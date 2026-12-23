
from flask import Flask, request, jsonify
import osmnx as ox
import networkx as nx
from shapely.geometry import LineString, mapping
import random
import math


# ==================================================
# CONFIGURATION
# ==================================================

ox.settings.use_cache = True
ox.settings.log_console = False

app = Flask(__name__)

PLACE = "Tirupati, India"

# Tirupati city center
CENTER_POINT = (13.6288, 79.4192)

# Download walking network within 10 km of city center
GRAPH_DISTANCE = 10000

DEFAULT_K = 3
MAX_K = 5
MAX_TARGETS = 20
MAX_ROUTES = 6

DENSITY_BETA = 4.0

# Reject coordinates too far from the available road network
MAX_SNAP_DISTANCE = 2000


# ==================================================
# LOAD ROAD NETWORK ONCE
# ==================================================

print("Loading walking graph for:", PLACE)

try:
    G = ox.graph_from_point(
        CENTER_POINT,
        dist=GRAPH_DISTANCE,
        network_type="walk",
        simplify=True
    )

    if len(G.nodes) == 0:
        raise RuntimeError("Downloaded road graph is empty.")

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    print("Graph loaded successfully.")
    print("Nodes:", len(G.nodes))
    print("Edges:", len(G.edges))

except Exception as error:
    raise RuntimeError(
        f"Unable to load the Tirupati walking network: {error}"
    ) from error


# ==================================================
# INPUT VALIDATION
# ==================================================

def validate_coordinates(lat, lon):

    try:
        lat = float(lat)
        lon = float(lon)

    except (TypeError, ValueError):
        raise ValueError("Coordinates must be numbers.")

    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError("Coordinates must be finite.")

    if not -90 <= lat <= 90:
        raise ValueError("Invalid latitude.")

    if not -180 <= lon <= 180:
        raise ValueError("Invalid longitude.")

    return lat, lon


def validate_payload(payload):

    if not isinstance(payload, dict):
        raise ValueError("Invalid JSON payload.")

    source = payload.get("source")
    targets = payload.get("targets", [])

    if not isinstance(source, dict):
        raise ValueError("Valid source is required.")

    if not isinstance(targets, list) or not targets:
        raise ValueError("At least one target is required.")

    if len(targets) > MAX_TARGETS:
        raise ValueError("Too many targets.")

    if "lat" not in source or "lon" not in source:
        raise ValueError("Source latitude and longitude required.")

    source_lat, source_lon = validate_coordinates(
        source["lat"],
        source["lon"]
    )

    valid_targets = []

    for index, target in enumerate(targets):

        if not isinstance(target, dict):
            raise ValueError("Invalid target.")

        if "lat" not in target or "lon" not in target:
            raise ValueError("Target coordinates required.")

        lat, lon = validate_coordinates(
            target["lat"],
            target["lon"]
        )

        valid_targets.append({
            "name": str(
                target.get("name", f"Exit {index + 1}")
            ),
            "lat": lat,
            "lon": lon
        })

    try:
        k = int(payload.get("k", DEFAULT_K))

    except (TypeError, ValueError):
        raise ValueError("k must be an integer.")

    if not 1 <= k <= MAX_K:
        raise ValueError(
            f"k must be between 1 and {MAX_K}."
        )

    return {
        "source": {
            "lat": source_lat,
            "lon": source_lon
        },
        "targets": valid_targets,
        "k": k
    }


# ==================================================
# DISTANCE CALCULATION
# ==================================================

def haversine(lat1, lon1, lat2, lon2):

    radius = 6371000

    lat1 = math.radians(lat1)
    lat2 = math.radians(lat2)

    dlat = lat2 - lat1
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * radius * math.asin(
        math.sqrt(min(1.0, a))
    )


# ==================================================
# SIMULATE CROWD DENSITY
# ==================================================

def simulate_density(graph):

    # These are simulated values, not live road-level
    # crowd measurements from the YOLO camera.

    for u, v, key, data in graph.edges(
        keys=True,
        data=True
    ):

        length = float(data.get("length", 10.0))

        density = random.uniform(0.0, 0.8)

        base_time = float(
            data.get("travel_time", length / 1.2)
        )

        data["density"] = density

        data["dyn_weight"] = (
            base_time *
            (1.0 + DENSITY_BETA * density)
        )


# ==================================================
# FIND NEAREST ROAD NODE
# ==================================================

def nearest_node(lat, lon):

    try:

        node = ox.distance.nearest_nodes(
            G,
            X=lon,
            Y=lat
        )

        node_lat = G.nodes[node]["y"]
        node_lon = G.nodes[node]["x"]

        distance = haversine(
            lat,
            lon,
            node_lat,
            node_lon
        )

        if distance > MAX_SNAP_DISTANCE:
            raise ValueError(
                "Location is too far from the available "
                "walking network."
            )

        return node

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            "No nearby road node found. Check the "
            "coordinates and Tirupati map coverage."
        ) from error


# ==================================================
# BUILD ROUTING GRAPH
# ==================================================

def build_routing_graph(graph):

    H = nx.DiGraph()

    H.add_nodes_from(graph.nodes(data=True))

    for u, v, key, data in graph.edges(
        keys=True,
        data=True
    ):

        weight = float(
            data.get(
                "dyn_weight",
                data.get("travel_time", 1.0)
            )
        )

        edge = {
            "weight": weight,
            "length": float(data.get("length", 1.0)),
            "density": float(data.get("density", 0.0)),
            "geometry": data.get("geometry")
        }

        # Keep the lowest-cost parallel road edge.
        if not H.has_edge(u, v):

            H.add_edge(u, v, **edge)

        elif weight < H[u][v]["weight"]:

            H[u][v].update(edge)

    return H


# ==================================================
# BUILD ROUTE GEOMETRY
# ==================================================

def build_route_geometry(graph, H, path):

    coordinates = []

    for u, v in zip(path[:-1], path[1:]):

        edge = H[u][v]

        road_geometry = edge.get("geometry")

        if road_geometry is not None:

            points = list(road_geometry.coords)

            start = (
                graph.nodes[u]["x"],
                graph.nodes[u]["y"]
            )

            end = (
                graph.nodes[v]["x"],
                graph.nodes[v]["y"]
            )

            if len(points) >= 2:

                direct_distance = (
                    math.dist(points[0], start)
                    + math.dist(points[-1], end)
                )

                reverse_distance = (
                    math.dist(points[-1], start)
                    + math.dist(points[0], end)
                )

                if reverse_distance < direct_distance:
                    points.reverse()

        else:

            points = [
                (
                    graph.nodes[u]["x"],
                    graph.nodes[u]["y"]
                ),
                (
                    graph.nodes[v]["x"],
                    graph.nodes[v]["y"]
                )
            ]

        for point in points:

            if (
                not coordinates
                or math.dist(coordinates[-1], point) > 0.0000001
            ):
                coordinates.append(point)

    if len(coordinates) < 2:
        return None

    return LineString(coordinates)


# ==================================================
# K SHORTEST ROUTES
# ==================================================

def k_shortest_routes_for_pair(
    graph,
    H,
    source_node,
    target_node,
    k=3
):

    paths = []

    try:

        generator = nx.shortest_simple_paths(
            H,
            source_node,
            target_node,
            weight="weight"
        )

        for index, path in enumerate(generator):

            if index >= k:
                break

            total_cost = 0.0
            total_length = 0.0
            density_total = 0.0

            for u, v in zip(path[:-1], path[1:]):

                edge = H[u][v]

                total_cost += edge["weight"]
                total_length += edge["length"]

                density_total += (
                    edge["density"] * edge["length"]
                )

            density_score = (
                density_total / total_length
                if total_length > 0
                else 0.0
            )

            geometry = build_route_geometry(
                graph,
                H,
                path
            )

            if geometry is None:
                continue

            paths.append({
                "cost": total_cost,
                "length_m": total_length,
                "density_score": density_score,
                "geometry": mapping(geometry)
            })

    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []

    except Exception as error:

        app.logger.exception(
            "Route calculation failed: %s",
            error
        )

        return []

    return paths


# ==================================================
# ROUTING API
# ==================================================

@app.route("/routes", methods=["POST"])
def get_routes():

    payload = request.get_json(silent=True)

    if payload is None:

        return jsonify({
            "error": "Send valid JSON payload."
        }), 400

    try:

        data = validate_payload(payload)

        source = data["source"]
        targets = data["targets"]
        k = data["k"]

        source_node = nearest_node(
            source["lat"],
            source["lon"]
        )

        # Make a separate graph copy for this request.
        # This prevents simultaneous requests from
        # modifying each other's density values.

        request_graph = G.copy()

        simulate_density(request_graph)

        H = build_routing_graph(request_graph)

        results = []

        for target in targets:

            target_node = nearest_node(
                target["lat"],
                target["lon"]
            )

            routes = k_shortest_routes_for_pair(
                request_graph,
                H,
                source_node,
                target_node,
                k
            )

            for route in routes:

                route["target_name"] = target["name"]

                route["target_lat"] = target["lat"]
                route["target_lon"] = target["lon"]

                results.append(route)

        # Sort all exit routes by total travel cost.
        results.sort(
            key=lambda route: route["cost"]
        )

        features = []

        for index, route in enumerate(
            results[:MAX_ROUTES]
        ):

            features.append({

                "type": "Feature",

                "properties": {

                    "route_id": index + 1,

                    "target_name": route["target_name"],

                    "target_lat": route["target_lat"],

                    "target_lon": route["target_lon"],

                    "cost": round(route["cost"], 2),

                    "length_m": round(
                        route["length_m"], 2
                    ),

                    "density_score": round(
                        route["density_score"], 4
                    ),

                    "combined_score": round(
                        route["cost"], 2
                    )
                },

                "geometry": route["geometry"]
            })

        return jsonify({

            "type": "FeatureCollection",

            "features": features

        }), 200

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception(
            "Routing API error: %s",
            error
        )

        return jsonify({
            "error": "Internal routing error."
        }), 500


# ==================================================
# HEALTH CHECK
# ==================================================

@app.route("/health", methods=["GET"])
def health_check():

    return jsonify({

        "status": "online",

        "service": "Crowd Exit Routing API",

        "place": PLACE,

        "nodes": len(G.nodes),

        "edges": len(G.edges)

    }), 200


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":

    print("\n====================================")
    print("AI CROWD DETECTOR - ROUTING API")
    print("====================================")

    print("Location:", PLACE)

    print("Endpoint: http://127.0.0.1:5000/routes")

    print("Health: http://127.0.0.1:5000/health")

    print("Crowd density: Simulated")

    print("Twilio dependency: Not required")

    print("====================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
