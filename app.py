
import streamlit as st
import streamlit.components.v1 as components
import cv2
import av
import time
import os
import json
import html
import requests
import threading
import sqlite3
from datetime import datetime

from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Crowd Detector",
    page_icon="👥",
    layout="wide"
)

st.title("AI Crowd Detector & Autonomous Exit Assistant")
st.caption("Intelligent Crowd Monitoring and Emergency Exit Routing")


# ==========================================================
# SQLITE DATABASE
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "crowd_detector.db")


def get_db_connection():
    connection = sqlite3.connect(DB_FILE, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    with get_db_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS incident_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT NOT NULL,
                detected_persons INTEGER NOT NULL,
                threshold INTEGER NOT NULL,
                routes_generated INTEGER DEFAULT 0,
                status TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS security_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)


def save_incident(person_count, threshold):

    with get_db_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO incident_logs (
                time,
                detected_persons,
                threshold,
                routes_generated,
                status
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
            int(person_count),
            int(threshold),
            0,
            "Emergency Alert"
        ))

        return cursor.lastrowid


def update_incident_routes(incident_id, route_count):

    if incident_id is None:
        return

    with get_db_connection() as connection:

        connection.execute("""
            UPDATE incident_logs
            SET routes_generated = ?
            WHERE id = ?
        """, (int(route_count), int(incident_id)))


def get_incident_logs():

    with get_db_connection() as connection:

        rows = connection.execute("""
            SELECT
                time AS 'Time',
                detected_persons AS 'Detected Persons',
                threshold AS 'Threshold',
                routes_generated AS 'Routes Generated',
                status AS 'Status'
            FROM incident_logs
            ORDER BY id DESC
            LIMIT 50
        """).fetchall()

        return [dict(row) for row in rows]


def get_incident_count():

    with get_db_connection() as connection:

        result = connection.execute("""
            SELECT COUNT(*) FROM incident_logs
        """).fetchone()

        return result[0]


def clear_incident_logs():

    with get_db_connection() as connection:
        connection.execute("DELETE FROM incident_logs")


def save_security_alert(category, description):

    with get_db_connection() as connection:

        connection.execute("""
            INSERT INTO security_alerts (
                time,
                category,
                description,
                status
            )
            VALUES (?, ?, ?, ?)
        """, (
            datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
            category,
            description,
            "Pending Human Review"
        ))


def get_security_alerts():

    with get_db_connection() as connection:

        rows = connection.execute("""
            SELECT
                time AS 'Time',
                category AS 'Category',
                description AS 'Description',
                status AS 'Status'
            FROM security_alerts
            ORDER BY id DESC
            LIMIT 50
        """).fetchall()

        return [dict(row) for row in rows]


def get_security_alert_count():

    with get_db_connection() as connection:

        result = connection.execute("""
            SELECT COUNT(*) FROM security_alerts
        """).fetchone()

        return result[0]


def get_pending_security_count():

    with get_db_connection() as connection:

        result = connection.execute("""
            SELECT COUNT(*)
            FROM security_alerts
            WHERE status = 'Pending Human Review'
        """).fetchone()

        return result[0]


def clear_security_alerts():

    with get_db_connection() as connection:
        connection.execute("DELETE FROM security_alerts")


try:
    initialize_database()

except sqlite3.Error as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()


# ==========================================================
# CONFIGURATION
# ==========================================================

def get_setting(key, default=""):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


ROUTING_API_URL = get_setting(
    "ROUTING_API_URL",
    "http://127.0.0.1:5000/routes"
)

GOOGLE_MAPS_API_KEY = get_setting(
    "GOOGLE_MAPS_JS_API_KEY"
)


# ==========================================================
# SESSION STATE
# ==========================================================

defaults = {
    "last_routes": [],
    "last_alert_time": 0,
    "route_error": "",
    "route_signature": None,
    "previous_crowd_alert": False,
    "last_incident_id": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# SHARED CAMERA DATA
# ==========================================================

class SharedState:

    def __init__(self):

        self.lock = threading.Lock()
        self.person_count = 0
        self.last_frame_time = 0
        self.camera_error = ""


@st.cache_resource
def get_shared_state():
    return SharedState()


shared_state = get_shared_state()


# ==========================================================
# YOLO MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


try:

    model = load_model()

except Exception as error:

    st.error(f"YOLO model loading failed: {error}")
    st.stop()


# ==========================================================
# YOLO VIDEO PROCESSOR
# ==========================================================

class CrowdDetectionProcessor(VideoProcessorBase):

    def __init__(self):

        self.model = model
        self.shared = shared_state

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        try:

            results = self.model(
                image,
                classes=[0],
                conf=0.35,
                verbose=False
            )

            result = results[0]

            count = (
                len(result.boxes)
                if result.boxes is not None
                else 0
            )

            annotated = result.plot()

            with self.shared.lock:

                self.shared.person_count = count
                self.shared.last_frame_time = time.time()
                self.shared.camera_error = ""

            return av.VideoFrame.from_ndarray(
                annotated,
                format="bgr24"
            )

        except Exception as error:

            with self.shared.lock:
                self.shared.camera_error = str(error)

            return frame


# ==========================================================
# SIDEBAR CONFIGURATION
# ==========================================================

st.sidebar.title("System Configuration")

st.sidebar.info(
    "Allow browser camera permission when starting monitoring."
)

crowd_limit = st.sidebar.number_input(
    "Crowd Threshold",
    min_value=1,
    max_value=10000,
    value=20,
    step=1
)

event_lat = st.sidebar.number_input(
    "Event Latitude",
    value=13.6288,
    format="%.6f"
)

event_lon = st.sidebar.number_input(
    "Event Longitude",
    value=79.4192,
    format="%.6f"
)

exits_json = st.sidebar.text_area(
    "Emergency Exit Locations",
    value='''[
    {
        "name": "Exit 1",
        "lat": 13.6300,
        "lon": 79.4200
    },
    {
        "name": "Exit 2",
        "lat": 13.6270,
        "lon": 79.4180
    }
]''',
    height=180
)


# ==========================================================
# VALIDATE EXIT LOCATIONS
# ==========================================================

def validate_exits():

    try:

        exits = json.loads(exits_json)

        if not isinstance(exits, list) or not exits:
            raise ValueError("At least one exit is required.")

        for point in exits:

            point["lat"] = float(point["lat"])
            point["lon"] = float(point["lon"])

            if not -90 <= point["lat"] <= 90:
                raise ValueError("Invalid exit latitude.")

            if not -180 <= point["lon"] <= 180:
                raise ValueError("Invalid exit longitude.")

            point.setdefault("name", "Emergency Exit")

        return exits

    except Exception as error:

        st.error(f"Invalid exit configuration: {error}")
        return []


# ==========================================================
# ROUTING API
# ==========================================================

def call_routing_api(source, exits):

    payload = {
        "source": source,
        "targets": exits,
        "k": 3
    }

    try:

        response = requests.post(
            ROUTING_API_URL,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        return data.get("features", [])

    except requests.exceptions.RequestException as error:

        st.session_state.route_error = str(error)
        return []

    except Exception as error:

        st.session_state.route_error = str(error)
        return []


# ==========================================================
# SMART EMERGENCY EXIT RECOMMENDATION
# ==========================================================

def get_smart_recommendation(features):

    valid_routes = []

    for route in features:

        properties = route.get("properties", {})

        try:

            cost = float(properties["cost"])
            distance = float(properties["length_m"])

            if cost >= 0 and distance >= 0:

                valid_routes.append({
                    "route": route,
                    "cost": cost,
                    "distance": distance,
                    "exit": properties.get(
                        "target_name",
                        "Emergency Exit"
                    )
                })

        except (KeyError, TypeError, ValueError):
            continue

    if not valid_routes:
        return None

    return min(
        valid_routes,
        key=lambda item: item["cost"]
    )


# ==========================================================
# GOOGLE MAPS VISUALIZATION
# ==========================================================

def display_routes(features, source):

    if not GOOGLE_MAPS_API_KEY:

        st.info(
            "Google Maps API key is not configured. "
            "Route calculations can still work."
        )

        return

    route_data = []

    for feature in features:

        geometry = feature.get("geometry", {})
        properties = feature.get("properties", {})

        coordinates = geometry.get("coordinates", [])

        if not coordinates:
            continue

        path = [
            {
                "lat": point[1],
                "lng": point[0]
            }
            for point in coordinates
        ]

        route_data.append({
            "path": path,
            "name": properties.get(
                "target_name",
                "Emergency Exit"
            )
        })

    if not route_data:

        st.info("No route geometry available.")
        return

    safe_key = html.escape(
        GOOGLE_MAPS_API_KEY,
        quote=True
    )

    map_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            #map {{
                height: 500px;
                width: 100%;
            }}
        </style>
    </head>
    <body>

        <div id="map"></div>

        <script>
            const routeData = {json.dumps(route_data)};

            const source = {{
                lat: {float(source["lat"])},
                lng: {float(source["lon"])}
            }};

            function initMap() {{

                const map = new google.maps.Map(
                    document.getElementById("map"),
                    {{
                        zoom: 16,
                        center: source
                    }}
                );

                const bounds = new google.maps.LatLngBounds();

                bounds.extend(source);

                new google.maps.Marker({{
                    position: source,
                    map: map,
                    title: "Crowd Location"
                }});

                const colors = [
                    "#008000",
                    "#0000FF",
                    "#FF0000",
                    "#FFA500"
                ];

                routeData.forEach((route, index) => {{

                    new google.maps.Polyline({{
                        path: route.path,
                        geodesic: true,
                        strokeColor: colors[index % colors.length],
                        strokeOpacity: 0.9,
                        strokeWeight: 5,
                        map: map
                    }});

                    route.path.forEach(point => {{
                        bounds.extend(point);
                    }});

                    const destination =
                        route.path[route.path.length - 1];

                    new google.maps.Marker({{
                        position: destination,
                        map: map,
                        title: route.name
                    }});

                }});

                map.fitBounds(bounds);
            }}
        </script>

        <script async defer
            src="https://maps.googleapis.com/maps/api/js?key={safe_key}&callback=initMap">
        </script>

    </body>
    </html>
    """

    components.html(
        map_html,
        height=520,
        scrolling=False
    )


# ==========================================================
# CAMERA CONTROLS AND LIVE VIDEO
# ==========================================================

st.subheader("Camera Controls")

ctx = webrtc_streamer(
    key="crowd-detection-camera",
    video_processor_factory=CrowdDetectionProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)


# ==========================================================
# LIVE MONITORING DASHBOARD
# ==========================================================

@st.fragment(run_every=1)
def live_dashboard():

    st.subheader("Live Monitoring Dashboard")

    is_active = (
        ctx.state.playing
        if ctx is not None
        else False
    )

    with shared_state.lock:

        person_count = shared_state.person_count
        frame_time = shared_state.last_frame_time
        camera_error = shared_state.camera_error

    col1, col2, col3 = st.columns(3)

    col1.metric("Detected Persons", person_count)
    col2.metric("Crowd Threshold", crowd_limit)

    col3.metric(
        "Monitoring Status",
        "Active" if is_active else "Inactive"
    )

    if camera_error:

        st.error(f"Detection error: {camera_error}")

    elif is_active and frame_time > 0:

        st.success("Live camera monitoring is running.")

    elif is_active:

        st.info("Camera is connecting...")

    else:

        st.info("Monitoring is inactive.")

    # CROWD ALERT

    if not is_active or frame_time <= 0:

        st.info(
            "Start camera monitoring to check crowd levels."
        )

    elif time.time() - frame_time > 10:

        st.warning(
            "No recent camera frames received. "
            "Check camera permission or connection."
        )

    elif person_count >= crowd_limit:

        st.error("Crowd threshold exceeded!")

    else:

        st.success(
            "Crowd level is within the configured threshold."
        )

    # ======================================================
    # SQLITE EMERGENCY INCIDENT LOG
    # ======================================================

    active_alert = (
        is_active
        and frame_time > 0
        and time.time() - frame_time <= 10
        and person_count >= crowd_limit
    )

    if (
        active_alert
        and not st.session_state.previous_crowd_alert
    ):

        try:

            incident_id = save_incident(
                person_count,
                crowd_limit
            )

            st.session_state.last_incident_id = incident_id

        except sqlite3.Error as error:

            st.error(f"Could not save incident: {error}")

    st.session_state.previous_crowd_alert = active_alert

    # ======================================================
    # ROUTE CALCULATION
    # ======================================================

    if active_alert:

        current_time = time.time()

        if (
            current_time -
            st.session_state.last_alert_time >= 30
        ):

            exits = validate_exits()

            if exits:

                source = {
                    "lat": float(event_lat),
                    "lon": float(event_lon)
                }

                routes = call_routing_api(
                    source,
                    exits
                )

                if routes:

                    st.session_state.last_routes = routes
                    st.session_state.route_error = ""

                    try:

                        update_incident_routes(
                            st.session_state.last_incident_id,
                            len(routes)
                        )

                    except sqlite3.Error as error:

                        st.error(
                            f"Could not update incident routes: {error}"
                        )

                    st.session_state.last_alert_time = current_time

                    st.rerun()

                else:

                    st.session_state.last_alert_time = current_time

    # CAMERA FRAME STATUS

    if is_active and frame_time > 0:

        if time.time() - frame_time > 10:

            st.warning(
                "No recent camera frames received. "
                "Check camera permission or connection."
            )

    # ======================================================
    # INCIDENT LOG DISPLAY FROM SQLITE
    # ======================================================

    st.divider()

    st.subheader("Emergency Incident Alert Log")

    try:

        incident_logs = get_incident_logs()
        total_incidents = get_incident_count()

        st.caption(
            f"Total incidents permanently saved: {total_incidents}"
        )

        if incident_logs:

            st.dataframe(
                incident_logs,
                use_container_width=True,
                hide_index=True
            )

            if st.button(
                "Clear Incident History",
                key="clear_incident_history"
            ):

                clear_incident_logs()

                st.session_state.last_incident_id = None
                st.session_state.previous_crowd_alert = False

                st.success("Incident history cleared.")

                st.rerun()

        else:

            st.info(
                "No emergency incidents recorded yet. "
                "An incident will be saved when the crowd "
                "threshold is exceeded during active monitoring."
            )

    except sqlite3.Error as error:

        st.error(f"Could not load incident history: {error}")


live_dashboard()


# ==========================================================
# SECURITY ALERT DASHBOARD
# ==========================================================

st.divider()

st.subheader("Security Alert Dashboard")

st.caption(
    "Security personnel can manually report suspicious "
    "objects or other security concerns for human review."
)

# ==========================================================
# SECURITY ALERT SUMMARY FROM SQLITE
# ==========================================================

try:

    total_security_alerts = get_security_alert_count()
    pending_alerts = get_pending_security_count()

except sqlite3.Error as error:

    st.error(f"Could not load security alert summary: {error}")

    total_security_alerts = 0
    pending_alerts = 0

security_col1, security_col2 = st.columns(2)

security_col1.metric(
    "Total Security Alerts",
    total_security_alerts
)

security_col2.metric(
    "Pending Human Review",
    pending_alerts
)


# ==========================================================
# SECURITY ALERT REPORTING FORM
# ==========================================================

with st.form("security_alert_form"):

    st.markdown("### Report a Security Concern")

    alert_category = st.selectbox(
        "Alert Category",
        [
            "Unattended Bag",
            "Suspicious Object",
            "Other Security Concern"
        ]
    )

    alert_description = st.text_area(
        "Location / Alert Description",
        placeholder=(
            "Describe the location and security concern..."
        )
    )

    submit_alert = st.form_submit_button(
        "Record Security Alert"
    )

    if submit_alert:

        if not alert_description.strip():

            st.warning("Please enter an alert description.")

        else:

            try:

                save_security_alert(
                    alert_category,
                    alert_description.strip()
                )

                st.success(
                    "Security alert saved permanently."
                )

                st.rerun()

            except sqlite3.Error as error:

                st.error(
                    f"Could not save security alert: {error}"
                )


# ==========================================================
# SECURITY INCIDENT HISTORY FROM SQLITE
# ==========================================================

st.subheader("Security Incident History")

try:

    security_alerts = get_security_alerts()

    if security_alerts:

        st.dataframe(
            security_alerts,
            use_container_width=True,
            hide_index=True
        )

        if st.button(
            "Clear Security Alert History",
            key="clear_security_alerts"
        ):

            clear_security_alerts()

            st.success("Security alert history cleared.")

            st.rerun()

    else:

        st.info(
            "No security alerts have been reported yet."
        )

except sqlite3.Error as error:

    st.error(f"Could not load security history: {error}")


# ==========================================================
# SMART EMERGENCY EXIT RECOMMENDATION + ROUTES
# ==========================================================

st.divider()

st.subheader("Smart Emergency Exit Recommendation")

routes = st.session_state.last_routes

if routes:

    recommendation = get_smart_recommendation(routes)

    if recommendation:

        st.success("SMART ROUTE ANALYSIS COMPLETED")

        st.markdown("### Recommended Emergency Exit")

        rec_col1, rec_col2, rec_col3 = st.columns(3)

        rec_col1.metric(
            "Recommended Exit",
            recommendation["exit"]
        )

        rec_col2.metric(
            "Distance",
            f'{recommendation["distance"]:.2f} m'
        )

        rec_col3.metric(
            "Calculated Route Cost",
            f'{recommendation["cost"]:.2f}'
        )

        st.info(
            "Recommendation is based on the lowest calculated "
            "route cost among available routes. Current route "
            "cost uses simulated density."
        )

    else:

        st.warning(
            "Unable to calculate a recommendation. "
            "Valid route cost and distance values are unavailable."
        )

    # ALL ALTERNATIVE ROUTES

    st.divider()

    st.subheader("All Available Emergency Exit Routes")

    for index, route in enumerate(routes, start=1):

        properties = route.get("properties", {})

        exit_name = properties.get(
            "target_name",
            "Emergency Exit"
        )

        try:

            distance = float(
                properties.get("length_m", 0)
            )

            cost = float(
                properties.get("cost", 0)
            )

        except (TypeError, ValueError):

            distance = 0
            cost = 0

        is_recommended = (
            recommendation is not None
            and route is recommendation["route"]
        )

        if is_recommended:

            st.success(
                f"⭐ Route {index}: {exit_name} "
                "— SMART RECOMMENDATION"
            )

        else:

            st.write(f"**Route {index}:** {exit_name}")

        st.write(f"Distance: {distance:.2f} metres")
        st.write(f"Route cost: {cost:.2f}")

        st.divider()

    # GOOGLE MAPS VISUALIZATION

    display_routes(
        routes,
        {
            "lat": float(event_lat),
            "lon": float(event_lon)
        }
    )

else:

    st.info(
        "Emergency routes will appear when a crowd alert "
        "is triggered and the routing API returns routes."
    )

if st.session_state.route_error:

    st.error(
        f"Routing error: {st.session_state.route_error}"
    )


# ==========================================================
# DATABASE STATUS
# ==========================================================

st.divider()

st.subheader("Database Status")

db_col1, db_col2 = st.columns(2)

db_col1.metric(
    "Database",
    "SQLite"
)

db_col2.metric(
    "Storage Status",
    "Connected"
)

st.caption(
    f"Database file: {DB_FILE}"
)


# ==========================================================
# SYSTEM STATUS
# ==========================================================

st.divider()

st.subheader("System Status")

status_col1, status_col2 = st.columns(2)

status_col1.metric(
    "Detection Engine",
    "YOLOv8 Active"
)

status_col2.metric(
    "Notification Service",
    "Not Enabled"
)

st.caption(
    "SMS notifications are not included in this version. "
    "Crowd detection and route calculation work independently."
)


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "AI Crowd Detector & Autonomous Exit Assistant | "
    "YOLOv8 | OpenCV | Flask | OSMnx | NetworkX | SQLite"
)
