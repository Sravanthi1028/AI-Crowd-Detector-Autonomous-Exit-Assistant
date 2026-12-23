# 🚨 AI Crowd Detector & Autonomous Exit Assistant

### 🤖 AI-Powered Crowd Monitoring | 🚶 Smart Emergency Exit Routing | 🗺️ Real-Time Visualization

An intelligent crowd monitoring and emergency exit assistance platform that combines **Artificial Intelligence, Computer Vision, and Geospatial Analysis** to support crowd observation and emergency route planning in public environments.

Powered by **YOLOv8, OpenCV, Python, and Streamlit**, the system detects people through a live camera feed, monitors configurable crowd thresholds, and generates alternative walking routes to designated emergency exits.

With an integrated **Flask routing backend, Google Maps visualization, and SQLite database**, the platform provides a centralized interface for crowd monitoring, emergency incident tracking, and manual security reporting.

---

## ✨ Key Highlights

| Feature | Description |
|---|---|
| 👥 Real-Time Detection | YOLOv8-based person detection through a live camera |
| 🚨 Crowd Alerts | Configurable crowd threshold monitoring |
| 🚶 Emergency Routing | Alternative walking routes to designated exits |
| 🧠 Smart Recommendation | Recommends the route with the lowest calculated cost |
| 🗺️ Map Visualization | Displays emergency routes using Google Maps |
| 📋 Incident Tracking | Automatically records crowd threshold incidents |
| 🛡️ Security Dashboard | Manual security incident reporting |
| 💾 Persistent Storage | SQLite-based incident and security history |

---

## 🎯 Project Overview

Crowd management is an important aspect of public safety, particularly in environments such as public gatherings, event venues, and crowded spaces.

The **AI Crowd Detector & Autonomous Exit Assistant** is designed to demonstrate how AI-based person detection and geospatial routing can work together in an integrated monitoring platform.

The system continuously processes camera frames, identifies people using YOLOv8, and compares the detected count against a configurable threshold.

When the threshold is reached during active monitoring, the application generates an emergency alert and communicates with a Flask-based routing service to retrieve alternative walking routes to configured exits.

The dashboard presents route information, highlights the recommended route, and maintains persistent records of emergency incidents and manually reported security concerns.

---

## 🔥 Core Features

### 👥 1. AI-Based Crowd Detection
- Real-time person detection using YOLOv8.
- Live camera processing with OpenCV and WebRTC.
- Person counting and annotated video output.
- Configurable detection confidence threshold.

### 🚨 2. Intelligent Crowd Monitoring
- Customizable crowd threshold.
- Automatic threshold-based emergency alerts.
- Live monitoring status.
- Camera connection and frame availability checks.

### 🚶 3. Autonomous Emergency Exit Routing
- Flask-based routing API.
- Walking-road network analysis using OSMnx.
- Graph-based route computation using NetworkX.
- Multiple alternative routes to configured emergency exits.

### 🧠 4. Smart Exit Recommendation
- Evaluates available route costs.
- Identifies the lowest-cost calculated route.
- Displays recommended exit and route distance.
- Provides alternative route comparisons.

### 🗺️ 5. Google Maps Integration
- Interactive route visualization.
- Crowd location marker.
- Emergency exit markers.
- Multiple route paths displayed on the map.

### 📋 6. Emergency Incident Management
- Automatic crowd emergency incident logging.
- Timestamp-based incident records.
- Detected person count and configured threshold.
- Generated route count tracking.

### 🛡️ 7. Security Alert Dashboard
- Manual reporting of security concerns.
- Unattended bag and suspicious object categories.
- Incident description and timestamp storage.
- Pending Human Review status.

### 💾 8. SQLite Persistent History
- Permanent local incident storage.
- Security alert history management.
- Records retained after application restarts.
- Database-backed dashboard information.

---

## 🏗️ System Architecture

The platform consists of two main components:

**Frontend – Streamlit**
- Live camera interface.
- YOLOv8 detection.
- Crowd monitoring dashboard.
- Incident and security reporting.
- Route recommendation display.
- SQLite database integration.

**Backend – Flask**
- Receives event coordinates and emergency exit locations.
- Retrieves walking-road network information.
- Calculates alternative walking routes.
- Returns route data to the Streamlit application.

### 🔄 System Workflow

```text
       📷 Live Camera Feed
                |
                v
        OpenCV + WebRTC
                |
                v
        YOLOv8 Detection
                |
                v
         Person Counting
                |
                v
       Crowd Threshold Check
                |
          +-----+-----+
          |           |
        Normal      Alert
          |           |
          v           v
      Monitoring   Flask API
                      |
                      v
                OSMnx + NetworkX
                      |
                      v
               Alternative Routes
                      |
                      v
              Smart Recommendation
                      |
                      v
              Google Maps Display

       📋 Incident & Security Logs
                      |
                      v
                 SQLite DB
```

---

## 🛠️ Technology Stack

**Programming Language**
- Python

**Artificial Intelligence & Computer Vision**
- YOLOv8
- OpenCV

**Frontend & Video Processing**
- Streamlit
- Streamlit-WebRTC
- PyAV

**Backend & Routing**
- Flask
- OSMnx
- NetworkX
- Requests

**Visualization & Storage**
- Google Maps JavaScript API
- SQLite

---

## 📁 Project Structure

```text
AI-Crowd-Detector-Autonomous-Exit-Assistant/
│
├── 📄 app.py
├── 📄 routing_api.py
├── 📄 requirements.txt
├── 📄 README.md
├── 📄 .gitignore
│
├── 🤖 yolov8n.pt
│
└── 📂 .streamlit/
    └── 📄 secrets.toml.example
```

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `routing_api.py` | Flask routing backend |
| `requirements.txt` | Python dependencies |
| `yolov8n.pt` | Pretrained YOLOv8 model weights |
| `README.md` | Project documentation |
| `.gitignore` | Excludes sensitive and unnecessary files |
| `secrets.toml.example` | Example configuration |

💡 The `crowd_detector.db` SQLite database is generated automatically when the application runs.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Crowd-Detector-Autonomous-Exit-Assistant.git
```

```bash
cd AI-Crowd-Detector-Autonomous-Exit-Assistant
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Configure API Settings

Create `.streamlit/secrets.toml`:

```toml
ROUTING_API_URL = "http://127.0.0.1:5000/routes"
GOOGLE_MAPS_JS_API_KEY = "YOUR_GOOGLE_MAPS_API_KEY"
```

Google Maps visualization is optional. The routing service can operate without the Google Maps key.

### 5️⃣ Start the Routing Backend

Open Terminal 1:

```bash
python routing_api.py
```

### 6️⃣ Launch the Streamlit Application

Open Terminal 2:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

🎉 Your AI Crowd Detector application is now ready to run!

---

## 💾 Database Management

The application uses SQLite for persistent local data storage.

**Database:** `crowd_detector.db`

| Database Table | Stored Information |
|---|---|
| `incident_logs` | Crowd emergency incidents |
| `security_alerts` | Manually reported security concerns |

The application retains records after restarting Streamlit. The dashboard displays the latest 50 records from each table.

---

## ⚠️ Important Notes & Limitations

- The system detects people using a pretrained YOLOv8 model.
- Security concerns are manually reported; automatic weapon or suspicious-object detection is not implemented.
- Security reports require human review.
- Route recommendations use calculated costs, including simulated density in the current implementation.
- A recommended route is not guaranteed to be safe or unobstructed.
- Google Maps visualization requires an appropriately configured API key.
- SQLite provides local storage rather than centralized multi-user storage.
- This project is an educational prototype, not a certified emergency response system.

---

## 🚀 Future Scope

- Advanced crowd density estimation.
- Improved congestion analysis.
- More comprehensive route risk assessment.
- Security alert review and resolution workflows.
- Historical incident analytics.
- Centralized database integration.
- Scalable deployment for controlled multi-user environments.

---

## 🎓 Project Objective

The objective of this project is to demonstrate the practical application of **Artificial Intelligence, Computer Vision, Backend API Development, Geospatial Analysis, and Database Management** in an integrated crowd monitoring and emergency exit assistance platform.

---

## 👩‍💻 Developed With

**Python | YOLOv8 | OpenCV | Streamlit | Flask | OSMnx | NetworkX | Google Maps | SQLite**

