# Real-Time People Tracking & Zone-Based Occupancy Analytics

### Professional AI-Powered Surveillance Intelligence & Behavioral Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Real--time%20Detection-00FFFF?logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-white?logo=opencv&logoColor=white)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

---

## 2. Project Overview

This project is an advanced **AI-powered surveillance analytics platform** designed to transform standard video feeds into actionable spatial intelligence. By combining state-of-the-art computer vision (YOLOv8) with robust multi-object tracking (DeepSORT), the system provides high-fidelity data on pedestrian movement, occupancy density, and behavioral patterns.

In modern surveillance, public safety, and facility management, understanding *how* people move through a space is as critical as knowing *how many* are present. This system solves the "black box" problem of traditional surveillance by providing granular insights into dwell times, zone-based engagement, and traffic flow bottlenecks.

### Real-World Applications:
*   **Spatial Intelligence:** Identify high-engagement zones and optimize regional layouts.
*   **Public Safety:** Monitor crowd density in real-time to prevent over-crowding in transit hubs.
*   **Smart Buildings:** Optimize HVAC and lighting based on actual occupancy heatmaps.
*   **Warehouse Logistics:** Track personnel movement to identify workflow inefficiencies.

---

## 3. Key Features

*   🚀 **High-Performance Detection:** Leverages **YOLOv8** for rapid and accurate person detection.
*   🆔 **Persistent Multi-Object Tracking:** Integrated **DeepSORT** for consistent identity tracking across frames, even through occlusions.
*   📐 **Dynamic Zone Configuration:** Interactive **Fabric.js** interface for drawing custom polygon detection zones on the fly.
*   📊 **Zonal Occupancy Analytics:** Real-time tracking of entry/exit counts, unique visitors, and peak occupancy per zone.
*   🕒 **Dwell Time Intelligence:** Precise calculation of how long individuals spend in specific regions.
*   🔥 **Occupancy Heatmaps:** Generation of smooth, density-based hotspots using Gaussian smoothing.
*   🛤️ **Pedestrian Trajectories:** Visualization of movement paths with fading history and anti-clutter logic.
*   📈 **Interactive Dashboard:** Multi-tabbed interface with **Plotly.js** for deep-dive temporal and spatial analysis.
*   🤖 **AI-Style Insights:** Automated summaries that interpret data trends into human-readable intelligence.
*   💾 **Comprehensive Exports:** One-click downloads for CSV frame logs, JSON summaries, and annotated video assets.

---

## 4. System Workflow

The system operates on a linear computer vision pipeline that transforms raw pixels into structured analytical data.

```mermaid
graph TD
    A[Video Input] --> B[YOLOv8 Object Detection]
    B --> C[DeepSORT Tracking ID Assignment]
    C --> D[Centroid-to-Zone Mapping]
    D --> E[Analytics Engine Statistics Update]
    E --> F[Heatmap & Trajectory Generation]
    F --> G[Interactive Dashboard Visualization]
    G --> H[Export results: CSV/JSON/MP4]
```

---

## 5. Project Architecture

The codebase is structured for modularity and scalability:

*   `app.py`: The Flask server and REST API handling video uploads, zone configuration, and data retrieval.
*   `tracker.py`: The core CV pipeline executing YOLO detection, DeepSORT tracking, and visual asset generation.
*   `analytics.py`: The business logic engine that processes raw tracks into occupancy, dwell time, and flow metrics.
*   `zone_config.py`: Utilities for saving and loading user-defined polygon configurations.
*   `ui_helpers.py`: Helper functions for dashboard rendering and interaction.
*   `templates/`: HTML5/CSS3/JS frontend featuring Fabric.js and Plotly.js.
*   `input/`: Staging area for uploaded surveillance footage.
*   `output/`: Storage for generated analytics assets (Videos, CSVs, Heatmaps).
*   `config/`: Persistent storage for zone layout definitions.

---

## 6. Zone Definition Logic

Users can dynamically define any number of polygon zones. The system uses a **Point-in-Polygon (PIP)** algorithm to assign individuals to zones.
*   **Centroid Logic:** The **bottom-center point** of the bounding box is used for zone assignment.
*   **Why Bottom-Center?** This point represents the "feet" of the person, providing the most accurate ground-plane coordinate for spatial mapping.
*   **Overlap Strategy:** If a point falls within multiple overlapping zones, the system logs the transition to ensure multi-zone engagement is captured.

---

## 7. Tracking Logic

The tracking system is built for stability in crowded environments:
*   **Confirmed Track Filtering:** Only tracks that persist for a minimum number of frames (`n_init`) are logged to eliminate "ghost tracks" from detection noise.
*   **Occlusion Handling:** DeepSORT uses **Kalman Filtering** to predict positions during brief occlusions.
*   **Parameter Tuning:**
    *   `max_age`: Increased to allow IDs to persist during longer disappearances.
    *   `n_init`: Set to filter out transient false-positive detections.
    *   `cosine_distance`: Tuned for optimal re-identification (Re-ID) performance.

---

## 8. Analytics Implemented

### Per-Zone Metrics
| Metric | Description |
| :--- | :--- |
| **Unique Visitors** | Count of distinct Track IDs that entered the zone. |
| **Total Entries/Exits** | Directional flow balance for traffic analysis. |
| **Average Dwell Time** | Mean engagement duration per visitor. |
| **Peak Occupancy** | The maximum number of concurrent people detected. |
| **Peak Timestamp** | Precise time when the zone was at maximum capacity. |

### Per-Person Metrics
*   **Track Life History:** Total visibility duration from entry to exit.
*   **Zone Journey:** Sequence of zones visited (e.g., *Zone A -> Zone B -> Exit*).
*   **Re-entry Tracking:** Detecting if the same ID returns to a previously visited area.

---

## 9. Dashboard Features

The dashboard is organized into three primary operational tabs:

1.  **Setup & Processing:** Upload video, draw detection zones, and trigger the processing pipeline.
2.  **Annotated Video:** View the processed output with bounding boxes, tracking IDs, and real-time KPI cards.
3.  **Analysis:** Deep-dive into 10+ interactive charts, heatmaps, and trajectory maps with automated AI insights.

---

## 10. Visualizations

*   📊 **Occupancy Trend:** Line chart showing how many people were in each zone over time.
*   🍩 **Visitor Distribution:** Share of total traffic per region.
*   📉 **Dwell Time Bar:** Comparison of engagement levels across zones.
*   🔥 **Occupancy Heatmap:** Visualizes "hotspots" where people spend the most time.
*   🛤️ **Trajectory Map:** Displays the "flow rivers" of pedestrian movement.
*   ⚖️ **Flow Balance:** Entry vs. Exit bars to identify accumulation points.

---

## 11. Track ID Analytics (New)

The system now supports **Individual Behavioral Analysis**. Users can select a specific Tracking ID to:
*   Visualize the exact movement path of that individual.
*   Inspect their zone-by-zone dwell time breakdown.
*   View a chronological log of their spatial transitions.

---

## 12. Performance Optimization

*   **Frame Skipping:** Configurable skip logic (e.g., processing every 2nd frame) to double throughput on CPU-bound systems.
*   **Inference Scaling:** Automatic resizing of frames to 640px for optimized YOLO inference speed.
*   **Trajectory Limiting:** History windowing (last 30 points) to prevent visual noise in long-running videos.
*   **Vectorized Calculations:** NumPy-based spatial checks for high-speed zone assignment.

---

## 13. Challenges & Solutions

*   **ID Switching:** Resolved by tuning the DeepSORT cosine distance threshold and increasing Kalman Filter `max_age`.
*   **Trajectory Clutter:** Solved by implementing a sliding-window history with alpha-fading for older segments.
*   **Processing Latency:** Addressed via frame-skipping and inference-size optimization.
*   **Heatmap "Stretching":** Fixed by moving from path-based heat to centroid-density accumulation with large Gaussian smoothing.

---

## 14. Output Files

*   🎬 `annotated_video.mp4`: Full surveillance footage with AI overlays.
*   📊 `frame_log.csv`: Frame-by-frame occupancy counts for external analysis.
*   📝 `event_log.csv`: Chronological list of every entry, exit, and transition event.
*   🔥 `heatmap.png`: High-resolution occupancy density visualization.
*   🛤️ `trajectories.png`: Static map of all pedestrian movement paths.
*   📋 `zone_summary.json`: Detailed statistical breakdown for all configured zones.

---

## 15. Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/realtime-ppl-tracking.git
cd realtime-ppl-tracking

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 16. Requirements

*   `ultralytics` (YOLOv8)
*   `opencv-python`
*   `deep-sort-realtime`
*   `flask`
*   `plotly`
*   `pandas`
*   `numpy`
*   `fabric` (via CDN)

---

## 17. How to Run

1.  **Start the Server:**
    ```bash
    python app.py
    ```
2.  **Open Dashboard:** Navigate to `http://localhost:5000`.
3.  **Upload:** Drag and drop your surveillance video into the Setup tab.
4.  **Configure:** Draw your detection zones on the first frame snapshot.
5.  **Process:** Click "Run Pipeline" and wait for the AI analysis to complete.
6.  **Analyze:** Explore the Video and Analysis tabs for insights.

---

## 18. Results Preview

*   **Dashboard Overview:** *[Placeholder: Add Screenshot]*
*   **Annotated Video Feed:** *[Placeholder: Add Screenshot]*
*   **Occupancy Analytics:** *[Placeholder: Add Screenshot]*
*   **Density Heatmap:** *[Placeholder: Add Screenshot]*
*   **Movement Trajectories:** *[Placeholder: Add Screenshot]*

---

## 19. Demo Video

🚀 [Watch the Full Project Demo on YouTube/Google Drive](your-link-here)

---

## 20. Future Improvements

*   🌐 **Multi-Camera Support:** Cross-camera re-identification for tracking across large facilities.
*   ⚡ **GPU Acceleration:** CUDA/TensorRT integration for real-time 30FPS+ processing.
*   🚨 **Alert System:** Webhook/Email notifications for "Zone Full" or "Suspicious Dwell Time" triggers.
*   ☁️ **Cloud Deployment:** Dockerization for AWS/GCP surveillance scaling.

---

## 21. Conclusion

This project demonstrates the power of modern Computer Vision in turning passive surveillance into active behavioral intelligence. By providing a bridge between raw video data and structured spatial analytics, it empowers facility managers and analysts to make data-driven decisions that improve efficiency, safety, and engagement.

---
*Developed with ❤️ using Python and YOLOv8.*
