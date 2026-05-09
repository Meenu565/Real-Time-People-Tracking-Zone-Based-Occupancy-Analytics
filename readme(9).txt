# Zone Tracker

A real-time people tracking and zone-based occupancy analytics system built with YOLOv8, DeepSORT, OpenCV, Pandas, Plotly, and Streamlit.

## Features

- Person-only detection with YOLOv8
- Persistent tracking with DeepSORT
- 4 semantic zones using polygon definitions
- Live occupancy per zone
- Unique visitors per zone
- Average dwell time
- Peak occupancy and timestamp
- Transition matrix between zones
- Annotated output video
- Streamlit analytics dashboard

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the task video in:

```text
input/video.mp4
```

Run:

```bash
streamlit run app.py
```

## Project Files

- `tracker.py` → detection + tracking + export
- `analytics.py` → dwell, occupancy, events, transitions
- `zone_config.py` → zone polygons and point assignment
- `ui_helpers.py` → frame annotation helpers
- `app.py` → demo UI

## Tracker Choices

### YOLOv8
Used `yolov8n.pt` because it is fast enough for interview-scale demos while still giving reliable pedestrian detection.

### DeepSORT
Used DeepSORT because it preserves identity more reliably than raw frame-to-frame association by combining motion and appearance cues. The `deep-sort-realtime` package expects detections in `([left, top, width, height], confidence, class)` format.

### Parameters
- `confidence_threshold = 0.45`
- `max_age = 30`
- `n_init = 3`
- `max_iou_distance = 0.7`
- `max_cosine_distance = 0.4`
- `nn_budget = 100`

These values were selected to balance false positives, short occlusions, and ID stability.

## Zone Rule

Zone assignment uses the **bottom-center point** of the bounding box.

If the point overlaps multiple zones, the smaller polygon wins.

## Outputs

- `output/annotated_video.mp4`
- `output/zone_summary.json`
- `output/frame_log.csv`
- `output/event_log.csv`
- `output/zone_snapshot.png`

## Notes

After reviewing the real video, update `config/zones.json` so the polygons match the actual scene layout.