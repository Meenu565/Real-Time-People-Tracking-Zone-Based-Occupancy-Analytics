import os
import json
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

from zone_config import load_zones, get_zone_for_point
from analytics import ZoneAnalytics
from ui_helpers import draw_zones, draw_track, draw_live_panel


# --- Paths ---
INPUT_VIDEO = "input/video.mp4"
OUTPUT_VIDEO = "output/annotated_video.mp4"
OUTPUT_SUMMARY = "output/zone_summary.json"
OUTPUT_FRAME_LOG = "output/frame_log.csv"
OUTPUT_EVENT_LOG = "output/event_log.csv"
OUTPUT_SNAPSHOT = "output/zone_snapshot.png"
OUTPUT_HEATMAP = "output/heatmap.png"
OUTPUT_TRAJECTORIES = "output/trajectories.png"

# --- Detection ---
YOLO_MODEL = "yolov8n.pt"
PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.45

# --- Tracker ---
TRACKER_MAX_AGE = 30
TRACKER_N_INIT = 3
TRACKER_MAX_IOU_DISTANCE = 0.7
TRACKER_MAX_COSINE_DISTANCE = 0.4
TRACKER_NN_BUDGET = 100


def ensure_output_dir():
    os.makedirs("output", exist_ok=True)


def build_tracker():
    """Construct a DeepSort tracker instance with tuned parameters."""
    return DeepSort(
        max_age=TRACKER_MAX_AGE,
        n_init=TRACKER_N_INIT,
        max_iou_distance=TRACKER_MAX_IOU_DISTANCE,
        max_cosine_distance=TRACKER_MAX_COSINE_DISTANCE,
        nn_budget=TRACKER_NN_BUDGET
    )


def run_pipeline(progress_callback=None):
    """
    Full detection → tracking → analytics → export pipeline.

    Args:
        progress_callback: optional callable(current_frame, total_frames)
    Returns:
        dict with summary, dataframes, transition matrix, and output paths.
    """
    ensure_output_dir()

    # Clear old results to prevent stale data being served
    for f in [OUTPUT_VIDEO, OUTPUT_SUMMARY, OUTPUT_FRAME_LOG, OUTPUT_EVENT_LOG, OUTPUT_SNAPSHOT]:
        if os.path.exists(f):
            try:
                os.remove(f)
            except:
                pass

    if not os.path.exists(INPUT_VIDEO):
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")

    # Reload zones from config/zones.json
    zones = load_zones()
    model = YOLO(YOLO_MODEL)
    tracker = build_tracker()

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    analytics = ZoneAnalytics(zones, fps)

    # Write to temp AVI first (XVID is reliable across platforms)
    temp_output = "output/_temp_annotated.avi"
    writer = cv2.VideoWriter(
        temp_output,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    frame_number = 0
    saved_snapshot = False
    first_frame_copy = None
    
    # Optimization: skip every Nth frame to speed up CPU processing
    FRAME_SKIP = 2 

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_number += 1
        
        # Capture first frame for background overlays
        if frame_number == 1:
            first_frame_copy = frame.copy()
            heatmap_accumulator = np.zeros((height, width), dtype=np.float32)
            trajectory_overlay = frame.copy()
            track_histories = defaultdict(list)

        # Skip logic
        if frame_number % FRAME_SKIP != 0:
            continue

        # Detect persons with optimized inference size
        results = model(frame, classes=[PERSON_CLASS_ID], conf=CONFIDENCE_THRESHOLD, imgsz=640, verbose=False)

        # Convert detections to deep-sort-realtime format: ([l, t, w, h], conf, class)
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

        # Update tracker
        tracks = tracker.update_tracks(detections, frame=frame)

        # Gather confirmed tracks with zone assignments
        active_tracks = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = [int(v) for v in ltrb]

            # Bottom-center point for zone assignment
            bottom_center = ((x1 + x2) // 2, y2)
            zone_id = get_zone_for_point(bottom_center, zones)

            active_tracks.append({
                "track_id": track_id,
                "zone_id": zone_id,
                "bbox": [x1, y1, x2, y2]
            })

        # Feed analytics
        analytics.update(frame_number, active_tracks)

        # Update heatmap and trajectories
        for item in active_tracks:
            x1, y1, x2, y2 = item["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Heatmap: increment density at centroid for pure occupancy accumulation
            if 0 <= cy < height and 0 <= cx < width:
                heatmap_accumulator[cy, cx] += 1
                
            # Trajectories: draw cleaner trails with history limit and fading
            tid = item["track_id"]
            track_histories[tid].append((cx, cy))
            if len(track_histories[tid]) > 30: # Limit history length
                track_histories[tid].pop(0)
            
            # Optimized Drawing: avoid creating copies inside inner loop
            history = track_histories[tid]
            if len(history) > 1:
                color = tuple(analytics.zones[item["zone_id"]]["color"]) if item["zone_id"] >= 0 else (180, 180, 180)
                # Draw only the latest segment for the live overlay (fast)
                p1 = history[-2]
                p2 = history[-1]
                cv2.line(trajectory_overlay, p1, p2, color, 2)

        # Annotate frame
        annotated = frame.copy()
        annotated = draw_zones(annotated, zones)

        for item in active_tracks:
            annotated = draw_track(
                annotated,
                item["bbox"],
                item["track_id"],
                item["zone_id"],
                zones
            )

        annotated = draw_live_panel(
            annotated,
            analytics.get_live_occupancy(),
            zones,
            frame_number,
            fps
        )

        writer.write(annotated)

        # Save first annotated frame as snapshot
        if not saved_snapshot:
            cv2.imwrite(OUTPUT_SNAPSHOT, annotated)
            saved_snapshot = True

        # Progress reporting
        if progress_callback and frame_number % 10 == 0:
            progress_callback(frame_number, total_frames)

    cap.release()
    writer.release()

    # Re-encode to browser-compatible H.264 MP4
    _reencode_to_h264(temp_output, OUTPUT_VIDEO)
    if os.path.exists(temp_output):
        os.remove(temp_output)

    # Generate final Heatmap image
    if np.max(heatmap_accumulator) > 0:
        # 1. Apply massive Gaussian blur to create soft 'cloud' occupancy regions
        # Large kernel size (15% of width) for professional smoothing
        ksize_val = int(width * 0.15) | 1
        ksize = (ksize_val, ksize_val)
        heatmap_blurred = cv2.GaussianBlur(heatmap_accumulator, ksize, 0)
        
        # 2. Use Non-linear scaling (Sqrt) to emphasize stationary points over trails
        heatmap_scaled = np.sqrt(heatmap_blurred)
        heatmap_norm = cv2.normalize(heatmap_scaled, None, 0, 255, cv2.NORM_MINMAX)
        
        # 3. Apply professional JET colormap
        heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
        
        # 4. Create a soft mask for natural blending
        gray_norm = heatmap_norm.astype(np.uint8)
        _, mask = cv2.threshold(gray_norm, 1, 255, cv2.THRESH_BINARY)
        mask = cv2.GaussianBlur(mask, (ksize_val, ksize_val), 0)
        
        if first_frame_copy is not None:
            # Alpha blend: heatmap hotspots show through the original frame
            alpha_mask = (mask / 255.0 * 0.7).reshape(height, width, 1)
            heatmap_final = (heatmap_color * alpha_mask + first_frame_copy * (1 - alpha_mask)).astype(np.uint8)
            cv2.imwrite(OUTPUT_HEATMAP, heatmap_final)
        else:
            cv2.imwrite(OUTPUT_HEATMAP, heatmap_color)
    else:
        if first_frame_copy is not None:
            cv2.imwrite(OUTPUT_HEATMAP, first_frame_copy)
        else:
            cv2.imwrite(OUTPUT_HEATMAP, np.zeros((height, width, 3), dtype=np.uint8))
        
    cv2.imwrite(OUTPUT_TRAJECTORIES, trajectory_overlay)

    # Build final outputs
    summary = analytics.build_summary()
    transition_matrix, zone_names = analytics.build_transition_matrix()

    # Update summary with enhanced meta
    old_meta = summary.get("_meta", {})
    summary["_meta"] = {
        **old_meta,
        "fps": fps,
        "total_frames_processed": frame_number,
        "tracker": "DeepSORT",
        "detector": "YOLOv8n",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "processed_timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(OUTPUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    frame_df = pd.DataFrame(analytics.frame_log)
    event_df = pd.DataFrame(analytics.events)

    frame_df.to_csv(OUTPUT_FRAME_LOG, index=False)
    event_df.to_csv(OUTPUT_EVENT_LOG, index=False)

    # Save full track histories for individual analysis
    # Convert track_histories (defaultdict of lists) to a serializable dict
    serializable_histories = {str(tid): pts for tid, pts in track_histories.items()}
    with open(os.path.join(OUTPUT_DIR, "track_histories.json"), "w") as f:
        json.dump(serializable_histories, f)

    return {
        "summary": summary,
        "frame_df": frame_df,
        "event_df": event_df,
        "transition_matrix": transition_matrix,
        "zone_names": zone_names,
        "output_video": OUTPUT_VIDEO,
        "snapshot": OUTPUT_SNAPSHOT
    }


def _reencode_to_h264(src, dst):
    """Re-encode AVI to H.264 MP4 for browser playback using bundled ffmpeg."""
    import subprocess

    # Use imageio-ffmpeg bundled binary (always available after pip install)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        import shutil
        ffmpeg = shutil.which("ffmpeg")

    if ffmpeg:
        subprocess.run(
            [ffmpeg, "-y", "-i", src, "-c:v", "libx264", "-preset", "fast",
             "-crf", "23", "-pix_fmt", "yuv420p", dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return

    # Last resort: copy the AVI as-is (may not play in browser)
    import shutil
    shutil.copy2(src, dst)


if __name__ == "__main__":
    result = run_pipeline()
    print("Pipeline completed.")
    print(json.dumps(result["summary"], indent=2))
