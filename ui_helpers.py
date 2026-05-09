import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_COLOR = (235, 235, 235)
PANEL_BG = (18, 18, 22)
BORDER = (79, 152, 163)
UNASSIGNED_COLOR = (180, 180, 180)
ZONE_ALPHA = 0.18


def draw_zones(frame, zones):
    """Draw semi-transparent polygon overlays and zone name labels."""
    overlay = frame.copy()

    for zone in zones:
        pts = np.array(zone["polygon"], dtype=np.int32)
        color = tuple(zone["color"])
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

    cv2.addWeighted(overlay, ZONE_ALPHA, frame, 1 - ZONE_ALPHA, 0, frame)

    for zone in zones:
        color = tuple(zone["color"])
        xs = [p[0] for p in zone["polygon"]]
        ys = [p[1] for p in zone["polygon"]]
        cx, cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
        label = zone["name"]

        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 6, cy - th - 8), (cx + tw // 2 + 6, cy + 4), PANEL_BG, -1)
        cv2.putText(frame, label, (cx - tw // 2, cy), FONT, 0.55, color, 1)

    return frame


def draw_track(frame, bbox, track_id, zone_id, zones):
    """Draw bounding box, ID label, and bottom-center dot for one track."""
    x1, y1, x2, y2 = [int(v) for v in bbox]

    color = UNASSIGNED_COLOR
    for zone in zones:
        if zone["id"] == zone_id:
            color = tuple(zone["color"])
            break

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID {track_id}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.52, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 4), FONT, 0.52, (0, 0, 0), 1)

    # Bottom-center dot (zone assignment point)
    gx, gy = (x1 + x2) // 2, y2
    cv2.circle(frame, (gx, gy), 4, color, -1)

    return frame


def draw_live_panel(frame, occupancy, zones, frame_number, fps):
    """Draw the live occupancy HUD panel in the top-right corner."""
    h, w = frame.shape[:2]
    x1, y1 = w - 250, 12
    x2, y2 = w - 12, 150 + len(zones) * 24

    cv2.rectangle(frame, (x1, y1), (x2, y2), PANEL_BG, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BORDER, 1)

    title = "Live Occupancy"
    cv2.putText(frame, title, (x1 + 12, y1 + 22), FONT, 0.62, TEXT_COLOR, 1)

    for i, zone in enumerate(zones):
        y = y1 + 52 + i * 24
        color = tuple(zone["color"])
        text = f"{zone['name']}: {occupancy.get(zone['id'], 0)}"
        cv2.putText(frame, text, (x1 + 12, y), FONT, 0.5, color, 1)

    ts = round(frame_number / fps, 2) if fps > 0 else 0.0
    cv2.putText(frame, f"Frame {frame_number}", (14, h - 28), FONT, 0.48, (150, 150, 150), 1)
    cv2.putText(frame, f"{ts}s", (14, h - 10), FONT, 0.48, (150, 150, 150), 1)

    return frame
