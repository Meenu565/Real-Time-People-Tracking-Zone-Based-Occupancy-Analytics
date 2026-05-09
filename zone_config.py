import json
import os

CONFIG_PATH = "config/zones.json"

# Default zones for a 1920x1080 overhead surveillance scene.
# Adjust polygon coordinates after reviewing the actual video.
DEFAULT_ZONES = [
    {
        "id": 0,
        "name": "entry_side",
        "color": [79, 152, 163],
        "polygon": [[0, 0], [480, 0], [480, 540], [0, 540]]
    },
    {
        "id": 1,
        "name": "center_floor",
        "color": [163, 121, 80],
        "polygon": [[480, 0], [1440, 0], [1440, 540], [480, 540]]
    },
    {
        "id": 2,
        "name": "service_side",
        "color": [79, 163, 100],
        "polygon": [[1440, 0], [1920, 0], [1920, 540], [1440, 540]]
    },
    {
        "id": 3,
        "name": "lower_walkway",
        "color": [163, 79, 130],
        "polygon": [[0, 540], [1920, 540], [1920, 1080], [0, 1080]]
    }
]


def ensure_config_dir():
    os.makedirs("config", exist_ok=True)


def save_zones(zones):
    ensure_config_dir()
    with open(CONFIG_PATH, "w") as f:
        json.dump(zones, f, indent=2)


def load_zones():
    ensure_config_dir()
    if not os.path.exists(CONFIG_PATH):
        save_zones(DEFAULT_ZONES)
        return DEFAULT_ZONES
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def polygon_area(polygon):
    """Shoelace formula for polygon area."""
    area = 0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


def point_in_polygon(point, polygon):
    """Ray-casting algorithm for point-in-polygon test."""
    x, y = point
    inside = False
    n = len(polygon)
    p1x, p1y = polygon[0]

    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y + 1e-9) + p1x
                    else:
                        xinters = p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y

    return inside


def get_zone_for_point(point, zones):
    """Return zone id for a point. If overlapping, smaller polygon wins."""
    matches = []
    for zone in zones:
        if point_in_polygon(point, zone["polygon"]):
            matches.append((zone["id"], polygon_area(zone["polygon"])))
    if not matches:
        return -1
    matches.sort(key=lambda x: x[1])
    return matches[0][0]


def get_zone_name(zone_id, zones):
    for zone in zones:
        if zone["id"] == zone_id:
            return zone["name"]
    return "unassigned"


def get_zone_color(zone_id, zones):
    for zone in zones:
        if zone["id"] == zone_id:
            return tuple(zone["color"])
    return (180, 180, 180)
