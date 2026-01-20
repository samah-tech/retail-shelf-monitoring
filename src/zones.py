# src/02_zones.py
import json
from shapely.geometry import Point, Polygon


def _scale_points(points, sx: float, sy: float):
    """Scale list of [x,y] points by sx, sy."""
    return [[float(x) * sx, float(y) * sy] for x, y in points]

def load_zones(zones_json_path: str, image_shape=None):
  
    with open(zones_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Reference size used when zones were drawn
    cfg_w, cfg_h = cfg.get("image_size", [None, None])

    sx = sy = 1.0
    if image_shape is not None and cfg_w and cfg_h:
        current_h, current_w = image_shape[:2]
        sx = current_w / float(cfg_w)
        sy = current_h / float(cfg_h)
        print(f"[zones] cfg_size=({cfg_w},{cfg_h}) current_size=({current_w},{current_h}) scale=({sx:.3f},{sy:.3f})")

    zones = []
    for z in cfg["zones"]:
        pts = z["polygon"]

        # Scale ONLY if needed
        if (sx != 1.0) or (sy != 1.0):
            pts = _scale_points(pts, sx, sy)

        poly = Polygon(pts)
        zones.append({
            "zone_id": z["zone_id"],
            "name": z.get("name", z["zone_id"]),
            "polygon": poly
        })

    return cfg["camera_id"], zones

def bbox_center(bbox_xyxy):
    x1, y1, x2, y2 = bbox_xyxy
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

def assign_zone(dets, zones):
    # returns dets with "zone_id" or None
    out = []
    for d in dets:
        cx, cy = bbox_center(d["bbox_xyxy"])
        p = Point(cx, cy)
        zid = None
        for z in zones:
            if z["polygon"].contains(p):
                zid = z["zone_id"]
                break
        d2 = dict(d)
        d2["zone_id"] = zid
        out.append(d2)
    return out
