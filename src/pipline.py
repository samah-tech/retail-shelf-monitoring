
import json
from typing import Dict, Any
from collections import defaultdict

from src.counting import count_facings
from src.infer import Detector, load_image
from src.zones import load_zones, assign_zone
from src.gap_detection import gap_score_for_zone
from src.baseline import open_db, get_baseline
from src.alerts import load_thresholds, compare_to_baseline

def run_on_image(image_path: str,
                 weights_path: str,
                 zones_path: str,
                 baseline_db_path="data/baseline.db",
                 thresholds_path="configs/thresholds.json") -> Dict[str, Any]:

    img = load_image(image_path)
    detector = Detector(weights_path=weights_path, conf=0.25, iou=0.5, imgsz=960)

    camera_id, zones = load_zones(zones_path, image_shape=img.shape)
    thr = load_thresholds(thresholds_path)

    dets = detector.predict(img)
    dets_z = assign_zone(dets, zones)

    # counts per zone / sku
    counts = count_facings(dets_z)

    # dets grouped per zone for gap detection
    dets_by_zone = defaultdict(list)
    for d in dets_z:
        if d.get("zone_id"):
            dets_by_zone[d["zone_id"]].append(d)

    gaps_now = {}
    for z in zones:
        zid = z["zone_id"]
        empty_ratio, has_big_gap, _ = gap_score_for_zone(
            image_shape=img.shape,
            zone_poly=z["polygon"],
            dets_in_zone=dets_by_zone.get(zid, []),
            min_gap_area_px=int(thr["gap_min_area_px"])
        )
        gaps_now[zid] = {
            "empty_ratio": float(empty_ratio),
            "has_big_gap": bool(has_big_gap),
            "gap_min_area_px": int(thr["gap_min_area_px"])
        }

    # baseline compare
    conn = open_db(baseline_db_path)
    baseline = get_baseline(conn, camera_id=camera_id)
    alerts = compare_to_baseline(camera_id, counts, baseline, gaps_now, thr)

    return {
        "camera_id": camera_id,
        "image_path": image_path,
        "counts": counts,
        "gaps": gaps_now,
        "alerts": [a.__dict__ for a in alerts]
    }

if __name__ == "__main__":
    out = run_on_image(
        image_path="img/3.png",
        weights_path="weights/best.pt",
        zones_path="configs/zones.json"
    )
    print(json.dumps(out, indent=2))
