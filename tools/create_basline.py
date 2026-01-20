import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.infer import Detector, load_image
from src.zones import load_zones, assign_zone
from src.counting import count_facings
from src.baseline import open_db, set_baseline

def main():
    # 1) paths
    image_path = "D:/optical_software/Graduation_project/Retail_analysis_project/img/test_40.jpg"         # <-- your reference image
    weights_path = "weights/best.pt"
    zones_path = "configs/zones.json"
    baseline_db_path = "data/baseline.db"

    os.makedirs("data", exist_ok=True)

    # 2) load image
    img = load_image(image_path)

    # 3) load zones (camera_id comes from zones.json)
    camera_id, zones = load_zones(zones_path)

    # 4) run detection (adjust these if you get 0 boxes)
    detector = Detector(weights_path=weights_path, conf=0.10, iou=0.5, imgsz=960)
    dets = detector.predict(img)

    # 5) assign each detection to a shelf(zone)
    dets_z = assign_zone(dets, zones)

    # 6) count per zone / sku(class)
    counts = count_facings(dets_z)

    print("Camera:", camera_id)
    print("Counts to save as baseline:")
    for zid, sku_counts in counts.items():
        print(" ", zid, sku_counts)

    # 7) write baseline to DB
    conn = open_db(baseline_db_path)
    set_baseline(conn, camera_id=camera_id, counts_by_zone=counts)
    conn.close()

    print(f"[OK] Baseline saved into {baseline_db_path}")

if __name__ == "__main__":
    main()
