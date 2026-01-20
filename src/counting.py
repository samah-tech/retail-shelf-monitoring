# src/03_counting.py
from collections import defaultdict

def count_facings(dets_with_zone):
    # counts[zone_id][class_name] = int
    counts = defaultdict(lambda: defaultdict(int))

    for d in dets_with_zone:
        zid = d.get("zone_id")
        if zid is None:
            continue
        cls = d["class_name"]
        counts[zid][cls] += 1

    # convert to normal dict
    return {z: dict(v) for z, v in counts.items()}
