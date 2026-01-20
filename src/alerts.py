# src/06_alerts.py
import json
from dataclasses import dataclass
from typing import Dict, List, Any

@dataclass
class Alert:
    camera_id: str
    zone_id: str
    type: str            # "GAP" or "LOW_COUNT"
    severity: str        # "INFO" | "WARN" | "CRITICAL"
    details: Dict[str, Any]

def load_thresholds(path="configs/thresholds.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def compare_to_baseline(camera_id: str,
                        counts_now: Dict[str, Dict[str, int]],
                        baseline: Dict[str, Dict[str, float]],
                        gaps_now: Dict[str, Dict[str, Any]],
                        thr: Dict[str, Any]) -> List[Alert]:

    alerts: List[Alert] = []

    min_ratio = float(thr["min_ratio_vs_baseline"])
    min_abs   = int(thr["min_count_absolute"])
    gap_empty_ratio_trigger = float(thr["gap_empty_ratio_trigger"])

    # 1) Gap-based alerts
    for zone_id, g in gaps_now.items():
        if g["has_big_gap"] or (g["empty_ratio"] >= gap_empty_ratio_trigger):
            alerts.append(Alert(
                camera_id=camera_id,
                zone_id=zone_id,
                type="GAP",
                severity="CRITICAL" if g["has_big_gap"] else "WARN",
                details=g
            ))

    # 2) Count vs baseline alerts
    for zone_id, base_skus in baseline.items():
        now_skus = counts_now.get(zone_id, {})
        for sku, exp in base_skus.items():
            now = int(now_skus.get(sku, 0))
            # trigger if drops below threshold
            if exp > 0:
                ratio = now / exp
                if (now < min_abs) or (ratio < min_ratio):
                    alerts.append(Alert(
                        camera_id=camera_id,
                        zone_id=zone_id,
                        type="LOW_COUNT",
                        severity="WARN" if ratio >= 0.3 else "CRITICAL",
                        details={"sku": sku, "now": now, "expected": exp, "ratio": ratio}
                    ))

    return alerts
