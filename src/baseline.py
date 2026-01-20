# src/05_baseline.py
import sqlite3
from typing import Dict

SCHEMA = """
CREATE TABLE IF NOT EXISTS baseline (
  camera_id TEXT NOT NULL,
  zone_id   TEXT NOT NULL,
  sku       TEXT NOT NULL,
  expected_count REAL NOT NULL,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (camera_id, zone_id, sku)
);
"""

def open_db(path="data/baseline.db"):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(SCHEMA)
    return conn

def set_baseline(conn, camera_id: str, counts_by_zone: Dict[str, Dict[str, int]]):
    """
    counts_by_zone: {zone_id: {sku_name: count}}
    """
    cur = conn.cursor()
    for zone_id, sku_counts in counts_by_zone.items():
        for sku, cnt in sku_counts.items():
            cur.execute(
                "INSERT INTO baseline(camera_id, zone_id, sku, expected_count) VALUES (?,?,?,?) "
                "ON CONFLICT(camera_id, zone_id, sku) DO UPDATE SET expected_count=excluded.expected_count, updated_at=CURRENT_TIMESTAMP",
                (camera_id, zone_id, sku, float(cnt))
            )
    conn.commit()

def get_baseline(conn, camera_id: str):
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT zone_id, sku, expected_count FROM baseline WHERE camera_id=?",
        (camera_id,)
    ).fetchall()
    base = {}
    for zone_id, sku, exp in rows:
        base.setdefault(zone_id, {})[sku] = float(exp)
    return base
