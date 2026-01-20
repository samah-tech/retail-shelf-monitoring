# app.py
import os
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import sqlite3

from src.pipline import run_on_image  # keep your module name as you have it
from src.infer import Detector        # <-- make sure this exists (infer.py)

st.set_page_config(page_title="Shelf OOS Detection", layout="wide")


# ---------- Helpers ----------
def bgr_from_uploaded(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image. Please upload JPG/PNG.")
    return bgr

def bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def draw_yolo_detections(image_bgr, dets):
    """Draw YOLO detections (bbox + class + conf) on image."""
    img = image_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        cls = d.get("class_name", "cls")
        conf = float(d.get("conf", 0.0))

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls} {conf:.2f}"
        cv2.putText(img, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return img

def load_baseline_table(db_path):
    if not os.path.exists(db_path):
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT camera_id, zone_id, sku, expected_count, updated_at FROM baseline",
            conn
        )
    finally:
        conn.close()
    return df


# ---------- Sidebar ----------
st.sidebar.title("Settings")

weights_path = st.sidebar.text_input("Weights path", value="weights/best.pt")
zones_path = st.sidebar.text_input("Zones JSON path", value="configs/zones.json")
thresholds_path = st.sidebar.text_input("Thresholds JSON path", value="configs/thresholds.json")
baseline_db_path = st.sidebar.text_input("Baseline DB path", value="data/baseline.db")

# YOLO controls (nice for debugging)
st.sidebar.subheader("YOLO debug controls")
conf_th = st.sidebar.slider("Confidence", 0.0, 1.0, 0.25, 0.01)
iou_th = st.sidebar.slider("IoU", 0.0, 1.0, 0.50, 0.01)
imgsz = st.sidebar.selectbox("imgsz", [640, 800, 960, 1280], index=2)

st.title("Shelf Product Detection & Out-of-Stock Alerts (YOLOv11)")


# ---------- Main UI ----------
col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload a shelf image", type=["jpg", "jpeg", "png"])
    run_btn = st.button("Run Analysis", type="primary", disabled=(uploaded is None))

with col2:
    st.subheader("Project status")
    st.write("✅ Weights:", os.path.exists(weights_path))
    st.write("✅ Zones file:", os.path.exists(zones_path))
    st.write("✅ Thresholds file:", os.path.exists(thresholds_path))
    st.write("✅ Baseline DB exists:", os.path.exists(baseline_db_path))


if uploaded is not None and run_btn:
    # 1) Decode upload
    try:
        img_bgr = bgr_from_uploaded(uploaded)
    except Exception as e:
        st.error(str(e))
        st.stop()

    st.subheader("Input image")
    st.image(bgr_to_rgb(img_bgr), use_container_width=True)

    # 2) Save temp image path for pipeline (because pipeline expects image_path: str)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        ok = cv2.imwrite(tmp.name, img_bgr)
        if not ok:
            st.error("Failed to save temp image.")
            st.stop()
        image_path = tmp.name

    # 3) Run pipeline
    with st.spinner("Running pipeline (zones + baseline + alerts)..."):
        try:
            result = run_on_image(
                image_path=image_path,
                weights_path=weights_path,
                zones_path=zones_path,
                baseline_db_path=baseline_db_path,
                thresholds_path=thresholds_path
            )
        finally:
            # cleanup temp file
            try:
                os.remove(image_path)
            except Exception:
                pass

    st.success("Pipeline finished ✅")

    # 4) Run YOLO detections for visualization (independent of pipeline output)
    with st.spinner("Running YOLO detections for visualization..."):
        detector = Detector(weights_path=weights_path, conf=0.33, iou=0.5, imgsz=640)
        dets = detector.predict(img_bgr)

    st.subheader(f"YOLO detections ({len(dets)} boxes)")
    vis = draw_yolo_detections(img_bgr, dets)
    st.image(bgr_to_rgb(vis), use_container_width=True)

    # 5) Show pipeline outputs (counts/gaps/alerts)
    st.subheader("Counts per Zone")
    counts = result.get("counts", {})
    rows = []
    for zone_id, sku_counts in counts.items():
        for sku, c in sku_counts.items():
            rows.append({"zone_id": zone_id, "sku": sku, "count": c})

    df_counts = pd.DataFrame(rows)
    if not df_counts.empty:
        st.write(df_counts.sort_values(["zone_id", "sku"]))  # use st.write to avoid pyarrow issues
    else:
        st.info("No counts produced.")

    st.subheader("Gap Detection per Zone")
    gaps = result.get("gaps", {})
    df_gaps = pd.DataFrame([{"zone_id": zid, **ginfo} for zid, ginfo in gaps.items()])
    if not df_gaps.empty:
        st.write(df_gaps.sort_values("zone_id"))
    else:
        st.info("No gap results produced.")

    st.subheader("Alerts")
    alerts = result.get("alerts", [])
    if not alerts:
        st.success("No alerts triggered.")
    else:
        for a in alerts:
            a_type = a.get("type", "UNKNOWN")
            zid = a.get("zone_id", "UNKNOWN_ZONE")
            sev = a.get("severity", "UNKNOWN")
            if a_type == "GAP":
                empty_ratio = float(a.get("details", {}).get("empty_ratio", 0.0))
                st.error(f"🚨 GAP in {zid} | severity={sev} | empty_ratio={empty_ratio:.2f}")
            elif a_type == "LOW_COUNT":
                d = a.get("details", {})
                ratio = d.get("ratio", None)
                ratio_str = f"{ratio:.2f}" if isinstance(ratio, (float, int)) else "?"
                st.warning(f"⚠️ LOW_COUNT in {zid} | {d.get('sku','?')} now={d.get('now','?')} "
                           f"expected={d.get('expected','?')} ratio={ratio_str}")
            else:
                st.warning(f"⚠️ {a_type} in {zid} | severity={sev}")

    with st.expander("Raw pipeline output (debug)"):
        st.json(result)


# ---------- Baseline inspector ----------
st.divider()
st.subheader("Baseline DB Viewer")
df_base = load_baseline_table(baseline_db_path)
if df_base.empty:
    st.info("baseline.db is empty or missing table rows. Populate baseline to enable LOW_COUNT alerts.")
else:
    st.write(df_base.sort_values(["camera_id", "zone_id", "sku"]))
