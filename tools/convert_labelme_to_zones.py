import json

LABELME_JSON = "labelme_format.json"      # input from Labelme
OUTPUT_ZONES = "configs/zones.json"           # output for your pipeline
CAMERA_ID = "store_001_cam_01"        # set your camera id

with open(LABELME_JSON, "r", encoding="utf-8") as f:
    lm = json.load(f)

zones = []
for shape in lm["shapes"]:
    if shape.get("shape_type") != "polygon":
        continue

    zones.append({
        "zone_id": shape["label"],
        "name": shape["label"],
        "polygon": [[int(x), int(y)] for x, y in shape["points"]]
    })

zones_json = {
    "camera_id": CAMERA_ID,
    "image_size": [lm["imageWidth"], lm["imageHeight"]],
    "zones": zones
}

with open(OUTPUT_ZONES, "w", encoding="utf-8") as f:
    json.dump(zones_json, f, indent=2)

print("Saved:", OUTPUT_ZONES)
