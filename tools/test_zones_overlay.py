import json, cv2, numpy as np

img = cv2.imread("img/15.jpg")
with open("configs/zones.json") as f:
    z = json.load(f)

for zone in z["zones"]:
    pts = np.array(zone["polygon"], dtype=np.int32)
    cv2.polylines(img, [pts], True, (255,0,0), 2)
    cv2.putText(img, zone["zone_id"], tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

cv2.imshow("Zones overlay", img)
cv2.waitKey(0)
