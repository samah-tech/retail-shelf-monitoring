# src/04_gap_detection.py
import numpy as np
import cv2
from shapely.geometry import Polygon

def polygon_to_mask(poly: Polygon, image_shape):
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(list(poly.exterior.coords), dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask

def boxes_to_mask(boxes_xyxy, image_shape):
    h, w = image_shape[:2]
    m = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes_xyxy:
        x1 = max(0, int(x1)); y1 = max(0, int(y1))
        x2 = min(w-1, int(x2)); y2 = min(h-1, int(y2))
        cv2.rectangle(m, (x1, y1), (x2, y2), 255, thickness=-1)
    return m

def gap_score_for_zone(image_shape, zone_poly: Polygon, dets_in_zone, min_gap_area_px=8000):
    """
    Returns:
      - empty_ratio: fraction of zone not covered by detections
      - has_big_gap: True if a connected empty region exceeds min_gap_area_px
      - big_gaps: list of gap contours (optional debug)
    """
    zone_mask = polygon_to_mask(zone_poly, image_shape)

    boxes = [d["bbox_xyxy"] for d in dets_in_zone]
    occ_mask = boxes_to_mask(boxes, image_shape)

    # occupancy only inside zone
    occ_in_zone = cv2.bitwise_and(occ_mask, zone_mask)
    zone_area = int(np.count_nonzero(zone_mask))
    occ_area  = int(np.count_nonzero(occ_in_zone))
    empty_area = max(0, zone_area - occ_area)

    empty_ratio = empty_area / max(1, zone_area)

    # gap mask = zone minus occupancy
    gap_mask = cv2.bitwise_and(zone_mask, cv2.bitwise_not(occ_in_zone))

    # Clean small noise
    kernel = np.ones((7,7), np.uint8)
    gap_mask = cv2.morphologyEx(gap_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find connected empty regions
    contours, _ = cv2.findContours(gap_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big_gaps = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= float(min_gap_area_px):
            big_gaps.append(cnt)

    has_big_gap = len(big_gaps) > 0
    return empty_ratio, has_big_gap, big_gaps
