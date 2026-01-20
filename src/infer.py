# src/01_infer.py
from ultralytics import YOLO
import cv2
import numpy as np

class Detector:
    def __init__(self, weights_path: str, conf: float = 0.33, iou: float = 0.5, imgsz: int = 960):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz

    def predict(self, image_bgr: np.ndarray):
        # Ultralytics expects BGR fine; it handles internally
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False
        )[0]

        # results.boxes: xyxy, conf, cls
        boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.zeros((0, 4))
        confs = results.boxes.conf.cpu().numpy() if results.boxes is not None else np.zeros((0,))
        clss  = results.boxes.cls.cpu().numpy().astype(int) if results.boxes is not None else np.zeros((0,), dtype=int)

        names = results.names  # dict: class_id -> class_name

        dets = []
        for (x1, y1, x2, y2), c, k in zip(boxes, confs, clss):
            dets.append({
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "conf": float(c),
                "class_id": int(k),
                "class_name": str(names[int(k)])
            })
        return dets

def load_image(path: str):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img
