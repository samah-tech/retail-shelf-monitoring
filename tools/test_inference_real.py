import cv2
from src.infer import Detector, load_image

def main():
    detector = Detector(
        weights_path="weights/best.pt",
        conf=0.25,
        iou=0.5,
        imgsz=960
    )

    img = load_image("img/1.png")
    dets = detector.predict(img)

    print(f"Detections: {len(dets)}")

    for d in dets:
        print(d["class_name"], d["conf"])

    # visualize
    for d in dets:
        x1,y1,x2,y2 = map(int, d["bbox_xyxy"])
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(img, d["class_name"], (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("YOLO detections", img)
    cv2.waitKey(0)

if __name__ == "__main__":
    main()
