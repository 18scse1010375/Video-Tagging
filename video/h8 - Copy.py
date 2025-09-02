import cv2
import pandas as pd
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

supported_animals = {
    "cat": {"top": 0.0, "bottom": 0.4, "side_pad": 0.15},
    "dog": {"top": 0.0, "bottom": 0.35, "side_pad": 0.20},
    "horse": {"top": 0.1, "bottom": 0.4, "side_pad": 0.25},
    "cow": {"top": 0.05, "bottom": 0.4, "side_pad": 0.20}
}

cap = cv2.VideoCapture("d1.mp4")
if not cap.isOpened():
    print("❌ Failed to open video.")
    exit()

frame_idx = 0
detections = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id].lower()
        conf = float(box.conf[0])

        if label in supported_animals and conf > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)  # full body box (gray)

            width = x2 - x1
            height = y2 - y1

            region = supported_animals[label]
            fx1 = x1 + int(region["side_pad"] * width)
            fx2 = x2 - int(region["side_pad"] * width)
            fy1 = y1 + int(region["top"] * height)
            fy2 = y1 + int(region["bottom"] * height)

            detections.append({
                'frame': frame_idx,
                'animal': label,
                'confidence': round(conf, 3),
                'x1': fx1,
                'y1': fy1,
                'x2': fx2,
                'y2': fy2,
                'width': fx2 - fx1,
                'height': fy2 - fy1
            })

            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label.capitalize()} Face ({conf:.2f})", (fx1, fy1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Animal Face Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
df = pd.DataFrame(detections)
df.to_csv("animal_faces_detected.csv", index=False)
print(f"✅ Done! Saved {len(df)} animal face detections to CSV.")
