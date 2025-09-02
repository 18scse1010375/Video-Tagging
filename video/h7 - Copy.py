import cv2
import pandas as pd
from ultralytics import YOLO

# Load YOLOv8 pretrained model
model = YOLO("yolov8n.pt")

# Load video
video_path = "running_cat.mp4"  # Use your actual video path
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Failed to open video.")
    exit()

frame_idx = 0
detections = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])

        if label.lower() == "dog" and conf > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            # Estimate the dog face region heuristically
            face_x1 = x1 + int(0.25 * w)
            face_x2 = x2 - int(0.25 * w)
            face_y1 = y1 + int(0.05 * h)
            face_y2 = y1 + int(0.4 * h)

            # Store detection
            detections.append({
                'frame': frame_idx,
                'label': 'dog_face',
                'confidence': round(conf, 3),
                'x1': face_x1,
                'y1': face_y1,
                'x2': face_x2,
                'y2': face_y2,
                'width': face_x2 - face_x1,
                'height': face_y2 - face_y1
            })

            # Draw bounding box for face
            cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), (0, 255, 0), 2)
            label_text = f"Dog Face ({conf:.2f})"
            cv2.putText(frame, label_text, (face_x1, face_y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("🐶 Dog Face Detector (Heuristic)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

# Save CSV
df = pd.DataFrame(detections)
df.to_csv("dog_face_detections.csv", index=False)
print(f"✅ Done! Saved {len(df)} dog face detections to 'dog_face_detections.csv'")
