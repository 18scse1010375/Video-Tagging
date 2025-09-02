import cv2
import pandas as pd
from ultralytics import YOLO

# ✅ Load the YOLOv8 model (you can use yolov8s.pt for better accuracy)
model = YOLO("yolov8n.pt")

# ✅ Set the animal you want to detect
TARGET_ANIMAL = "cat"  # 🔄 Change this to 'cat', 'cow', 'horse', etc.

# ✅ Confidence threshold
CONFIDENCE_THRESHOLD = 0.6

# ✅ Input video path
video_path = "running_cat.mp4"  # ⬅️ Replace with your actual video file name
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Failed to open video.")
    exit()

frame_idx = 0
detections = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Perform detection
    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            # ✅ Filter by target animal and confidence
            if label == TARGET_ANIMAL and conf >= CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1

                detections.append({
                    'frame': frame_idx,
                    'label': label,
                    'confidence': round(conf, 3),
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2,
                    'width': width,
                    'height': height
                })

                # Draw bounding box on the frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show annotated frame
    cv2.imshow("Specific Animal Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

# ✅ Save to CSV
df = pd.DataFrame(detections)
output_csv = f"{TARGET_ANIMAL}_detections.csv"
df.to_csv(output_csv, index=False)

print(f"✅ Done! Saved {len(df)} high-confidence '{TARGET_ANIMAL}' detections to {output_csv}")
