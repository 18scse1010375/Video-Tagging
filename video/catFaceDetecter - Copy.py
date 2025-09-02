import cv2
import pandas as pd

# Load Haar cascade for cat face
cascade_path = 'haarcascade_frontalcatface.xml'
cat_cascade = cv2.CascadeClassifier(cascade_path)

if cat_cascade.empty():
    print(f"❌ Failed to load cascade file: {cascade_path}")
    exit()

# Load video
video_path = 'running_cat.mp4'  # Replace with your video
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

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cat_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

    for (x, y, w, h) in faces:
        x1, y1 = x, y
        x2, y2 = x + w, y + h

        # Save detection
        detections.append({
            'frame': frame_idx,
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2,
            'width': w,
            'height': h
        })

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), thickness=3)
        label = "Cat Face"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Display frame
    cv2.imshow("🐱 Cat Face Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

# Save results
df = pd.DataFrame(detections)
df.to_csv("cat_face_detections.csv", index=False)
print(f"✅ Done! Saved {len(df)} cat face detections to 'cat_face_detections.csv'")
