import cv2
import pandas as pd

# Load video
video_path = 'running_cat.mp4'
cap = cv2.VideoCapture(video_path)

# Load Haar cascade
cat_cascade = cv2.CascadeClassifier('haarcascade_frontalcatface.xml')

if cat_cascade.empty():
    print("❌ Failed to load Haar Cascade!")
    exit()

# Data storage
data = []
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cat_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

    for (x, y, w, h) in faces:
        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h

        data.append({
            'frame': frame_idx,
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2,
            'width': w,
            'height': h
        })

        # Optional: draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Cat Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

# Save to CSV
df = pd.DataFrame(data)
df.to_csv('cat_bounding_boxes_full.csv', index=False)

print(f"✅ Done! Saved {len(df)} boxes to cat_bounding_boxes_full.csv")
