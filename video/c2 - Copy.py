import cv2
import os
import numpy as np
from datetime import datetime

# Output directory for clips
OUTPUT_DIR = "object_clips"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def detect_motion_objects(frame, bg_subtractor):
    fg_mask = bg_subtractor.apply(frame)
    _, thresh = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) > 500:  # minimum area to be considered motion
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x, y, w, h))
    return boxes

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def main(video_path):
    cap = cv2.VideoCapture(video_path)
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, detectShadows=True)
    trackers = []
    writers = []
    object_ids = []
    clip_index = 0

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    frame_idx = 0
    max_skip_frames = 30  # Stop tracker if object is stationary for these many frames

    inactive_trackers = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Update existing trackers
        new_trackers = []
        new_writers = []
        new_ids = []
        for i, tracker in enumerate(trackers):
            success, bbox = tracker.update(frame)
            if success:
                x, y, w, h = [int(v) for v in bbox]

                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                obj_id = object_ids[i]
                cv2.putText(frame, f"Object {obj_id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                # Write this frame to corresponding video
                writers[i].write(frame)

                # Object still moving
                inactive_trackers[obj_id] = 0
                new_trackers.append(tracker)
                new_writers.append(writers[i])
                new_ids.append(obj_id)
            else:
                # Tracker lost or object stopped moving
                obj_id = object_ids[i]
                inactive_trackers[obj_id] += 1
                if inactive_trackers[obj_id] < max_skip_frames:
                    new_trackers.append(tracker)
                    new_writers.append(writers[i])
                    new_ids.append(obj_id)
                else:
                    # Stop writer
                    print(f"[INFO] 🔴 Stopped writing Object {obj_id}")
                    writers[i].release()

        trackers = new_trackers
        writers = new_writers
        object_ids = new_ids

        # Every few frames, detect new motion objects
        if frame_idx % 10 == 0:
            boxes = detect_motion_objects(frame, bg_subtractor)
            for box in boxes:
                x, y, w, h = box
                new_tracker = cv2.TrackerCSRT_create()
                new_tracker.init(frame, (x, y, w, h))

                # Avoid duplicating same region
                overlapped = False
                for t in trackers:
                    ok, existing_box = t.update(frame)
                    if ok:
                        iou = compute_iou(existing_box, (x, y, w, h))
                        if iou > 0.5:
                            overlapped = True
                            break
                if not overlapped:
                    trackers.append(new_tracker)
                    obj_id = clip_index
                    object_ids.append(obj_id)
                    inactive_trackers[obj_id] = 0

                    out_path = os.path.join(OUTPUT_DIR, f"object_{obj_id}_{get_timestamp()}.mp4")
                    out_writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
                    writers.append(out_writer)
                    print(f"[INFO] 🟢 Started new object {obj_id} -> {out_path}")
                    clip_index += 1

        frame_idx += 1
        cv2.imshow("Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    for w in writers:
        w.release()
    cap.release()
    cv2.destroyAllWindows()

def compute_iou(boxA, boxB):
    xA = max(int(boxA[0]), int(boxB[0]))
    yA = max(int(boxA[1]), int(boxB[1]))
    xB = min(int(boxA[0]+boxA[2]), int(boxB[0]+boxB[2]))
    yB = min(int(boxA[1]+boxA[3]), int(boxB[1]+boxB[3]))

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = int(boxA[2]) * int(boxA[3])
    boxBArea = int(boxB[2]) * int(boxB[3])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

if __name__ == "__main__":
    video_path = "assets/output_000.mp4"  # <-- change your path here
    main(video_path)
