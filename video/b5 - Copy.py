# b4.py
import cv2
import os
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)

# Create output directory
output_dir = "tracked_objects_clips"
os.makedirs(output_dir, exist_ok=True)

def get_timestamp(frame_idx, fps):
    seconds = frame_idx / fps
    return seconds

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error("Failed to open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logging.info(f"📹 Processing video: {video_path} ({width}x{height}, {fps:.2f} FPS, {total_frames} frames)")

    # Background subtractor
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

    # Object tracker info
    object_trackers = {}
    object_last_seen = {}
    object_video_writers = {}
    object_start_frame = {}

    object_id_counter = 0
    max_disappeared_frames = int(fps * 1.5)  # Allow up to 1.5 seconds of disappearance

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask = backSub.apply(frame)
        _, mask = cv2.threshold(mask, 250, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        current_objects = []

        for cnt in contours:
            if cv2.contourArea(cnt) < 500:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            box = (x, y, w, h)
            current_objects.append((x, y, w, h))

        # Update existing trackers
        updated_trackers = {}
        for obj_id, tracker in list(object_trackers.items()):
            success, bbox = tracker.update(frame)
            if success:
                updated_trackers[obj_id] = tracker
                object_last_seen[obj_id] = frame_idx

                # Write frame to this object's video
                if obj_id not in object_video_writers:
                    start_sec = get_timestamp(frame_idx, fps)
                    video_filename = os.path.join(output_dir, f"object_{obj_id}_from_{start_sec:.2f}.mp4")
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))
                    object_video_writers[obj_id] = out
                    object_start_frame[obj_id] = frame_idx
                    logging.info(f"🎬 Started recording clip for Object {obj_id} at {start_sec:.2f}s")

                object_video_writers[obj_id].write(frame)
            else:
                logging.warning(f"⚠️ Tracker lost for Object {obj_id}")

        # Assign new trackers to new boxes
        for (x, y, w, h) in current_objects:
            already_tracked = False
            for obj_id, tracker in updated_trackers.items():
                ok, tbox = tracker.update(frame)
                if not ok:
                    continue
                tx, ty, tw, th = tbox
                iou = calculate_iou((x, y, w, h), (int(tx), int(ty), int(tw), int(th)))
                if iou > 0.3:
                    already_tracked = True
                    break

            if not already_tracked:
                tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, (x, y, w, h))
                object_trackers[object_id_counter] = tracker
                object_last_seen[object_id_counter] = frame_idx
                object_id_counter += 1

        # Remove stale trackers
        for obj_id in list(object_trackers.keys()):
            if frame_idx - object_last_seen.get(obj_id, 0) > max_disappeared_frames:
                logging.info(f"🛑 Object {obj_id} stopped moving. Closing clip.")
                if obj_id in object_video_writers:
                    object_video_writers[obj_id].release()
                    del object_video_writers[obj_id]
                del object_trackers[obj_id]
                del object_last_seen[obj_id]

        frame_idx += 1

    # Final cleanup
    for obj_id, writer in object_video_writers.items():
        writer.release()
        logging.info(f"✅ Finalized clip for Object {obj_id}")

    cap.release()
    logging.info(f"\n🚀 Done! Video processed. Clips saved to: {output_dir}")

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-5)
    return iou

if __name__ == "__main__":
    video_path = "assets/running_cat.mp4"  # Change this if needed
    process_video(video_path)
