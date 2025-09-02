# KEEP THIS AT THE TOP
import cv2
import os
import logging
import numpy as np
from datetime import timedelta

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# Output directory
CLIPS_DIR = "tracked_objects_clips"
os.makedirs(CLIPS_DIR, exist_ok=True)

# Minimum motion area
MIN_AREA = 500
MAX_OBJECTS = 10
MAX_FRAMES_NO_DETECTION = 30

def detect_motion(frame, bg_subtractor):
    fg_mask = bg_subtractor.apply(frame)
    _, thresh = cv2.threshold(fg_mask, 244, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > MIN_AREA:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((x, y, w, h))
    return boxes

def initialize_trackers(boxes, frame):
    trackers = []
    for box in boxes:
        tracker = cv2.TrackerCSRT_create()
        tracker.init(frame, tuple(box))
        trackers.append({
            'tracker': tracker,
            'positions': [box],
            'frames': [frame.copy()],
            'frames_since_seen': 0
        })
    return trackers

def save_clip(frames, fps, idx):
    if len(frames) < 2:
        logging.warning(f"Skipping short clip for object {idx} (only {len(frames)} frame).")
        return
    h, w, _ = frames[0].shape
    output_path = os.path.join(CLIPS_DIR, f"object_clip_{idx}.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    duration_sec = len(frames) / fps
    logging.info(f"📦 Saved clip {idx}: 0.00s to {duration_sec:.2f}s ➡ {output_path}")

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error("❌ Failed to open video.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logging.info(f"📹 Processing video: {video_path} ({width}x{height}, {fps:.2f} FPS, {total_frames} frames)")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2()
    trackers = []
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes = detect_motion(frame, bg_subtractor)

        # If no active trackers, initialize
        if len(trackers) == 0 and boxes:
            trackers = initialize_trackers(boxes[:MAX_OBJECTS], frame)
            logging.info(f"🎯 Initialized {len(trackers)} trackers.")
            frame_index += 1
            continue

        new_trackers = []
        for i, trk in enumerate(trackers):
            ok, box = trk['tracker'].update(frame)
            if ok:
                trk['positions'].append(box)
                trk['frames'].append(frame.copy())
                trk['frames_since_seen'] = 0
                new_trackers.append(trk)
            else:
                trk['frames_since_seen'] += 1
                if trk['frames_since_seen'] < MAX_FRAMES_NO_DETECTION:
                    new_trackers.append(trk)

        trackers = new_trackers
        frame_index += 1

    cap.release()

    if len(trackers) == 0:
        logging.warning("⚠️ No valid trackers found. No clips will be saved.")
    else:
        logging.info(f"🎯 {len(trackers)} object(s) tracked. Extracting clips...")

    for idx, trk in enumerate(trackers, 1):
        save_clip(trk['frames'], fps, idx)

    logging.info(f"\n🚀 Done! {len(trackers)} motion clips saved in: {CLIPS_DIR}")
    logging.info(f"⏱️ Total processing time: {round(cv2.getTickCount() / cv2.getTickFrequency(), 2)} sec")

if __name__ == "__main__":
    video_path = "assets/output_000.mp4"
    process_video(video_path)
