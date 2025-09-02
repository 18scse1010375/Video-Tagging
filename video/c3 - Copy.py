import cv2
import csv
import os


def load_detection_data(csv_path):
    data = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row['frame'] = int(row['frame'])
            row['x1'] = int(row['x1'])
            row['y1'] = int(row['y1'])
            row['x2'] = int(row['x2'])
            row['y2'] = int(row['y2'])
            data.append(row)
    return data


def group_by_object(data):
    objects = {}
    for row in data:
        key = row['label']
        if key not in objects:
            objects[key] = []
        objects[key].append(row)
    return objects


def detect_motion_segments(object_frames, movement_threshold=10, min_segment_length=10):
    segments = []
    start_frame = None
    prev_row = None

    for row in object_frames:
        if prev_row is not None:
            dx = abs(row['x1'] - prev_row['x1'])
            dy = abs(row['y1'] - prev_row['y1'])
            moving = dx > movement_threshold or dy > movement_threshold
        else:
            moving = False

        if moving and start_frame is None:
            start_frame = row['frame']
        elif not moving and start_frame is not None:
            if row['frame'] - start_frame >= min_segment_length:
                segments.append((start_frame, row['frame']))
            start_frame = None

        prev_row = row

    if start_frame is not None and prev_row:
        if prev_row['frame'] - start_frame >= min_segment_length:
            segments.append((start_frame, prev_row['frame']))

    return segments


def save_video_segments(video_path, output_dir, label, segments, fps):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    for idx, (start, end) in enumerate(segments):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(output_dir, f"{label}_{start}_{end}.mp4")
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        for i in range(start, end + 1):
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        out.release()
        print(f"[INFO] Saved: {out_path}")

    cap.release()


# === MAIN EXECUTION ===
video_path = "assets/output_000.mp4"
csv_path = "detections_log.csv"
output_dir = "object_clips"
fps = 30  # Change this if your video has a different FPS

print("[INFO] Loading detection data...")
data = load_detection_data(csv_path)
objects = group_by_object(data)

print("[INFO] Processing each object...")
for label, frames in objects.items():
    motion_segments = detect_motion_segments(frames)
    if motion_segments:
        print(f"[INFO] Found {len(motion_segments)} motion segment(s) for '{label}'")
        save_video_segments(video_path, output_dir, label, motion_segments, fps)
    else:
        print(f"[INFO] No motion segments found for '{label}'")

print("[DONE] All clips saved.")
