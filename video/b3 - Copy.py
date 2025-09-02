import cv2
import os
from moviepy.editor import VideoFileClip

def extract_motion_clips(input_path, output_dir, min_motion_frames=5, min_area=300):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"📹 Video opened: {input_path}")
    print(f"🔢 Total frames: {total_frames}, FPS: {fps}, Resolution: {width}x{height}")

    first_frame = None
    motion_start = None
    motion_clips = []
    frame_number = 0
    consecutive_motion_frames = 0

    while frame_number < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if first_frame is None:
            first_frame = gray
            frame_number += 1
            continue

        delta = cv2.absdiff(first_frame, gray)
        thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion = any(cv2.contourArea(c) > min_area for c in contours)

        if motion:
            if motion_start is None:
                motion_start = frame_number
                print(f"🟢 Motion started at frame: {motion_start}")
            consecutive_motion_frames += 1
        else:
            if motion_start is not None and consecutive_motion_frames >= min_motion_frames:
                motion_end = frame_number
                start_time = motion_start / fps
                end_time = motion_end / fps
                print(f"🔴 Motion ended at frame: {motion_end}")
                motion_clips.append((start_time, end_time))
            motion_start = None
            consecutive_motion_frames = 0

        frame_number += 1

    # ✅ Handle motion continuing till end of video
    if motion_start is not None and consecutive_motion_frames >= min_motion_frames:
        motion_end = total_frames
        start_time = motion_start / fps
        end_time = motion_end / fps
        print(f"🔴 Motion ended at final frame: {motion_end}")
        motion_clips.append((start_time, end_time))

    cap.release()

    if not motion_clips:
        print("❌ No motion clips detected. Try lowering `min_area` or `min_motion_frames`.")
        return

    print(f"🎬 Total motion clips detected: {len(motion_clips)}")

    full_video = VideoFileClip(input_path)
    for i, (start, end) in enumerate(motion_clips):
        output_path = os.path.join(output_dir, f"motion_clip_{i + 1}.mp4")
        print(f"✂️ Saving motion clip {i+1}: {start:.2f}s to {end:.2f}s")
        clip = full_video.subclip(start, end)
        clip.write_videofile(output_path, codec="libx264", audio=False)

    print(f"✅ Done. All motion clips saved in: {output_dir}")


# ---------- USAGE ----------
extract_motion_clips("assets/output_000.mp4", "motion_clips", min_motion_frames=1, min_area=100)
