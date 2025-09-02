import cv2
import os
from moviepy.video.io.VideoFileClip import VideoFileClip

def detect_motion_segments(video_path, min_area=500):
    cap = cv2.VideoCapture(video_path)
    motion_segments = []

    ret, prev_frame = cap.read()
    if not ret:
        print("Error: Could not read video.")
        return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    motion_start = None
    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)

    while True:
        ret, frame = cap.read()
        if not ret:
            if motion_start is not None:
                motion_segments.append((motion_start / fps, frame_count / fps))
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_delta = cv2.absdiff(prev_gray, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = any(cv2.contourArea(c) > min_area for c in contours)

        if motion_detected and motion_start is None:
            motion_start = frame_count
        elif not motion_detected and motion_start is not None:
            motion_segments.append((motion_start / fps, frame_count / fps))
            motion_start = None

        prev_gray = gray
        frame_count += 1

    cap.release()
    return motion_segments

def save_motion_clips(video_path, motion_segments, output_folder):
    clip = VideoFileClip(video_path)
    os.makedirs(output_folder, exist_ok=True)

    for idx, (start, end) in enumerate(motion_segments):
        try:
            subclip = clip.subclip(start, end)
            output_path = os.path.join(output_folder, f"motion_clip_{idx+1}.mp4")
            subclip.write_videofile(output_path, codec="libx264", audio_codec="aac", logger=None)
            print(f"✅ Saved clip {idx+1} from {start:.2f}s to {end:.2f}s")
        except Exception as e:
            print(f"❌ Error saving clip {idx+1}: {e}")

def main():
    video_path = "assets/running_cat.mp4"  # 🔁 Replace with your video filename
    output_folder = "motion_clips"

    print("🔍 Detecting motion...")
    segments = detect_motion_segments(video_path)

    if segments:
        print(f"📸 Detected {len(segments)} motion segments.")
        save_motion_clips(video_path, segments, output_folder)
    else:
        print("⚠️ No motion segments detected.")

if __name__ == "__main__":
    main()
