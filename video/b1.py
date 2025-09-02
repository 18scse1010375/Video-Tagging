# KEEP THIS AT THE TOP
import tkinter as tk
from tkinter import filedialog, messagebox, Scrollbar, Toplevel, Label, simpledialog
from PIL import Image, ImageTk
import cv2
import os
import time
import shutil
import numpy as np
import csv
from threading import Thread
from ultralytics import YOLO
import datetime  # 💡 For timestamp formatting
from moviepy.video.io.VideoFileClip import VideoFileClip  # 💡 For saving motion clips



class ThemedVideoManager:
    def __init__(self, root):
        self.root = root
        self.root.title("🎥 Video Tagging Tool")
        self.root.geometry("1000x700")

        self.theme_mode = 'dark'
        self.video_path = None
        self.cap = None
        self.current_frame_index = 0
        self.playing = False
        self.manual_boxes = []
        self.trackers = []
        self.drawing = False
        self.start_x = self.start_y = None
        self.temp_rect = None
        self.slider = None
        self.export_data = []

        self.model = YOLO("yolov8n.pt")
        self.detection_root = "detections_crops"
        self.motion_detected = False  # 💡 Flag for motion state
        self.motion_start_frame = None  # 💡 To capture motion start frame
        self.motion_events = []  # 💡 Store motion events
        self.motion_clip_dir = "motion_clips"
        self.motion_csv_dir = "motion_csv"
        os.makedirs(self.motion_clip_dir, exist_ok=True)
        os.makedirs(self.motion_csv_dir, exist_ok=True)
        
        
        
        if not os.path.exists(self.detection_root):
            os.makedirs(self.detection_root)

        self.setup_themes()
        self.create_ui()
        self.apply_theme()

    def setup_themes(self):
        self.themes = {
            "dark": {
                "bg": "#1e1e1e", "fg": "#ffffff", "frame_bg": "#2b2b2b", "highlight": "#00ffcc",
                "button_bg": "#262626", "button_fg": "#ffffff", "metadata_fg": "#aaffaa", "footer_fg": "#777777"
            },
            "light": {
                "bg": "#f5f5f5", "fg": "#000000", "frame_bg": "#ffffff", "highlight": "#0066cc",
                "button_bg": "#e0e0e0", "button_fg": "#000000", "metadata_fg": "#007744", "footer_fg": "#444444"
            }
        }

    def create_ui(self):
        self.theme_btn = tk.Button(self.root, text="🌙 Toggle Theme", font=("Segoe UI", 10, "bold"),
                                   command=self.toggle_theme, cursor="hand2")
        self.theme_btn.pack(pady=3, anchor="ne", padx=10)

        self.title_label = tk.Label(self.root, text="📂 Upload & Tag Video", font=("Segoe UI", 18, "bold"))
        self.title_label.pack(pady=(3, 1))

        self.upload_btn = tk.Button(self.root, text="Browse Video", font=("Segoe UI", 11, "bold"),
                                    command=self.upload_video, cursor="hand2")
        self.upload_btn.pack(pady=3)

        nav_frame = tk.Frame(self.root)
        nav_frame.pack(pady=2)
        self.prev_btn = tk.Button(nav_frame, text="⏮️ Prev", width=10, command=self.prev_frame, cursor="hand2")
        self.play_btn = tk.Button(nav_frame, text="▶️ Play", width=10, command=self.toggle_play, cursor="hand2")
        self.next_btn = tk.Button(nav_frame, text="⏭️ Next", width=10, command=self.next_frame, cursor="hand2")
        self.prev_btn.pack(side=tk.LEFT, padx=5)
        self.play_btn.pack(side=tk.LEFT, padx=5)
        self.next_btn.pack(side=tk.LEFT, padx=5)

        self.info_frame = tk.Frame(self.root, bd=1, relief=tk.RIDGE)
        self.info_frame.pack_forget()

        self.path_label = tk.Label(self.info_frame, font=("Segoe UI", 9), anchor="w", wraplength=750, justify="left")
        self.path_label.pack(padx=8, pady=(4, 1))

        self.metadata_label = tk.Label(self.info_frame, font=("Consolas", 9), anchor="w", justify="left")
        self.metadata_label.pack(padx=8, pady=(0, 6))

        self.canvas_frame = None
        self.canvas = None

        self.footer = tk.Label(self.root, text="Powered by OpenCV, YOLOv8 & Tkinter", font=("Segoe UI", 8))
        self.footer.pack(side=tk.BOTTOM, pady=3)

    def apply_theme(self):
        theme = self.themes[self.theme_mode]
        self.root.configure(bg=theme["bg"])
        for widget in [self.theme_btn, self.upload_btn, self.prev_btn, self.play_btn, self.next_btn]:
            widget.config(bg=theme["button_bg"], fg=theme["button_fg"], activebackground=theme["highlight"])
        self.title_label.config(bg=theme["bg"], fg=theme["highlight"])
        self.info_frame.config(bg=theme["frame_bg"])
        self.path_label.config(bg=theme["frame_bg"], fg=theme["fg"])
        self.metadata_label.config(bg=theme["frame_bg"], fg=theme["metadata_fg"])
        if self.canvas:
            self.canvas.config(bg=theme["bg"])
        if self.canvas_frame:
            self.canvas_frame.config(bg=theme["bg"])
        self.footer.config(bg=theme["bg"], fg=theme["footer_fg"])

    def toggle_theme(self):
        self.theme_mode = 'light' if self.theme_mode == 'dark' else 'dark'
        self.apply_theme()

    def upload_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not file_path:
            return

        self.video_path = file_path
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "❌ Cannot open video file.")
            return

        self.video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        self.video_folder = os.path.join(self.detection_root, f"{self.video_name}_assets")

        if os.path.exists(self.video_folder):
            shutil.rmtree(self.video_folder)
        os.makedirs(self.video_folder)

        self.path_label.config(text=f"📁 {os.path.basename(file_path)}")
        self.show_metadata()
        self.info_frame.pack(pady=(5, 6), padx=10, fill=tk.X)

        if self.canvas_frame:
            self.canvas_frame.destroy()

        self.canvas_frame = tk.Frame(self.root)
        self.canvas_frame.pack(pady=(0, 2))

        self.canvas = tk.Canvas(self.canvas_frame, width=500, height=300, cursor="cross")
        self.canvas.pack(side=tk.LEFT, padx=2, pady=2)

        self.canvas.bind("<ButtonPress-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw_motion)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

        scrollbar = Scrollbar(self.canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.config(yscrollcommand=scrollbar.set)

        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.slider:
            self.slider.destroy()

        self.slider = tk.Scale(self.root, from_=0, to=total_frames - 1, orient=tk.HORIZONTAL, length=500, showvalue=0)
        self.slider.pack(pady=(2, 4))

        self.manual_boxes.clear()
        self.trackers.clear()
        self.export_data.clear()
        self.read_frame(0)
        self.slider.set(0)
        self.apply_theme()

    def show_metadata(self):
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps else 0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta_text = (
            f"🎮 Total Frames : {total_frames}\n"
            f"⏱️ Duration      : {duration:.2f} sec\n"
            f"🎯 FPS           : {fps:.2f}\n"
            f"🖼️ Resolution    : {width} x {height}"
        )
        self.metadata_label.config(text=meta_text)
        
        
    def read_frame(self, index):
        if not self.cap:
            return False

        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if index >= total_frames:
            return False

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        if not ret:
            return False

        self.current_frame_index = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if not hasattr(self, 'prev_gray'):
            self.prev_gray = gray
            self.motion_detected = False
            return True

        diff = cv2.absdiff(self.prev_gray, gray)
        thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_found = False
        for contour in contours:
            if cv2.contourArea(contour) < 1000:
                continue
            motion_found = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if not self.motion_detected:
                self.motion_detected = True
                self.motion_start_frame = self.current_frame_index
                self.motion_start_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                self.motion_start_coords = (x, y, w, h)

        if not motion_found and self.motion_detected:
            self.motion_detected = False
            end_frame = self.current_frame_index
            end_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            start_coords = self.motion_start_coords
            self.motion_events.append({
            "start_frame": self.motion_start_frame,
            "end_frame": end_frame,
            "start_time": self.motion_start_time,
            "end_time": end_time,
            "x": start_coords[0],
            "y": start_coords[1],
            "w": start_coords[2],
            "h": start_coords[3],
            })
            self.save_motion_clip(self.motion_start_frame, end_frame)

        self.prev_gray = gray
        self.display_current_frame()

        
        
        return True
    
    
    def display_current_frame(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_index)
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.resize(frame, (500, 300))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        photo = ImageTk.PhotoImage(image=image)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.canvas.image = photo  # 💡 Prevent garbage collection
        self.slider.set(self.current_frame_index)

    
    
    def save_motion_clip(self, start_frame, end_frame):
        try:
            video_path = self.video_path
            filename = os.path.basename(video_path).split('.')[0]
            clip = VideoFileClip(video_path)
            start_time = start_frame / self.fps
            end_time = end_frame / self.fps
            motion_clip = clip.subclip(start_time, end_time)
            out_path = os.path.join(self.motion_clip_dir, f"{filename}_motion_{start_frame}_{end_frame}.mp4")
            motion_clip.write_videofile(out_path, codec="libx264", audio=False, verbose=False, logger=None)
        except Exception as e:
            print(f"❌ Failed to save motion clip: {e}")

        
    def export_motion_events_to_csv(self):
        try:
            filename = os.path.basename(self.video_path).split('.')[0]
            csv_path = os.path.join(self.motion_csv_dir, f"{filename}_motions.csv")
            with open(csv_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["start_frame", "end_frame", "start_time", "end_time", "x", "y", "w", "h"])
                for event in self.motion_events:
                    writer.writerow([
                    event["start_frame"],
                    event["end_frame"],
                    round(event["start_time"], 2),
                    round(event["end_time"], 2),
                    event["x"], event["y"], event["w"], event["h"]
                    ])
            print(f"✅ Motion events exported to {csv_path}")
        except Exception as e:
            print(f"❌ Error exporting CSV: {e}")

    
    def handle_video_end(self):
        self.is_playing = False
        self.play_button.config(state=tk.NORMAL)
        self.root.after_cancel(self.playback_job)
    
        self.cap.release()
        self.cap = None

    # Save all motion clips if any
        if self.motion_events:
            for idx, (start, end, bbox) in enumerate(self.motion_events):
                self.save_motion_clip(start, end, bbox, idx)

        # ✅ CALL HERE AFTER ALL CLIPS ARE SAVED
            self.export_motion_events_to_csv()

    # Show export CSV button
        self.export_button.pack(side=tk.RIGHT, padx=10, pady=10)

   
  
    def start_draw(self, event):
        self.drawing = True
        self.start_x, self.start_y = event.x, event.y
        self.temp_rect = self.canvas.create_rectangle(self.start_x, self.start_y, event.x, event.y, outline="lime", width=2)

    def draw_motion(self, event):
        if self.drawing and self.temp_rect:
            self.canvas.coords(self.temp_rect, self.start_x, self.start_y, event.x, event.y)

    def end_draw(self, event):
        if not self.drawing:
            return
        end_x, end_y = event.x, event.y
        label = simpledialog.askstring("Object Label", "Enter label for this object:")
        if label:
            x1, y1, x2, y2 = map(int, (min(self.start_x, end_x), min(self.start_y, end_y), max(self.start_x, end_x), max(self.start_y, end_y)))
            display_w, display_h = 500, 300
            frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            scale_x = frame_w / display_w
            scale_y = frame_h / display_h
            fx1, fy1 = int(x1 * scale_x), int(y1 * scale_y)
            fx2, fy2 = int(x2 * scale_x), int(y2 * scale_y)
            w, h = fx2 - fx1, fy2 - fy1
            tracker = cv2.TrackerCSRT_create()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_index)
            ret, frame = self.cap.read()
            if ret:
                tracker.init(frame, (fx1, fy1, w, h))
                self.trackers.append(tracker)
                self.manual_boxes.append({'label': label, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'frame': self.current_frame_index})
        self.canvas.delete(self.temp_rect)
        self.temp_rect = None
        self.drawing = False
        self.read_frame(self.current_frame_index)

    def next_frame(self):
        return self.read_frame(self.current_frame_index + 1)

    def prev_frame(self):
        self.read_frame(max(0, self.current_frame_index - 1))

    def toggle_play(self):
        if self.playing:
            self.playing = False
            self.play_btn.config(text="▶️ Play")
        else:
            self.playing = True
            self.play_btn.config(text="⏸️ Pause")
            Thread(target=self.play_video, daemon=True).start()

    def play_video(self):
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        delay = 1 / fps if fps > 0 else 0.03
        while self.playing:
            success = self.read_frame(self.current_frame_index + 1)
            if not success:
                break
            time.sleep(delay)
        self.playing = False
        self.play_btn.config(text="▶️ Play")
        self.auto_export_csv()

    def auto_export_csv(self):
        if not self.export_data:
            print("⚠️ No data to export.")
            return
        csv_file = os.path.join(self.video_folder, f"{self.video_name}_detections.csv")
        with open(csv_file, mode='w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=[
                'frame', 'timestamp', 'label',
                'x1', 'y1', 'x2', 'y2',
                'width', 'height',
                'center_x', 'center_y',
                'area', 'video'
            ])
            writer.writeheader()
            writer.writerows(self.export_data)
        print(f"✅ CSV exported to: {csv_file}")
        messagebox.showinfo("CSV Exported", f"✅ Detection data saved to:\n{csv_file}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ThemedVideoManager(root)
    root.mainloop()
