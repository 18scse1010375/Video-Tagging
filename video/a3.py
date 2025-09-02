# KEEP THIS AT THE TOP
import tkinter as tk
from tkinter import filedialog, messagebox, Scrollbar, Toplevel, Label, simpledialog
from PIL import Image, ImageTk
import cv2
import os
import time
import csv
import shutil
import numpy as np
from threading import Thread
from ultralytics import YOLO
import smtplib
from email.message import EmailMessage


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
        self.export_btn = None

        self.model = YOLO("yolov8n.pt")

        self.detection_root = "detections_crops"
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
        if self.export_btn:
            self.export_btn.config(bg="#198754", fg="white", font=("Segoe UI", 10, "bold"))

    def toggle_theme(self):
        self.theme_mode = 'light' if self.theme_mode == 'dark' else 'dark'
        self.apply_theme()

    def upload_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not file_path:
            return

        if self.export_btn:
            self.export_btn.destroy()
            self.export_btn = None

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

        self.csv_path = os.path.join(self.video_folder, f"{self.video_name}_detection.csv")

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
        orig_h, orig_w = frame.shape[:2]
        display_w, display_h = 500, 300
        scale_x = display_w / orig_w
        scale_y = display_h / orig_h

        new_boxes = []
        print(f"\n📸 Frame {self.current_frame_index}:")
        for i, tracker in enumerate(self.trackers):
            success, bbox = tracker.update(frame)
            if success:
                x, y, w, h = [int(v) for v in bbox]
                x1 = int(x * scale_x)
                y1 = int(y * scale_y)
                x2 = int((x + w) * scale_x)
                y2 = int((y + h) * scale_y)
                label = self.manual_boxes[i]['label']
                new_boxes.append({'label': label, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
                print(f"🔷 {label}: ({x1},{y1}) → ({x2},{y2})")

        self.manual_boxes = new_boxes
        resized = cv2.resize(frame.copy(), (display_w, display_h))

        for box in self.manual_boxes:
            sx1, sy1, sx2, sy2 = box['x1'], box['y1'], box['x2'], box['y2']
            label = box['label']
            color = (0, 255, 0)
            cv2.rectangle(resized, (sx1, sy1), (sx2, sy2), color, 2)
            coord_text = f"{label}: ({sx1},{sy1})→({sx2},{sy2})"
            cv2.putText(resized, coord_text, (sx1, sy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        self.tk_image = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

        if self.slider:
            self.slider.set(self.current_frame_index)

        return True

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
            frame_x1 = int(x1 * scale_x)
            frame_y1 = int(y1 * scale_y)
            frame_x2 = int(x2 * scale_x)
            frame_y2 = int(y2 * scale_y)
            w = frame_x2 - frame_x1
            h = frame_y2 - frame_y1
            tracker = cv2.TrackerCSRT_create()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_index)
            ret, frame = self.cap.read()
            if ret:
                tracker.init(frame, (frame_x1, frame_y1, w, h))
                self.trackers.append(tracker)
                self.manual_boxes.append({'label': label, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2 ,"frame": self.current_frame_index })

               

            self.canvas.delete(self.temp_rect)
            self.temp_rect = None
            self.drawing = False
            self.read_frame(self.current_frame_index)
        
        
            if not self.drawing:
                return

        end_x, end_y = event.x, event.y
        label = simpledialog.askstring("Object Label", "Enter label for this object:")
        if label:
        # Canvas coordinates
            x1, y1, x2, y2 = map(int, (
            min(self.start_x, end_x), min(self.start_y, end_y),
            max(self.start_x, end_x), max(self.start_y, end_y)
            ))

        # Scale factors from canvas to actual video frame
        display_w, display_h = 500, 300
        frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale_x = frame_w / display_w
        scale_y = frame_h / display_h

        # Convert to frame coordinates
        frame_x1 = int(x1 * scale_x)
        frame_y1 = int(y1 * scale_y)
        frame_x2 = int(x2 * scale_x)
        frame_y2 = int(y2 * scale_y)

        # Tracker initialization
        w = frame_x2 - frame_x1
        h = frame_y2 - frame_y1
        tracker = cv2.TrackerCSRT_create()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_index)
        ret, frame = self.cap.read()
        if ret:
            tracker.init(frame, (frame_x1, frame_y1, w, h))
            self.trackers.append(tracker)

            # ✅ Save actual frame coordinates in the box
            self.manual_boxes.append({
                'label': label,
                'x1': frame_x1,
                'y1': frame_y1,
                'x2': frame_x2,
                'y2': frame_y2,
                'frame': self.current_frame_index
            })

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
        self.save_to_csv()
        self.show_export_button()

    # def save_to_csv(self):
    #     with open(self.csv_path, "w", newline="") as f:
    #         writer = csv.DictWriter(f, fieldnames=["frame", "label", "x1", "y1", "x2", "y2"])
    #         writer.writeheader()
    #         for box in self.manual_boxes:
    #             writer.writerow({"frame": self.current_frame_index, **box})

    # def save_to_csv(self):
    #     fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
    #     fieldnames = [
    #     "frame", "timestamp (sec)", "label",
    #     "x1", "y1", "x2", "y2",
    #     "width", "height", "center_x", "center_y", "area",
    #     "video_filename"
    # ]
    
    #     with open(self.csv_path, "w", newline="") as f:
    #         writer = csv.DictWriter(f, fieldnames=fieldnames)
    #         writer.writeheader()

    #         for box in self.manual_boxes:
    #             x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    #             width = x2 - x1
    #             height = y2 - y1
    #             center_x = x1 + width // 2
    #             center_y = y1 + height // 2
    #             area = width * height
    #             timestamp = round(self.current_frame_index / fps, 2)

    #             writer.writerow({
    #             "frame": self.current_frame_index,
    #             "timestamp (sec)": timestamp,
    #             "label": box["label"],
    #             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
    #             "width": width, "height": height,
    #             "center_x": center_x, "center_y": center_y,
    #             "area": area,
    #             "video_filename": os.path.basename(self.video_path)
    #         })

    def save_to_csv(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        fieldnames = [
        "frame", "timestamp (sec)", "label",
        "x1", "y1", "x2", "y2",
        "width", "height", "center_x", "center_y", "area",
        "video_filename"
        ]

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for box in self.manual_boxes:
                frame_index = box["frame"]  # ✅ Use frame from box
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                width = x2 - x1
                height = y2 - y1
                center_x = x1 + width // 2
                center_y = y1 + height // 2
                area = width * height
                timestamp = round(frame_index / fps, 2)
                writer.writerow({
                "frame": frame_index,
                "timestamp (sec)": timestamp,
                "label": box["label"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "width": width, "height": height,
                "center_x": center_x, "center_y": center_y,
                "area": area,
                "video_filename": os.path.basename(self.video_path)
                })

           

            
   
    def show_export_button(self):
        if not self.export_btn:
            self.export_btn = tk.Button(self.root, text="📤 Export CSV", font=("Segoe UI", 11, "bold"),
                                        command=self.export_csv_email, bg="#198754", fg="white", cursor="hand2")
            self.export_btn.pack(pady=10)

    def export_csv_email(self):
        messagebox.showinfo("Export", f"CSV saved at: {self.csv_path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ThemedVideoManager(root)
    root.mainloop()
