# KEEP THIS AT THE TOP
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
import numpy as np
from ultralytics import YOLO


class ThemedVideoManager:
    def __init__(self, root):
        self.root = root
        self.root.title("Motion-Based Object Splitter")
        self.root.configure(bg="#2b2b2b")

        self.model = YOLO("yolov8n.pt")
        self.cap = None
        self.canvas = None
        self.frame_img = None
        self.video_path = ""
        self.frame_width = 640
        self.frame_height = 480
        self.current_frame_index = 0
        self.total_frames = 0
        self.motion_tracks = {}
        self.object_id_counter = 0
        self.object_clips = {}

        self.create_ui()

    def create_ui(self):
        upload_btn = tk.Button(self.root, text="📁 Upload Video", command=self.load_video, bg="#4CAF50", fg="white", cursor="hand2")
        upload_btn.pack(pady=10)

        self.canvas = tk.Canvas(self.root, width=self.frame_width, height=self.frame_height, bg="black")
        self.canvas.pack()

        nav_frame = tk.Frame(self.root, bg="#2b2b2b")
        nav_frame.pack(pady=10)

        self.prev_btn = tk.Button(nav_frame, text="⏮️ Prev", width=10, command=self.prev_frame, cursor="hand2")
        self.prev_btn.grid(row=0, column=0, padx=5)

        self.next_btn = tk.Button(nav_frame, text="⏭️ Next", width=10, command=self.next_frame, cursor="hand2")
        self.next_btn.grid(row=0, column=1, padx=5)

        process_btn = tk.Button(self.root, text="✂️ Process Motion Objects", command=self.process_video, bg="#2196F3", fg="white", cursor="hand2")
        process_btn.pack(pady=10)

    def load_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if not self.video_path:
            return

        self.cap = cv2.VideoCapture(self.video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.current_frame_index = 0

        self.read_frame(self.current_frame_index)

    def read_frame(self, index):
        if not self.cap:
            return

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        if not ret:
            return

        results = self.model.predict(frame, conf=0.4)[0]
        boxes = results.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = int(box.cls[0])
            class_name = self.model.names[label]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        self.frame_img = ImageTk.PhotoImage(img_pil)
        self.canvas.create_image(0, 0, anchor="nw", image=self.frame_img)

    def prev_frame(self):
        if self.cap and self.current_frame_index > 0:
            self.current_frame_index -= 1
            self.read_frame(self.current_frame_index)

    def next_frame(self):
        if self.cap and self.current_frame_index < self.total_frames - 1:
            self.current_frame_index += 1
            self.read_frame(self.current_frame_index)

    def process_video(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please upload a video first.")
            return

        self.motion_tracks = {}
        self.object_id_counter = 0
        self.object_clips = {}

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_dir = "motion_clips"
        os.makedirs(output_dir, exist_ok=True)

        frame_idx = 0
        object_frames = {}

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model.predict(frame, conf=0.4, verbose=False)[0]

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = int(box.cls[0])
                object_id = f"{label}_{x1}_{y1}_{x2}_{y2}"

                if object_id not in object_frames:
                    object_frames[object_id] = []

                object_frames[object_id].append((frame_idx, frame.copy()))

            frame_idx += 1

        for obj_id, frames in object_frames.items():
            if len(frames) < 5:
                continue  # skip noise

            filename = f"{obj_id.replace(':', '_').replace(' ', '_')}.mp4"
            path = os.path.join(output_dir, filename)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(path, fourcc, fps, (w, h))

            for _, frame in frames:
                out.write(frame)

            out.release()
            print(f"✅ Saved: {path}")

        messagebox.showinfo("Done", f"Motion-based object videos saved to: {output_dir}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ThemedVideoManager(root)
    root.mainloop()
