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
import subprocess
from moviepy.video.io.VideoFileClip import VideoFileClip




class ThemedVideoManager:
    def __init__(self, root):
        self.root = root
        self.root.title("🎥 Video Tagging Tool")
        self.root.geometry("1000x700")
        self.time_annotations = {}
        self.total_frames = 0
        
        # ✅ Always define bounding_boxes upfront
        self.bounding_boxes = {}  # frame_index -> list of boxes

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
        self.time_data = {
        "start_time": None,
        "end_time": None
        }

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
        
       # Export Clips button (initially hidden, shown only after video ends)
        self.export_btn = tk.Button(
        self.root,
        text="🎞️ Export Clips",
        width=20,
        font=("Segoe UI", 10, "bold"),
        command=self.export_clip,
        bg="#4CAF50",
        fg="white",
        cursor="hand2"
        )
        self.export_btn.pack(pady=(8, 4))
        self.export_btn.pack_forget()  # Hidden until video playback ends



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
        self.bounding_boxes.clear()  # ⬅️ Add this FIRST
        file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not file_path:
            return
        self.video_path = file_path
        self.filename = file_path
        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        if hasattr(self, 'export_button'):
            self.export_button.place_forget()
        if not self.cap.isOpened():
            messagebox.showerror("Error", "❌ Cannot open video file.")
            return

        self.video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        self.video_folder = os.path.join(self.detection_root, f"{self.video_name}_assets")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))  # ✅ Moved here after self.cap is ready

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
            else:
                if i < len(self.manual_boxes):
                    x1_prev, y1_prev, x2_prev, y2_prev = (
                        self.manual_boxes[i]['x1'],
                        self.manual_boxes[i]['y1'],
                        self.manual_boxes[i]['x2'],
                        self.manual_boxes[i]['y2'],
                    )
                    x = int(x1_prev / scale_x)
                    y = int(y1_prev / scale_y)
                    w = int((x2_prev - x1_prev) / scale_x)
                    h = int((y2_prev - y1_prev) / scale_y)
                else:
                    print(f"⚠️ Skipping tracker {i} due to failure and no fallback.")
                    continue

            x1 = int(x * scale_x)
            y1 = int(y * scale_y)
            x2 = int((x + w) * scale_x)
            y2 = int((y + h) * scale_y)
            label = self.manual_boxes[i]['label']
            # new_boxes.append({'label': label, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
            box_data = {
                'label': label,
                'x1': x1, 'y1': y1,
                'x2': x2, 'y2': y2
                }
            
            # Carry over start/end time if they exist
            if 'start_time' in self.manual_boxes[i]:
                box_data['start_time'] = self.manual_boxes[i]['start_time']
            if 'end_time' in self.manual_boxes[i]:
                box_data['end_time'] = self.manual_boxes[i]['end_time']

            new_boxes.append(box_data)
            

            # ✅ Save the box for export_detections
            frame_idx = self.current_frame_index
            if frame_idx not in self.bounding_boxes:
                self.bounding_boxes[frame_idx] = []
            self.bounding_boxes[frame_idx].append(box_data)
            
            
            
            
            print(f"🔷 {label}: ({x1},{y1}) → ({x2},{y2})")

            width = x2 - x1
            height = y2 - y1
            cx, cy = x1 + width // 2, y1 + height // 2
            area = width * height
            timestamp = self.current_frame_index / self.cap.get(cv2.CAP_PROP_FPS)
            self.export_data.append({
                'frame': self.current_frame_index,
                'timestamp': f"{timestamp:.2f}s",
                'label': label,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'width': width, 'height': height,
                'center_x': cx, 'center_y': cy,
                'area': area,
                'video': os.path.basename(self.video_path)
            })

        self.manual_boxes = new_boxes
        resized = cv2.resize(frame.copy(), (display_w, display_h))
        timestamp = self.current_frame_index / self.cap.get(cv2.CAP_PROP_FPS)

        print(f"[DEBUG] 🕒 Current Timestamp: {timestamp:.2f}s")
        for box in self.manual_boxes:
            label = box['label']
            x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
            color = (0, 255, 0)

            # Draw box
            cv2.rectangle(resized, (x1, y1), (x2, y2), color, 2)
            cv2.putText(resized, f"{label}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Print bounding box metadata
            if 'start_time' in box and 'end_time' in box:
                try:
                    start = float(box['start_time'])
                    end = float(box['end_time'])
                    print(f"[DEBUG] 📦 {label}: Start={start}, End={end}")

                    if start <= timestamp <= end:
                        coord_text = f"({x1},{y1})→({x2},{y2})"
                        cv2.putText(resized, coord_text, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        print(f"[✅] Showing coordinates for {label} at {timestamp:.2f}s")
                    else:
                        print(f"[⏳] Hiding coordinates for {label} at {timestamp:.2f}s (Outside range)")
                except Exception as e:
                    print(f"[❌] Error parsing start/end time for {label}: {e}")
            else:
                print(f"[⚠️] Missing 'start_time'/'end_time' in box for {label}")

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
    
    def time_str_to_seconds(self, time_str):
        """Convert 'HH:MM:SS' time format to total seconds"""
        try:
            h, m, s = map(int, time_str.split(':'))
            return h * 3600 + m * 60 + s
        except Exception as e:
            print(f"[ERROR] Invalid time format: {time_str} — {e}")
            return 0
    
    
    
    def end_draw(self, event):
        if not self.drawing:
            return
        end_x, end_y = event.x, event.y
        label = simpledialog.askstring("Object Label", "Enter label for this object:")
        # Ask for start and end time
        start_time_str = simpledialog.askstring("Start Time", "Enter start time (HH:MM:SS):")
        end_time_str = simpledialog.askstring("End Time", "Enter end time (HH:MM:SS):")
        
        print("start->time---->"  , start_time_str    )
        print("end->time---->"  , end_time_str    )

        # Convert to seconds for internal use
        start_seconds = self.time_str_to_seconds(start_time_str)
        end_seconds = self.time_str_to_seconds(end_time_str)

        self.time_annotations[label] = {
            'start': start_seconds,
            'end': end_seconds
            }
      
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
                self.manual_boxes.append({
                    'label': label,
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2,
                    'frame': self.current_frame_index,
                    'start_time': start_seconds,
                    'end_time': end_seconds
                    })
                print("⬆️ ADDED TO manual_boxes:")
                print(self.manual_boxes[-1])
               
        self.canvas.delete(self.temp_rect)
        self.temp_rect = None
        self.drawing = False
        self.read_frame(self.current_frame_index)
        print("inside end_draw : manual box is :" ) 
        print(self.manual_boxes)
        # self.save_clip_for_object(start_seconds, end_seconds, label)
        
    def save_clip_for_object(self, start_time, end_time, label):
        if not self.video_path:
            print("[ERROR] Video path is missing.")
            return

        if start_time >= end_time:
            print("[ERROR] Invalid time range: start_time must be less than end_time.")
            return

        print("[INFO] Starting object clip export...")

        # Prepare output path
        filename = os.path.basename(self.video_path)
        clip_filename = f"{label}_{filename}_clip.avi"
        out_path = os.path.join("object_clips", clip_filename)
        os.makedirs("object_clips", exist_ok=True)

        # Reload the video file
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("[ERROR] Could not open video for clip export.")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = None
        frame_written = False
        current_frame = start_frame

        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Frame read failed during clip export.")
                break

            if out is None:
                height, width = frame.shape[:2]
                out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

            out.write(frame)
            frame_written = True
            current_frame += 1

        if out:
            out.release()
            if frame_written:
                print(f"[INFO] Clip saved successfully to: {out_path}")
            else:
                print("[ERROR] No frames were written to the clip.")
        else:
            print("[ERROR] Clip writer failed.")

        cap.release()

        
    
    def next_frame(self):
        return self.read_frame(self.current_frame_index + 3)

    def prev_frame(self):
        self.read_frame(max(0, self.current_frame_index - 3))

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
            success = self.read_frame(self.current_frame_index + 3)
            if not success:
                break
            time.sleep(delay)

        self.playing = False
        self.play_btn.config(text="▶️ Play")
        print("[INFO] Video playback finished.")
        self.export_detections()

        # self.auto_export_csv()
        # print("[INFO] Starting object clip export...")

        # # ✅ Show Export button if it's not visible
        # if not self.export_btn.winfo_ismapped():
        #     self.export_btn.pack(pady=(8, 4))

        # # ✅ Export detections only if video is at the end
        # if self.current_frame_index >= self.total_frames - 1:
        #     print("[INFO] Exporting detected clips...")
        #     self.export_detections()

        
    def save_object_clips(self):
        clips_dir = os.path.join(self.video_folder, "clips")
        os.makedirs(clips_dir, exist_ok=True)
        if not self.export_data or not self.cap:
            print("[INFO] No export data or video not loaded.")
            return

        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        label_entries = {}
        for entry in self.export_data:
            label = entry['label']
            if label not in label_entries:
                label_entries[label] = []
            label_entries[label].append(entry)

        csv_rows = []

        for label, entries in label_entries.items():
            entries.sort(key=lambda x: x['frame'])

            has_motion = any(
                entries[i]['x1'] != entries[i + 1]['x1'] or entries[i]['y1'] != entries[i + 1]['y1']
                for i in range(len(entries) - 1)
            )
            if not has_motion:
                print(f"[SKIP] No motion detected for label '{label}'. Skipping clip save.")
                continue

            start_frame = entries[0]['frame']
            end_frame = entries[-1]['frame']
            print(f"[SAVE] Preparing to save clip for '{label}' from frame {start_frame} to {end_frame}")

            clip_filename = os.path.join(clips_dir, f"{label}_clip.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(clip_filename, fourcc, fps, (frame_width, frame_height))

            for frame_idx in range(start_frame, end_frame + 1):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = self.cap.read()
                if not ret:
                    print(f"[WARN] Failed to read frame {frame_idx}")
                    continue

                matched_entries = [e for e in entries if e['frame'] == frame_idx]
                for entry in matched_entries:
                    x, y, w, h = entry['x1'], entry['y1'], entry['width'], entry['height']
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    cv2.putText(frame, entry['label'], (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    print(f"[FRAME] Writing {label} frame {frame_idx}: box=({x},{y},{x+w},{y+h})")

                out.write(frame)

            out.release()
            print(f"[DONE] Saved clip: {clip_filename}")

            # Save timing info for this label
            start_time = start_frame / fps
            end_time = end_frame / fps
            duration = end_time - start_time
            csv_rows.append({
            'label': label,
            'start_time': round(start_time, 2),
            'end_time': round(end_time, 2),
            'duration': round(duration, 2)
            })

        # Write summary CSV
        if csv_rows:
            csv_path = os.path.join(clips_dir, "movement_summary.csv")
            with open(csv_path, 'w', newline='') as csvfile:
                fieldnames = ['label', 'start_time', 'end_time', 'duration']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"[CSV] Movement summary saved at: {csv_path}")

  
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
    
    
    
    def export_detections(self):
        print("[INFO] Starting export_detections...")

        if not self.bounding_boxes:
            print("[WARNING] No bounding boxes found.")
            return

        grouped = {}
        print("[DEBUG] Grouping bounding boxes by label...")

        for frame_idx, boxes in self.bounding_boxes.items():
            timestamp = frame_idx / self.fps
            for box in boxes:
                label = box['label']
                start_time = box.get('start_time', timestamp)
                end_time = box.get('end_time', timestamp)

                if label not in grouped:
                    grouped[label] = {'start': start_time, 'end': end_time, 'frames': []}
                else:
                    grouped[label]['start'] = min(grouped[label]['start'], start_time)
                    grouped[label]['end'] = max(grouped[label]['end'], end_time)

                grouped[label]['frames'].append((frame_idx, timestamp, box))

        video_name = os.path.splitext(os.path.basename(self.filename))[0]
        base_dir = os.path.join("detection_crops", f"{video_name}_detections")
        os.makedirs(base_dir, exist_ok=True)

        for label, data in grouped.items():
            start = round(data['start'], 2)
            end = round(data['end'], 2)
            print(f"[INFO] Processing label '{label}' (start={start}, end={end})")

            label_folder = os.path.join(base_dir, f"{label}_detections")
            if os.path.exists(label_folder):
                shutil.rmtree(label_folder)
            os.makedirs(label_folder, exist_ok=True)

            # ➕ Save CSV
            csv_filename = f"{label}_{int(start)}sec_{int(end)}sec.csv"
            csv_path = os.path.join(label_folder, csv_filename)
            with open(csv_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Frame", "Timestamp", "Label", "X1", "Y1", "X2", "Y2", "Width", "Height", "Center_X", "Center_Y", "Area"])
                for frame_idx, timestamp, box in data['frames']:
                    if not (start <= timestamp <= end):
                        continue
                    x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    cx = x1 + width // 2
                    cy = y1 + height // 2
                    writer.writerow([frame_idx, round(timestamp, 2), label, x1, y1, x2, y2, width, height, cx, cy, area])
            print(f"[SUCCESS] Saved CSV: {csv_path}")

            # ➕ Save Annotated Clip
            try:
                cap = cv2.VideoCapture(self.filename)
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                output_clip_path = os.path.join(label_folder, f"{label}_{int(start)}sec_{int(end)}sec.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_clip_path, fourcc, fps, (width, height))

                start_frame = int(start * fps)
                end_frame = int(end * fps)
                current_frame = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or current_frame > end_frame:
                        break

                    if current_frame >= start_frame:
                        # Overlay boxes for current frame
                        boxes = [box for fidx, _, box in data['frames'] if fidx == current_frame]
                        for box in boxes:
                            x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, label, (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        out.write(frame)

                    current_frame += 1

                cap.release()
                out.release()
                print(f"[SUCCESS] Saved annotated video clip: {output_clip_path}")

            except Exception as e:
                print(f"[ERROR] Failed to export annotated video for label '{label}': {e}")

     
    
    def export_clip(self):
        print("[INFO] Starting object clip export...")

        # Ensure video path is set
        if not self.video_path:
            messagebox.showerror("Export Error", "No video file loaded.")
            return

        if not hasattr(self, 'time_annotations') or not self.time_annotations:
            messagebox.showerror("Export Error", "No time annotations found for any objects.")
            return

        # Prepare export folder
        export_folder = os.path.join(self.video_folder, "exported_clips")
        os.makedirs(export_folder, exist_ok=True)

        # Loop through time_annotations to export clips
        for label, times in self.time_annotations.items():
            start_seconds = times.get('start')
            end_seconds = times.get('end')

            print(f"[INFO] Processing '{label}' => start: {start_seconds}, end: {end_seconds}")

            if start_seconds is None or end_seconds is None:
                print(f"[WARNING] Skipping '{label}' - Missing start_time or end_time.")
                continue

            # Generate output filename
            base_name = os.path.splitext(self.video_name)[0]
            output_filename = f"{base_name}_{label}_{int(start_seconds)}s_to_{int(end_seconds)}s.mp4"
            output_path = os.path.join(export_folder, output_filename)

            # Build FFmpeg command safely
            cmd = [
            'ffmpeg', '-y',
            '-ss', str(start_seconds),
            '-to', str(end_seconds),
            '-copyts',
            '-start_at_zero',
            '-i', self.video_path,
            '-avoid_negative_ts', '1',
            '-c:v', 'libx264',
            '-c:a', 'aac',
            output_path
            ]


            try:
                print(f"[INFO] Exporting clip for '{label}' from {start_seconds}s to {end_seconds}s...")
                subprocess.run(cmd, check=True)
                print(f"✅ Clip exported: {output_path}")
            except subprocess.CalledProcessError as e:
                print(f"❌ Error exporting clip for '{label}': {e}")

        # Notify and trigger CSV export
        messagebox.showinfo("Export Complete", f"✅ All clips exported to:\n{export_folder}")
        self.auto_export_csv()


if __name__ == "__main__":
    root = tk.Tk()
    app = ThemedVideoManager(root)
    root.mainloop()
