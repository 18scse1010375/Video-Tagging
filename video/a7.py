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
            # 🔄 Fallback to last known box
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
                continue  # Skip this box entirely

        # Scale and save
        x1 = int(x * scale_x)
        y1 = int(y * scale_y)
        x2 = int((x + w) * scale_x)
        y2 = int((y + h) * scale_y)
        label = self.manual_boxes[i]['label']
        new_boxes.append({'label': label, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        print(f"🔷 {label}: ({x1},{y1}) → ({x2},{y2})")

        # 📝 Log data for CSV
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

    for box in self.manual_boxes:
        x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
        label = box['label']
        color = (0, 255, 0)
        cv2.rectangle(resized, (x1, y1), (x2, y2), color, 2)
        cv2.putText(resized, f"{label}: ({x1},{y1})→({x2},{y2})", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    self.tk_image = ImageTk.PhotoImage(img)
    self.canvas.delete("all")
    self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

    if self.slider:
        self.slider.set(self.current_frame_index)

    return True
