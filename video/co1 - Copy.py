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
