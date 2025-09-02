from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64
import csv
import time
import os


app = Flask(__name__)

# Global tracker
tracker = None
initBB = None



frame_counter = 0
csv_file = "tracking_log.csv"

# Initialize CSV header only once
with open(csv_file, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame_id", "timestamp", "success", "x", "y", "w", "h"])



@app.route("/init_tracker", methods=["POST"])
def init_tracker():
    global tracker, initBB

    if "frame" not in request.files or "bbox" not in request.form:
        return jsonify({"error": "frame (file) and bbox are required"}), 400

    file = request.files["frame"]
    bbox = request.form.get("bbox")  # "[x,y,w,h]" as string

    # Convert bbox string to list
    bbox = eval(bbox)

    # Read image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    tracker = cv2.TrackerCSRT_create()
    initBB = tuple(bbox)
    tracker.init(frame, initBB)


    with open(csv_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([0, time.time(), True, bbox[0], bbox[1], bbox[2], bbox[3]])

    return jsonify({"message": "Tracker initialized", "bbox": bbox})






@app.route("/track", methods=["POST"])
def track():
    global tracker, frame_counter

    if tracker is None:
        return jsonify({"error": "Tracker not initialized"}), 400

    if 'frame' not in request.files:
        return jsonify({"error": "frame file is required"}), 400

    file = request.files['frame']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    success, box = tracker.update(frame)
    frame_counter += 1
    ts = time.time()

    if success:
        (x, y, w, h) = [int(v) for v in box]

        # Save to CSV
        with open(csv_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([frame_counter, ts, True, x, y, w, h])

        return jsonify({
            "success": True,
            "bbox": [x, y, w, h],
            "frame_id": frame_counter
        })
    else:
        with open(csv_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([frame_counter, ts, False, None, None, None, None])

        return jsonify({"success": False, "bbox": None, "frame_id": frame_counter})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
