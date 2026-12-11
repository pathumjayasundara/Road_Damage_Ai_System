from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import os
import uuid
import base64
import numpy as np

#Configuration
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# YOLO Model
model = YOLO("best.pt")  # best.pt baher rkhna

# CLASS NAME -> CODE MAP (module level so every route can reuse it)
CLASS_MAP = {
    "Longitudinal Crack": "D00",
    "Transverse Crack": "D10",
    "Alligator Crack": "D20",
    "Potholes": "D40"
}


# Helper Function → Count Classes
def count_detections(results):

    counts = {
        "D00": 0,   # Longitudinal
        "D10": 0,   # Transverse
        "D20": 0,   # Alligator
        "D40": 0,   # Pothole
        "OTHER": 0
    }

    for r in results:
        if r.boxes is None:
            continue

        for cls in r.boxes.cls.tolist():

            name = model.names[int(cls)]

            if name in CLASS_MAP:
                counts[CLASS_MAP[name]] += 1
            else:
                counts["OTHER"] += 1

    return counts


# Helper Function → Extract box coordinates + labels (for live overlay drawing)
def extract_boxes(results):
    boxes = []

    for r in results:
        if r.boxes is None:
            continue

        xyxy = r.boxes.xyxy.tolist()
        cls_list = r.boxes.cls.tolist()
        conf_list = r.boxes.conf.tolist()

        for (x1, y1, x2, y2), cls, cf in zip(xyxy, cls_list, conf_list):
            name = model.names[int(cls)]
            boxes.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "label": name,
                "code": CLASS_MAP.get(name, "OTHER"),
                "conf": round(cf, 2)
            })

    return boxes

# Routes
@app.route("/")
def index():
    return render_template("index.html")


# Image_prediction process
@app.route("/predict_image", methods=["POST"])
def predict_image():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    conf = float(request.form.get("confidence", 0.25))

    if file.filename == "":
        return jsonify({"error": "Empty filename"})

    # Unique filename (overwrite nahi hona chahye)
    filename = str(uuid.uuid4()) + ".jpg"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)

    # Run YOLO detection — imgsz raised above the default 640 so finer/smaller
    # cracks are more likely to be picked up (higher resolution feature maps).
    results = model(upload_path, conf=conf, imgsz=960)
    counts = count_detections(results)

    # Annotated image
    annotated = results[0].plot()
    result_path = os.path.join(RESULT_FOLDER, filename)
    cv2.imwrite(result_path, annotated)

    return jsonify({
        "result_image": "/" + result_path,
        "counts": counts
    })

# LIVE DETECTION - single frame in, box coordinates out (used by BOTH
# the webcam feed and the "Analyze Video" real-time overlay). Returning
# just coordinates instead of a re-encoded JPEG keeps this fast enough
# to call several times a second.
@app.route("/predict_frame", methods=["POST"])
def predict_frame():

    if "frame" not in request.files:
        return jsonify({"error": "No frame uploaded"})

    try:
        file = request.files["frame"]
        conf = float(request.form.get("confidence", 0.25))

        file_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid frame received"})

        results = model(frame, conf=conf, imgsz=800, verbose=False)
        counts = count_detections(results)
        boxes = extract_boxes(results)

        return jsonify({
            "boxes": boxes,
            "counts": counts,
            "width": frame.shape[1],
            "height": frame.shape[0]
        })
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"})


# ===== Progress Tracker =====
video_progress = {
    "percent": 0
}

# VIDEO PREDICTION
@app.route("/predict_video", methods=["POST"])
def predict_video():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    conf = float(request.form.get("confidence", 0.25))

    filename = str(uuid.uuid4()) + ".mp4"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)

    cap = cv2.VideoCapture(upload_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS) or 25)

    result_path = os.path.join(
        RESULT_FOLDER,
        "annotated_" + filename
    )

    out = cv2.VideoWriter(
        result_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    counts = {
        "D00": 0,
        "D10": 0,
        "D20": 0,
        "D40": 0,
        "OTHER": 0
    }

    # Process frames
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf)
        frame_counts = count_detections(results)

        # Aggregate counts
        for k in counts:
            counts[k] += frame_counts[k]

        annotated = results[0].plot()
        out.write(annotated)

    cap.release()
    out.release()

    return jsonify({
        "result_video": "/" + result_path,
        "counts": counts
    })
# Run
if __name__ == "__main__":
    # threaded=True: lets the server accept a new frame while still finishing
    # the previous YOLO inference, instead of blocking and dropping requests.
    # use_reloader=False: the debug auto-reloader restarts the whole server
    # (killing in-flight requests -> "Failed to fetch") whenever it notices
    # new files, which happens constantly during live detection.
    app.run(debug=True, threaded=True, use_reloader=False)
