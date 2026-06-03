import os
import uuid
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

MODEL_PATH = r"C:\Users\MALIK COMPUTERS\Downloads\bugguard_yolov11_premium\best.pt"
IMG_SIZE = 640
DEFAULT_CONF = 0.25

model = YOLO(MODEL_PATH)

CLASS_INFO = {
    "Aphids_Bugs": {"label": "Aphids", "risk": "High", "color": "#84cc16"},
    "Fly_Bugs": {"label": "Fly", "risk": "Medium", "color": "#38bdf8"},
    "Mites-Bugs": {"label": "Mites", "risk": "Critical", "color": "#f97316"},
    "Thrips-Bugs": {"label": "Thrips", "risk": "High", "color": "#a78bfa"},
}


def unique_name(filename: str) -> str:
    safe = secure_filename(filename or "upload.jpg")
    stem, ext = os.path.splitext(safe)
    return f"{stem}_{uuid.uuid4().hex[:8]}{ext or '.jpg'}"


def summarize_results(result):
    detections = []
    counts = {}
    confidences = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names.get(cls_id, str(cls_id))
        conf = float(box.conf[0])
        xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
        info = CLASS_INFO.get(cls_name, {"label": cls_name, "risk": "Unknown", "color": "#22c55e"})

        detections.append({
            "class": cls_name,
            "label": info["label"],
            "risk": info["risk"],
            "confidence": round(conf * 100, 2),
            "box": xyxy
        })
        counts[cls_name] = counts.get(cls_name, 0) + 1
        confidences.append(conf)

    top_prediction = "No Bug Detected"
    top_confidence = 0
    if detections:
        top = max(detections, key=lambda x: x["confidence"])
        top_prediction = top["class"]
        top_confidence = top["confidence"]

    return {
        "detections": detections,
        "class_counts": counts,
        "total_detections": len(detections),
        "prediction": top_prediction,
        "confidence": top_confidence,
        "average_confidence": round(float(np.mean(confidences) * 100), 2) if confidences else 0,
    }


def predict_and_save(image_path, conf=DEFAULT_CONF):
    result = model.predict(source=image_path, conf=conf, imgsz=IMG_SIZE, verbose=False)[0]
    annotated = result.plot()
    out_name = f"result_{uuid.uuid4().hex[:8]}.jpg"
    out_path = os.path.join(RESULT_FOLDER, out_name)
    cv2.imwrite(out_path, annotated)
    summary = summarize_results(result)
    summary["image_url"] = "/" + image_path.replace("\\", "/")
    summary["annotated_image_url"] = "/" + out_path.replace("\\", "/")
    return summary


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict-image", methods=["POST"])
def predict_image():
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image uploaded"})

    conf = float(request.form.get("conf", DEFAULT_CONF))
    filename = unique_name(file.filename)
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)
    return jsonify(predict_and_save(image_path, conf))


@app.route("/predict-webcam", methods=["POST"])
def predict_webcam():
    file = request.files.get("webcam_image")
    if file is None:
        return jsonify({"error": "No webcam image received"})

    conf = float(request.form.get("conf", DEFAULT_CONF))
    filename = unique_name("webcam.jpg")
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)
    return jsonify(predict_and_save(image_path, conf))


@app.route("/predict-video", methods=["POST"])
def predict_video():
    file = request.files.get("video")
    if file is None:
        return jsonify({"error": "No video uploaded"})

    conf = float(request.form.get("conf", DEFAULT_CONF))
    sample_rate = int(request.form.get("sample_rate", 10))
    filename = unique_name(file.filename)
    video_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(video_path)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    checked = 0
    all_detections = []
    class_counts = {}
    best_frame = None
    best_score = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % sample_rate != 0:
            continue

        checked += 1
        tmp_name = f"frame_{uuid.uuid4().hex[:8]}.jpg"
        tmp_path = os.path.join(UPLOAD_FOLDER, tmp_name)
        cv2.imwrite(tmp_path, frame)
        result = model.predict(source=tmp_path, conf=conf, imgsz=IMG_SIZE, verbose=False)[0]
        summary = summarize_results(result)

        if summary["total_detections"] > 0:
            all_detections.extend(summary["detections"])
            for k, v in summary["class_counts"].items():
                class_counts[k] = class_counts.get(k, 0) + v
            if summary["average_confidence"] > best_score:
                best_score = summary["average_confidence"]
                best_frame = result.plot()

        try:
            os.remove(tmp_path)
        except OSError:
            pass

    cap.release()

    if checked == 0:
        return jsonify({"error": "No valid frames found in video"})

    annotated_url = ""
    if best_frame is not None:
        out_name = f"video_result_{uuid.uuid4().hex[:8]}.jpg"
        out_path = os.path.join(RESULT_FOLDER, out_name)
        cv2.imwrite(out_path, best_frame)
        annotated_url = "/" + out_path.replace("\\", "/")

    prediction = "No Bug Detected"
    confidence = 0
    if all_detections:
        top = max(all_detections, key=lambda x: x["confidence"])
        prediction = top["class"]
        confidence = top["confidence"]

    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "average_confidence": round(float(np.mean([d["confidence"] for d in all_detections])), 2) if all_detections else 0,
        "total_detections": len(all_detections),
        "detections": all_detections[:50],
        "class_counts": class_counts,
        "frames_checked": checked,
        "annotated_image_url": annotated_url,
        "image_url": "/" + video_path.replace("\\", "/")
    })


if __name__ == "__main__":
    app.run(debug=True)
