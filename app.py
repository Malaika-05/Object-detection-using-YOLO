from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained YOLO model
model = YOLO("best.pt")

# Example validation results (replace with your real values from Colab)
VALIDATION_RESULTS = {
    "precision": 0.71,
    "recall": 0.65,
    "mAP50": 0.52
}

@app.route("/")
def home():
    return render_template("index.html", metrics=VALIDATION_RESULTS)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    results = model.predict(source=filepath, conf=0.25)

    detected_objects = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]
            confidence = float(box.conf[0])
            detected_objects.append({
                "object": name,
                "confidence": round(confidence, 2)
            })

    return jsonify({"detections": detected_objects})

if __name__ == "__main__":
    app.run(debug=True)