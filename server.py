import ssl
import cv2
import base64
import numpy as np
import os
import json
from flask import Flask, render_template
from flask_socketio import SocketIO
import tensorflow as tf

app = Flask(__name__)
socketio = SocketIO(app, async_mode="threading")

MODEL_PATH = os.getenv("MODEL_PATH", "inception_v3.h5")
CLASS_INDICES_PATH = os.getenv("CLASS_INDICES_PATH", "class_indices.json")

model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = 224

with open(CLASS_INDICES_PATH) as f:
    class_indices = json.load(f)
# class_indices example: {"with_mask": 1, "without_mask": 0}
WITH_MASK_IDX = class_indices.get("with_mask", 1)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def preprocess(roi):
    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def predict_mask(roi):
    prob = float(model.predict(preprocess(roi), verbose=0)[0][0])
    if WITH_MASK_IDX == 1:
        mask_prob = prob
    else:
        mask_prob = 1.0 - prob
    label = "Mask" if mask_prob >= 0.5 else "No Mask"
    return label, mask_prob

@app.route("/")
def index():
    return render_template("index.html")

@socketio.on("video_frame")
def handle_video_frame(data):
    img_data = base64.b64decode(data.split(",")[1])
    np_img = np.frombuffer(img_data, dtype=np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    results = []
    for (x, y, w, h) in faces:
        roi = frame[y:y + h, x:x + w]
        label, confidence = predict_mask(roi)
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{label} {confidence * 100:.1f}%"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        results.append({"label": label, "confidence": round(confidence, 3), "bbox": [int(x), int(y), int(w), int(h)]})

    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
    socketio.emit("annotated_frame", {"frame": annotated_b64, "detections": results})

if __name__ == "__main__":
    cert_file = "certificates/certificate.crt"
    key_file = "certificates/private.key"

    ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ssl_context.load_cert_chain(certfile=cert_file, keyfile=key_file)
    socketio.run(app, host="0.0.0.0", port=5000, ssl_context=ssl_context, allow_unsafe_werkzeug=True)
