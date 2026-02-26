from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os

app = Flask(__name__)

# Load your model and scaler
model = tf.lite.Interpreter(model_path='domain_model.tflite')
model.allocate_tensors()

with open('scaler.save', 'rb') as f:
    scaler = pickle.load(f)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

# Camera setup
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('jjk.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict')
def predict():
    # Your prediction logic here
    # Return JSON with domain and hand landmarks
    return jsonify({
        'domain': 'Neutral',
        'hands': []
    })

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)