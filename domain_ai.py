import cv2
import mediapipe as mp
import numpy as np
import joblib
import tensorflow as tf
import pygame
import random
import time

# ==========================
# Load TFLite model
# ==========================
interpreter = tf.lite.Interpreter(model_path="domain_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ==========================
# Load scaler
# ==========================
scaler = joblib.load("scaler.save")

# ==========================
# Label mapping
# ==========================
labels = {
    0: "Neutral",
    1: "Gojo",
    2: "Sukuna",
    3: "Megumi"
}

# ==========================
# Sound system
# ==========================
pygame.mixer.init()

current_domain = "Neutral"
last_trigger_time = 0
cooldown = 6  # seconds between triggers
domain_active = False

def trigger_domain(label):
    global current_domain, last_trigger_time, domain_active

    if label == "Neutral":
        return

    now = time.time()

    # prevent spam
    if label == current_domain and now - last_trigger_time < cooldown:
        return

    current_domain = label
    last_trigger_time = now
    domain_active = True

    pygame.mixer.music.stop()

    if label == "Gojo":
        pygame.mixer.music.load("gojo.mp3")

    elif label == "Sukuna":
        pygame.mixer.music.load("sukuna.mp3")

    elif label == "Megumi":
        pygame.mixer.music.load("megumi.mp3")

    pygame.mixer.music.play()


# ==========================
# Mediapipe setup
# ==========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

# ==========================
# Camera
# ==========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:

    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    all_landmarks = []

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            for lm in hand.landmark:
                all_landmarks.extend([lm.x, lm.y, lm.z])

    while len(all_landmarks) < 126:
        all_landmarks.append(0)

    # ==========================
    # AI Prediction
    # ==========================
    if len(all_landmarks) == 126:

        data = np.array(all_landmarks).reshape(1, -1)
        data = scaler.transform(data)
        data = data.astype(np.float32)

        interpreter.set_tensor(input_details[0]['index'], data)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])

        class_id = np.argmax(prediction)
        confidence = np.max(prediction)
        label = labels[class_id]

        cv2.putText(frame,
                    f"{label} ({confidence:.2f})",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        if confidence > 0.92:
            trigger_domain(label)

    # ==========================
    # Cinematic Domain Visuals
    # ==========================
    if domain_active:

        height, width = frame.shape[:2]

        if current_domain == "Gojo":

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (160, 0, 255), -1)
            frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

            for _ in range(120):
                x = random.randint(0, width)
                y = random.randint(0, height)
                cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)

            cv2.putText(frame,
                        "LIMITLESS VOID",
                        (40, 120),
                        cv2.FONT_HERSHEY_TRIPLEX,
                        2.3,
                        (255, 255, 255),
                        4)


        elif current_domain == "Sukuna":

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 200), -1)
            frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

            for _ in range(200):
                x = random.randint(0, width)
                y = random.randint(0, height)
                cv2.line(frame, (x, y), (x+10, y+10), (0, 0, 0), 2)

            cv2.putText(frame,
                        "MALEVOLENT SHRINE",
                        (20, 120),
                        cv2.FONT_HERSHEY_DUPLEX,
                        2.1,
                        (0, 0, 0),
                        5)


        elif current_domain == "Megumi":

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (20, 20, 20), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

            for _ in range(100):
                x = random.randint(0, width)
                y = random.randint(0, height)
                cv2.circle(frame, (x, y), 4, (255, 255, 0), -1)

            cv2.putText(frame,
                        "CHIMERA SHADOW GARDEN",
                        (10, 120),
                        cv2.FONT_HERSHEY_COMPLEX,
                        1.9,
                        (255, 255, 0),
                        4)

    cv2.imshow("AI Domain Expansion System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        domain_active = False
        current_domain = "Neutral"

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()