import cv2
import mediapipe as mp
import csv
import os
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

file_name = "dataset.csv"

# Create dataset header
if not os.path.exists(file_name):
    with open(file_name, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = []
        for i in range(42):
            header += [f"x{i}", f"y{i}", f"z{i}"]
        header.append("label")
        writer.writerow(header)

print("Controls:")
print("G → Record Gojo (5 sec)")
print("S → Record Sukuna (5 sec)")
print("M → Record Megumi (5 sec)")
print("N → Record Neutral (5 sec)")
print("Q → Quit")

current_label = None
recording = False
record_start = 0
record_duration = 5  # seconds

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    all_landmarks = []

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            for lm in hand.landmark:
                all_landmarks.extend([lm.x, lm.y, lm.z])

    # Pad zeros if less than 2 hands
    while len(all_landmarks) < 126:
        all_landmarks.append(0)

    # Recording logic
    if recording and time.time() - record_start < record_duration:
        row = all_landmarks + [current_label]
        with open(file_name, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        cv2.putText(frame, "RECORDING...", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    elif recording and time.time() - record_start >= record_duration:
        recording = False
        print("Recording complete.")

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("g"):
        current_label = 1
        recording = True
        record_start = time.time()
        print("Recording Gojo...")

    elif key == ord("s"):
        current_label = 2
        recording = True
        record_start = time.time()
        print("Recording Sukuna...")

    elif key == ord("m"):
        current_label = 3
        recording = True
        record_start = time.time()
        print("Recording Megumi...")

    elif key == ord("n"):
        current_label = 0
        recording = True
        record_start = time.time()
        print("Recording Neutral...")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()