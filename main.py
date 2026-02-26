import cv2
import mediapipe as mp
import pygame
import random

# ==========================
# Sound Setup
# ==========================
pygame.mixer.init()
pygame.mixer.music.load("domain.mp3")

# ==========================
# Mediapipe Setup
# ==========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
domain_active = False

while cap.isOpened():

    success, frame = cap.read()
    if not success:
        print("Camera not detected")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gojo_pose = False

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:

            finger_tips = [4, 8, 12, 16, 20]
            fingers_up = []

            for tip in finger_tips:
                if hand.landmark[tip].y < hand.landmark[tip-2].y:
                    fingers_up.append(1)
                else:
                    fingers_up.append(0)

            print("Finger:", fingers_up)

            # FLEXIBLE GOJO ✌️ DETECTION
            if (
                fingers_up[1] == 1 and  # index up
                fingers_up[2] == 1 and  # middle up
                fingers_up[3] == 0 and  # ring down
                fingers_up[4] == 0      # pinky down
            ):
                gojo_pose = True

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ==========================
    # DOMAIN ACTIVATION
    # ==========================
    if gojo_pose and not domain_active:
        domain_active = True
        pygame.mixer.music.play()

    if domain_active:

        overlay = frame.copy()
        cv2.rectangle(overlay,(0,0),(frame.shape[1],frame.shape[0]),(90,0,150),-1)
        frame = cv2.addWeighted(overlay,0.4,frame,0.6,0)

        # lightning particles
        for _ in range(80):
            x = random.randint(0, frame.shape[1])
            y = random.randint(0, frame.shape[0])
            cv2.circle(frame,(x,y),2,(255,255,255),-1)

        # Anime glow text
        for i in range(8,0,-2):
            cv2.putText(frame,"DOMAIN EXPANSION",(30,120),
                        cv2.FONT_HERSHEY_DUPLEX,2.3,(150,0,255),i)

        cv2.putText(frame,"DOMAIN EXPANSION",(30,120),
                    cv2.FONT_HERSHEY_DUPLEX,2.3,(255,255,255),2)

        for i in range(6,0,-2):
            cv2.putText(frame,"INFINITE VOID",(70,200),
                        cv2.FONT_HERSHEY_DUPLEX,2,(120,120,255),i)

        cv2.putText(frame,"INFINITE VOID",(70,200),
                    cv2.FONT_HERSHEY_DUPLEX,2,(255,255,255),2)

    cv2.imshow("Gojo Domain System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    if key == ord('q'):
        break
    if key == ord('r'):
        domain_active = False

cap.release()
cv2.destroyAllWindows()