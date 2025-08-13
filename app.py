import cv2
import mediapipe as mp
import pyautogui
import math

# Initialize Mediapipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Get screen size
screen_width, screen_height = pyautogui.size()

# Webcam
cap = cv2.VideoCapture(0)

# Mediapipe hands detector
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

click_down = False  # Track click state

# For smoothing
prev_x, prev_y = 0, 0
smooth_factor = 0.2  # Lower = smoother but slower

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to RGB for Mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Index & thumb tips
            index_finger = hand_landmarks.landmark[8]
            thumb_finger = hand_landmarks.landmark[4]

            # Convert to screen coordinates
            target_x = int(index_finger.x * screen_width)
            target_y = int(index_finger.y * screen_height)

            # Smooth movement
            curr_x = prev_x + (target_x - prev_x) * smooth_factor
            curr_y = prev_y + (target_y - prev_y) * smooth_factor

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            # Calculate pinch distance
            dist = math.hypot(index_finger.x - thumb_finger.x,
                              index_finger.y - thumb_finger.y)

            # Click if pinch detected
            if dist < 0.03:
                if not click_down:
                    pyautogui.click()
                    click_down = True
            else:
                click_down = False

            # Draw landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show webcam feed
    cv2.imshow("Smooth Hand Mouse Control", frame)

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
