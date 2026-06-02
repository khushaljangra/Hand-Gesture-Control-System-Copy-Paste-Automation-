import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

def count_fingers(hand_landmarks, hand_label):
    """
    Detects which fingers are open.
    hand_label: 'Left' or 'Right' (as reported by MediaPipe)
    Returns a list of 5 booleans [thumb, index, middle, ring, pinky].
    """
    fingers = []
    
    # 1. Thumb detection (based on X-coordinate)
    # MediaPipe labels are from the perspective of the camera.
    # If the image is flipped (selfie-view), the labels might be swapped or need adjustment.
    # In our code, we flip the frame: frame = cv2.flip(frame, 1)
    
    if hand_label == "Right":
        # Right hand thumb open if tip X < IP joint X
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            fingers.append(True)
        else:
            fingers.append(False)
    else:
        # Left hand thumb open if tip X > IP joint X
        if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x:
            fingers.append(True)
        else:
            fingers.append(False)

    # 2. Other 4 Fingers: Check if the Tip (8, 12, 16, 20) is above the PIP joint (6, 10, 14, 18)
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    
    for tip, pip in zip(finger_tips, finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers.append(True)
        else:
            fingers.append(False)
            
    return fingers

def main():
    cap = cv2.VideoCapture(0)
    last_action_time = 0
    cooldown = 1.5  # Reduced cooldown for better responsiveness

    print("[INFO] Hand Gesture Controller Started.")
    print("[INFO] Open Hand (5 fingers) = Paste (Ctrl+V)")
    print("[INFO] Fist (0 fingers) = Select All + Copy (Ctrl+A, Ctrl+C)")
    print("[INFO] Press 'q' to exit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Flip horizontally for selfie-view
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        gesture_text = "No Hand"
        finger_status = ""
        
        if results.multi_hand_landmarks and results.multi_handedness:
            # We only track the first hand detected
            hand_lms = results.multi_hand_landmarks[0]
            hand_label = results.multi_handedness[0].classification[0].label # 'Left' or 'Right'
            
            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Detect fingers
            fingers = count_fingers(hand_lms, hand_label)
            open_count = fingers.count(True)
            
            # Debug text for each finger
            # T:Thumb, I:Index, M:Middle, R:Ring, P:Pinky
            labels = ['T', 'I', 'M', 'R', 'P']
            finger_status = " ".join([f"{labels[i]}:{'Up' if fingers[i] else 'Dn'}" for i in range(5)])

            current_time = time.time()
            
            # GESTURE: OPEN HAND (5 fingers) -> PASTE
            if open_count == 5:
                gesture_text = "OPEN (PASTE)"
                if current_time - last_action_time > cooldown:
                    print("[ACTION] Triggering Paste (Ctrl+V)")
                    pyautogui.hotkey('ctrl', 'v')
                    last_action_time = current_time
            
            # GESTURE: FIST (0 fingers) -> SELECT ALL + COPY
            elif open_count == 0:
                gesture_text = "FIST (COPY ALL)"
                if current_time - last_action_time > cooldown:
                    print("[ACTION] Triggering Select All + Copy (Ctrl+A, Ctrl+C)")
                    pyautogui.hotkey('ctrl', 'a')
                    time.sleep(0.2) # Slightly longer delay for stability
                    pyautogui.hotkey('ctrl', 'c')
                    last_action_time = current_time
            else:
                gesture_text = f"Finger Count: {open_count}"

        # Visual feedback on screen
        cv2.putText(frame, f"Gesture: {gesture_text}", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, finger_status, (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Show some instructions on frame
        cv2.putText(frame, "FIST: Copy All | OPEN: Paste", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Hand Gesture Controller", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
