import cv2
import mediapipe as mp
import pyautogui
import time
import os

# Khởi tạo MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
is_captured = False # Biến để tránh chụp liên tục nghìn tấm

print("Giơ 2 ngón tay (Trỏ & Giữa) để chụp màn hình nhé!")

while True:
    success, img = cap.read()
    if not success: break
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    lm_list = []
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            for id, lm in enumerate(hand_lms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])

    if len(lm_list) != 0:
        fingers = []
        # Ngón cái
        if lm_list[4][1] > lm_list[3][1]: fingers.append(1)
        else: fingers.append(0)
        # 4 ngón còn lại
        for id in [8, 12, 16, 20]:
            if lm_list[id][2] < lm_list[id-2][2]: fingers.append(1)
            else: fingers.append(0)

        total_fingers = fingers.count(1)
        
        # LOGIC: Nếu giơ đúng 2 ngón (Trỏ và Giữa)
        # Ngón trỏ (8) và giữa (12) giơ lên, các ngón khác gập
        if fingers == [0, 1, 1, 0, 0] and not is_captured:
            cv2.putText(img, "CHEESE! (Capturing...)", (50, 200), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.imshow("Capture", img)
            cv2.waitKey(1)
            
            # Chụp màn hình
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            pyautogui.screenshot(f"screenshot_{timestamp}.png")
            print(f"Đã chụp ảnh: screenshot_{timestamp}.png")
            
            is_captured = True # Đánh dấu đã chụp xong
            time.sleep(2) # Nghỉ 2 giây để ông kịp hạ tay xuống
        
        elif total_fingers != 2:
            is_captured = False # Reset để có thể chụp tiếp lần sau

        cv2.putText(img, f"Fingers: {total_fingers}", (50, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)

    cv2.imshow("Hand Capture AI", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()