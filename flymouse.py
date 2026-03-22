import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Cấu hình
w_cam, h_cam = 640, 480
w_scr, h_scr = pyautogui.size() # Lấy độ phân giải màn hình
frame_r = 100 # Vùng đệm để dễ di chuyển
smoothening = 5 # Độ mượt (càng cao càng chậm nhưng đỡ rung)

p_loc_x, p_loc_y = 0, 0
c_loc_x, c_loc_y = 0, 0

cap = cv2.VideoCapture(0)
cap.set(3, w_cam)
cap.set(4, h_cam)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

print("Mở 'Chuột bay' rồi nhé! Dùng ngón trỏ để di chuyển.")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_lms.landmark):
                h, w, c = img.shape
                lm_list.append([id, int(lm.x * w), int(lm.y * h)])

            if len(lm_list) != 0:
                # Tọa độ đầu ngón trỏ (8) và ngón giữa (12)
                x1, y1 = lm_list[8][1:]
                x2, y2 = lm_list[12][1:]

                # 1. Kiểm tra ngón nào đang giơ lên
                # (Logic đơn giản: nếu đầu ngón cao hơn khớp thứ 2)
                fingers = []
                for id in [8, 12]:
                    if lm_list[id][2] < lm_list[id-2][2]: fingers.append(1)
                    else: fingers.append(0)

                # 2. Chế độ Di chuyển: Chỉ giơ ngón trỏ
                if fingers[0] == 1 and fingers[1] == 0:
                    # Chuyển đổi tọa độ Cam sang tọa độ Màn hình
                    x3 = np.interp(x1, (frame_r, w_cam - frame_r), (0, w_scr))
                    y3 = np.interp(y1, (frame_r, h_cam - frame_r), (0, h_scr))
                    
                    # Làm mượt chuyển động (đỡ bị run tay)
                    c_loc_x = p_loc_x + (x3 - p_loc_x) / smoothening
                    c_loc_y = p_loc_y + (y3 - p_loc_y) / smoothening
                    
                    pyautogui.moveTo(c_loc_x, c_loc_y)
                    cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
                    p_loc_x, p_loc_y = c_loc_x, c_loc_y

                # 3. Chế độ Click: Giơ cả trỏ và giữa rồi chạm vào nhau
                if fingers[0] == 1 and fingers[1] == 1:
                    # Tính khoảng cách giữa 2 đầu ngón
                    dist = np.hypot(x2 - x1, y2 - y1)
                    if dist < 40: # Nếu khoảng cách đủ gần
                        cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)
                        pyautogui.click()
                        print("Click!")

    cv2.imshow("Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()