import cv2

# Tải bộ nhận diện khuôn mặt có sẵn của OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

print("Đang quét mặt... Nhấn 'q' để thoát chuẩn bài nhé!")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Lật cam cho chuẩn đẹp trai
    frame = cv2.flip(frame, 1)

    # 2. Chuyển ảnh xám (AI nhận diện ảnh xám nhanh hơn ảnh màu)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 3. Tìm khuôn mặt trong ảnh
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # 4. Vẽ khung hình chữ nhật quanh mặt
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, 'Doi tuong: Dep Trai Tinh Quai', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Hiển thị kết quả
    cv2.imshow('AI Face Detection - UTE', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()