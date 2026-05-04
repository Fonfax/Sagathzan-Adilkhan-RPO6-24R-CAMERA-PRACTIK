import cv2
from ultralytics import YOLO

# Загружаем модель YOLO
model = YOLO("yolov8n.pt")

# Открываем камеру (через DirectShow для Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Проверка камеры
if not cap.isOpened():
    print("❌ Камера не открылась")
    exit()

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Ошибка чтения кадра")
        break

    frame_count += 1

    # Чтобы не перегружать ПК — детект каждые 3 кадра
    if frame_count % 3 == 0:
        results = model(frame)
        annotated_frame = results[0].plot()
    else:
        annotated_frame = frame

    # Показываем видео
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # ESC для выхода
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Освобождаем ресурсы
cap.release()
cv2.destroyAllWindows()