from ultralytics import YOLO
import cvzone
import cv2

model = YOLO('yolov10n.pt')

# Test camera indices
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(f"Camera index {i} is available")
        cap.release()
    else:
        print(f"Camera index {i} is not available")

# Open camera with the correct index
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Adjust to the correct index
if not cap.isOpened():
    print("Cannot open camera")
    exit()
else:
    print("Camera opened successfully")

while True:
    ret, image = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    results = model(image)
    for info in results:
        parameters = info.boxes
        for box in parameters:
            x1, y1, x2, y2 = box.xyxy[0].numpy().astype('int')
            confidence = box.conf[0].numpy() * 100
            class_detected_number = int(box.cls[0])
            class_detected_name = info.names[class_detected_number]

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cvzone.putTextRect(image, f'{class_detected_name} {confidence:.1f}%', 
                             [x1 + 8, y1 - 12], thickness=2, scale=1.5)

    cv2.imshow('frame', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()