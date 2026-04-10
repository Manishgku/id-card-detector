
import cv2
import numpy as np

# Make sure haarcascade_frontalface_default.xml is in the same folder
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        chest_y1 = y + h
        chest_y2 = y + h + int(h * 1.5)
        chest_x1 = x - int(w * 0.5)
        chest_x2 = x + int(w * 1.5)

        chest_x1 = max(0, chest_x1)
        chest_y2 = min(frame.shape[0], chest_y2)
        chest_x2 = min(frame.shape[1], chest_x2)

        chest_region = frame[chest_y1:chest_y2, chest_x1:chest_x2]
        chest_gray = cv2.cvtColor(chest_region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(chest_gray, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        id_card_found = False

        for cnt in contours:
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)

            if len(approx) == 4:
                x1, y1, w1, h1 = cv2.boundingRect(approx)
                if 50 < w1 < 200 and 50 < h1 < 200:
                    id_card_found = True
                    cv2.rectangle(chest_region, (x1, y1), (x1+w1, y1+h1), (0, 255, 0), 2)
                    break

        if id_card_found:
            cv2.putText(frame, "ID Card Worn", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "ID Card Not Worn", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        frame[chest_y1:chest_y2, chest_x1:chest_x2] = chest_region

    cv2.imshow("Student ID Card Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
