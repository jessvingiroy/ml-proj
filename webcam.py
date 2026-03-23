import cv2
import numpy as np

# Load model
age_net = cv2.dnn.readNetFromCaffe(
    "deploy_age.prototxt",
    "age_net.caffemodel"
)

# Age groups
AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)",
               "(25-32)", "(38-43)", "(48-53)", "(60-100)"]

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    (h, w) = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, fw, fh) in faces:
        face = frame[y:y+fh, x:x+fw]

        blob = cv2.dnn.blobFromImage(
            face, 1.0, (227, 227),
            (78.426, 87.768, 114.895), swapRB=False
        )

        age_net.setInput(blob)
        preds = age_net.forward()
        age = AGE_BUCKETS[preds[0].argmax()]

        # Classify child vs adult
        if age in ["(0-2)", "(4-6)", "(8-12)"]:
            label = "Child"
            color = (0, 255, 0)
        else:
            label = "Adult"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x,y), (x+fw,y+fh), color, 2)
        cv2.putText(frame, label + " " + age, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Age Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()