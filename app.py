import cv2
import cv2
print(cv2.__file__)
print(cv2.__version__)

face_cascade = cv2.CascadeClassifier(
    "smiledetectionproject/haarcascade_frontalface_default (2).xml"
)

if face_cascade.empty():
    raise FileNotFoundError("Could not load the face cascade XML file")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("webcam face detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()