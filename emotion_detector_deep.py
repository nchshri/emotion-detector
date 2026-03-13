import cv2
from deepface import DeepFace

# no need to train a model, uses pre-trained models under the hood skip all the training code and just real-time emotion detection from the webcam feed
cap = cv2.VideoCapture(0)
happy_img = cv2.imread("happy.jpg")

happy_window_open = False

while True:
    ret, frame = cap.read()

    faces = DeepFace.extract_faces(img_path=frame, detector_backend='opencv', enforce_detection=False)

    happy_detected = False

    for face in faces:
        x = face['facial_area']['x']
        y = face['facial_area']['y']
        w = face['facial_area']['w']
        h = face['facial_area']['h']

        start_x, start_y, end_x, end_y = x, y, x+w, y+h

        face_crop = frame[start_y:end_y, start_x:end_x]

        result = DeepFace.analyze(face_crop, actions=['emotion'], enforce_detection=False)

        emotion = result[0]['dominant_emotion']

        label = f'Emotion: {emotion}'

        cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), (0,255,0), 2)
        cv2.putText(frame, label, (start_x, start_y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        if emotion == "happy":
            happy_detected = True

    # show or hide image
    if happy_detected:
        cv2.imshow("happy", happy_img)
        happy_window_open = True
    else:
        if happy_window_open:
            cv2.destroyWindow("happy")
            happy_window_open = False

    cv2.imshow("emotion detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()