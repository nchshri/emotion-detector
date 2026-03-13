import cv2  # OpenCV library for image processing and webcam access
from sklearn.model_selection import train_test_split  # splits data into training and testing sets
from sklearn.ensemble import RandomForestClassifier  # ensemble learning method using multiple decision trees
from sklearn.pipeline import Pipeline  # chains multiple processing steps into a single workflow
import joblib  # saves and loads trained machine learning models to/from disk
import pandas as pd  # data manipulation library for creating and managing DataFrames
import numpy as np  # numerical computing library for array operations and random number generation

def generate_synthetic_data(num_samples=1000):
    # num_samples defines how many fake data samples to generate (default 1000)
    np.random.seed(42)  # setting seed to 42 ensures we get the same random numbers every time, making results reproducible
    emotions = ['happy', 'sad', 'angry', 'neutral']  # the four emotion labels that will be randomly assigned to synthetic images
    data = {'image': [], 'emotion': []}  # initialize empty dictionary with two lists - one for images, one for emotion labels

    for _ in range(num_samples):
        # we use _ as the loop variable because we don't actually need to use the loop counter
        # this loop runs 1000 times, generating one fake image and one random emotion label per iteration

        image_data = np.random.rand(100, 100, 3) * 255  # generate a random 100x100 RGB image (3 channels), pixel values between 0-255
        emotion = np.random.choice(emotions)  # randomly pick one of the four emotions to label this image
        data['image'].append(image_data)  # add the fake image to our image list
        data['emotion'].append(emotion)  # add the corresponding emotion label to our emotion list

    df = pd.DataFrame(data)  # convert the dictionary of lists into a structured table (DataFrame) where each row is one sample
    return df  # return the completed dataset for use in training

# generate the full synthetic dataset of 1000 fake labeled images
train_data = generate_synthetic_data()

# split the data into training and testing sets
# X = images (inputs), y = emotions (answers)
# test_size=0.2 means 20% (200 samples) goes to testing, 80% (800 samples) goes to training
# random_state=42 ensures the split is the same every time for reproducibility
X_train, X_test, y_train, y_test = train_test_split(train_data['image'], train_data['emotion'], test_size=0.2, random_state=42)

# build the machine learning pipeline
# a pipeline chains steps together so data flows through each one automatically
# here we only have one step - the classifier - but more preprocessing steps could be added later
model = Pipeline([
    ('classifier', RandomForestClassifier(n_estimators=100))  # RandomForest builds 100 decision trees and takes a majority vote for predictions
])

# flatten each 100x100x3 image into a single 1D array of 30000 values
# this is necessary because RandomForestClassifier expects a flat array, not a 3D image
X_train_flat = [img.flatten() for img in X_train]
model.fit(X_train_flat, y_train)  # train the model by feeding it the flattened images and their corresponding emotion labels

# save the trained model to disk as a .pkl file so we don't have to retrain it every time
model_filename = 'emotion_detector_model.pkl'
joblib.dump(model, model_filename)
print(f'Model trained and saved as {model_filename}')

# load the saved model back from disk
# in a real app you would skip training and just load the pre-trained model directly
loaded_model = joblib.load(model_filename)

# load OpenCV's built-in Haar Cascade face detector
# this is a pre-trained XML file that comes bundled with OpenCV - no extra downloads needed
# it works by scanning the image at multiple scales looking for face-like patterns
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)  # start capturing video from the default webcam (0 = first webcam)
print("Webcam started - press Q to quit")

while True:
    ret, frame = cap.read()  # read one frame from the webcam - ret is True if successful, frame is the image
    if not ret:
        # if the webcam fails to return a frame, print an error and exit the loop
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # convert the frame to grayscale - face detection works better on grayscale images

    # detect faces in the grayscale frame
    # scaleFactor=1.1 means the image is scaled down by 10% each pass to detect faces at different sizes
    # minNeighbors=5 means a region must be detected 5 times to be considered a face (reduces false positives)
    # minSize=(30,30) means faces smaller than 30x30 pixels are ignored
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # x, y = top left corner of the detected face rectangle
        # w, h = width and height of the detected face rectangle

        face_crop = frame[y:y+h, x:x+w]  # crop just the face region out of the full frame
        face_resize = cv2.resize(face_crop, (100, 100))  # resize the cropped face to 100x100 to match the training data size
        face_flatten = face_resize.flatten()  # flatten the 100x100x3 face image into a 1D array of 30000 values for the model

        emotion = loaded_model.predict([face_flatten])  # feed the flattened face into the model and get an emotion prediction
        label = f'emotion: {emotion[0]}'  # format the predicted emotion as a string label

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # draw a green rectangle around the detected face
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)  # display the emotion label just above the rectangle in green

    cv2.imshow('Emotion Detector', frame)  # display the current frame with all face boxes and labels in a window
    if cv2.waitKey(1) & 0xFF == ord('q'):  # wait 1ms for a keypress - if 'q' is pressed, exit the loop
        break

cap.release()  # release the webcam so other applications can use it
cv2.destroyAllWindows()  # close all OpenCV windows
