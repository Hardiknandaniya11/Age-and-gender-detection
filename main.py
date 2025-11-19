import cv2
import numpy as np
import os

# Load the pre-trained models for age and gender
ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"
genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

# Ensure model files exist
if not all(os.path.exists(f) for f in [ageProto, ageModel, genderProto, genderModel]):
    print("Error: One or more model files are missing. Please ensure all files are in the correct location.")
    exit()

# Load models
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# Mean values for model input
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Age categories
AGE_RANGES = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# Gender labels
GENDERS = ['Male', 'Female']

# Load the pre-trained face detection model
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"

if not all(os.path.exists(f) for f in [faceProto, faceModel]):
    print("Error: Face detection model files are missing.")
    exit()

faceNet = cv2.dnn.readNet(faceModel, faceProto)

# Function to detect faces and return bounding boxes
def faceBox(faceNet, frame):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False)
    faceNet.setInput(blob)
    detections = faceNet.forward()
    bboxes = []
    
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.7:  # Confidence threshold
            x1 = max(0, int(detections[0, 0, i, 3] * width))
            y1 = max(0, int(detections[0, 0, i, 4] * height))
            x2 = min(width - 1, int(detections[0, 0, i, 5] * width))
            y2 = min(height - 1, int(detections[0, 0, i, 6] * height))
            bboxes.append((x1, y1, x2, y2))
    
    return bboxes

# Start video capture
video = cv2.VideoCapture(0)  # Use webcam

while True:
    ret, frame = video.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Detect faces in the frame
    bboxes = faceBox(faceNet, frame)

    if len(bboxes) == 0:
        cv2.putText(frame, "No face detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    for bbox in bboxes:
        x1, y1, x2, y2 = bbox

        # Ensure valid face ROI
        if x2 <= x1 or y2 <= y1:  # Check if the bounding box is valid
            print("Warning: Invalid face coordinates, skipping...")
            continue

        face = frame[y1:y2, x1:x2]

        # Validate extracted face before passing to the model
        if face is None or face.size == 0:
            print("Error: Extracted face is empty, skipping...")
            continue

        try:
            # Ensure the face has the correct shape before processing
            if face.shape[0] == 0 or face.shape[1] == 0:
                print("Error: Extracted face has zero height/width, skipping...")
                continue

            # Preprocess the face for gender and age models
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

            # Predict gender
            genderNet.setInput(blob)
            genderPreds = genderNet.forward()
            gender = GENDERS[genderPreds[0].argmax()]

            # Predict age
            ageNet.setInput(blob)
            agePreds = ageNet.forward()
            age = AGE_RANGES[agePreds[0].argmax()]

            # Display results
            label = f"{gender}, {age}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        except cv2.error as e:
            print(f"OpenCV error: {e}")

    # Display the video feed
    cv2.imshow("Age and Gender Detection", frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
video.release()
cv2.destroyAllWindows()
