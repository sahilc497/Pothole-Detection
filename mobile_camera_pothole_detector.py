import cv2
import tensorflow as tf
import numpy as np

IMG_SIZE = 224

print("Loading model...")
model = tf.saved_model.load("pothole_saved_model")
infer = model.signatures["serving_default"]
print("Model loaded successfully")

def preprocess(frame):
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = frame / 255.0
    frame = np.expand_dims(frame, axis=0)
    return frame.astype(np.float32)

# Replace with your phone IP camera URL
stream_url = "http://192.0.0.4:8080/video"

cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Could not connect to phone camera")
    exit()

print("Connected to camera stream")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    img = preprocess(frame)

    prediction = infer(tf.constant(img))
    output = list(prediction.values())[0].numpy()

    confidence = float(output[0][0])

    if confidence > 0.5:
        label = "Pothole"
        color = (0,0,255)
    else:
        label = "Normal Road"
        color = (0,255,0)

    cv2.putText(frame, f"{label} {confidence:.2f}", (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Live Pothole Detection", frame)

    if cv2.waitKey(1) == 27:  # press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()