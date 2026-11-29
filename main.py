from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Pothole Detection API")

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IMG_SIZE = 224

# Load SavedModel
model = tf.saved_model.load("pothole_saved_model")

# Get inference function
infer = model.signatures["serving_default"]


def preprocess(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)


@app.get("/")
def home():
    return {"message": "Pothole detection API running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        contents = await file.read()

        image = Image.open(io.BytesIO(contents)).convert("RGB")

        img = preprocess(image)

        prediction = infer(tf.constant(img))

        output = list(prediction.values())[0].numpy()

        confidence = float(output[0][0])

        if confidence > 0.5:
            label = "Pothole"
        else:
            label = "Normal Road"

        return {
            "prediction": label,
            "confidence": confidence
        }

    except Exception as e:
        return {"error": str(e)}