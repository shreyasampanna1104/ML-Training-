from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import io

app = FastAPI()

LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

model = None

def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("L")  # grayscale
    image = image.resize((28, 28))
    image = img_to_array(image)
    image = image.reshape(1, 28, 28, 1).astype("float32") / 255.0
    return image

@app.on_event("startup")
def load_tf_model():
    global model
    model = load_model("fashion_mnist_cnn.h5")

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        global model
        if model is None:
            model = load_model("fashion_mnist_cnn.h5")

        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        processed = preprocess_image(image)
        predictions = model.predict(processed)
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))
        
        return {
            "class_id": predicted_class,
            "class_name": LABELS[predicted_class],
            "confidence": confidence
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
