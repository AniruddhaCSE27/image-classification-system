import os
import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from utils import preprocess_uploaded_image


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def predict_image(image_path):
    model_path = "model/image_classifier.h5"

    if not os.path.exists(model_path):
        print("Error: Trained model not found. Run train.py first.")
        return

    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return

    model = load_model(model_path)

    image = Image.open(image_path).convert("RGB")
    processed_image = preprocess_uploaded_image(image)

    predictions = model.predict(processed_image)
    predicted_index = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))

    print(f"Predicted Class: {CLASS_NAMES[predicted_index]}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        predict_image(sys.argv[1])