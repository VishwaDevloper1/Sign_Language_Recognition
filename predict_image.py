import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model

MODEL_PATH = "models/saved_model.h5"
LABEL_MAP_PATH = "models/label_map.json"

model = load_model(MODEL_PATH)

with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

index_to_label = {int(k): v for k, v in label_map.items()}

def predict_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Image not found: {img_path}")

    img = cv2.resize(img, (128,128))   
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1) 
    img = np.expand_dims(img, axis=0)    

    # Predict
    preds = model.predict(img)
    class_idx = np.argmax(preds, axis=1)[0]
    confidence = np.max(preds)

    label = index_to_label[class_idx]

    return label, confidence

if __name__ == "__main__":
    test_img = "images.jpg"
    label, conf = predict_image(test_img)
    print(f"Prediction: {label} (confidence: {conf:.2f})")
