import cv2
import numpy as np
from tensorflow.keras.models import load_model

class SignLanguageRecognizer:
    def __init__(self, model_path):
        self.model = load_model(model_path)

    def preprocess_image(self, img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=-1)
        img = np.expand_dims(img, axis=0)
        return img

    def predict_from_image(self, img_path):
        img = self.preprocess_image(img_path)
        pred = self.model.predict(img)
        predicted_class = np.argmax(pred, axis=1)[0]
        return predicted_class
