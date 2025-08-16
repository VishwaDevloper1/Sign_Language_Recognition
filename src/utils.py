import os
import cv2
import numpy as np

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def preprocess_image(img_path, img_size=(64, 64)):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, img_size)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    return img
