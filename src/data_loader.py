import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

class DataLoader:
    def __init__(self, data_dir, img_size=(128,128)):
        self.data_dir = data_dir
        self.img_size = img_size
        self.classes = sorted(os.listdir(data_dir))  

    def load_data(self, test_size=0.2):
        X, y = [], []
        for idx, cls in enumerate(self.classes):
            cls_path = os.path.join(self.data_dir, cls)
            for img_name in os.listdir(cls_path):
                img_path = os.path.join(cls_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, self.img_size)
                img = img.astype("float32") / 255.0
                X.append(img)
                y.append(idx)

        X = np.array(X)
        X = np.expand_dims(X, axis=-1)  
        y = to_categorical(y, num_classes=len(self.classes))
        return train_test_split(X, y, test_size=test_size, random_state=42)
