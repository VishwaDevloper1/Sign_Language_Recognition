from src.data_loader import DataLoader
from src.model import build_model
from src.trainer import Trainer
import json
import os

DATA_DIR = "data/raw"
MODEL_PATH = "models/saved_model.h5"
LABEL_MAP_PATH = "models/label_map.json"

loader = DataLoader(DATA_DIR, img_size=(128,128))
X_train, X_val, y_train, y_val = loader.load_data()

model = build_model(input_shape=(128,128,1), num_classes=len(loader.classes))

trainer = Trainer(model, MODEL_PATH)
trainer.train(X_train, X_val, y_train, y_val, epochs=10)

os.makedirs("models", exist_ok=True)
label_map = {i: cls for i, cls in enumerate(loader.classes)}
with open(LABEL_MAP_PATH, "w") as f:
    json.dump(label_map, f)
