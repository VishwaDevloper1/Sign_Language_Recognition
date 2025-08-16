import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json

MODEL_PATH = "models/saved_model.h5"
LABEL_MAP_PATH = "models/label_map.json"

model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    index_to_label = json.load(f)
index_to_label = {int(k): v for k,v in index_to_label.items()}

def preprocess_frame(frame):
    img = cv2.resize(frame, (128,128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype("float32")/255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

cap = cv2.VideoCapture(0)
from collections import deque, Counter
pred_history = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    if not ret: break
    roi = frame 
    img = preprocess_frame(roi)
    preds = model.predict(img, verbose=0)
    class_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label = index_to_label[class_idx]
    
    pred_history.append(label)
    most_common = Counter(pred_history).most_common(1)[0][0]
    
    cv2.putText(frame, f"{most_common} ({confidence:.2f})", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Sign Language Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
