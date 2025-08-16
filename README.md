>>>>> Hand Sign Recognition Project <<<<<

This project is a **Hand Sign Recognition System** built using **Python, TensorFlow/Keras, and OpenCV**.  
It can classify different hand signs from both static images and real-time webcam feed.

---

---->>> 📂 Project Structure

```
hand-sign-recognition/
│
├── dataset/                  
│   ├── A/                   
│   ├── B/
│   ├── V/
│   └── ...
│
├── model/
│   └── hand_sign_model.h5    
│
├── label_map.json            
├── train.py                  
├── predict_image.py                
├── predict_realtime.py               
├── requirements.txt          
└── README.md                 
```

---

---->>>>> ⚙️ Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/hand-sign-recognition.git
   cd hand-sign-recognition
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate     
   venv\Scripts\activate       
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

---->>>>> 📊 Dataset

- Each class should have its own folder under `dataset/`.
- Example:
  ```
  dataset/
  ├── A/
  │   ├── img1.jpg
  │   ├── img2.jpg
  │   └── ...
  ├── V/
  │   ├── img1.jpg
  │   └── ...
  ```

---

---->>>>>   🚀 Training

To train the model on your dataset:
```bash
python train.py
```
This will:
- Load images from `dataset/`
- Train a CNN model
- Save it to `model/hand_sign_model.h5`
- Save label mappings in `label_map.json`

---

---->>>>>   📷 Prediction on Images

To predict a hand sign from an image:
```bash
python predict.py --image path/to/image.jpg
```
Output example:
```
Predicted: V (confidence: 92.34%)
```

---

---->>>>>  🎥 Real-Time Webcam Prediction

To run the webcam hand sign detector:
```bash
python predict_realtime.py
```
- Opens webcam
- Detects hand signs in real time
- Displays predictions on screen

Press **'q'** to quit.

---

---->>>>> 🛠 Requirements

Main dependencies (listed in `requirements.txt`):
- Python 3.8+
- TensorFlow / Keras
- OpenCV
- NumPy

Install them using:
```bash
pip install -r requirements.txt
```

---

---->>>>> 📌 Notes

- Ensure dataset images are **128x128** or will be resized automatically during training.
- If predictions are biased towards one class, check:
  - Dataset balance (same number of images per class).
  - Training epochs (may need more).
  - Model architecture (try deeper CNN).

---




----->>>>> 📚 Dataset

The dataset used for training is the **ASL Alphabet Dataset** (available on [Kaggle](https://www.kaggle.com/grassknoted/asl-alphabet)).

- It contains 87,000+ images of American Sign Language (ASL) hand signs.
- Each image is **128x128 pixels** in size.
- There are **29 classes**, including:
  - Alphabets: A–Z
  - Special classes: `space`, `del`, `nothing`

⚠️ **Note**: Due to the large size of the dataset, it is **not included in this repository**.  
You can download it directly from Kaggle and place it in the `data/` folder of the project before training.




---->>>>> 📜 License

This project is open-source. Use it freely for learning or development.

