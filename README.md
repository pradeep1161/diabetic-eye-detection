# 🩺 AI‑DRIVE: Diabetic Eye Detection System

AI-powered web app for early detection of diabetic eye diseases from Fundus and OCT images.

## ✨ Features

- **Multi‑modal imaging**: Fundus + OCT
- **Diseases**: Cataract, Diabetic Retinopathy, Glaucoma, DME, Normal
- **Accurate classifiers**: TensorFlow/Keras (transfer learning)
- **Reports & records**: PDF reports, patient/user management
- **Production‑ready**: Dockerized, responsive UI

## 🚀 Quick Start

Prerequisites: Python 3.11+ (Docker optional)

```bash
git clone <your_repo_url>
cd <project_dir>
pip install -r requirements.txt
python app.py
```

Access: http://localhost:8501

## 🔧 Configuration

Create `.env` if needed (examples):

```env
SECRET_KEY=your-secret
DATABASE_URL=sqlite:///patients.db
PORT=8501
```

## 🧠 Model Overview (from Kaggle notebook)

- **Data & preprocessing**: directory-based image loading, 224×224 resizing, 1/255 scaling, augmentations.
- **Backbone**: EfficientNetB0 (ImageNet), global average pooling, dropout, softmax head.
- **Training**: Adam, categorical cross‑entropy, early stopping; optional fine‑tuning with lower LR.
- **Export**: `.h5` and TFLite for deployment.

Minimal training snippet:
```python
from tensorflow.keras.applications import EfficientNetB0
base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(224,224,3))
base.trainable = False
# … GAP -> Dropout -> Dense(num_classes, softmax)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=20)
```

Full notebook: `https://www.kaggle.com/code/tallapallypradeep/ai-driven-system-for-early-diagnosis-and-preventio`

## 📦 Docker (optional)

```bash
docker compose up -d
# or
docker build -t ai-drive . && docker run -p 8501:8501 ai-drive
```

## 📁 Structure

```
app.py, models/, templates/, static/, assets/, database/
```

## ⚠️ Disclaimer

For research/education only. Not a medical device. Consult professionals.

## 📫 Contact

Issues/PRs welcome. Email: tallapallypradeep116@gmail.com
