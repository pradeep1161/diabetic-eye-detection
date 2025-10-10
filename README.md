# 🩺 AI-DRIVE: Diabetic Eye Detection System

## ✨ Features

- **🔍 Multi-Modal Analysis**: Fundus and OCT image analysis
- **🤖 AI-Powered Diagnosis**: TensorFlow/Keras-based classifiers
- **📊 Conditions Detected**: Cataract, Diabetic Retinopathy, Glaucoma, DME, Normal
- **📄 PDF Reports** and **👤 User Management**
- **🐳 Docker Ready** and **📱 Responsive UI**

## 🚀 Setup

### Prerequisites
- Python 3.11+
- (Optional) Docker

### Install and Run
```bash
git clone <your_repo_url>
cd <project_dir>
pip install -r requirements.txt
python app.py
```

## 🧪 Model Building: Steps and Code (from Kaggle Notebook)

Source: `AI-driven system for early diagnosis and preventio` (Kaggle) by Tallapally Pradeep

### 1) Data Loading & Preprocessing
```python
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Example directory structure assumptions
DATA_DIR = "/kaggle/input/eye-disease-dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='training',
    class_mode='categorical'
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='categorical'
)
```

### 2) Model Architecture (Transfer Learning)
```python
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

base_model = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(train_gen.num_classes, activation='softmax')(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()
```

### 3) Training & Fine-tuning
```python
early_stop = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
checkpoint = tf.keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=[early_stop, checkpoint]
)

# Optional fine-tuning
base_model.trainable = True
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
fine_history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    callbacks=[early_stop]
)
```

### 4) Evaluation & Export
```python
val_loss, val_acc = model.evaluate(val_gen)
print(f"Validation Accuracy: {val_acc:.4f}")

# Save Keras and TFLite
model.save('fundus_model.h5')

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open('fundus_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

For the complete notebook and context, see Kaggle: `https://www.kaggle.com/code/tallapallypradeep/ai-driven-system-for-early-diagnosis-and-preventio`.
