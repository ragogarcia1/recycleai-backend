"""
RecycleAI — predictor.py
Carga el modelo entrenado y expone predict_image() para ser usado por FastAPI.
"""

import time
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import os

# Clases en el mismo orden que el generador (flow_from_directory ordena alfabéticamente)
# O = 0 → No reciclable
# R = 1 → Reciclable
CLASS_NAMES = {0: "No reciclable", 1: "Reciclable"}
CLASS_KEYS  = {0: "O", 1: "R"}

MODEL_PATH  = os.environ.get("MODEL_PATH", "model/recycleai_model.h5")

# Carga el modelo una sola vez al iniciar la app
_model = None

def load_model():
    global _model
    if _model is None:
        print(f"[RecycleAI] Cargando modelo desde {MODEL_PATH}...")
        _model = tf.keras.models.load_model(MODEL_PATH)
        print("[RecycleAI] Modelo cargado correctamente.")
    return _model


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocesa los bytes de una imagen al formato que espera el modelo:
    - Convierte a RGB
    - Redimensiona a 150x150 (igual que en el entrenamiento)
    - Normaliza píxeles a [0, 1] (igual que rescale=1./255 del ImageDataGenerator)
    - Agrega dimensión de batch
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((150, 150))
    img_array = np.array(img) / 255.0          # rescale=1./255 del notebook
    img_array = np.expand_dims(img_array, 0)   # (1, 150, 150, 3)
    return img_array


def predict_image(image_bytes: bytes) -> dict:
    """
    Recibe los bytes de una imagen y retorna:
    - label:      'Reciclable' | 'No reciclable'
    - recyclable: True | False
    - confidence: float entre 0 y 1
    - class_index: 0 | 1
    - probabilities: [prob_O, prob_R]
    - response_ms: tiempo de inferencia en milisegundos
    """
    model = load_model()

    img_array = preprocess_image(image_bytes)

    start = time.perf_counter()
    predictions = model.predict(img_array, verbose=0)   # shape: (1, 2)
    elapsed_ms  = round((time.perf_counter() - start) * 1000, 2)

    class_index = int(np.argmax(predictions[0]))        # 0 o 1
    confidence  = float(predictions[0][class_index])

    return {
        "label":         CLASS_NAMES[class_index],
        "recyclable":    class_index == 1,
        "confidence":    round(confidence, 4),
        "class_index":   class_index,
        "probabilities": {
            "O": round(float(predictions[0][0]), 4),
            "R": round(float(predictions[0][1]), 4),
        },
        "response_ms": elapsed_ms,
    }
