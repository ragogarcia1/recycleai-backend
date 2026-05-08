"""
RecycleAI — train.py
Misma arquitectura y lógica del notebook perrosygatos.ipynb
Solo se adaptaron nombres de clases, rutas y dataset.
"""

import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import plotly.express as px

from shutil import copyfile
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── CONFIGURACIÓN ─────────────────────────────────────────────────────────────
# Ajusta esta ruta a donde tengas el dataset en tu máquina
DATASET_BASE = os.environ.get("DATASET_PATH", "DATASET")

RECYCLABLE_DIR     = os.path.join(DATASET_BASE, "TRAIN", "R")
NON_RECYCLABLE_DIR = os.path.join(DATASET_BASE, "TRAIN", "O")

BASE_DIR       = "recycleai-dataset"
TRAINING_DIR   = os.path.join(BASE_DIR, "training")
VALIDATION_DIR = os.path.join(BASE_DIR, "validation")
TEST_DIR       = os.path.join(BASE_DIR, "test")

TRAINING_R   = os.path.join(TRAINING_DIR,   "R")
TRAINING_O   = os.path.join(TRAINING_DIR,   "O")
VALIDATION_R = os.path.join(VALIDATION_DIR, "R")
VALIDATION_O = os.path.join(VALIDATION_DIR, "O")
TEST_R       = os.path.join(TEST_DIR,       "R")
TEST_O       = os.path.join(TEST_DIR,       "O")

INCLUDE_TEST = True

CLASS_NAMES = ["O", "R"]   # 0 = No reciclable, 1 = Reciclable

MODEL_OUTPUT = os.path.join("model", "recycleai_model.h5")


# ── DISTRIBUCIÓN DEL DATASET ──────────────────────────────────────────────────
def print_distribution():
    n_r = len(os.listdir(RECYCLABLE_DIR))
    n_o = len(os.listdir(NON_RECYCLABLE_DIR))
    print(f"Reciclable (R):     {n_r} imágenes")
    print(f"No reciclable (O):  {n_o} imágenes")
    fig = px.pie(names=["Reciclable", "No reciclable"], values=[n_r, n_o])
    fig.show()


# ── CREAR DIRECTORIOS ─────────────────────────────────────────────────────────
def create_dirs():
    dirs = [TRAINING_R, TRAINING_O, VALIDATION_R, VALIDATION_O]
    if INCLUDE_TEST:
        dirs += [TEST_R, TEST_O]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Directorios creados exitosamente")


# ── SPLIT DE DATOS ────────────────────────────────────────────────────────────
# Misma lógica exacta que split_data() del notebook
def split_data(main_dir, training_dir, validation_dir, test_dir=None,
               include_test_split=True, split_size=0.9):
    files = []
    for file in os.listdir(main_dir):
        if os.path.getsize(os.path.join(main_dir, file)):   # descarta archivos vacíos
            files.append(file)

    shuffled_files = random.sample(files, len(files))        # mezcla aleatoria
    split = int(split_size * len(shuffled_files))
    train = shuffled_files[:split]
    split_valid_test = int(split + (len(shuffled_files) - split) / 2)

    if include_test_split:
        validation = shuffled_files[split:split_valid_test]
        test       = shuffled_files[split_valid_test:]
    else:
        validation = shuffled_files[split:]

    for element in train:
        copyfile(os.path.join(main_dir, element),
                 os.path.join(training_dir, element))

    for element in validation:
        copyfile(os.path.join(main_dir, element),
                 os.path.join(validation_dir, element))

    if include_test_split:
        for element in test:
            copyfile(os.path.join(main_dir, element),
                     os.path.join(test_dir, element))

    print("Split exitoso!")


# ── GENERADORES DE DATOS ──────────────────────────────────────────────────────
# Misma lógica exacta del notebook
def build_generators():
    train_gen      = ImageDataGenerator(rescale=1./255)
    validation_gen = ImageDataGenerator(rescale=1./255)
    test_gen       = ImageDataGenerator(rescale=1./255)

    train_generator = train_gen.flow_from_directory(
        TRAINING_DIR,
        target_size=(150, 150),
        batch_size=32,
        class_mode="sparse"
    )
    validation_generator = validation_gen.flow_from_directory(
        VALIDATION_DIR,
        target_size=(150, 150),
        batch_size=32,
        class_mode="sparse"
    )
    test_generator = test_gen.flow_from_directory(
        TEST_DIR,
        target_size=(150, 150),
        batch_size=32,
        class_mode="sparse"
    )
    return train_generator, validation_generator, test_generator


# ── ARQUITECTURA DEL MODELO ───────────────────────────────────────────────────
# Exactamente la misma arquitectura del notebook — sin cambios
def build_model():
    inputs = tf.keras.layers.Input(shape=(150, 150, 3))

    # Primer bloque convolucional
    x = tf.keras.layers.Conv2D(32,  (3, 3), activation="relu")(inputs)
    x = tf.keras.layers.Conv2D(64,  (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2, 2)(x)

    # Segundo bloque convolucional
    x = tf.keras.layers.Conv2D(64,  (3, 3), activation="relu")(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2, 2)(x)

    # Tercer bloque convolucional
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu")(x)
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu")(x)

    # GlobalAveragePooling en lugar de Flatten (igual que el notebook)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Capas densas
    x = Dense(1024, activation="relu")(x)
    x = tf.keras.layers.Dense(2, activation="softmax")(x)   # 2 clases: O, R

    model = Model(inputs=inputs, outputs=x)

    # Compilación exacta del notebook
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ── ENTRENAMIENTO ─────────────────────────────────────────────────────────────
def train(model, train_generator, validation_generator, epochs=10):
    r = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator
    )
    return r


# ── VISUALIZACIÓN DE RESULTADOS ───────────────────────────────────────────────
def plot_results(r):
    results = {
        "loss":     r.history["loss"],
        "val_loss": r.history["val_loss"],
        "accuracy": r.history["accuracy"],
        "val_accuracy": r.history["val_accuracy"],
    }
    fig = px.line(
        results,
        y=["loss", "val_loss"],
        template="seaborn",
        color_discrete_sequence=["#23c57b", "red"],
        title="Loss por época"
    )
    fig.update_layout(
        title_font_color="#23c57b",
        xaxis=dict(color="#23c57b", title="Epochs"),
        yaxis=dict(color="#23c57b")
    )
    fig.show()

    fig2 = px.line(
        results,
        y=["accuracy", "val_accuracy"],
        template="seaborn",
        color_discrete_sequence=["#23c57b", "#378add"],
        title="Accuracy por época"
    )
    fig2.show()


# ── GUARDAR MODELO ────────────────────────────────────────────────────────────
def save_model(model):
    os.makedirs(os.path.dirname(MODEL_OUTPUT), exist_ok=True)
    model.save(MODEL_OUTPUT)
    print(f"Modelo guardado en: {MODEL_OUTPUT}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== RecycleAI — Entrenamiento CNN ===\n")

    # 1. Verificar distribución del dataset original
    print("[1/5] Distribución del dataset original:")
    print_distribution()

    # 2. Crear estructura de directorios
    print("\n[2/5] Creando directorios...")
    create_dirs()

    # 3. Dividir dataset en train / validation / test
    print("\n[3/5] Dividiendo dataset...")
    split_data(RECYCLABLE_DIR,     TRAINING_R, VALIDATION_R, TEST_R,     INCLUDE_TEST, 0.9)
    split_data(NON_RECYCLABLE_DIR, TRAINING_O, VALIDATION_O, TEST_O,     INCLUDE_TEST, 0.9)

    print(f"  Train R:      {len(os.listdir(TRAINING_R))}")
    print(f"  Train O:      {len(os.listdir(TRAINING_O))}")
    print(f"  Validation R: {len(os.listdir(VALIDATION_R))}")
    print(f"  Validation O: {len(os.listdir(VALIDATION_O))}")
    if INCLUDE_TEST:
        print(f"  Test R:       {len(os.listdir(TEST_R))}")
        print(f"  Test O:       {len(os.listdir(TEST_O))}")

    # 4. Construir generadores y modelo
    print("\n[4/5] Construyendo modelo y generadores...")
    train_generator, validation_generator, test_generator = build_generators()
    model = build_model()
    model.summary()

    # 5. Entrenar
    print("\n[5/5] Entrenando...")
    r = train(model, train_generator, validation_generator, epochs=10)

    # Evaluar en test
    if INCLUDE_TEST:
        print("\nEvaluación en test set:")
        model.evaluate(test_generator)

    # Graficar
    plot_results(r)

    # Guardar
    save_model(model)
    print("\n✓ Entrenamiento completado.")
