# RecycleAI Backend 🌿

Clasificador binario de residuos basado en CNN — **Somos R · Uniagustiniana 2026**

## Stack

| Capa | Tecnología |
|---|---|
| Modelo CNN | TensorFlow / Keras |
| API | FastAPI |
| Base de datos | Supabase (PostgreSQL) |
| Deploy | Railway |
| Métricas sistema | psutil |

## Estructura

```
recycleai-backend/
├── model/
│   └── train.py              ← Entrena la CNN y exporta recycleai_model.h5
├── app/
│   ├── main.py               ← FastAPI: /predict /logs /metrics /health
│   ├── predictor.py          ← Carga el .h5 y clasifica imágenes
│   └── schemas.py            ← Modelos Pydantic
├── db/
│   ├── supabase_client.py    ← Conexión y queries a Supabase
│   └── schema.sql            ← SQL para crear tabla prediction_logs
├── .env.example
├── Dockerfile
└── requirements.txt
```

## Setup local

### 1. Clonar e instalar dependencias

```bash
git clone https://github.com/ragogarcia1/recycleai-backend.git
cd recycleai-backend
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Variables de entorno

```bash
cp .env.example .env
# Edita .env con tus credenciales de Supabase
```

### 3. Crear tabla en Supabase

Entra a tu proyecto Supabase → SQL Editor → pega y ejecuta `db/schema.sql`.

### 4. Entrenar el modelo

Coloca tu dataset en la raíz del proyecto con esta estructura:

```
DATASET/
├── TRAIN/
│   ├── R/    ← imágenes reciclables
│   └── O/    ← imágenes no reciclables
└── TEST/
    ├── R/
    └── O/
```

Luego ejecuta:

```bash
python model/train.py
# Genera: model/recycleai_model.h5
```

### 5. Levantar la API localmente

```bash
uvicorn app.main:app --reload
# API disponible en http://localhost:8000
# Docs en http://localhost:8000/docs
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado de la API |
| `POST` | `/predict` | Clasifica una imagen |
| `GET` | `/logs` | Lista logs de predicciones |
| `GET` | `/metrics` | Métricas agregadas |

### POST /predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "X-User-Email: demo@somosr.co" \
  -F "file=@mi_imagen.jpg"
```

**Respuesta:**
```json
{
  "label": "Reciclable",
  "recyclable": true,
  "confidence": 0.9423,
  "confidence_pct": "94.23%",
  "probabilities": { "O": 0.0577, "R": 0.9423 },
  "response_ms": 312.5,
  "tip": "Deposita este material en el punto de reciclaje azul más cercano."
}
```

## Deploy en Railway

1. Conecta tu repo de GitHub en [railway.app](https://railway.app)
2. Agrega las variables de entorno (`SUPABASE_URL`, `SUPABASE_KEY`, `MODEL_PATH`)
3. Sube el `recycleai_model.h5` al servidor (o usa Railway Volumes)
4. Railway detecta el `Dockerfile` automáticamente y hace el deploy

## Arquitectura del modelo CNN

Misma arquitectura del notebook de entrenamiento — sin cambios de lógica:

```
Input(150x150x3)
→ Conv2D(32) → Conv2D(64) → MaxPooling2D
→ Conv2D(64) → Conv2D(128) → MaxPooling2D
→ Conv2D(128) → Conv2D(256) → GlobalAveragePooling2D
→ Dense(1024, relu)
→ Dense(2, softmax)   ← O=No reciclable, R=Reciclable
```

Compilado con `RMSprop(lr=0.001)` + `sparse_categorical_crossentropy`.
