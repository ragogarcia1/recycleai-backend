"""
RecycleAI — main.py
FastAPI backend: recibe imagen, clasifica con CNN y guarda log en Supabase.
"""

import psutil
import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional

from app.predictor import predict_image
from app.schemas import PredictionResponse, LogResponse, MetricsSummary
from db.supabase_client import save_log, get_logs, get_metrics_summary

TIPS_RECYCLABLE = [
    "Deposita este material en el punto de reciclaje azul más cercano.",
    "Asegúrate de limpiar el residuo antes de reciclarlo.",
    "¡Gracias por reciclar! Cada acción suma para Somos R.",
]
TIPS_NON_RECYCLABLE = [
    "Este residuo debe ir a la basura general.",
    "Considera reducir el uso de este tipo de materiales.",
    "Revisa si tu municipio tiene puntos de disposición especial.",
]

import random

app = FastAPI(
    title="RecycleAI API",
    description="Clasificador binario de residuos — Somos R · Uniagustiniana 2026",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # En producción reemplaza con el dominio del frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── HEALTH ─────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Sistema"])
def health():
    return {
        "status": "ok",
        "project": "RecycleAI",
        "team": "Somos R",
        "institution": "Uniagustiniana 2026",
    }


# ── PREDICT ────────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse, tags=["Modelo"])
async def predict(
    file: UploadFile = File(...),
    user_email: Optional[str] = Header(None, alias="X-User-Email"),
):
    """
    Recibe una imagen y retorna si el residuo es reciclable o no.
    - Mide tiempo de inferencia del modelo CNN.
    - Mide CPU y RAM del servidor en el momento de la predicción.
    - Guarda el log en Supabase si se provee X-User-Email.
    """
    # Validar que sea imagen
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="La imagen no debe superar 10 MB.")

    # Clasificar
    result = predict_image(image_bytes)

    # Métricas del sistema
    cpu_pct = psutil.cpu_percent(interval=0.1)
    ram_mb  = round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 2)

    # Tip contextual
    tips = TIPS_RECYCLABLE if result["recyclable"] else TIPS_NON_RECYCLABLE
    tip  = random.choice(tips)

    # Guardar log si hay usuario autenticado
    if user_email:
        try:
            save_log(
                user_email  = user_email,
                label       = result["label"],
                recyclable  = result["recyclable"],
                confidence  = result["confidence"],
                response_ms = result["response_ms"],
                cpu_pct     = cpu_pct,
                ram_mb      = ram_mb,
            )
        except Exception as e:
            print(f"[RecycleAI] Warning: no se pudo guardar log — {e}")

    return PredictionResponse(
        label           = result["label"],
        recyclable      = result["recyclable"],
        confidence      = result["confidence"],
        confidence_pct  = f"{round(result['confidence'] * 100, 2)}%",
        probabilities   = result["probabilities"],
        response_ms     = result["response_ms"],
        tip             = tip,
    )


# ── LOGS ───────────────────────────────────────────────────────────────────────
@app.get("/logs", tags=["Logs"])
def logs(limit: int = 50, user_email: Optional[str] = None):
    """
    Retorna los últimos logs de predicción desde Supabase.
    Opcionalmente filtra por usuario.
    """
    try:
        return get_logs(limit=limit, user_email=user_email)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── METRICS ────────────────────────────────────────────────────────────────────
@app.get("/metrics", response_model=MetricsSummary, tags=["Logs"])
def metrics():
    """
    Retorna métricas agregadas: total de predicciones, promedios de tiempo,
    CPU y tasa de reciclables.
    """
    try:
        return get_metrics_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
