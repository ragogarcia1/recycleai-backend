"""
RecycleAI — schemas.py
Modelos Pydantic para validación de entrada y salida de la API.
"""

from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class PredictionResponse(BaseModel):
    label: str                          # 'Reciclable' | 'No reciclable'
    recyclable: bool
    confidence: float                   # 0.0 – 1.0
    confidence_pct: str                 # '94.23%'
    probabilities: dict                 # {'O': 0.0577, 'R': 0.9423}
    response_ms: float
    tip: Optional[str] = None


class LogEntry(BaseModel):
    user_email: str
    label: str
    recyclable: bool
    confidence: float
    response_ms: float
    cpu_pct: float
    ram_mb: float
    created_at: Optional[datetime] = None


class LogResponse(BaseModel):
    id: Optional[str] = None
    user_email: str
    label: str
    recyclable: bool
    confidence: float
    response_ms: float
    cpu_pct: float
    ram_mb: float
    created_at: datetime


class MetricsSummary(BaseModel):
    total_predictions: int
    avg_response_ms: float
    avg_cpu_pct: float
    recyclable_rate: float              # porcentaje 0–100
