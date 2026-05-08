"""
RecycleAI — supabase_client.py
Conexión a Supabase para persistir logs de predicciones.
"""

import os
from supabase import create_client, Client
from datetime import datetime, timezone

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

_client: Client = None


def get_client() -> Client:
    global _client
    if _client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError(
                "Variables de entorno SUPABASE_URL y SUPABASE_KEY son requeridas."
            )
        _client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _client


def save_log(
    user_email: str,
    label: str,
    recyclable: bool,
    confidence: float,
    response_ms: float,
    cpu_pct: float,
    ram_mb: float,
) -> dict:
    """
    Guarda un registro de predicción en la tabla 'prediction_logs' de Supabase.
    Retorna la fila insertada.
    """
    client = get_client()
    payload = {
        "user_email":  user_email,
        "label":       label,
        "recyclable":  recyclable,
        "confidence":  confidence,
        "response_ms": response_ms,
        "cpu_pct":     cpu_pct,
        "ram_mb":      ram_mb,
        "created_at":  datetime.now(timezone.utc).isoformat(),
    }
    response = client.table("prediction_logs").insert(payload).execute()
    return response.data[0] if response.data else {}


def get_logs(limit: int = 50, user_email: str = None) -> list:
    """
    Recupera los últimos logs ordenados por fecha descendente.
    Opcionalmente filtra por usuario.
    """
    client = get_client()
    query = (
        client.table("prediction_logs")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
    )
    if user_email:
        query = query.eq("user_email", user_email)

    response = query.execute()
    return response.data or []


def get_metrics_summary() -> dict:
    """
    Calcula métricas agregadas desde Supabase:
    total, promedio de tiempo, promedio de CPU y tasa de reciclables.
    """
    client  = get_client()
    logs    = client.table("prediction_logs").select("*").execute().data or []

    total   = len(logs)
    if total == 0:
        return {
            "total_predictions": 0,
            "avg_response_ms":   0.0,
            "avg_cpu_pct":       0.0,
            "recyclable_rate":   0.0,
        }

    avg_ms  = round(sum(l["response_ms"] for l in logs) / total, 2)
    avg_cpu = round(sum(l["cpu_pct"]     for l in logs) / total, 2)
    r_rate  = round(sum(1 for l in logs if l["recyclable"]) / total * 100, 2)

    return {
        "total_predictions": total,
        "avg_response_ms":   avg_ms,
        "avg_cpu_pct":       avg_cpu,
        "recyclable_rate":   r_rate,
    }
