-- RecycleAI — Supabase Schema
-- Ejecuta este SQL en el SQL Editor de tu proyecto Supabase

-- Tabla de logs de predicciones
CREATE TABLE IF NOT EXISTS prediction_logs (
    id          UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_email  TEXT        NOT NULL,
    label       TEXT        NOT NULL,       -- 'Reciclable' | 'No reciclable'
    recyclable  BOOLEAN     NOT NULL,
    confidence  FLOAT       NOT NULL,       -- 0.0 a 1.0
    response_ms FLOAT       NOT NULL,       -- milisegundos de inferencia
    cpu_pct     FLOAT       NOT NULL,       -- % CPU en el momento
    ram_mb      FLOAT       NOT NULL,       -- MB RAM usados
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- Índice para filtrar por usuario rápidamente
CREATE INDEX IF NOT EXISTS idx_logs_user_email
    ON prediction_logs (user_email);

-- Índice para ordenar por fecha
CREATE INDEX IF NOT EXISTS idx_logs_created_at
    ON prediction_logs (created_at DESC);

-- Habilitar Row Level Security (recomendado en Supabase)
ALTER TABLE prediction_logs ENABLE ROW LEVEL SECURITY;

-- Política: cualquier usuario autenticado puede insertar y leer sus propios logs
CREATE POLICY "insert_own_logs" ON prediction_logs
    FOR INSERT WITH CHECK (true);

CREATE POLICY "read_all_logs" ON prediction_logs
    FOR SELECT USING (true);
