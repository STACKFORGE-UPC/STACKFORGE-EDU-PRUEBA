"""
db_config.py — Configuración centralizada de PostgreSQL
=======================================================
Carga las credenciales de conexión de forma segura desde variables de entorno
(y desde .env en la raíz del proyecto si python-dotenv está disponible).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_ENV = RAIZ_PROYECTO / ".env"

try:
    from dotenv import load_dotenv

    if RUTA_ENV.exists():
        load_dotenv(RUTA_ENV)
except ImportError:
    pass


def obtener_config_postgres() -> dict[str, Any]:
    """Devuelve los parámetros de conexión PostgreSQL desde variables de entorno."""
    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": int(os.environ.get("DB_PORT", "5432")),
        "dbname": os.environ.get("DB_NAME", "stackforge"),
        "user": os.environ.get("DB_USER", "postgres"),
        "password": os.environ.get("DB_PASSWORD", ""),
    }


PG_SCHEMA = os.environ.get("DB_SCHEMA", "public")


def conectar_postgres(*, dict_cursor: bool = False) -> psycopg2.extensions.connection:
    """Abre una conexión a PostgreSQL configurada con el schema del proyecto."""
    config = obtener_config_postgres()
    kwargs: dict[str, Any] = {**config}
    if dict_cursor:
        kwargs["cursor_factory"] = RealDictCursor
    conn = psycopg2.connect(**kwargs)
    with conn.cursor() as cur:
        cur.execute(f"SET search_path TO {PG_SCHEMA}, public;")
    conn.commit()
    return conn
