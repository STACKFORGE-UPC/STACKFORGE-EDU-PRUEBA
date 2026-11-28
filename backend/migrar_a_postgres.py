"""
migrar_a_postgres.py — Migración SQLite → PostgreSQL
=====================================================
Lee las tablas de data/plataforma_educativa.db (SQLite) y las recrea
con tipos nativos de PostgreSQL, insertando todos los datos.

Uso:
    # 1. Copia .env.example → .env y completa las credenciales
    # 2. pip install psycopg2-binary python-dotenv pandas
    # 3. python backend/migrar_a_postgres.py

Variables de entorno requeridas (ver .env.example en la raíz):
    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD, DB_SCHEMA
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

# Carga automática de .env si python-dotenv está disponible
try:
    from dotenv import load_dotenv
    _ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
        print(f"[ENV] Variables cargadas desde {_ENV_FILE}")
    else:
        print(f"[ENV] Archivo .env no encontrado en {_ENV_FILE}. "
              "Se usarán las variables de entorno del sistema.")
except ImportError:
    print("[ENV] python-dotenv no instalado. "
          "Usando variables de entorno del sistema directamente.")

try:
    import psycopg2
    from psycopg2 import sql
    from psycopg2.extras import execute_values
except ImportError:
    print(
        "\n[ERROR] psycopg2 no está instalado.\n"
        "  Instálalo con:  pip install psycopg2-binary\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuración de rutas
# ---------------------------------------------------------------------------
RAIZ         = Path(__file__).resolve().parent.parent
RUTA_SQLITE  = RAIZ / "data" / "plataforma_educativa.db"

# ---------------------------------------------------------------------------
# Parámetros PostgreSQL desde variables de entorno
# ---------------------------------------------------------------------------
PG_CONFIG = {
    "host":     os.environ.get("DB_HOST",     "localhost"),
    "port":     int(os.environ.get("DB_PORT", "5432")),
    "dbname":   os.environ.get("DB_NAME",     "stackforge"),
    "user":     os.environ.get("DB_USER",     "postgres"),
    "password": os.environ.get("DB_PASSWORD", ""),
}
PG_SCHEMA = os.environ.get("DB_SCHEMA", "public")

# ---------------------------------------------------------------------------
# DDL de tablas en PostgreSQL (tipos nativos apropiados)
# ---------------------------------------------------------------------------
DDL_ALUMNOS = f"""
CREATE TABLE IF NOT EXISTS {PG_SCHEMA}.alumnos (
    alumno_id               VARCHAR(20)    PRIMARY KEY,
    StageID                 VARCHAR(30)    NOT NULL,
    GradeID                 VARCHAR(20)    NOT NULL,
    Topic                   VARCHAR(60)    NOT NULL
);
"""

DDL_INTENTOS = f"""
CREATE TABLE IF NOT EXISTS {PG_SCHEMA}.intentos_lectura (
    id                  SERIAL          PRIMARY KEY,
    alumno_id           VARCHAR(20)     NOT NULL
                            REFERENCES {PG_SCHEMA}.alumnos(alumno_id)
                            ON DELETE CASCADE,
    tema                VARCHAR(100)    NOT NULL,
    numero_intento      INTEGER         NOT NULL DEFAULT 1,
    respuesta_correcta  BOOLEAN         NOT NULL,
    fecha_hora          TIMESTAMP       NOT NULL DEFAULT NOW()
);
"""

DDL_RECURSOS = f"""
CREATE TABLE IF NOT EXISTS {PG_SCHEMA}.estado_recursos (
    alumno_id     VARCHAR(20)  NOT NULL
                      REFERENCES {PG_SCHEMA}.alumnos(alumno_id)
                      ON DELETE CASCADE,
    tema          VARCHAR(100) NOT NULL,
    marcado_leido BOOLEAN      NOT NULL DEFAULT FALSE,
    PRIMARY KEY (alumno_id, tema)
);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _leer_sqlite(tabla: str) -> pd.DataFrame:
    with sqlite3.connect(RUTA_SQLITE) as conn:
        df = pd.read_sql_query(f"SELECT * FROM {tabla};", conn)
    print(f"  → SQLite [{tabla}]: {len(df)} filas leídas.")
    return df


def _conectar_postgres() -> psycopg2.extensions.connection:
    try:
        conn = psycopg2.connect(**PG_CONFIG)
        conn.autocommit = False
        return conn
    except psycopg2.OperationalError as exc:
        print(
            f"\n[ERROR] No se pudo conectar a PostgreSQL:\n  {exc}\n"
            "  Verifica DB_HOST, DB_PORT, DB_USER y DB_PASSWORD en tu .env"
        )
        sys.exit(1)


def _ejecutar_ddl(cur: psycopg2.extensions.cursor, ddl: str, nombre: str) -> None:
    cur.execute(ddl)
    print(f"  → Tabla '{nombre}' verificada/creada en PostgreSQL.")


def _insertar_dataframe(
    cur: psycopg2.extensions.cursor,
    df: pd.DataFrame,
    tabla: str,
    schema: str = PG_SCHEMA,
    modo: str = "upsert_alumno_id",
) -> None:
    """Inserta o actualiza filas usando execute_values para eficiencia."""
    if df.empty:
        print(f"  → [{tabla}] Sin filas para insertar.")
        return

    # Convertir NaN → None para compatibilidad con NULL de PostgreSQL
    df = df.where(pd.notnull(df), other=None)

    columnas   = list(df.columns)
    filas      = [tuple(row) for row in df.itertuples(index=False, name=None)]
    cols_sql   = sql.SQL(", ").join(map(sql.Identifier, columnas))
    placeholders = sql.SQL("(%s)" + ", (%s)" * (len(columnas) - 1))

    if modo == "upsert_alumno_id" and "alumno_id" in columnas:
        # ON CONFLICT → actualizar todas las columnas salvo la PK
        updates = sql.SQL(", ").join(
            sql.SQL("{col} = EXCLUDED.{col}").format(col=sql.Identifier(c))
            for c in columnas if c != "alumno_id"
        )
        query = sql.SQL(
            "INSERT INTO {schema}.{tabla} ({cols}) VALUES %s "
            "ON CONFLICT (alumno_id) DO UPDATE SET {updates}"
        ).format(
            schema=sql.Identifier(schema),
            tabla=sql.Identifier(tabla),
            cols=cols_sql,
            updates=updates,
        )
    else:
        query = sql.SQL(
            "INSERT INTO {schema}.{tabla} ({cols}) VALUES %s "
            "ON CONFLICT DO NOTHING"
        ).format(
            schema=sql.Identifier(schema),
            tabla=sql.Identifier(tabla),
            cols=cols_sql,
        )

    execute_values(cur, query, filas, page_size=200)
    print(f"  → [{tabla}] {len(filas)} filas insertadas/actualizadas en PostgreSQL.")


# ---------------------------------------------------------------------------
# Migración principal
# ---------------------------------------------------------------------------
def migrar() -> None:
    if not RUTA_SQLITE.exists():
        print(f"[ERROR] Base de datos SQLite no encontrada en {RUTA_SQLITE}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  STACKFORGE — Migración SQLite → PostgreSQL")
    print("=" * 60)
    print(f"\n  Origen  : {RUTA_SQLITE}")
    print(f"  Destino : {PG_CONFIG['host']}:{PG_CONFIG['port']}/"
          f"{PG_CONFIG['dbname']} (schema: {PG_SCHEMA})")
    print()

    # 1. Leer datos de SQLite
    print("[1/4] Leyendo datos desde SQLite...")
    df_alumnos   = _leer_sqlite("alumnos")
    df_intentos  = _leer_sqlite("intentos_lectura")
    df_recursos  = _leer_sqlite("estado_recursos")

    # 2. Conectar a PostgreSQL
    print("\n[2/4] Conectando a PostgreSQL...")
    pg_conn = _conectar_postgres()
    cur = pg_conn.cursor()
    print("  → Conexión establecida.")

    try:
        # 3. Crear esquema y tablas
        print(f"\n[3/4] Creando esquema '{PG_SCHEMA}' y tablas...")
        cur.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {schema};")
            .format(schema=sql.Identifier(PG_SCHEMA))
        )
        _ejecutar_ddl(cur, DDL_ALUMNOS,   "alumnos")
        _ejecutar_ddl(cur, DDL_INTENTOS,  "intentos_lectura")
        _ejecutar_ddl(cur, DDL_RECURSOS,  "estado_recursos")

        # 4. Transferir datos (alumnos primero por las FK)
        print("\n[4/4] Transfiriendo datos...")

        # Limpiar columnas autoincrement de SQLite y normalizar tipos BOOLEAN/TIMESTAMP
        if "id" in df_intentos.columns:
            df_intentos = df_intentos.drop(columns=["id"])
        if "respuesta_correcta" in df_intentos.columns:
            df_intentos["respuesta_correcta"] = df_intentos["respuesta_correcta"].astype(bool)
        if "marcado_leido" in df_recursos.columns:
            df_recursos["marcado_leido"] = df_recursos["marcado_leido"].astype(bool)

        # Normalizar nombres de columnas sin comillas a minúsculas en PostgreSQL
        df_alumnos.columns = [c.lower() for c in df_alumnos.columns]
        df_intentos.columns = [c.lower() for c in df_intentos.columns]
        df_recursos.columns = [c.lower() for c in df_recursos.columns]

        _insertar_dataframe(cur, df_alumnos,  "alumnos",  modo="upsert_alumno_id")
        _insertar_dataframe(cur, df_intentos, "intentos_lectura", modo="ignore")
        _insertar_dataframe(cur, df_recursos, "estado_recursos",  modo="ignore")

        pg_conn.commit()
        print("\n✅  Migración completada exitosamente.")
        print("    Todos los datos fueron confirmados (COMMIT) en PostgreSQL.")

    except Exception as exc:  # pylint: disable=broad-except
        pg_conn.rollback()
        print(f"\n[ERROR] Migración fallida — ROLLBACK ejecutado.\n  Detalle: {exc}")
        sys.exit(1)
    finally:
        cur.close()
        pg_conn.close()


# ---------------------------------------------------------------------------
# Instrucciones post-migración
# ---------------------------------------------------------------------------
def _imprimir_instrucciones_post() -> None:
    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PRÓXIMOS PASOS para usar PostgreSQL en producción
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Actualiza backend/servidor_api.py:
   - pip install psycopg2-binary python-dotenv
   - Reemplaza:  sqlite3.connect(RUTA_DB)
     con:        psycopg2.connect(**PG_CONFIG)
   - Usa %s como placeholder en lugar de ?

2. Actualiza backend/inicializar_db.py de la misma forma.

3. Guarda las credenciales en un .env (ver .env.example).
   NUNCA commits .env al repositorio.

4. Verifica la conexión con:
   psql -h $DB_HOST -U $DB_USER -d $DB_NAME
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")


if __name__ == "__main__":
    migrar()
    _imprimir_instrucciones_post()
