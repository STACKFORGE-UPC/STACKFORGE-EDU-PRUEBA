import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from psycopg2.extras import execute_values

from db_config import PG_SCHEMA, conectar_postgres

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_DATA = RAIZ_PROYECTO / "data"
RUTA_CSV = CARPETA_DATA / "xAPI-Edu-Data_enriched.csv"


def conectar(*, dict_cursor: bool = False):
    """Abre una conexión PostgreSQL usando variables de entorno."""
    return conectar_postgres(dict_cursor=dict_cursor)


def inicializar_base_datos(
    ruta_csv: str | Path = RUTA_CSV,
) -> int:
    """
    Crea las tablas alumnos, intentos_lectura y estado_recursos en PostgreSQL,
    e importa los datos básicos desde xAPI-Edu-Data_enriched.csv.
    """
    with conectar() as conn:
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {PG_SCHEMA};")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS alumnos (
                    alumno_id VARCHAR(20) PRIMARY KEY,
                    StageID VARCHAR(30) NOT NULL,
                    GradeID VARCHAR(20) NOT NULL,
                    Topic VARCHAR(60) NOT NULL
                );

                CREATE TABLE IF NOT EXISTS intentos_lectura (
                    id SERIAL PRIMARY KEY,
                    alumno_id VARCHAR(20) NOT NULL REFERENCES alumnos (alumno_id) ON DELETE CASCADE,
                    tema VARCHAR(100) NOT NULL,
                    numero_intento INTEGER NOT NULL,
                    respuesta_correcta BOOLEAN NOT NULL,
                    fecha_hora TIMESTAMP NOT NULL
                );

                CREATE TABLE IF NOT EXISTS estado_recursos (
                    alumno_id VARCHAR(20) NOT NULL REFERENCES alumnos (alumno_id) ON DELETE CASCADE,
                    tema VARCHAR(100) NOT NULL,
                    marcado_leido BOOLEAN NOT NULL DEFAULT FALSE,
                    PRIMARY KEY (alumno_id, tema)
                );
                """
            )

            with open(ruta_csv, mode="r", encoding="utf-8", newline="") as archivo:
                lector = csv.DictReader(archivo)
                registros = [
                    (
                        fila["alumno_id"],
                        fila["StageID"],
                        fila["GradeID"],
                        fila["Topic"],
                    )
                    for fila in lector
                ]

            execute_values(
                cur,
                """
                INSERT INTO alumnos (alumno_id, StageID, GradeID, Topic)
                VALUES %s
                ON CONFLICT (alumno_id) DO NOTHING;
                """,
                registros,
                page_size=200,
            )

            cur.execute("SELECT COUNT(*) FROM alumnos;")
            total_alumnos = cur.fetchone()[0]
        conn.commit()
    return int(total_alumnos)


def registrar_intento(
    alumno_id: str,
    tema: str,
    respuesta_correcta: bool,
) -> dict[str, Any]:
    """
    Registra un nuevo intento en intentos_lectura calculando el numero_intento
    de forma incremental para (alumno_id, tema).
    """
    fecha_hora = datetime.now().replace(microsecond=0)

    with conectar() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(MAX(numero_intento), 0)
                FROM intentos_lectura
                WHERE alumno_id = %s AND tema = %s;
                """,
                (alumno_id, tema),
            )
            ultimo_intento = cur.fetchone()[0]
            numero_intento = int(ultimo_intento) + 1

            cur.execute(
                """
                INSERT INTO intentos_lectura (
                    alumno_id, tema, numero_intento, respuesta_correcta, fecha_hora
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (alumno_id, tema, numero_intento, bool(respuesta_correcta), fecha_hora),
            )
            intento_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO estado_recursos (alumno_id, tema, marcado_leido)
                VALUES (%s, %s, FALSE)
                ON CONFLICT (alumno_id, tema) DO NOTHING;
                """,
                (alumno_id, tema),
            )
        conn.commit()

    return {
        "id": intento_id,
        "alumno_id": alumno_id,
        "tema": tema,
        "numero_intento": numero_intento,
        "respuesta_correcta": bool(respuesta_correcta),
        "fecha_hora": fecha_hora.isoformat(timespec="seconds"),
    }


def puede_marcar_leido(
    alumno_id: str,
    tema: str,
) -> bool:
    """
    Devuelve True si el alumno cuenta con al menos una respuesta correcta
    registrada para ese tema en intentos_lectura.
    """
    with conectar() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT 1
                FROM intentos_lectura
                WHERE alumno_id = %s AND tema = %s AND respuesta_correcta = TRUE
                LIMIT 1;
                """,
                (alumno_id, tema),
            )
            fila = cur.fetchone()
    return fila is not None


def marcar_recurso_leido(
    alumno_id: str,
    tema: str,
) -> bool:
    """
    Marca el recurso como leído en estado_recursos solo si el alumno
    superó previamente el micro-cuestionario del tema.
    """
    if not puede_marcar_leido(alumno_id, tema):
        return False

    with conectar() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO estado_recursos (alumno_id, tema, marcado_leido)
                VALUES (%s, %s, TRUE)
                ON CONFLICT (alumno_id, tema)
                DO UPDATE SET marcado_leido = TRUE;
                """,
                (alumno_id, tema),
            )
        conn.commit()
    return True


if __name__ == "__main__":
    total = inicializar_base_datos()
    print(f"Base de datos PostgreSQL inicializada (schema: {PG_SCHEMA})")
    print(f"Alumnos importados en tabla 'alumnos': {total}")

    intento_1 = registrar_intento("A001", "IT", False)
    print("Intento 1 registrado:", intento_1)
    print("¿Puede marcar como leído tras intento 1?:", puede_marcar_leido("A001", "IT"))

    intento_2 = registrar_intento("A001", "IT", True)
    print("Intento 2 registrado:", intento_2)
    print("¿Puede marcar como leído tras intento 2?:", puede_marcar_leido("A001", "IT"))
    print("¿Marcado como leído?:", marcar_recurso_leido("A001", "IT"))
