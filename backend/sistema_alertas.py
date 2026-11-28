import csv
from pathlib import Path
from typing import Any


RUTA_CSV_DEFECTO = (
    Path(__file__).resolve().parent.parent / "data" / "xAPI-Edu-Data_enriched.csv"
)


def evaluar_alertas_escolares(
    ruta_csv: str | Path = RUTA_CSV_DEFECTO,
    fallos_por_alumno: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Evalúa cada registro de alumno en el CSV enriquecido y devuelve
    una lista de alertas activas para los estudiantes que cumplan
    al menos una condición de riesgo.
    """
    fallos_lookup = fallos_por_alumno or {}
    alertas_activas: list[dict[str, Any]] = []

    with open(ruta_csv, mode="r", encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)

        for fila in lector:
            alumno_id = fila["alumno_id"]
            indice_participacion = float(fila["indice_participacion"])
            recursos_visitados = float(fila["VisITedResources"])
            faltas_mas_7 = fila["faltas_mas_7"].strip()
            fallos_consecutivos = fallos_lookup.get(alumno_id, 0)

            motivos: list[str] = []

            if indice_participacion < 25:
                motivos.append("Baja participación en clase")

            if recursos_visitados < 15:
                motivos.append("Lecturas y recursos pendientes")

            if faltas_mas_7 == "Sí":
                motivos.append("Inasistencias críticas acumuladas")

            if fallos_consecutivos >= 2:
                motivos.append("Alerta de aprendizaje: Pregunta fallada dos veces")

            if motivos:
                mensaje = (
                    f"Atención requerida para el alumno {alumno_id} "
                    f"(Grado {fila.get('GradeID', 'N/A')} - {fila.get('Topic', 'N/A')}): "
                    f"se detectaron {len(motivos)} alerta(s): {', '.join(motivos)}."
                )
                alertas_activas.append(
                    {
                        "alumno_id": alumno_id,
                        "grado": fila.get("GradeID", "N/A"),
                        "materia": fila.get("Topic", "N/A"),
                        "motivos": motivos,
                        "mensaje": mensaje,
                    }
                )

    return alertas_activas


def formatear_reporte_docente(alertas: list[dict[str, Any]]) -> str:
    """Formatea la lista de alertas activas en un reporte legible para el docente."""
    if not alertas:
        return "REPORTE DE ALERTAS ESCOLARES\nNo se registran alumnos en riesgo."

    lineas = [
        "==========================================",
        "      REPORTE DE ALERTAS ESCOLARES        ",
        "==========================================",
        f"Total de alumnos con alertas activas: {len(alertas)}\n",
    ]

    for alerta in alertas:
        lineas.append(
            f"• Alumno {alerta['alumno_id']} ({alerta['grado']} | {alerta['materia']})"
        )
        for motivo in alerta["motivos"]:
            lineas.append(f"   - {motivo}")
        lineas.append("")

    return "\n".join(lineas)


if __name__ == "__main__":
    fallos_externos = {
        "A001": 2,
        "A003": 3,
        "A005": 1,
    }

    alertas = evaluar_alertas_escolares(
        ruta_csv=RUTA_CSV_DEFECTO,
        fallos_por_alumno=fallos_externos,
    )
    print(formatear_reporte_docente(alertas))
