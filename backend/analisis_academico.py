from pathlib import Path
from typing import Any

import pandas as pd

MAPEO_CLASE = {"L": 1, "M": 2, "H": 3}
RUTA_DEFECTO = (
    Path(__file__).resolve().parent.parent / "data" / "xAPI-Edu-Data_enriched.csv"
)


def calcular_temas_a_repasar(ruta_csv: str | Path = RUTA_DEFECTO) -> pd.DataFrame:
    """
    Agrupa por Topic mapeando Class (L=1, M=2, H=3) y calcula la nota promedio
    y el indice_participacion promedio, ordenado de menor a mayor.
    """
    df = pd.read_csv(ruta_csv)
    df["nota_numerica"] = df["Class"].map(MAPEO_CLASE)

    resumen = (
        df.groupby("Topic", as_index=False)
        .agg(
            nota_promedio=("nota_numerica", "mean"),
            indice_participacion_promedio=("indice_participacion", "mean"),
            total_alumnos=("alumno_id", "count"),
        )
        .sort_values(
            by=["nota_promedio", "indice_participacion_promedio"],
            ascending=True,
        )
        .reset_index(drop=True)
    )

    resumen["nota_promedio"] = resumen["nota_promedio"].round(2)
    resumen["indice_participacion_promedio"] = resumen[
        "indice_participacion_promedio"
    ].round(2)
    return resumen


def obtener_avance_alumno(
    alumno_id: str,
    ruta_csv: str | Path = RUTA_DEFECTO,
    registro_intentos: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Genera un historial estructurado de preguntas/temas, número de intentos
    realizados y estado final ('Superado' / 'Pendiente') para un alumno.
    """
    df = pd.read_csv(ruta_csv)
    fila = df.loc[df["alumno_id"] == alumno_id]

    if fila.empty:
        raise ValueError(f"No se encontró el alumno con ID '{alumno_id}'.")

    registro = fila.iloc[0]
    tema_actual = str(registro["Topic"])
    nota = MAPEO_CLASE.get(str(registro["Class"]), 1)
    participacion = float(registro["indice_participacion"])

    if registro_intentos and alumno_id in registro_intentos:
        historial = registro_intentos[alumno_id]
    else:
        # Derivación determinista desde el registro del alumno cuando no hay log externo
        estado_tema = "Superado" if (nota >= 2 and participacion >= 25) else "Pendiente"
        intentos_tema = 1 if nota == 3 else (2 if nota == 2 else 3)

        historial = [
            {
                "tema": tema_actual,
                "pregunta": f"Evaluación diagnóstica de {tema_actual}",
                "intentos": intentos_tema,
                "estado": estado_tema,
            },
            {
                "tema": tema_actual,
                "pregunta": f"Micro-cuestionario de lectura ({tema_actual})",
                "intentos": 1 if participacion >= 25 else 2,
                "estado": "Superado" if participacion >= 25 else "Pendiente",
            },
        ]

    superados = sum(1 for item in historial if item["estado"] == "Superado")

    return {
        "alumno_id": alumno_id,
        "grado": str(registro["GradeID"]),
        "tema_principal": tema_actual,
        "resumen": {
            "total_actividades": len(historial),
            "superadas": superados,
            "pendientes": len(historial) - superados,
        },
        "historial": historial,
    }


def calcular_indice_participacion(datos_formulario: dict[str, Any]) -> float:
    """Calcula el índice de participación promedio (0-100) a partir de los 4 indicadores."""
    campos = ("raisedhands", "VisITedResources", "AnnouncementsView", "Discussion")
    valores = [float(datos_formulario.get(campo, 0) or 0) for campo in campos]
    return round(sum(valores) / len(campos), 2)


def clasificar_estado_alumno(datos_formulario: dict[str, Any]) -> str:
    """
    Clasifica al alumno en 'Óptimo', 'Estable', 'Preventivo' o 'Crítico'
    según su indice_participacion y StudentAbsenceDays.
    """
    indice = float(
        datos_formulario.get(
            "indice_participacion", calcular_indice_participacion(datos_formulario)
        )
    )
    ausencias_raw = str(datos_formulario.get("StudentAbsenceDays", "Under-7")).strip().lower()
    ausencias_altas = ausencias_raw in {"above-7", "above_7", "sí", "si", "true", "1"}

    if indice < 25 or (indice < 40 and ausencias_altas):
        return "Crítico"
    if indice < 45 or ausencias_altas:
        return "Preventivo"
    if indice >= 70:
        return "Óptimo"
    return "Estable"


if __name__ == "__main__":
    print("=== MÓDULO 1: TEMAS A REPASAR (ORDENADOS DE MENOR A MAYOR) ===")
    tabla_temas = calcular_temas_a_repasar()
    print(tabla_temas.to_string(index=False))

    print("\n=== MÓDULO 2: AVANCE POR ALUMNO (EJEMPLO: A001) ===")
    avance = obtener_avance_alumno("A001")
    print(avance)
