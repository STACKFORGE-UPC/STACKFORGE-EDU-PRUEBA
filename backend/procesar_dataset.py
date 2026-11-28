from pathlib import Path

import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_DATA = RAIZ_PROYECTO / "data"


def procesar_dataset(
    ruta_entrada: str | Path = CARPETA_DATA / "xAPI-Edu-Data.csv",
    ruta_salida: str | Path = CARPETA_DATA / "xAPI-Edu-Data_enriched.csv",
) -> pd.DataFrame:
    """Procesa el dataset educativo y guarda la versión enriquecida sin índice."""
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ruta_entrada)

    # Añadir 'alumno_id' al principio ('A001' hasta 'A480')
    ids = [f"A{i:03d}" for i in range(1, len(df) + 1)]
    df.insert(0, "alumno_id", ids)

    # Calcular el promedio horizontal de participación
    columnas_participacion = [
        "raisedhands",
        "VisITedResources",
        "AnnouncementsView",
        "Discussion",
    ]
    df["indice_participacion"] = df[columnas_participacion].mean(axis=1)

    # Indicar si supera las 7 faltas
    df["faltas_mas_7"] = (
        df["StudentAbsenceDays"].eq("Above-7").map({True: "Sí", False: "No"})
    )

    df.to_csv(ruta_salida, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    procesar_dataset()
