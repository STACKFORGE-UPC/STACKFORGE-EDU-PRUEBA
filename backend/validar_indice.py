from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ORDEN_CLASES = ["L", "M", "H"]
ETIQUETAS_CLASE = {
    "L": "Bajo (L)",
    "M": "Medio (M)",
    "H": "Alto (H)",
}
PALETA_CONTRASTE = {
    "L": "#d93025",
    "M": "#f9ab00",
    "H": "#188038",
}

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ_PROYECTO / "data" / "xAPI-Edu-Data_enriched.csv"
RUTA_GRAFICO = RAIZ_PROYECTO / "reports" / "grafico_validacion.png"


def calcular_resumen_estadistico(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula media, mediana, mínimo y máximo de indice_participacion por Class."""
    resumen = (
        df.groupby("Class")["indice_participacion"]
        .agg(
            media="mean",
            mediana="median",
            minimo="min",
            maximo="max",
            cantidad="count",
        )
        .reindex(ORDEN_CLASES)
        .round(2)
    )
    return resumen


def generar_boxplot_validacion(df: pd.DataFrame, ruta_salida: Path = RUTA_GRAFICO) -> None:
    """Genera y guarda el boxplot comparativo a 300 DPI con etiquetas en español."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 5.5))

    sns.boxplot(
        data=df,
        x="Class",
        y="indice_participacion",
        order=ORDEN_CLASES,
        hue="Class",
        hue_order=ORDEN_CLASES,
        palette=PALETA_CONTRASTE,
        legend=False,
        width=0.55,
        linewidth=1.5,
        ax=ax,
    )

    ax.set_xticks(range(len(ORDEN_CLASES)))
    ax.set_xticklabels([ETIQUETAS_CLASE[c] for c in ORDEN_CLASES])
    ax.set_title(
        "Validación del Índice de Participación frente al Rendimiento Real",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Nivel de Rendimiento Académico (Class)", fontsize=11, labelpad=8)
    ax.set_ylabel("Índice de Participación Promedio", fontsize=11, labelpad=8)

    fig.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def confirmar_separacion_estadistica(df: pd.DataFrame, resumen: pd.DataFrame) -> None:
    """Evalúa y muestra por consola si el índice separa adecuadamente los grupos."""
    grupos = [
        df.loc[df["Class"] == c, "indice_participacion"].to_numpy()
        for c in ORDEN_CLASES
    ]
    medias = resumen["media"]
    medianas = resumen["mediana"]
    orden_monotono = (
        medias["L"] < medias["M"] < medias["H"]
        and medianas["L"] < medianas["M"] < medianas["H"]
    )

    # Cálculo de ANOVA de un factor (F y Eta-cuadrado)
    k = len(grupos)
    n_total = sum(len(g) for g in grupos)
    media_global = float(df["indice_participacion"].mean())
    ss_entre = sum(len(g) * (float(np.mean(g)) - media_global) ** 2 for g in grupos)
    ss_dentro = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in grupos)
    f_stat = (ss_entre / (k - 1)) / (ss_dentro / (n_total - k))
    eta_cuadrado = ss_entre / (ss_entre + ss_dentro)

    p_valor_texto = ""
    try:
        from scipy.stats import f_oneway

        _, p_valor = f_oneway(*grupos)
        p_valor_texto = f" | p-valor = {p_valor:.3e}"
        es_significativo = p_valor < 0.05
    except ImportError:
        es_significativo = f_stat > 3.0

    print("\n=== CONFIRMACIÓN ESTADÍSTICA DE SEPARACIÓN ===")
    print(f"Orden monotónico (L < M < H) en media y mediana: {'Sí' if orden_monotono else 'No'}")
    print(f"Estadístico F (ANOVA): {f_stat:.2f}{p_valor_texto} | Eta² = {eta_cuadrado:.3f}")

    if orden_monotono and es_significativo:
        print(
            "CONCLUSIÓN: Confirmado. El 'indice_participacion' separa de forma "
            "estadísticamente significativa y consistente a los alumnos según su "
            "rendimiento real (L < M < H)."
        )
    else:
        print(
            "CONCLUSIÓN: El índice no muestra una separación suficientemente "
            "clara o monotónica entre los tres grupos."
        )


def main() -> None:
    df = pd.read_csv(RUTA_CSV)

    resumen = calcular_resumen_estadistico(df)
    print("=== TABLA RESUMEN DE ÍNDICE DE PARTICIPACIÓN POR CLASE ===")
    print(resumen.to_string())

    generar_boxplot_validacion(df, RUTA_GRAFICO)
    print(f"\nGráfico guardado en: {RUTA_GRAFICO}")

    confirmar_separacion_estadistica(df, resumen)


if __name__ == "__main__":
    main()
