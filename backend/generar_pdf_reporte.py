from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from analisis_academico import calcular_temas_a_repasar
from sistema_alertas import evaluar_alertas_escolares

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ_PROYECTO / "data" / "xAPI-Edu-Data_enriched.csv"
RUTA_PDF = RAIZ_PROYECTO / "reports" / "Reporte_Alertas_Docente.pdf"


def generar_reporte_pdf(
    ruta_csv: str | Path = RUTA_CSV,
    ruta_pdf: str | Path = RUTA_PDF,
) -> Path:
    """
    Genera el PDF institucional Reporte_Alertas_Docente.pdf con estadísticas
    generales y la tabla ordenada de alumnos en estado de alerta crítica.
    """
    df = pd.read_csv(ruta_csv)
    total_alumnos = len(df)

    alertas = evaluar_alertas_escolares(ruta_csv=ruta_csv)
    # Ordenar de mayor a menor severidad (cantidad de motivos) y luego por ID
    alertas_ordenadas = sorted(
        alertas,
        key=lambda a: (-len(a["motivos"]), a["alumno_id"]),
    )
    # Alerta crítica: alumnos con 2 o más factores de riesgo simultáneos
    alertas_criticas = [a for a in alertas_ordenadas if len(a["motivos"]) >= 2]

    temas_df = calcular_temas_a_repasar(ruta_csv=ruta_csv)
    top_criticas = temas_df.head(3)
    resumen_temas = ", ".join(
        f"{fila['Topic']} ({fila['nota_promedio']:.2f})"
        for _, fila in top_criticas.iterrows()
    )

    doc = SimpleDocTemplate(
        str(ruta_pdf),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Reporte de Alertas Tempranas y Rendimiento Académico",
    )

    estilos = getSampleStyleSheet()
    estilo_institucional = ParagraphStyle(
        "Institucional",
        parent=estilos["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#1e3a8a"),
        fontName="Helvetica-Bold",
        spaceAfter=4,
    )
    estilo_titulo = ParagraphStyle(
        "TituloReporte",
        parent=estilos["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    estilo_subtitulo = ParagraphStyle(
        "Subtitulo",
        parent=estilos["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    estilo_seccion = ParagraphStyle(
        "Seccion",
        parent=estilos["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=12,
        spaceAfter=8,
    )
    estilo_celda = ParagraphStyle(
        "Celda",
        parent=estilos["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )
    estilo_celda_header = ParagraphStyle(
        "CeldaHeader",
        parent=estilos["Normal"],
        fontSize=9,
        leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    elementos: list = []

    # 1. Encabezado institucional
    fecha_actual = datetime.now().strftime("%d/%m/%Y %H:%M")
    elementos.append(
        Paragraph("PLATAFORMA EDUCATIVA · DIRECCIÓN ACADÉMICA", estilo_institucional)
    )
    elementos.append(
        Paragraph(
            "Reporte de Alertas Tempranas y Rendimiento Académico",
            estilo_titulo,
        )
    )
    elementos.append(
        Paragraph(
            f"Fecha de emisión: {fecha_actual} | Fuente: xAPI-Edu-Data_enriched.csv",
            estilo_subtitulo,
        )
    )
    elementos.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=colors.HexColor("#1e3a8a"),
            spaceAfter=12,
        )
    )

    # 2. Sección de estadísticas generales
    elementos.append(Paragraph("1. Estadísticas Generales", estilo_seccion))

    datos_resumen = [
        [
            Paragraph("Indicador", estilo_celda_header),
            Paragraph("Valor", estilo_celda_header),
        ],
        [
            Paragraph("Total de alumnos evaluados", estilo_celda),
            Paragraph(str(total_alumnos), estilo_celda),
        ],
        [
            Paragraph("Total de alumnos en riesgo (al menos 1 alerta)", estilo_celda),
            Paragraph(
                f"{len(alertas)} ({len(alertas) / total_alumnos * 100:.1f}%)",
                estilo_celda,
            ),
        ],
        [
            Paragraph("Alumnos en estado de alerta crítica (2 o más motivos)", estilo_celda),
            Paragraph(str(len(alertas_criticas)), estilo_celda),
        ],
        [
            Paragraph("Asignaturas con menor rendimiento promedio (L=1, M=2, H=3)", estilo_celda),
            Paragraph(resumen_temas, estilo_celda),
        ],
    ]

    tabla_resumen = Table(datos_resumen, colWidths=[3.8 * inch, 3.3 * inch])
    tabla_resumen.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elementos.append(tabla_resumen)
    elementos.append(Spacer(1, 14))

    # 3. Tabla ordenada de alumnos en estado de alerta crítica
    elementos.append(
        Paragraph(
            f"2. Alumnos en Estado de Alerta Crítica ({len(alertas_criticas)} registros)",
            estilo_seccion,
        )
    )

    datos_alertas = [
        [
            Paragraph("ID", estilo_celda_header),
            Paragraph("Materia / Grado", estilo_celda_header),
            Paragraph("Motivo detallado de la alerta", estilo_celda_header),
        ]
    ]

    for alerta in alertas_criticas:
        motivos_texto = "; ".join(alerta["motivos"])
        datos_alertas.append(
            [
                Paragraph(alerta["alumno_id"], estilo_celda),
                Paragraph(f"{alerta['materia']} ({alerta['grado']})", estilo_celda),
                Paragraph(motivos_texto, estilo_celda),
            ]
        )

    tabla_alertas = Table(
        datos_alertas,
        colWidths=[0.85 * inch, 1.55 * inch, 4.7 * inch],
        repeatRows=1,
    )
    tabla_alertas.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#991b1b")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fef2f2")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elementos.append(tabla_alertas)

    Path(ruta_pdf).parent.mkdir(parents=True, exist_ok=True)
    doc.build(elementos)
    return Path(ruta_pdf)


if __name__ == "__main__":
    salida = generar_reporte_pdf()
    print(f"PDF generado correctamente en: {salida}")
