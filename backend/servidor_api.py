import csv
import logging
from pathlib import Path
from typing import Any, Literal

import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analisis_academico import (
    calcular_indice_participacion,
    calcular_temas_a_repasar,
    clasificar_estado_alumno,
)
from agente_docente import consultar_agente
from asistente_rag import consultar_asistente_rag
from gemini_client import MODELO_DEFECTO, GeminiError, GeminiNoConfigurado, gemini_disponible
from inicializar_db import (
    inicializar_base_datos,
    marcar_recurso_leido,
    puede_marcar_leido,
    registrar_intento,
)

log = logging.getLogger("stackforge.api")

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_DATA = RAIZ_PROYECTO / "data"
RUTA_CSV = CARPETA_DATA / "xAPI-Edu-Data_enriched.csv"

# Respuestas correctas esperadas por tema (alineado con recurso_lectura.html)
RESPUESTAS_CORRECTAS: dict[str, str] = {
    "IT": "b",
    "default": "b",
}

app = FastAPI(
    title="API Plataforma Educativa STACKFORGE",
    description="Analítica docente, agente pedagógico con Gemini (Function Calling) y RAG.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

for carpeta, ruta_mount in [
    ("frontend", RAIZ_PROYECTO / "frontend"),
    ("reports", RAIZ_PROYECTO / "reports"),
    ("data", CARPETA_DATA),
]:
    if ruta_mount.exists():
        app.mount(f"/{carpeta}", StaticFiles(directory=str(ruta_mount)), name=carpeta)


class IntentoLecturaRequest(BaseModel):
    alumno_id: str = Field(..., min_length=1, examples=["A001"])
    tema: str = Field(..., min_length=1, examples=["IT"])
    respuesta: str = Field(..., min_length=1, examples=["b"])


class SimuladorIntervencionRequest(BaseModel):
    raisedhands: int = Field(..., ge=0, le=100, examples=[10])
    VisITedResources: int = Field(..., ge=0, le=100, examples=[5])
    AnnouncementsView: int = Field(..., ge=0, le=100, examples=[8])
    Discussion: int = Field(..., ge=0, le=100, examples=[12])
    StudentAbsenceDays: Literal["Under-7", "Above-7"] = Field(..., examples=["Above-7"])


class MarcarLeidoRequest(BaseModel):
    alumno_id: str = Field(..., pattern=r"^A\d{3}$", examples=["A042"])
    tema: str = Field(..., min_length=1, max_length=100, examples=["IT"])


class MensajeHistorial(BaseModel):
    rol: Literal["usuario", "agente"]
    texto: str = Field(..., max_length=8000)


class ConsultaAgenteRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=2000,
                          examples=["¿Por qué el alumno A003 está en riesgo y qué plan me sugieres?"])
    historial: list[MensajeHistorial] = Field(default_factory=list, max_length=40)


@app.on_event("startup")
def asegurar_base_datos() -> None:
    """Garantiza que las tablas en PostgreSQL estén inicializadas al arrancar."""
    try:
        inicializar_base_datos(RUTA_CSV)
    except psycopg2.OperationalError as exc:
        log.warning(
            "No se pudo conectar a PostgreSQL al iniciar (%s). "
            "Verifica las variables DB_HOST/DB_USER/DB_PASSWORD en .env.",
            exc,
        )


@app.get("/alumnos/riesgo")
def obtener_alumnos_en_riesgo() -> dict[str, Any]:
    """Devuelve la lista de alumnos con indice_participacion < 25%."""
    alumnos_riesgo: list[dict[str, Any]] = []

    with open(RUTA_CSV, mode="r", encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        for fila in lector:
            indice = float(fila["indice_participacion"])
            if indice < 25:
                alumnos_riesgo.append(
                    {
                        "alumno_id": fila["alumno_id"],
                        "StageID": fila["StageID"],
                        "GradeID": fila["GradeID"],
                        "Topic": fila["Topic"],
                        "VisITedResources": int(fila["VisITedResources"]),
                        "indice_participacion": indice,
                        "faltas_mas_7": fila["faltas_mas_7"],
                        "Class": fila["Class"],
                    }
                )

    return {
        "total": len(alumnos_riesgo),
        "alumnos": alumnos_riesgo,
    }


@app.get("/reporte/temas")
def obtener_reporte_temas() -> dict[str, Any]:
    """Devuelve el ranking de asignaturas críticas ordenado de menor a mayor."""
    tabla = calcular_temas_a_repasar(RUTA_CSV)
    return {
        "total_temas": len(tabla),
        "temas": tabla.to_dict(orient="records"),
    }


@app.post("/lectura/registrar_intento")
def registrar_intento_lectura(payload: IntentoLecturaRequest) -> dict[str, Any]:
    """
    Valida la respuesta enviada desde el frontend, registra el intento en PostgreSQL
    e indica si se habilita el botón 'Marcar como leído'.
    """
    respuesta_esperada = RESPUESTAS_CORRECTAS.get(
        payload.tema, RESPUESTAS_CORRECTAS["default"]
    )
    es_correcta = payload.respuesta.strip().lower() == respuesta_esperada.lower()

    try:
        intento = registrar_intento(
            alumno_id=payload.alumno_id.strip(),
            tema=payload.tema.strip(),
            respuesta_correcta=es_correcta,
        )
    except psycopg2.IntegrityError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"El alumno '{payload.alumno_id}' no existe en la base de datos.",
        ) from exc
    except psycopg2.OperationalError as exc:
        raise HTTPException(
            status_code=503,
            detail="Base de datos PostgreSQL no disponible. Revisa la configuración en .env.",
        ) from exc

    habilitar = puede_marcar_leido(
        alumno_id=payload.alumno_id.strip(),
        tema=payload.tema.strip(),
    )

    mensaje = (
        "Respuesta correcta. Botón 'Marcar como leído' habilitado."
        if habilitar
        else "Respuesta incorrecta. Revisa la lectura e inténtalo de nuevo."
    )

    return {
        "alumno_id": payload.alumno_id.strip(),
        "tema": payload.tema.strip(),
        "respuesta_correcta": es_correcta,
        "numero_intento": intento["numero_intento"],
        "habilitar_marcar_leido": habilitar,
        "mensaje": mensaje,
        "intento": intento,
    }


@app.post("/simulador/generar_plan")
def generar_plan_simulador(payload: SimuladorIntervencionRequest) -> dict[str, Any]:
    """
    Clasifica el estado de un alumno simulado y genera un plan de intervención
    pedagógica personalizado mediante el motor RAG.
    """
    datos = payload.model_dump()
    indice = calcular_indice_participacion(datos)
    estado = clasificar_estado_alumno(datos)

    ficha_analitica = "\n".join(
        [
            "FICHA ANALÍTICA DE SIMULACIÓN DE INTERVENCIÓN TEMPRANA",
            f"- Estado clasificado: {estado}",
            f"- Índice de participación calculado: {indice:.2f}%",
            f"- Manos levantadas (raisedhands): {datos['raisedhands']}",
            f"- Recursos visitados (VisITedResources): {datos['VisITedResources']}",
            f"- Anuncios vistos (AnnouncementsView): {datos['AnnouncementsView']}",
            f"- Participación en foros (Discussion): {datos['Discussion']}",
            f"- Días de ausencia (StudentAbsenceDays): {datos['StudentAbsenceDays']}",
        ]
    )

    instruccion = (
        f"Genera un plan de intervención pedagógica detallado para un alumno en estado [{estado}] "
        f"con los siguientes indicadores: índice de participación={indice:.2f}%, "
        f"raisedhands={datos['raisedhands']}, VisITedResources={datos['VisITedResources']}, "
        f"AnnouncementsView={datos['AnnouncementsView']}, Discussion={datos['Discussion']}, "
        f"StudentAbsenceDays={datos['StudentAbsenceDays']}. "
        "Recupera estrategias de aprendizaje activo, autoevaluación y retroalimentación."
    )

    resultado_rag = consultar_asistente_rag(
        pregunta=instruccion,
        ficha_externa=ficha_analitica,
        indicadores=datos,
    )

    return {
        "estado": estado,
        "indice_participacion": indice,
        "indicadores": datos,
        "ficha_analitica": ficha_analitica,
        "motor": resultado_rag["motor"],
        "aviso": resultado_rag["aviso"],
        "plan_intervencion": resultado_rag["respuesta"],
        "chunks_recuperados": resultado_rag["chunks_recuperados"],
    }


@app.post("/lectura/marcar_leido")
def marcar_lectura_leida(payload: MarcarLeidoRequest) -> dict[str, Any]:
    """Persiste 'Marcar como leído' solo si el alumno superó antes el micro-cuestionario."""
    try:
        ok = marcar_recurso_leido(payload.alumno_id, payload.tema.strip())
    except psycopg2.OperationalError as exc:
        raise HTTPException(status_code=503, detail="Base de datos PostgreSQL no disponible.") from exc
    if not ok:
        raise HTTPException(status_code=409, detail="Primero debes responder correctamente el micro-cuestionario.")
    return {"alumno_id": payload.alumno_id, "tema": payload.tema.strip(), "marcado_leido": True}


@app.get("/salud")
def salud() -> dict[str, Any]:
    """Estado de los servicios: Gemini configurado y modelo en uso."""
    return {"api": "ok", "gemini_configurado": gemini_disponible(), "modelo": MODELO_DEFECTO}


@app.post("/agente/consultar")
def consultar_agente_docente(payload: ConsultaAgenteRequest) -> dict[str, Any]:
    """
    Agente pedagógico: Gemini interpreta la pregunta, decide qué herramientas usar
    (Function Calling), el backend las ejecuta y Gemini redacta la respuesta final.
    """
    try:
        return consultar_agente(
            payload.pregunta.strip(), historial=[m.model_dump() for m in payload.historial]
        )
    except GeminiNoConfigurado as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GeminiError as exc:
        raise HTTPException(status_code=429 if exc.codigo == 429 else 502, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("servidor_api:app", host="127.0.0.1", port=8000, reload=True)
