# STACKFORGE — Alertas tempranas educativas con un Agente Gemini

**Eje temático:** Educación · **Hackathon:** Build with Gemini UPC 2026

STACKFORGE detecta estudiantes en riesgo académico (baja participación, recursos sin revisar, inasistencias) y ayuda al docente a intervenir a tiempo con un **agente pedagógico construido sobre Google Gemini API**.

## ¿Cómo usa Gemini?

| Bloque | Implementación | Archivo |
|---|---|---|
| **Gemini API** | SDK oficial `google-genai`, modelo `gemini-3.8-flash` (configurable), timeout, reintentos con backoff ante 429/5xx | `backend/gemini_client.py` |
| **Agente + Function Calling** | Gemini decide qué herramienta usar; el backend valida (lista blanca + parámetros), ejecuta la función real y devuelve el resultado a Gemini hasta la respuesta final | `backend/agente_docente.py` |
| **RAG** | Ingesta de lecturas del LMS → chunking con solapamiento → TF-IDF + coseno (umbral 0.05) → contexto numerado [F1..] en el prompt → Gemini genera el plan citando fuentes | `backend/asistente_rag.py` |

Herramientas del agente (todas de solo lectura):

| Herramienta | Qué hace |
|---|---|
| `obtener_ficha_alumno` | Ficha analítica real (CSV + historial en PostgreSQL) |
| `listar_alumnos_en_riesgo` | Alumnos con alertas, filtrable por asignatura |
| `ranking_asignaturas` | Asignaturas críticas por nota y participación |
| `buscar_contenido_curso` | Búsqueda RAG en la base de conocimiento del curso |
| `simular_estado` | Clasifica un alumno hipotético (Crítico / Preventivo / Estable / Óptimo) |

Si Gemini no está configurado o falla, el simulador usa un plan determinista basado en los indicadores y lo indica en la interfaz (`motor` y `aviso`). El agente requiere Gemini y responde 503 con un mensaje claro si falta la clave.

## Arquitectura

```
frontend/index.html ──fetch──► FastAPI (backend/servidor_api.py)
                                 ├─ /agente/consultar ─► agente_docente ─► Gemini (Function Calling)
                                 │                           └─ herramientas ─► CSV · PostgreSQL · RAG
                                 ├─ /simulador/generar_plan ─► asistente_rag ─► TF-IDF + Gemini
                                 ├─ /alumnos/riesgo · /reporte/temas ─► CSV (pandas)
                                 └─ /lectura/* ─► PostgreSQL
```

## Inicio rápido

```powershell
pip install -r requirements.txt
copy .env.example .env      # agrega GEMINI_API_KEY (https://aistudio.google.com/apikey) y los datos de PostgreSQL
python run.py               # backend :8000, frontend :3000 y abre el navegador
```

PostgreSQL se usa para registrar los intentos de micro-cuestionario y las lecturas marcadas. Sin él, el dashboard, el simulador y el agente siguen funcionando (el historial aparece como "no disponible").

## Endpoints (puerto 8000, documentación en `/docs`)

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/agente/consultar` | Agente Gemini con Function Calling. Body: `{"pregunta": "..."}` |
| `POST` | `/simulador/generar_plan` | Clasifica indicadores y genera el plan con RAG + Gemini |
| `GET` | `/salud` | Estado de la API y de Gemini |
| `GET` | `/alumnos/riesgo` | Alumnos con índice de participación < 25 % |
| `GET` | `/reporte/temas` | Ranking de asignaturas críticas |
| `POST` | `/lectura/registrar_intento` | Registra un intento del micro-cuestionario |
| `POST` | `/lectura/marcar_leido` | Marca la lectura como leída (requiere respuesta correcta previa) |

## Demo sugerida

1. Pestaña **Alumnos en Riesgo**: 114 de 480 alumnos con menos de 25 % de participación.
2. Pestaña **Agente IA (Gemini)**: «¿Por qué el alumno A003 está en riesgo y qué hago esta semana?». La interfaz muestra las herramientas que invocó el agente.
3. Pestaña **Simulador**: comparar «Caso Crítico» y «Caso Óptimo»; el plan cambia según el estado.

## Pruebas

```powershell
python -m pytest tests -q
```

No requieren clave de Gemini ni PostgreSQL (Gemini se simula).

## Tecnologías

Python 3.12+, FastAPI, Uvicorn, google-genai, pandas, NumPy, SciPy, PostgreSQL (psycopg2), ReportLab, Matplotlib/Seaborn, HTML + JS + Tailwind CSS v4.
