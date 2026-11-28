"""Pruebas del backend STACKFORGE (no requieren PostgreSQL ni clave de Gemini)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import agente_docente  # noqa: E402
import asistente_rag  # noqa: E402
import gemini_client  # noqa: E402
from analisis_academico import clasificar_estado_alumno  # noqa: E402


def _ind(valor, ausencia="Under-7"):
    return {"raisedhands": valor, "VisITedResources": valor, "AnnouncementsView": valor,
            "Discussion": valor, "StudentAbsenceDays": ausencia}


@pytest.fixture(autouse=True)
def sin_gemini(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(gemini_client, "_cliente", None)
    # Ignorar la clave real del .env: las pruebas nunca llaman a Gemini
    monkeypatch.setattr(gemini_client, "_api_key", lambda: None)


@pytest.mark.parametrize("valor,ausencia,esperado", [
    (24, "Under-7", "Crítico"), (39, "Above-7", "Crítico"), (44, "Under-7", "Preventivo"),
    (60, "Above-7", "Preventivo"), (50, "Under-7", "Estable"), (70, "Under-7", "Óptimo"),
])
def test_clasificacion_limites(valor, ausencia, esperado):
    assert clasificar_estado_alumno(_ind(valor, ausencia)) == esperado


def test_plan_optimo_no_recibe_nivelacion():
    pasos = " ".join(asistente_rag._pasos_por_indicadores(_ind(80)))
    assert "Nivelación" not in pasos and "Consolidación" in pasos


def test_plan_critico_incluye_asistencia_y_prioridad():
    pasos = " ".join(asistente_rag._pasos_por_indicadores(_ind(5, "Above-7")))
    assert "asistencia" in pasos and "Prioridad alta" in pasos


def test_rag_umbral_descarta_consultas_fuera_de_dominio():
    assert asistente_rag.buscar_contexto_curso("receta de ceviche peruano") == []
    assert asistente_rag.buscar_contexto_curso("autoevaluación y retroalimentación inmediata")


def test_rag_sin_gemini_usa_respaldo_e_informa():
    r = asistente_rag.consultar_asistente_rag("¿Qué plan para A003?")
    assert r["motor"].startswith("Sintetizador") and "GEMINI_API_KEY" in r["aviso"]


def test_rag_con_gemini_envia_contexto(monkeypatch):
    capturado = {}

    def falso(prompt, system_instruction=None, **_):
        capturado["prompt"] = prompt
        return "## Diagnóstico\nok [F1]"

    monkeypatch.setattr(asistente_rag, "generar_texto", falso)
    r = asistente_rag.consultar_asistente_rag("autoevaluación para el alumno A003")
    assert r["motor"].startswith("Gemini")
    assert "FICHA ANALÍTICA DEL ALUMNO A003" in capturado["prompt"] and "[F1]" in capturado["prompt"]


def test_herramienta_no_autorizada_y_parametros_invalidos():
    assert "no autorizada" in agente_docente.ejecutar_herramienta("borrar_bd", {})["error"]
    assert "inválido" in agente_docente.ejecutar_herramienta("obtener_ficha_alumno", {"alumno_id": "X; DROP"})["error"]
    assert "error" in agente_docente.ejecutar_herramienta("simular_estado", {**_ind(500)})


def test_bucle_agente_ejecuta_herramienta_real(monkeypatch):
    respuestas = iter([
        SimpleNamespace(function_calls=[SimpleNamespace(name="obtener_ficha_alumno", args={"alumno_id": "A003"})],
                        text=None, candidates=[SimpleNamespace(content="turno-modelo")]),
        SimpleNamespace(function_calls=None, text="A003 está en riesgo crítico.", candidates=[]),
    ])
    monkeypatch.setattr(agente_docente, "generar_contenido", lambda *a, **k: next(respuestas))
    r = agente_docente.consultar_agente("¿Cómo está A003?")
    assert r["respuesta"] == "A003 está en riesgo crítico."
    assert r["herramientas_usadas"] == [{"herramienta": "obtener_ficha_alumno", "argumentos": {"alumno_id": "A003"}, "ok": True}]


def test_agente_recibe_historial_de_la_conversacion(monkeypatch):
    capturado = {}

    def falso(contenidos, **_):
        capturado["contenidos"] = contenidos
        return SimpleNamespace(function_calls=None, text="Sí, A003 sigue en riesgo.", candidates=[])

    monkeypatch.setattr(agente_docente, "generar_contenido", falso)
    historial = [{"rol": "usuario", "texto": "¿Cómo está A003?"}, {"rol": "agente", "texto": "A003 está crítico."}]
    agente_docente.consultar_agente("¿y qué hago con él?", historial=historial)
    roles = [c.role for c in capturado["contenidos"]]
    assert roles == ["user", "model", "user"]
    assert capturado["contenidos"][-1].parts[0].text == "¿y qué hago con él?"


def test_herramienta_investigar_en_internet(monkeypatch):
    monkeypatch.setattr(agente_docente, "buscar_con_google",
                        lambda q: {"resumen": f"resumen de {q}", "fuentes": [{"titulo": "x", "url": "https://x.org"}]})
    r = agente_docente.ejecutar_herramienta("investigar_en_internet", {"consulta": "aprendizaje activo"})
    assert r["fuentes"][0]["url"] == "https://x.org"
    assert "error" in agente_docente.ejecutar_herramienta("investigar_en_internet", {"consulta": ""})


def test_endpoints():
    from fastapi.testclient import TestClient
    import servidor_api

    with TestClient(servidor_api.app) as c:
        assert c.get("/salud").json()["gemini_configurado"] is False
        assert c.post("/agente/consultar", json={"pregunta": "hola agente"}).status_code == 503
        assert c.post("/simulador/generar_plan", json={**_ind(80), "StudentAbsenceDays": "x"}).status_code == 422
        r = c.post("/simulador/generar_plan", json=_ind(80)).json()
        assert r["estado"] == "Óptimo" and "Nivelación" not in r["plan_intervencion"]
        assert c.post("/lectura/marcar_leido", json={"alumno_id": "bad", "tema": "IT"}).status_code == 422
