"""
gemini_client.py — Cliente centralizado de Google Gemini API
============================================================
Encapsula la conexión con Gemini (SDK oficial `google-genai`):
  * API Key desde variables de entorno / .env (GEMINI_API_KEY o GOOGLE_API_KEY)
  * Modelo configurable (GEMINI_MODEL, por defecto gemini-3.8-flash)
  * Timeout por solicitud y reintentos con backoff exponencial ante 429 / 5xx
  * Errores tipados (GeminiNoConfigurado, GeminiError) para que la API responda
    con mensajes claros en lugar de fallar silenciosamente.
"""

from __future__ import annotations

import logging
import os
import random
import time
from pathlib import Path
from typing import Any

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    if (RAIZ_PROYECTO / ".env").exists():
        load_dotenv(RAIZ_PROYECTO / ".env")
except ImportError:
    pass

log = logging.getLogger("stackforge.gemini")

MODELO_DEFECTO = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "60000"))
MAX_REINTENTOS = int(os.environ.get("GEMINI_MAX_RETRIES", "3"))
CODIGOS_REINTENTABLES = {429, 500, 502, 503, 504}


class GeminiNoConfigurado(RuntimeError):
    """No hay API Key o el SDK google-genai no está instalado."""


class GeminiError(RuntimeError):
    """Error devuelto por Gemini tras agotar los reintentos."""

    def __init__(self, mensaje: str, codigo: int | None = None) -> None:
        super().__init__(mensaje)
        self.codigo = codigo


_cliente: Any = None
_clave_cliente: str | None = None


def _api_key() -> str | None:
    # Relee .env en cada consulta: permite agregar/cambiar la clave sin reiniciar el servidor
    try:
        from dotenv import dotenv_values

        valores = dotenv_values(RAIZ_PROYECTO / ".env") if (RAIZ_PROYECTO / ".env").exists() else {}
        if valores.get("GEMINI_API_KEY"):
            return valores["GEMINI_API_KEY"].strip()
    except ImportError:
        pass
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def usa_vertex(clave: str | None = None) -> bool:
    """True si la clave es de Vertex AI (modo express) o si se fuerza con GOOGLE_GENAI_USE_VERTEXAI."""
    # Por defecto se usa la API de Gemini (AI Studio), que acepta claves "AIza..." y "AQ...".
    return os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {"1", "true", "yes"}


def gemini_disponible() -> bool:
    """True si hay API Key y el SDK está instalado."""
    if not _api_key():
        return False
    try:
        import google.genai  # noqa: F401
    except ImportError:
        return False
    return True


def obtener_cliente() -> Any:
    """Devuelve un cliente genai.Client reutilizable (lazy singleton)."""
    global _cliente, _clave_cliente
    clave = _api_key()
    if _cliente is not None and clave == _clave_cliente:
        return _cliente
    if not clave:
        raise GeminiNoConfigurado(
            "GEMINI_API_KEY no está configurada. Copia .env.example a .env y agrega tu clave "
            "de Google AI Studio (https://aistudio.google.com/apikey)."
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiNoConfigurado(
            "El SDK 'google-genai' no está instalado. Ejecuta: pip install -r requirements.txt"
        ) from exc

    opciones = types.HttpOptions(timeout=TIMEOUT_MS)
    if usa_vertex(clave):
        # Vertex AI (modo express), solo si GOOGLE_GENAI_USE_VERTEXAI=true
        _cliente = genai.Client(vertexai=True, api_key=clave, http_options=opciones)
    else:
        # API de Gemini (Google AI Studio)
        _cliente = genai.Client(api_key=clave, http_options=opciones)
    _clave_cliente = clave
    return _cliente


def generar_contenido(
    contents: Any,
    *,
    system_instruction: str | None = None,
    tools: list[Any] | None = None,
    temperature: float = 0.3,
    max_output_tokens: int = 2048,
    modelo: str | None = None,
) -> Any:
    """
    Llama a models.generate_content con reintentos. Devuelve la respuesta cruda
    del SDK (GenerateContentResponse) para que el llamador pueda leer texto o
    function calls.
    """
    from google.genai import errors, types

    cliente = obtener_cliente()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        tools=tools,
        # El bucle de herramientas lo controla nuestro agente (lista blanca + validación).
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True) if tools else None,
    )

    ultimo_error: Exception | None = None
    for intento in range(1, MAX_REINTENTOS + 1):
        try:
            return cliente.models.generate_content(
                model=modelo or MODELO_DEFECTO, contents=contents, config=config
            )
        except errors.APIError as exc:
            ultimo_error = exc
            codigo = getattr(exc, "code", None)
            if codigo not in CODIGOS_REINTENTABLES or intento == MAX_REINTENTOS:
                if codigo == 429:
                    raise GeminiError(
                        "Cuota de Gemini agotada (429). Espera unos segundos o revisa tu plan.", 429
                    ) from exc
                raise GeminiError(f"Error de Gemini API ({codigo}): {exc}", codigo) from exc
            espera = (2 ** (intento - 1)) + random.uniform(0, 0.5)
            log.warning("Gemini respondió %s. Reintento %d en %.1fs", codigo, intento, espera)
            time.sleep(espera)
        except Exception as exc:  # timeouts de red, DNS, etc.
            ultimo_error = exc
            if intento == MAX_REINTENTOS:
                raise GeminiError(f"No se pudo contactar a Gemini: {exc}") from exc
            time.sleep(2 ** (intento - 1))
    raise GeminiError(f"No se pudo contactar a Gemini: {ultimo_error}")


def buscar_con_google(consulta: str) -> dict[str, Any]:
    """
    Investiga en internet usando la herramienta nativa Google Search de Gemini (grounding).
    Devuelve un resumen y las fuentes web consultadas.
    """
    from google.genai import errors, types

    cliente = obtener_cliente()
    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        temperature=0.3,
        # La búsqueda web tarda más que una generación normal
        http_options=types.HttpOptions(timeout=max(TIMEOUT_MS, 90000)),
        system_instruction=(
            "Investiga la consulta en internet y responde en español con un resumen factual y "
            "concreto (máximo 250 palabras), útil para un docente. Incluye cifras o pasos cuando existan."
        ),
    )
    respuesta = None
    for intento in range(1, MAX_REINTENTOS + 1):
        try:
            respuesta = cliente.models.generate_content(model=MODELO_DEFECTO, contents=consulta, config=config)
            break
        except errors.APIError as exc:
            if exc.code not in CODIGOS_REINTENTABLES or intento == MAX_REINTENTOS:
                raise GeminiError(f"Error en la búsqueda web ({exc.code}): {exc}", exc.code) from exc
            log.warning("Búsqueda web respondió %s. Reintento %d", exc.code, intento)
            time.sleep(2 ** (intento - 1))

    fuentes: list[dict[str, str]] = []
    try:
        metadata = respuesta.candidates[0].grounding_metadata
        for chunk in (metadata.grounding_chunks or []) if metadata else []:
            if chunk.web and chunk.web.uri:
                fuentes.append({"titulo": chunk.web.title or chunk.web.uri, "url": chunk.web.uri})
    except (AttributeError, IndexError):
        pass
    return {"resumen": (respuesta.text or "").strip(), "fuentes": fuentes[:6]}


def generar_texto(prompt: str, *, system_instruction: str | None = None, **kwargs: Any) -> str:
    """Atajo: genera texto plano y valida que la respuesta no esté vacía."""
    respuesta = generar_contenido(prompt, system_instruction=system_instruction, **kwargs)
    texto = (respuesta.text or "").strip()
    if not texto:
        raise GeminiError("Gemini devolvió una respuesta vacía (posible bloqueo de seguridad).")
    return texto
