"""
run.py — Launcher DevOps STACKFORGE v2
======================================
Arranca el backend FastAPI (puerto 8000) y el frontend HTTP (puerto 3000),
vigila cambios en frontend/ para re-indexar el RAG automáticamente,
y abre el navegador.  Cierre limpio con Ctrl + C.

Dependencias opcionales:
  pip install watchdog        → vigilante de archivos en tiempo real
  pip install fastapi uvicorn → servidor backend
"""

from __future__ import annotations

import http.server
import importlib.util
import logging
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging con timestamp
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stackforge")

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
RAIZ_PROYECTO   = Path(__file__).resolve().parent
CARPETA_DATA    = RAIZ_PROYECTO / "data"
CARPETA_BACKEND = RAIZ_PROYECTO / "backend"
CARPETA_FRONTEND = RAIZ_PROYECTO / "frontend"
CARPETA_REPORTS  = RAIZ_PROYECTO / "reports"

RUTA_RAG_MODULE = CARPETA_BACKEND / "asistente_rag.py"

PUERTO_BACKEND  = int(os.environ.get("STACKFORGE_BACKEND_PORT", "8000"))
PUERTO_FRONTEND = int(os.environ.get("STACKFORGE_FRONTEND_PORT", "3000"))
URL_FRONTEND    = f"http://localhost:{PUERTO_FRONTEND}"


# ===========================================================================
# A. SERVIDOR HTTP FRONTEND — traduce /reports y /data a sus carpetas reales
# ===========================================================================
class FrontendHandler(http.server.SimpleHTTPRequestHandler):
    """Sirve frontend/ en la raíz y expone /reports y /data."""

    def do_GET(self) -> None:  # noqa: N802
        # config.js dinámico: indica al frontend en qué puerto está el backend
        if self.path.split("?", 1)[0] == "/config.js":
            cuerpo = f'window.STACKFORGE_API_BASE = "http://127.0.0.1:{PUERTO_BACKEND}";\n'.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        ruta_limpia = path.split("?", 1)[0].split("#", 1)[0]
        if ruta_limpia.startswith("/reports/"):
            return str(CARPETA_REPORTS / ruta_limpia.removeprefix("/reports/"))
        if ruta_limpia.startswith("/data/"):
            return str(CARPETA_DATA / ruta_limpia.removeprefix("/data/"))
        return super().translate_path(path)

    def end_headers(self) -> None:
        # Evita que el navegador muestre versiones antiguas del frontend durante el desarrollo
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        pass  # Silenciar logs HTTP para mantener la consola limpia


class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads      = True


# ===========================================================================
# B. VIGILANTE DE ARCHIVOS RAG (watchdog)
# ===========================================================================
def _tiene_watchdog() -> bool:
    return importlib.util.find_spec("watchdog") is not None


def _reindexar_rag() -> None:
    """Llama a ingestar_documentos_lms() del módulo RAG en un hilo aparte."""
    def _tarea() -> None:
        try:
            spec = importlib.util.spec_from_file_location(
                "asistente_rag", RUTA_RAG_MODULE
            )
            if spec is None or spec.loader is None:
                log.warning("[RAG] No se pudo cargar asistente_rag.py para re-indexar.")
                return
            modulo = importlib.util.module_from_spec(spec)
            # Añadir backend al path para que el módulo resuelva sus imports
            sys.path.insert(0, str(CARPETA_BACKEND))
            spec.loader.exec_module(modulo)  # type: ignore[arg-type]
            if hasattr(modulo, "ingestar_documentos_lms"):
                modulo.ingestar_documentos_lms()
                print(
                    "[INFO] Detectado cambio en el contenido del LMS. "
                    "Re-indexando la base de datos vectorial... ¡Asistente RAG actualizado!"
                )
            else:
                log.warning("[RAG] La función ingestar_documentos_lms() no fue encontrada.")
        except Exception as exc:  # pylint: disable=broad-except
            log.error("[RAG] Error durante la re-indexación: %s", exc)

    threading.Thread(target=_tarea, daemon=True, name="rag-reindex").start()


def iniciar_vigilante() -> None:
    """
    Lanza un FileSystemEventHandler de watchdog sobre la carpeta frontend/.
    Si watchdog no está instalado, avisa y continúa sin vigilancia.
    """
    if not _tiene_watchdog():
        log.warning(
            "[RAG] 'watchdog' no está instalado. "
            "Instálalo con: pip install watchdog\n"
            "         El vigilante de re-indexación automática no estará activo."
        )
        return

    from watchdog.events import FileSystemEvent, FileSystemEventHandler
    from watchdog.observers import Observer

    # Tiempo de debounce (segundos) para evitar re-indexaciones duplicadas
    _DEBOUNCE = 2.0
    _ultimo: dict[str, float] = {"t": 0.0}

    class LMSEventHandler(FileSystemEventHandler):
        EXTENSIONES = {".html", ".css", ".js", ".md", ".txt"}

        def on_modified(self, event: FileSystemEvent) -> None:
            self._disparar(event.src_path)

        def on_created(self, event: FileSystemEvent) -> None:
            self._disparar(event.src_path)

        def _disparar(self, src_path: str) -> None:
            if Path(src_path).suffix.lower() not in self.EXTENSIONES:
                return
            ahora = time.monotonic()
            if ahora - _ultimo["t"] < _DEBOUNCE:
                return
            _ultimo["t"] = ahora
            log.info(
                "[INFO] Detectado cambio en el contenido del LMS (%s). "
                "Re-indexando la base de datos vectorial...",
                Path(src_path).name,
            )
            _reindexar_rag()

    observer = Observer()
    observer.schedule(LMSEventHandler(), str(CARPETA_FRONTEND), recursive=True)
    observer.daemon = True
    observer.start()
    log.info("[RAG] Vigilante activo → monitoreando %s", CARPETA_FRONTEND)


# ===========================================================================
# C. HELPERS
# ===========================================================================
def verificar_entorno() -> None:
    """Verifica carpetas e inicializa la base de datos PostgreSQL si está disponible."""
    for carpeta in (CARPETA_DATA, CARPETA_BACKEND, CARPETA_FRONTEND, CARPETA_REPORTS):
        carpeta.mkdir(parents=True, exist_ok=True)

    try:
        sys.path.insert(0, str(CARPETA_BACKEND))
        from db_config import conectar_postgres  # type: ignore[import-not-found]
import utils.transport
import utils.session
        with conectar_postgres() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('alumnos');")
                existe = cur.fetchone()[0] is not None
        if not existe:
            log.info("[1/4] Tablas no encontradas en PostgreSQL. Ejecutando inicializar_db.py ...")
            subprocess.run(
                [sys.executable, str(CARPETA_BACKEND / "inicializar_db.py")],
                check=True,
            )
        else:
            log.info("[1/4] Estructura y base de datos PostgreSQL verificadas.")
    except Exception as exc:  # pylint: disable=broad-except
        log.warning(
            "[1/4] Carpetas verificadas. PostgreSQL no disponible aún (%s). "
            "Configura .env para usar la base de datos en producción.",
            exc,
        )


def esperar_puerto(host: str, puerto: int, timeout: float = 12.0) -> bool:
    """Espera hasta que un puerto TCP acepte conexiones."""
    inicio = time.monotonic()
    while time.monotonic() - inicio < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex((host, puerto)) == 0:
                return True
        time.sleep(0.2)
    return False


def detener_proceso(proc: subprocess.Popen | None) -> None:  # type: ignore[type-arg]
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


# ===========================================================================
# D. PUNTO DE ENTRADA
# ===========================================================================
def main() -> None:
    # 1. Verificar entorno
    verificar_entorno()

    # 2. Lanzar servidor Backend (FastAPI + Uvicorn)
    log.info("[2/4] Iniciando servidor Backend (FastAPI) en http://127.0.0.1:%d ...", PUERTO_BACKEND)

    env_backend = os.environ.copy()
    env_backend["PYTHONPATH"] = str(CARPETA_BACKEND)

    backend_proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "servidor_api:app",
            "--host", "127.0.0.1",
            "--port", str(PUERTO_BACKEND),
        ],
        cwd=str(CARPETA_BACKEND),
        env=env_backend,
    )

    # 3. Lanzar servidor Frontend (HTTP en puerto 3000)
    handler = lambda *a, **kw: FrontendHandler(*a, directory=str(CARPETA_FRONTEND), **kw)
    httpd = ReusableTCPServer(("127.0.0.1", PUERTO_FRONTEND), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http-frontend").start()
    log.info("[3/4] Iniciando servidor Frontend (HTTP) en %s ...", URL_FRONTEND)

    # 3b. Iniciar vigilante RAG
    iniciar_vigilante()

    try:
        # Esperar a que ambos servidores estén listos
        backend_ok  = esperar_puerto("127.0.0.1", PUERTO_BACKEND,  timeout=12.0)
        frontend_ok = esperar_puerto("127.0.0.1", PUERTO_FRONTEND, timeout=5.0)

        if not backend_ok:
            log.warning("El backend tardó más de lo esperado. Verifica uvicorn.")
        if not frontend_ok:
            log.warning("El servidor frontend no respondió en 5s.")

        # 4. Abrir navegador
        log.info("[4/4] Abriendo navegador en %s ...", URL_FRONTEND)
        log.info("=" * 58)
        log.info("  STACKFORGE listo.  Presiona Ctrl+C para detener.")
        log.info("  Frontend : %s", URL_FRONTEND)
        log.info("  Backend  : http://127.0.0.1:%d/docs", PUERTO_BACKEND)
        log.info("=" * 58)
        webbrowser.open(URL_FRONTEND)

        # Mantener vivo hasta que el backend termine o el usuario interrumpa
        while backend_proc.poll() is None:
            time.sleep(0.5)

    except KeyboardInterrupt:
        log.info("\nSeñal de interrupción recibida. Deteniendo servidores...")
    finally:
        httpd.shutdown()
        httpd.server_close()
        detener_proceso(backend_proc)
        log.info("Servidores detenidos correctamente. Puertos liberados.")


if __name__ == "__main__":
    main()
