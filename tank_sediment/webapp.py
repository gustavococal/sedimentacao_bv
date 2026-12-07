"""The app as a page in the browser.

Start it, and a page opens: choose the tank from the saved list (or add it),
drop the photos, press Analisar. If the app cannot read a photo or cannot tell
where the photos were taken, the next page asks. The last page shows the
report. Every analysis keeps its own folder in resultados/, and the page
"Análises anteriores" lists them.

Everything runs on this computer. The server listens on 127.0.0.1 only, and
the photos never leave the machine.
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, quote, unquote

from . import __version__, storage
from .analysis import PhotoOptions, PhotoResult, analyse_photo, build_model, needs_help
from .detect import DetectionError
from .marking import apply_marks, marking_page, parse_marks
from .placement import placement_page
from .registration import Registration, register_views
from .report import write_outputs
from .storage import (LEGACY_OVERLAY_PREFIX, OVERLAY_PREFIX, PHOTOS_DIR, REPORT_FILE, RunInfo, Tank, TankExists,
                      TankNotFound, TankRegistry)
from .text import fmt, fmt_g, signed_angle

MAX_UPLOAD = 150_000_000  # bytes of JSON per request
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".bmp": "image/bmp", ".gif": "image/gif", ".tif": "image/tiff", ".tiff": "image/tiff"}
_TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json",
          ".obj": "text/plain; charset=utf-8", ".mtl": "text/plain; charset=utf-8", **_IMAGE_TYPES}
_TANK_PATH = re.compile(r"/api/tanks/([a-z0-9][a-z0-9-]{0,79})(/delete)?")


class TankApp:
    """One analysis at a time, walked through its steps: home, mark, place, done.

    out_root holds one folder per analysis (resultados/ in the app folder when
    not given). The saved tanks live in tanques.json next to it unless
    tanks_path says otherwise.

    Until an analysis has a result, its photos wait in a temporary folder.
    The run folder in out_root is made when the result is written, so an
    analysis the person leaves half-way leaves nothing in resultados/.
    """

    def __init__(self, out_root: str | Path | None = None, tanks_path: str | Path | None = None) -> None:
        if out_root is None:
            self.out_root = storage.results_dir()
            default_tanks = storage.tanks_path()
        else:
            self.out_root = Path(out_root)
            default_tanks = self.out_root.parent / storage.TANKS_FILENAME
        self.tanks_path = Path(default_tanks if tanks_path is None else tanks_path)
        self.lock = threading.Lock()
        self.step = "home"
        self.photos: list[PhotoResult] = []
        self.reasons: dict[int, list[str]] = {}
        self.registration: Registration | None = None
        self.staging: Path | None = None  # photos of the analysis under way, before it has a folder
        self.run_tank: Tank | None = None
        self.run_dir: Path | None = None  # folder of the last finished analysis
        self.settings: dict = {}
        self.summary: dict = {}
        # A read that sets a damaged tanques.json aside says so once. Whichever request read first,
        # the tank list on the page shows the warning. Its own lock: reads happen outside app.lock.
        self.tank_warning: str | None = None
        self._warning_lock = threading.Lock()

    @property
    def tanks(self) -> TankRegistry:
        """The saved tanks. A fresh registry each time, so the command line's changes show at once."""
        return TankRegistry(self.tanks_path)

    def _keep_warning(self, registry: TankRegistry) -> None:
        """Remember a warning from this read until the tank list on the page has shown it."""
        if registry.warning:
            with self._warning_lock:
                self.tank_warning = registry.warning

    def _take_warning(self, registry: TankRegistry) -> str | None:
        with self._warning_lock:
            pending, self.tank_warning = self.tank_warning, None
        texts = [t for t in (pending, registry.warning) if t]
        return " ".join(dict.fromkeys(texts)) or None

    def tank_names(self) -> dict[str, str]:
        """The current name of every saved tank, by id."""
        registry = self.tanks
        names = {t.id: t.name for t in registry.list()}
        self._keep_warning(registry)
        return names

    # ---- steps -------------------------------------------------------------

    def path_for_step(self) -> str:
        return {"home": "/", "mark": "/mark", "place": "/place", "done": "/result"}[self.step]

    def start(self, body: dict) -> str:
        """Save the uploaded photos, read them, and say which page comes next.

        body names a saved tank by tank_id. Scripts written for older versions
        may send diameter and height instead; that run then has no tank name.
        """
        tank = self._chosen_tank(body)
        if tank is not None:
            diameter, height = tank.diameter_m, tank.height_m
        else:
            diameter = _metres(body.get("diameter"), "O diâmetro")
            height = _metres(body.get("height"), "A altura do costado")
        fill = body.get("fill_height")
        fill = None if fill is None or str(fill).strip() == "" else _metres(fill, "O nível do líquido")
        if fill is not None and fill > height:
            raise ValueError("O nível do líquido precisa ficar entre zero e a altura do costado.")
        uploads = body.get("photos") or []
        if not isinstance(uploads, list) or not uploads:
            raise ValueError("Adicione pelo menos uma foto.")

        staging = Path(tempfile.mkdtemp(prefix="tank-sediment-"))
        try:
            photos = _read_uploads(staging, uploads, diameter, height)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        self._discard_unfinished()  # the person left the previous analysis half-way
        self.step = "home"  # until this run is read, /result must not show the previous one
        self.staging, self.photos, self.run_tank, self.run_dir = staging, photos, tank, None
        self.settings = {"diameter": diameter, "height": height, "fill_height": fill}
        self.registration, self.summary = None, {}
        reasons = {i: needs_help(p) for i, p in enumerate(photos)}
        reasons = {i: r for i, r in reasons.items() if r}
        if body.get("mark_always"):
            reasons = {i: reasons.get(i) or ["Você escolheu marcar todas as fotos."] for i in range(len(photos))}
        return self._after_reading(reasons)

    def _chosen_tank(self, body: dict) -> Tank | None:
        tank_id = body.get("tank_id")
        if tank_id not in (None, ""):
            registry = self.tanks
            tank = registry.get(str(tank_id))
            self._keep_warning(registry)
            if tank is None and registry.warning:  # this read found tanques.json damaged and set it aside
                raise ValueError(f"O tanque escolhido não pôde ser lido. {registry.warning} Recarregue a página.")
            if tank is None:
                raise ValueError("O tanque escolhido não está mais na lista. Recarregue a página e escolha o tanque de novo.")
            return tank
        if body.get("diameter") in (None, "") and body.get("height") in (None, ""):
            raise ValueError("Escolha o tanque antes de analisar.")
        return None

    def _after_reading(self, reasons: dict[int, list[str]]) -> str:
        self.reasons = reasons
        if reasons:
            self.step = "mark"
            return "/mark"
        usable = [i for i, p in enumerate(self.photos) if p.ok]
        if len(usable) > 1:
            self.registration = register_views([p.profile if p.ok else None for p in self.photos])
            if not self.registration.complete:
                self.step = "place"
                return "/place"
            for i in usable:
                self.photos[i].azimuth_deg = float(self.registration.azimuths[i])
                self.photos[i].azimuth_source = "foto de referência" if i == usable[0] else "encaixada pelo padrão da parede"
        return self._finish()

    def submit(self, body: dict) -> str:
        """Take the answer of the page the person is on."""
        if self.step == "mark":
            marks = parse_marks(body, set(self.reasons))
            still = {}
            for i, answer in marks.items():
                old = self.photos[i]
                self.photos[i] = analyse_photo(old.path, apply_marks(old.options, answer), **self._size())
                if not self.photos[i].ok:
                    errors = sorted({p.error for p in self.photos[i].panels if p.error})
                    still[i] = ["Ainda sem leitura com estas marcações. Desenhe as três linhas: borda, sedimento e base. " + " ".join(errors)]
            return self._after_reading(still)
        if self.step == "place":
            valid = {i for i, p in enumerate(self.photos) if p.ok}
            positions = {int(p["index"]): float(p["azimuth"]) for p in body["positions"]}
            if set(positions) != valid or not all(-360 <= a <= 360 for a in positions.values()):
                raise ValueError("as posições não correspondem às fotos")
            for i, angle in positions.items():
                self.photos[i].azimuth_deg = (angle + 180) % 360 - 180
                self.photos[i].azimuth_source = "posicionada à mão"
            return self._finish()
        raise ValueError("Não há nada a responder nesta página. Comece de novo pela primeira página.")

    def _size(self) -> dict:
        return {"diameter": self.settings["diameter"], "height": self.settings["height"]}

    def _finish(self) -> str:
        try:
            model = build_model(self.photos, self.settings["diameter"], self.settings["height"], self.settings["fill_height"])
        except DetectionError as exc:
            raise ValueError(str(exc)) from None
        self.run_dir = self._save_run(model)
        self.summary = model.summary()
        self.step = "done"
        return "/result"

    def _save_run(self, model) -> Path:
        """Make the analysis's folder in resultados/ now that it has a result, and write everything there."""
        run_dir = storage.new_run_dir(self.out_root)
        staged = [p.path for p in self.photos]
        try:
            shutil.copytree(self.staging / PHOTOS_DIR, run_dir / PHOTOS_DIR)
            for photo in self.photos:  # resultados.json names the copies that stay with the analysis
                photo.path = run_dir / PHOTOS_DIR / photo.path.name
            write_outputs(run_dir, self.photos, model, run=storage.run_metadata(self.run_tank))
        except BaseException:
            for photo, path in zip(self.photos, staged):
                photo.path = path
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        self._discard_unfinished()
        return run_dir

    def _discard_unfinished(self) -> None:
        """Delete the waiting photos of an analysis that has no result."""
        if self.staging is not None:
            shutil.rmtree(self.staging, ignore_errors=True)
            self.staging = None

    def close(self) -> None:
        """Clean up when the app stops."""
        with self.lock:
            self._discard_unfinished()

    # ---- pages -------------------------------------------------------------

    def page(self, path: str) -> str | None:
        """HTML for a step's path, or None if the person belongs on another page."""
        if path == "/":
            return home_page(self.out_root)
        if path == "/mark" and self.step == "mark":
            return _with_nav(marking_page(self.photos, self.reasons))
        if path == "/place" and self.step == "place":
            return _with_nav(placement_page(self.photos, self.registration))
        if path == "/result" and self.step == "done":
            loaded = storage.load_run(self.out_root, self.run_dir.name)
            if loaded is None:
                return not_found_page(f"O resultado desta análise não pôde ser lido em {self.run_dir}.")
            return run_page(*loaded, current=True, names=self.tank_names())
        return None

    def history_page(self) -> str:
        registry = self.tanks
        tanks = registry.list()
        self._keep_warning(registry)
        return history_page(storage.list_runs(self.out_root), tanks, self.out_root)

    def history_run_page(self, run_id: str) -> str | None:
        """The page of one past analysis, or None for an id that is not saved."""
        loaded = storage.load_run(self.out_root, run_id)
        return None if loaded is None else run_page(*loaded, names=self.tank_names())

    def file(self, name: str) -> Path | None:
        """A file of the current result: a bare name, or fotos/<name>."""
        if self.run_dir is None:
            return None
        return storage.run_file(self.out_root, self.run_dir.name, name)

    def run_file(self, run_id: str, relpath: str) -> Path | None:
        """A file of any saved analysis. storage.run_file keeps the request inside that run's folder."""
        return storage.run_file(self.out_root, run_id, relpath)

    def open_folder(self, run_id: str | None = None) -> bool:
        """Show a run's folder in File Explorer: the given run, or the current one."""
        folder = self.run_dir if run_id in (None, "") else storage.run_path(self.out_root, run_id)
        if folder is None or not hasattr(os, "startfile"):
            return False
        try:
            os.startfile(str(Path(folder).resolve()))  # Windows only
        except OSError:
            return False
        return True

    # ---- tanks -------------------------------------------------------------

    def tank_list(self) -> dict:
        registry = self.tanks
        tanks = registry.list()
        return {"tanks": [_tank_json(t) for t in tanks], "warning": self._take_warning(registry)}

    def tank_check(self, query: dict[str, list[str]]) -> dict:
        """Saved tanks that clash with what the person is typing."""
        first = lambda key: (query.get(key) or [""])[0]
        registry = self.tanks
        found = registry.check(first("name"), first("diameter"), first("height"), ignore_id=first("ignore") or None)
        self._keep_warning(registry)
        return {"name": _tank_json(found["name"]) if found["name"] else None,
                "size": [_tank_json(t) for t in found["size"]]}

    def save_tank(self, body: dict, tank_id: str | None = None) -> tuple[int, dict]:
        """Add a tank, or change the tank tank_id. Returns the HTTP code and the reply."""
        registry = self.tanks
        try:
            return self._save_tank(registry, body, tank_id)
        finally:
            self._keep_warning(registry)

    def _save_tank(self, registry: TankRegistry, body: dict, tank_id: str | None) -> tuple[int, dict]:
        name, diameter, height = body.get("name"), body.get("diameter"), body.get("height")
        force = body.get("force") is True
        try:
            if tank_id is None:
                tank = registry.add(name, diameter, height, force=force)
            else:
                tank = registry.update(tank_id, name, diameter, height, force=force)
        except TankExists as exc:
            reply = {"ok": False, "conflict": exc.conflict, "tank": _tank_json(exc.tank), "message": exc.message}
            if exc.conflict == "size":  # every saved tank of this size, so the page can offer each one
                same = registry.check(name, diameter, height, ignore_id=tank_id)["size"]
                reply["tanks"] = [_tank_json(t) for t in same] or [reply["tank"]]
            return 409, reply
        except TankNotFound as exc:
            return 404, {"ok": False, "message": str(exc)}
        except ValueError as exc:
            return 400, {"ok": False, "message": str(exc)}
        except OSError as exc:
            return 500, {"ok": False, "message": self._cannot_write(exc)}
        return 200, {"ok": True, "tank": _tank_json(tank)}

    def remove_tank(self, tank_id: str) -> tuple[int, dict]:
        registry = self.tanks
        try:
            gone = registry.remove(tank_id)
        except ValueError as exc:
            return 400, {"ok": False, "message": str(exc)}
        except OSError as exc:
            return 500, {"ok": False, "message": self._cannot_write(exc)}
        finally:
            self._keep_warning(registry)
        if gone is None:
            return 404, {"ok": False, "message": str(TankNotFound(tank_id))}
        return 200, {"ok": True, "tank": _tank_json(gone)}

    def _cannot_write(self, exc: OSError) -> str:
        return (f"Não foi possível salvar a lista de tanques em {self.tanks_path} ({exc.strerror or exc}). "
                "Feche outros programas que estejam usando o arquivo e tente de novo.")


def _read_uploads(staging: Path, uploads: list, diameter: float, height: float) -> list[PhotoResult]:
    """Write the uploaded photos into staging/fotos and read each one."""
    folder = staging / PHOTOS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    photos = []
    for n, item in enumerate(uploads, 1):
        shown = str(item["name"])
        # Windows drops trailing dots and spaces, so leave them out of the saved name
        name = re.sub(r"[^\w.\- ]", "_", Path(shown).name).rstrip(". ") or f"foto{n}"
        path = folder / f"{n:02d}_{name}"
        try:
            path.write_bytes(base64.b64decode(item["data"]))
        except (binascii.Error, TypeError, ValueError):
            raise ValueError(f"{shown} não chegou inteira. Adicione a foto de novo.") from None
        try:
            photos.append(analyse_photo(path, PhotoOptions(), diameter=diameter, height=height))
        except ValueError:
            raise ValueError(f"{shown} não é uma imagem que o app consiga abrir. Use PNG, JPG ou WebP.") from None
    return photos


def _metres(value, label: str) -> float:
    """A length sent by a page: a number, or a text such as "9,5"."""
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
    try:
        if isinstance(value, bool):
            raise TypeError
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} precisa ser um número em metros, por exemplo 18 ou 9,5.") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} precisa ser maior que zero.")
    return number


def _e(text) -> str:
    return html.escape(str(text), quote=True)


def _size_text(diameter: float, height: float) -> str:
    return f"Ø {fmt_g(diameter)} m × {fmt_g(height)} m"


def _tank_json(tank: Tank) -> dict:
    """A tank for the page, with its sizes already written the Brazilian way."""
    return {**tank.to_dict(), "diameter_text": fmt_g(tank.diameter_m), "height_text": fmt_g(tank.height_m),
            "size_text": _size_text(tank.diameter_m, tank.height_m)}


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


# ---- server ------------------------------------------------------------------

class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        """A browser that drops a connection is normal. Anything else gets one line in the window, no traceback.

        Browsers open spare connections and reset them before sending a
        request, which socketserver would print as a long English traceback.
        """
        exc = sys.exc_info()[1]
        if isinstance(exc, ConnectionError):
            return
        print(f"aviso: um pedido do navegador falhou ({type(exc).__name__}: {exc})", file=sys.stderr)


_REFUSED = "Pedido recusado: ele não veio de uma página deste app.".encode("utf-8")


def make_server(app: TankApp, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _from_this_app(self) -> bool:
            """Only this app's own pages, opened as 127.0.0.1 or localhost on this port, may use it.

            Another website can make its own name point at 127.0.0.1 (DNS
            rebinding). The browser then sends that name as Host and Origin,
            and the request is refused, for reading as well as for changes.
            """
            own_port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{own_port}", f"localhost:{own_port}"}
            if own_port == 80:
                hosts |= {"127.0.0.1", "localhost"}
            if str(self.headers.get("Host", "")).strip().lower() not in hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin.strip().lower() in {"http://" + h for h in hosts}

        def _send(self, code: int, data: bytes, kind: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _html(self, code: int, page: str) -> None:
            self._send(code, page.encode("utf-8"), "text/html; charset=utf-8")

        def _file(self, found: Path | None) -> None:
            data = None
            if found is not None:
                try:
                    data = found.read_bytes()
                except OSError:
                    pass
            if data is None:
                self._html(404, not_found_page())
                return
            kind = _TYPES.get(found.suffix.lower())
            if kind is None:  # anything else is a download, never a page
                self._send(200, data, "application/octet-stream", {"Content-Disposition": "attachment"})
            else:
                self._send(200, data, kind)

        def do_GET(self) -> None:
            path, _, query = self.path.partition("?")
            try:
                if not self._from_this_app():
                    self._send(403, _REFUSED, "text/plain; charset=utf-8")
                    return
                self._get(path, query)
            except ConnectionError:
                pass  # the browser stopped listening, for instance when the person left the page
            except Exception as exc:  # one odd saved file must not leave the page blank
                try:
                    self._html(500, error_page(f"Algo deu errado ao montar esta página: {exc}"))
                except ConnectionError:
                    pass

        def _get(self, path: str, query: str) -> None:
            if path.startswith("/files/"):
                with app.lock:
                    found = app.file(unquote(path[len("/files/"):]))
                self._file(found)
                return
            if path.startswith("/runs/"):
                run_id, _, relpath = path[len("/runs/"):].partition("/")
                self._file(app.run_file(unquote(run_id), unquote(relpath)))
                return
            if path == "/api/tanks":
                self._json(200, app.tank_list())
                return
            if path == "/api/tanks/check":
                self._json(200, app.tank_check(parse_qs(query, keep_blank_values=True)))
                return
            if path == "/historico":
                self._html(200, app.history_page())
                return
            if path.startswith("/historico/"):
                page = app.history_run_page(unquote(path[len("/historico/"):]))
                if page is None:
                    self._html(404, not_found_page("Esta análise não está salva. A pasta dela pode ter sido apagada ou movida."))
                else:
                    self._html(200, page)
                return
            if path not in ("/", "/mark", "/place", "/result"):
                self._html(404, not_found_page())
                return
            with app.lock:
                html_page = app.page(path)
                target = app.path_for_step()
            if html_page is None:  # wrong page for this step: send the person where they belong
                self._send(302, b"", "text/plain", {"Location": target})
            else:
                self._html(200, html_page)

        def do_POST(self) -> None:
            path = self.path.partition("?")[0]
            if not self._from_this_app():  # another website must not change the tanks or start analyses
                try:
                    self._send(403, _REFUSED, "text/plain; charset=utf-8")
                except ConnectionError:
                    pass
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_UPLOAD:
                    raise ValueError("As fotos são grandes demais para enviar de uma vez. Use menos arquivos ou arquivos menores.")
                body = json.loads(self.rfile.read(length)) if length else {}
                if not isinstance(body, dict):
                    raise ValueError("Pedido inválido.")
                if path == "/api/tanks" or path.startswith("/api/tanks/"):
                    self._tanks(path, body)
                    return
                with app.lock:
                    if path == "/api/start":
                        self._json(200, {"ok": True, "next": app.start(body)})
                    elif path == "/submit":
                        self._json(200, {"ok": True, "next": app.submit(body)})
                    elif path == "/api/open-folder":
                        self._json(200, {"ok": app.open_folder(body.get("run"))})
                    else:
                        self._send(404, "não encontrado".encode("utf-8"), "text/plain; charset=utf-8")
            except ConnectionError:
                pass  # the browser stopped listening
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
            except Exception as exc:  # say what happened instead of dropping the connection
                self._send(500, f"Algo deu errado no app: {exc}".encode("utf-8"), "text/plain; charset=utf-8")

        def _tanks(self, path: str, body: dict) -> None:
            match = _TANK_PATH.fullmatch(path)
            with app.lock:
                if path == "/api/tanks":
                    code, reply = app.save_tank(body)
                elif match and match.group(2):
                    code, reply = app.remove_tank(match.group(1))
                elif match:
                    code, reply = app.save_tank(body, match.group(1))
                else:
                    code, reply = 404, {"ok": False, "message": "Endereço desconhecido."}
            self._json(code, reply)

    return _Server(("127.0.0.1", port), Handler)


def run_app(
    port: int = 8765,
    out_root: str | Path | None = None,
    open_browser: bool = True,
    on_ready: Callable[[str], None] | None = None,
    tanks_path: str | Path | None = None,
) -> None:
    """Start the app and keep it running until Ctrl+C or the window closes."""
    app = TankApp(out_root, tanks_path)
    try:
        server = make_server(app, port)
    except OSError:  # the usual port is taken, perhaps by a copy that is already open
        server = make_server(app, 0)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Analisador de sedimento de tanques {__version__} rodando em {url}")
    print(f"As análises ficam em {app.out_root.resolve()}")
    print("Deixe esta janela aberta enquanto usa o app. Feche-a para encerrar o app.")
    if on_ready:
        on_ready(url)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()


# ---- pages -------------------------------------------------------------------

_STYLE = """
:root{--ink:#1c2329;--muted:#5b6770;--line:#dde2e6;--bg:#f5f6f7;--accent:#1f6fb4}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
button{font:inherit;cursor:pointer}
.primary{font-weight:600;padding:11px 22px;border:0;border-radius:8px;background:var(--accent);color:#fff}
.primary:disabled{background:#8a97a1;cursor:default}
a.primary{text-decoration:none;display:inline-block}
.plain{padding:8px 14px;border:1px solid #b9c1c7;border-radius:8px;background:#fff;color:var(--ink);text-decoration:none;display:inline-block}
.plain:disabled{color:#8a97a1;cursor:default}
"""

# Also added to the marking and placement pages, which bring their own colours
_NAV_CSS = """
.appnav{background:#fff;border-bottom:1px solid #dde2e6;padding:8px 16px;display:flex;gap:4px 22px;align-items:center;flex-wrap:wrap;font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.appnav b{margin-right:auto;font-weight:600;color:#1c2329}
.appnav a{color:#1f6fb4;text-decoration:none;padding:3px 0;border-bottom:2px solid transparent}
.appnav a:hover{border-bottom-color:#9cc0e0}
.appnav a[aria-current=page]{color:#1c2329;font-weight:600;border-bottom-color:#1f6fb4}
"""

_LINKS = (("/", "Nova análise"), ("/historico", "Análises anteriores"))


def _nav(current: str | None = None) -> str:
    links = []
    for href, label in _LINKS:
        mark = ' aria-current="page"' if href == current else ""
        links.append(f'<a href="{href}"{mark}>{label}</a>')
    return '<nav class="appnav" aria-label="Páginas do app"><b>Analisador de sedimento</b>' + "".join(links) + "</nav>"


def _with_nav(page: str, current: str | None = None) -> str:
    """Put the app's top navigation on a page made elsewhere (marking, placement)."""
    page = page.replace("</style>", _NAV_CSS + "</style>", 1)
    return page.replace("<body>", "<body>" + _nav(current), 1)


def _document(title: str, body: str, css: str = "", script: str = "", current: str | None = None) -> str:
    return (
        '<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(title)}</title><style>{_STYLE}{_NAV_CSS}{css}</style></head><body>"
        + _nav(current) + body + (f"<script>{script}</script>" if script else "") + "</body></html>"
    )


_SIMPLE_CSS = """
main{max-width:760px;margin:0 auto;padding:36px 16px 48px}
h1{font-size:24px;margin:0 0 8px}
.row{display:flex;gap:12px;flex-wrap:wrap;margin-top:18px}
"""


def not_found_page(text: str = "Esta página não existe.") -> str:
    body = (f'<main><h1>Página não encontrada</h1><p>{_e(text)}</p>'
            '<p class="row"><a class="plain" href="/historico">Ver as análises anteriores</a>'
            '<a class="primary" href="/">Nova análise</a></p></main>')
    return _document("Página não encontrada - Analisador de sedimento de tanques", body, _SIMPLE_CSS)


def error_page(text: str) -> str:
    body = (f'<main><h1>Algo deu errado</h1><p>{_e(text)}</p>'
            '<p class="row"><a class="plain" href="/historico">Ver as análises anteriores</a>'
            '<a class="primary" href="/">Nova análise</a></p></main>')
    return _document("Erro - Analisador de sedimento de tanques", body, _SIMPLE_CSS)


def home_page(out_root: str | Path) -> str:
    page = _HOME.replace("__NAV__", _nav("/")).replace("__VERSION__", __version__)
    return page.replace("__WHERE__", _e(Path(out_root).resolve()))  # last, so nothing is replaced inside the path


# ---- past analyses -----------------------------------------------------------

def _run_tank_name(run: RunInfo, names: dict[str, str]) -> tuple[str | None, str | None]:
    """The name to show for a run's tank, and the name it had at the analysis if it was renamed since.

    names holds the saved tanks by id. A tank that was removed keeps the name
    the run recorded.
    """
    now = names.get(run.tank_id) if run.tank_id else None
    if now and run.tank_name and now != run.tank_name:
        return now, run.tank_name
    return now or run.tank_name, None


def _run_group(run: RunInfo, names: dict[str, str]) -> tuple[str, str, bool]:
    """Key, label and namelessness of the tank a run belongs to, for the filter on the list."""
    if run.tank_id:
        return "id:" + run.tank_id, names.get(run.tank_id) or run.tank_name or run.tank_id, False
    if run.tank_name:
        return "name:" + storage.normalize_name(run.tank_name), run.tank_name, False
    d, h = round(run.diameter_m, 2), round(run.height_m, 2)
    return f"size:{d:g}x{h:g}", "Sem nome, " + _size_text(d, h), True


def history_page(runs: list[RunInfo], tanks: list[Tank], out_root: str | Path) -> str:
    names = {t.id: t.name for t in tanks}
    groups: dict[str, tuple[str, bool]] = {}
    rows = []
    for r in runs:
        key, label, nameless = _run_group(r, names)
        groups.setdefault(key, (label, nameless))
        href = "/historico/" + quote(r.id)
        shown, before = _run_tank_name(r, names)
        if shown:
            tank = f'<span class="name">{_e(shown)}</span>'
            if before:
                tank += f" <small>antes chamado {_e(before)}</small>"
        else:
            tank = f'<span class="name muted">Sem nome</span> <small>{_e(_size_text(r.diameter_m, r.height_m))}</small>'
        fill = "—" if r.fill_pct is None else f"{fmt(r.fill_pct, 0)}%"
        rows.append(
            f'<tr data-tank="{_e(key)}" data-href="{href}">'
            f'<td><a href="{href}">{_e(storage.fmt_datetime(r.created))}</a></td>'
            f"<td>{tank}</td>"
            f'<td class="num">{fmt(r.sediment_pct, 1)}%</td>'
            f'<td class="num">{fmt(r.liquid_pct, 1)}%</td>'
            f'<td class="num">{fill}</td>'
            f'<td class="num">{fmt(r.sediment_volume_m3, 1)}</td>'
            f'<td class="num">{r.n_photos}</td></tr>'
        )

    where = f'<p class="sub">Cada análise fica numa pasta própria em {_e(Path(out_root).resolve())}.</p>'
    if not runs:
        body = ('<main class="wide"><h1>Análises anteriores</h1>' + where +
                '<div class="empty"><p><b>Nenhuma análise salva ainda.</b></p>'
                '<p>Depois que você analisar um tanque em <a href="/">Nova análise</a>, a análise aparece nesta lista.</p></div></main>')
        return _document("Análises anteriores - Analisador de sedimento de tanques", body, _HISTORY_CSS, current="/historico")

    options = ['<option value="">Todos os tanques</option>']
    for key, (label, _) in sorted(groups.items(), key=lambda kv: (kv[1][1], kv[1][0].casefold())):
        options.append(f'<option value="{_e(key)}">{_e(label)}</option>')
    count = "1 análise" if len(runs) == 1 else f"{len(runs)} análises"
    body = (
        '<main class="wide"><h1>Análises anteriores</h1>' + where +
        '<div class="filter"><label>Tanque <select id="filter">' + "".join(options) + "</select></label>"
        f'<span id="count">{count}</span></div>'
        '<div class="tablewrap"><table id="runs"><thead><tr><th>Data</th><th>Tanque</th>'
        '<th class="num">Sedimento<br><small>% do conteúdo</small></th>'
        '<th class="num">Líquido<br><small>% do conteúdo</small></th>'
        '<th class="num">Enchimento<br><small>% do costado</small></th>'
        '<th class="num">Sedimento<br><small>m³</small></th>'
        '<th class="num">Fotos</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
        '<p class="hint">Clique numa linha para ver o resultado completo da análise.</p></main>'
    )
    return _document("Análises anteriores - Analisador de sedimento de tanques", body, _HISTORY_CSS, _HISTORY_JS,
                     current="/historico")


def run_page(info: RunInfo, data: dict, current: bool = False, names: dict[str, str] | None = None) -> str:
    """One saved analysis: the numbers on top, the report below.

    current is the analysis just finished (/result); otherwise the page of a
    past analysis. Runs whose report was not kept get a page built from
    resultados.json. names, the saved tanks by id, gives a renamed tank its
    current name.
    """
    base = f"/runs/{quote(info.id)}/"
    folder = str(info.path.resolve())
    shown, before = _run_tank_name(info, names or {})
    tank = shown or "Sem nome"
    when = storage.fmt_datetime(info.created)
    numbers = [f"Sedimento {fmt(info.sediment_pct, 1)}%", f"Líquido {fmt(info.liquid_pct, 1)}%"]
    if info.fill_pct is not None:
        numbers.append(f"Tanque cheio até {fmt(info.fill_pct, 0)}%")

    if current:
        actions = ['<a class="primary" href="/">Nova análise</a>', '<a class="plain" href="/historico">Análises anteriores</a>']
    else:
        actions = ['<a class="plain" href="/historico">Voltar à lista</a>']
    if info.has_report:
        actions.append(f'<a class="plain" href="{base}{REPORT_FILE}" target="_blank" rel="noopener">Abrir o relatório em outra aba</a>')
    if info.model_file:
        actions.append(f'<a class="plain" href="{base}{quote(info.model_file)}" download>Baixar o modelo 3D</a>')
    actions.append(f'<button class="plain" id="folder" type="button" data-run="{_e(info.id)}" data-path="{_e(folder)}">'
                   "Mostrar os arquivos</button>")
    renamed = f"antes chamado {before}" if before else ""
    meta = " &middot; ".join(_e(x) for x in (renamed, _size_text(info.diameter_m, info.height_m), when) if x)
    header = (
        f'<header class="run"><div class="what"><span class="tank">{_e(tank)}</span><span class="meta">{meta}</span>'
        f'<strong>{" &middot; ".join(numbers)}</strong></div>'
        + "".join(actions) + f'<span class="where">Salvo em {_e(folder)}</span></header>'
    )
    if info.has_report:
        content = f'<iframe src="{base}{REPORT_FILE}" title="Relatório de sedimento do tanque"></iframe>'
    else:
        content = _saved_results(info, data)
    title = ("Resultado" if current else "Análise") + f" de {when}: {tank}" if when else tank
    return _document(f"{title} - Analisador de sedimento de tanques", header + content, _RUN_CSS, _RUN_JS,
                     current=None if current else "/historico")


def _overlay_files(info: RunInfo) -> list[str]:
    """The pictures with the detected lines, in photo order."""
    try:
        names = [p.name for p in info.path.iterdir()]
    except OSError:
        return []
    found = [n for n in names if n.lower().endswith(".png") and n.startswith((OVERLAY_PREFIX, LEGACY_OVERLAY_PREFIX))
             and storage.run_file(info.path.parent, info.id, n) is not None]

    def order(name: str) -> tuple:
        m = re.match(r"[a-z]+_(\d+)_", name)
        return (int(m.group(1)) if m else 0, name)

    return sorted(found, key=order)


def _saved_results(info: RunInfo, data: dict) -> str:
    """A page for an analysis whose report was not kept: the numbers, the line pictures, the photos."""
    tank = data.get("tank") if isinstance(data.get("tank"), dict) else {}
    num = lambda key: _number(tank.get(key))
    tiles = []

    def tile(text: str, label: str, key: bool = False) -> None:
        tiles.append(f'<div class="tile{" key" if key else ""}"><b>{text}</b><span>{label}</span></div>')

    # the same tiles as the report, as far as resultados.json has the numbers
    tile(f"{fmt(info.sediment_pct, 1)}%", "sedimento, parte do conteúdo do tanque", key=True)
    tile(f"{fmt(info.liquid_pct, 1)}%", "líquido, parte do conteúdo do tanque")
    tile(f"{fmt(info.sediment_volume_m3, 1)} m³", "volume de sedimento")
    liquid = num("liquid_volume_m3")
    if liquid is not None:
        tile(f"{fmt(liquid, 1)} m³", "volume de líquido")
    mean, low, high = num("sediment_height_mean_m"), num("sediment_height_min_m"), num("sediment_height_max_m")
    if mean is not None:
        spread = f" (medida entre {fmt(low, 2)} e {fmt(high, 2)} m)" if low is not None and high is not None else ""
        tile(f"{fmt(mean, 2)} m", "altura média do sedimento" + spread)
    level = num("fill_height_m")
    if info.fill_pct is not None:
        detail = f": líquido a {fmt_g(level)} m de {fmt_g(info.height_m)} m" if level is not None else ""
        tile(f"{fmt(info.fill_pct, 0)}%", "enchimento" + detail)
    capacity = num("sediment_pct_of_capacity")
    if capacity is not None:
        tile(f"{fmt(capacity, 1)}%", "sedimento, parte do tanque inteiro")
    wall = num("wall_measured_deg")
    if wall is not None:
        tile(f"{wall:.0f}°", "da parede vistos nas fotos, de 360°")

    level_text = f", nível do líquido a {fmt_g(level)} m" if level is not None else ""
    parts = [
        '<main class="saved"><div class="wrap">',
        '<p class="note">O relatório completo desta análise não foi guardado. Esta página mostra os números salvos em '
        "resultados.json e as imagens com as linhas que ficaram na pasta.</p>",
        f'<p class="sub">Tanque de {fmt_g(info.diameter_m)} m de diâmetro × {fmt_g(info.height_m)} m de altura do costado'
        f"{level_text}. {info.n_photos} foto(s).</p>",
        '<div class="tiles">', *tiles, "</div>",
    ]

    base = f"/runs/{quote(info.id)}/"
    overlays = _overlay_files(info)
    if overlays:
        parts += [
            "<h2>Linhas encontradas nas fotos</h2>",
            "<p class='legend'><span><i style='background:#50dc50'></i>borda (topo do costado)</span>"
            "<span><i style='background:#00e5ff'></i>linha de nível, se o tanque não estiver cheio</span>"
            "<span><i style='background:#eb2828'></i>linha de sedimento</span>"
            "<span><i style='background:#2896eb'></i>base do costado</span></p>",
        ]
        for n, name in enumerate(overlays, 1):
            parts.append(f'<figure><img src="{base}{quote(name)}" alt="Linhas encontradas na foto {n}" loading="lazy">'
                         f"<figcaption>{_e(name)}</figcaption></figure>")

    photos = data.get("photos") if isinstance(data.get("photos"), list) else []
    rows = []
    for n, entry in enumerate(photos, 1):
        if not isinstance(entry, dict):
            continue
        name = re.split(r"[\\/]", str(entry.get("file") or ""))[-1]
        if name and storage.run_file(info.path.parent, info.id, f"{PHOTOS_DIR}/{name}") is not None:
            shown = f'<a href="{base}{PHOTOS_DIR}/{quote(name)}" target="_blank" rel="noopener">{_e(name)}</a>'
        else:
            shown = _e(name or "—")
        share = _number(entry.get("sediment_pct_of_shell_height"))
        share = f"{fmt(share, 1)}%" if share is not None else ("sem leitura" if entry.get("ok") is False else "—")
        angle = _number(entry.get("camera_azimuth_deg"))
        rows.append(f"<tr><td>Foto {n}</td><td>{shown}</td><td>{share}</td>"
                    f"<td>{signed_angle(angle) if angle is not None else '—'}</td></tr>")
    if rows:
        parts += ["<h2>Fotos</h2>", "<table><tr><th>Foto</th><th>Arquivo</th><th>Sedimento, % da altura do costado</th>"
                  "<th>Câmera</th></tr>", *rows, "</table>"]
    parts.append("</div></main>")
    return "".join(parts)


_HISTORY_CSS = """
main.wide{max-width:1040px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 18px;overflow-wrap:anywhere}
.hint{color:var(--muted);font-size:14px;margin:10px 0 0}
.filter{display:flex;gap:10px 16px;align-items:center;flex-wrap:wrap;margin:0 0 12px}
.filter label{font-size:14px;color:var(--muted);display:flex;gap:8px;align-items:center}
.filter select{padding:7px 10px;font:inherit;color:var(--ink);border:1px solid #b9c1c7;border-radius:8px;background:#fff;max-width:100%}
#count{color:var(--muted);font-size:14px}
.tablewrap{overflow-x:auto;background:#fff;border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600;font-size:13px;vertical-align:bottom;line-height:1.3}
th small{font-weight:400}
td:nth-child(2){white-space:normal;min-width:170px;overflow-wrap:anywhere}
.num{text-align:right}
tbody tr{cursor:pointer}
tbody tr:hover{background:#f0f5fa}
tbody tr:last-child td{border-bottom:0}
td a{color:var(--accent);font-weight:600;text-decoration:none}
td small,.muted{color:var(--muted)}
.empty{background:#fff;border:1px solid var(--line);border-radius:12px;padding:6px 18px}
.empty a{color:var(--accent)}
"""

_HISTORY_JS = r"""
(function () {
  const rows = Array.prototype.slice.call(document.querySelectorAll('#runs tbody tr'));
  rows.forEach(row => row.addEventListener('click', e => {
    if (e.target.closest('a')) return;
    location.href = row.getAttribute('data-href');
  }));
  const filter = document.getElementById('filter'), count = document.getElementById('count');
  if (!filter) return;
  function apply() {
    let shown = 0;
    rows.forEach(row => {
      const keep = !filter.value || row.getAttribute('data-tank') === filter.value;
      row.hidden = !keep;
      if (keep) shown++;
    });
    count.textContent = shown === 1 ? '1 análise' : shown + ' análises';
  }
  try {  // keep the filter when the person comes back from an analysis
    const saved = sessionStorage.getItem('history-filter');
    if (saved && Array.prototype.some.call(filter.options, o => o.value === saved)) filter.value = saved;
  } catch (e) {}
  filter.addEventListener('change', () => {
    try { sessionStorage.setItem('history-filter', filter.value); } catch (e) {}
    apply();
  });
  apply();
})();
"""

_RUN_CSS = """
html,body{height:100%}
body{display:flex;flex-direction:column}
header.run{background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px 14px;align-items:center;flex-wrap:wrap}
header.run .what{display:flex;flex-direction:column;margin-right:6px;min-width:0}
header.run .tank{font-weight:600;overflow-wrap:anywhere}
header.run .meta{color:var(--muted);font-size:13px}
header.run strong{font-size:17px}
header.run .where{color:var(--muted);font-size:13px;overflow-wrap:anywhere;flex:1 1 240px}
iframe{flex:1;width:100%;border:0;min-height:480px}
.saved{flex:1;overflow:auto}
.saved .wrap{max-width:1100px;margin:0 auto;padding:20px 16px 48px}
.note{background:#fff6ec;border:1px solid #f0c9a0;border-radius:10px;padding:10px 14px;margin:0 0 14px}
.sub{color:var(--muted);margin:0 0 16px}
h2{font-size:18px;margin:28px 0 10px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
@media(max-width:760px){.tiles{grid-template-columns:repeat(2,1fr)}}
.tile{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:24px;line-height:1.2}
.tile span{color:var(--muted);font-size:13px}
.tile.key b{color:#8a5a2b}
figure{margin:0 0 14px;background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px}
figure img{max-width:100%;height:auto;display:block;border-radius:6px}
figcaption{color:var(--muted);font-size:13px;margin-top:6px;overflow-wrap:anywhere}
.legend span{display:inline-block;margin-right:16px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:18px;height:4px;vertical-align:middle;margin-right:6px;border-radius:2px}
table{border-collapse:collapse;width:100%;font-size:14px;background:#fff;border:1px solid var(--line)}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}
td a{color:var(--accent);overflow-wrap:anywhere}
"""

_RUN_JS = r"""
const folder = document.getElementById('folder');
folder.addEventListener('click', async () => {
  let ok = false;
  try {
    const res = await fetch('/api/open-folder', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({run: folder.getAttribute('data-run')})});
    ok = res.ok && (await res.json()).ok;
  } catch (e) {}
  if (!ok) alert('Abra esta pasta manualmente:\n' + folder.getAttribute('data-path'));
});
"""

_HOME = r"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Analisador de sedimento de tanques</title>
<style>""" + _STYLE + _NAV_CSS + r"""
main{max-width:760px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 22px}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}
h2{font-size:17px;margin:0 0 10px}
h3{font-size:15px;margin:0 0 10px}
#drop{border:2px dashed #9aa5ad;border-radius:10px;padding:26px 14px;text-align:center;color:var(--muted);cursor:pointer;background:#fafbfc}
#drop.over{border-color:var(--accent);background:#eef5fb;color:var(--ink)}
#drop b{color:var(--accent)}
#list{list-style:none;margin:12px 0 0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
#list li{border:1px solid var(--line);border-radius:8px;padding:6px;font-size:13px;position:relative;background:#fff}
#list img{width:100%;height:84px;object-fit:cover;border-radius:5px;display:block;background:#111}
#list span{display:block;margin-top:4px;overflow-wrap:anywhere}
#list button{position:absolute;top:2px;right:2px;border:0;border-radius:50%;width:24px;height:24px;background:rgba(0,0,0,.65);color:#fff;line-height:1}
.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.fields.one{grid-template-columns:minmax(0,260px)}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
label{display:block;font-size:14px;color:var(--muted)}
input[type=text],select{display:block;width:100%;margin-top:4px;padding:9px 10px;font:inherit;color:var(--ink);border:1px solid #b9c1c7;border-radius:8px;background:#fff}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
#tank-size{margin:8px 0 0}
#tank-form{margin-top:16px;padding-top:16px;border-top:1px solid var(--line)}
#tank-form.first{margin-top:0;padding-top:0;border-top:0}
#first-tank{margin:0 0 12px}
.clash{margin-top:12px;padding:10px 12px;border-radius:8px;background:#fff6ec;border:1px solid #f0c9a0}
.clash p{margin:0}
.clash .row{margin-top:8px}
.warn{color:#a23b00}
.check{display:flex;gap:8px;align-items:flex-start;margin-top:14px;color:var(--ink);font-size:15px}
.go{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
#status{color:var(--muted)}#status.warn{color:#a23b00}
.hint{color:var(--muted);font-size:14px;margin:10px 0 0}
footer{color:var(--muted);font-size:13px;margin-top:18px;overflow-wrap:anywhere}
</style></head><body>__NAV__<main>
<h1>Analisador de sedimento de tanques</h1>
<p class="sub">Mede o sedimento decantado em um tanque a partir de fotos infravermelhas.</p>

<div class="card">
  <h2>1. Tanque</h2>
  <p id="tank-warning" class="warn" role="alert" hidden></p>
  <div id="tank-pick" hidden>
    <label for="tank">Tanque desta análise</label>
    <select id="tank"></select>
    <p id="tank-size"></p>
    <div class="row">
      <button id="tank-add" class="plain" type="button">Adicionar tanque</button>
      <button id="tank-edit" class="plain" type="button" disabled>Editar</button>
      <button id="tank-remove" class="plain" type="button" disabled>Remover</button>
    </div>
  </div>
  <form id="tank-form" hidden novalidate>
    <h3 id="form-title">Novo tanque</h3>
    <p id="first-tank" class="hint" hidden>Ainda não há tanques salvos. Adicione o primeiro tanque para começar. O nome e as medidas ficam guardados, e nas próximas análises basta escolher o tanque na lista.</p>
    <div class="fields">
      <label>Nome<input id="t-name" type="text" maxlength="80" autocomplete="off" placeholder="por exemplo Tanque 1"></label>
      <label>Diâmetro (m)<input id="t-diameter" type="text" inputmode="decimal" autocomplete="off" placeholder="por exemplo 18"></label>
      <label>Altura do costado (m)<input id="t-height" type="text" inputmode="decimal" autocomplete="off" placeholder="por exemplo 9,5"></label>
    </div>
    <div id="clash" class="clash" role="status" hidden></div>
    <div class="row">
      <button id="t-save" class="primary" type="submit">Salvar tanque</button>
      <button id="t-cancel" class="plain" type="button">Cancelar</button>
      <span id="form-status" class="warn" role="status"></span>
    </div>
  </form>
</div>

<div class="card">
  <h2>2. Fotos do tanque</h2>
  <div id="drop" tabindex="0" role="button" aria-label="Escolher fotos">Solte as fotos aqui, ou <b>clique para escolher</b></div>
  <input id="pick" type="file" accept="image/*" multiple hidden>
  <ul id="list"></ul>
  <p class="hint">Um arquivo para cada lugar de onde você fotografou o tanque. Um arquivo pode ter a mesma imagem em várias paletas.</p>
</div>

<div class="card">
  <h2>3. Se precisar</h2>
  <div class="fields one">
    <label>Nível do líquido (m), se souber<input id="fill" type="text" inputmode="decimal" autocomplete="off" placeholder="lido nas fotos"></label>
  </div>
  <label class="check"><input id="always" type="checkbox"> <span>Quero marcar eu mesmo a borda, a linha de nível, a linha de sedimento e a base em todas as fotos</span></label>
</div>

<div class="go"><button id="go" class="primary" type="button">Analisar</button><span id="status" role="status"></span></div>
<footer>Versão __VERSION__. As fotos ficam neste computador. As análises ficam em __WHERE__.</footer>
</main>
<script>
const $ = id => document.getElementById(id);
const files = [];
const drop = $('drop'), pick = $('pick'), list = $('list');
const go = $('go'), status = $('status'), fill = $('fill');
const tankWarning = $('tank-warning'), tankPick = $('tank-pick'), tankSelect = $('tank'), tankSize = $('tank-size');
const form = $('tank-form'), formTitle = $('form-title'), firstTank = $('first-tank'), clash = $('clash'), formStatus = $('form-status');
const tName = $('t-name'), tDiameter = $('t-diameter'), tHeight = $('t-height'), save = $('t-save'), cancel = $('t-cancel');

// ---- the tank list ----
let tanks = [], editing = null, checkTimer = 0, checkSeq = 0;

function stored(key) { try { return localStorage.getItem(key) || ''; } catch (e) { return ''; } }
function store(key, value) { try { localStorage.setItem(key, value); } catch (e) {} }
function chosen() { return tanks.find(t => t.id === tankSelect.value) || null; }
function button(text, kind, action) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = kind; b.textContent = text;
  b.addEventListener('click', action);
  return b;
}
function warnTanks(text) { tankWarning.textContent = text || ''; tankWarning.hidden = !text; }

async function loadTanks(select) {
  let data;
  try {
    const res = await fetch('/api/tanks');
    data = await res.json();
  } catch (err) {
    warnTanks('Não foi possível ler a lista de tanques. Recarregue a página.');
    return;
  }
  tanks = data.tanks;
  warnTanks(data.warning);
  const want = select === undefined ? (tankSelect.value || stored('tank-id')) : select;
  tankSelect.textContent = '';
  const none = document.createElement('option');
  none.value = ''; none.textContent = 'Escolha o tanque';
  tankSelect.appendChild(none);
  for (const t of tanks) {
    const o = document.createElement('option');
    o.value = t.id; o.textContent = t.name + ', ' + t.size_text;
    tankSelect.appendChild(o);
  }
  tankSelect.value = tanks.some(t => t.id === want) ? want : '';
  tankPick.hidden = !tanks.length;
  if (!tanks.length) openForm(null);
  showChosen();
}

function showChosen() {
  const t = chosen();
  tankSize.textContent = t ? 'Diâmetro ' + t.diameter_text + ' m, altura do costado ' + t.height_text + ' m.'
    : 'Escolha o tanque na lista, ou adicione um tanque novo.';
  $('tank-edit').disabled = !t;
  $('tank-remove').disabled = !t;
}

function openForm(tank) {
  editing = tank ? tank.id : null;
  const first = !tank && !tanks.length;  // nothing saved yet: the first tank has to be added
  form.classList.toggle('first', first);
  formTitle.textContent = tank ? 'Editar ' + tank.name : 'Novo tanque';
  formTitle.hidden = first;
  firstTank.hidden = !first;
  cancel.hidden = first;
  tName.value = tank ? tank.name : '';
  // the sizes older versions remembered help with the first tank
  tDiameter.value = tank ? tank.diameter_text : (first ? stored('tank-diameter').replace('.', ',') : '');
  tHeight.value = tank ? tank.height_text : (first ? stored('tank-height').replace('.', ',') : '');
  save.textContent = tank ? 'Salvar alterações' : 'Salvar tanque';
  formStatus.textContent = '';
  clearClash();
  form.hidden = false;
  if (!first) tName.focus();
}
function closeForm() {
  clearTimeout(checkTimer);
  form.hidden = true; editing = null; formStatus.textContent = '';
  clearClash();
}
function clearClash() {
  checkSeq++;  // an answer still on its way is out of date
  clash.hidden = true; clash.textContent = ''; save.disabled = false;
}
function showClash(conflict, matches, message, afterSave) {
  clash.textContent = '';
  const p = document.createElement('p');
  p.textContent = message;
  const row = document.createElement('div');
  row.className = 'row';
  for (const t of matches) row.appendChild(button('Usar ' + t.name, 'plain', () => useTank(t.id)));
  if (conflict === 'size' && afterSave) {
    row.appendChild(button(editing ? 'Salvar mesmo assim' : 'Adicionar mesmo assim', 'plain', () => saveTank(true)));
  }
  clash.append(p, row);
  clash.hidden = false;
  save.disabled = conflict === 'name';  // a second tank with the same name is never saved
}
function sizeMessage(matches) {
  const names = matches.map(t => t.name + ' (' + t.size_text + ')').join(', ');
  return (matches.length > 1 ? 'Os tanques ' + names + ' já têm estas medidas.' : 'O tanque ' + names + ' já tem estas medidas.')
    + ' É o mesmo tanque?';
}
function useTank(id) {
  closeForm();
  store('tank-id', id);
  status.textContent = '';
  // added in another window after this page loaded: read the list again, then choose it
  if (!tanks.some(t => t.id === id)) return loadTanks(id);
  tankSelect.value = id;
  showChosen();
}
function typed() { return {name: tName.value.trim(), diameter: tDiameter.value.trim(), height: tHeight.value.trim()}; }

function scheduleCheck() {
  clearClash();
  formStatus.textContent = '';
  clearTimeout(checkTimer);
  checkTimer = setTimeout(checkTyped, 350);
}
async function checkTyped() {
  const v = typed();
  if (!v.name && !(v.diameter && v.height)) return;
  const seq = ++checkSeq;
  const q = new URLSearchParams({name: v.name, diameter: v.diameter, height: v.height});
  if (editing) q.set('ignore', editing);
  let found;
  try {
    found = await (await fetch('/api/tanks/check?' + q.toString())).json();
  } catch (e) { return; }
  if (seq !== checkSeq || form.hidden) return;  // the person typed on, or closed the form
  if (found.name) {
    showClash('name', [found.name], 'Já existe um tanque com este nome: ' + found.name.name + ' (' + found.name.size_text + ').', false);
  } else if (found.size.length) {
    showClash('size', found.size, sizeMessage(found.size), false);
  }
}

async function saveTank(force) {
  const v = typed();
  formStatus.textContent = '';
  if (!v.name) { formStatus.textContent = 'Digite o nome do tanque.'; tName.focus(); return; }
  if (!v.diameter || !v.height) { formStatus.textContent = 'Digite o diâmetro e a altura do costado em metros.'; return; }
  clearTimeout(checkTimer);
  clearClash();
  save.disabled = true;
  let res, data;
  try {
    res = await fetch(editing ? '/api/tanks/' + encodeURIComponent(editing) : '/api/tanks', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({name: v.name, diameter: v.diameter, height: v.height, force: force === true})});
    data = await res.json();
  } catch (err) {
    save.disabled = false;
    formStatus.textContent = 'Algo deu errado: ' + err.message;
    return;
  }
  save.disabled = false;
  if (res.status === 409) {
    showClash(data.conflict, data.tanks || [data.tank], data.message, true);
    return;
  }
  if (!data.ok) { formStatus.textContent = data.message || 'Não foi possível salvar o tanque.'; return; }
  closeForm();
  store('tank-id', data.tank.id);
  await loadTanks(data.tank.id);
  status.className = ''; status.textContent = '';
}

async function removeTank() {
  const t = chosen();
  if (!t) return;
  if (!confirm('Remover o tanque "' + t.name + '" da lista?\nAs análises já feitas com ele continuam em Análises anteriores.')) return;
  try {
    const res = await fetch('/api/tanks/' + encodeURIComponent(t.id) + '/delete', {method: 'POST'});
    const data = await res.json();
    if (!data.ok && res.status !== 404) { warnTanks(data.message); return; }
  } catch (err) { warnTanks('Algo deu errado: ' + err.message); return; }
  closeForm();
  await loadTanks('');
}

tankSelect.addEventListener('change', () => {
  if (tankSelect.value) store('tank-id', tankSelect.value);
  if (editing) closeForm();
  showChosen();
  status.textContent = '';
});
$('tank-add').addEventListener('click', () => openForm(null));
$('tank-edit').addEventListener('click', () => { const t = chosen(); if (t) openForm(t); });
$('tank-remove').addEventListener('click', removeTank);
cancel.addEventListener('click', closeForm);
form.addEventListener('submit', e => { e.preventDefault(); saveTank(false); });
for (const input of [tName, tDiameter, tHeight]) input.addEventListener('input', scheduleCheck);
loadTanks();

// ---- the photos ----
function render() {
  list.innerHTML = '';
  files.forEach((f, n) => {
    const li = document.createElement('li');
    const img = document.createElement('img'); img.src = URL.createObjectURL(f); img.alt = '';
    const name = document.createElement('span'); name.textContent = 'Foto ' + (n + 1) + ': ' + f.name;
    const del = document.createElement('button'); del.type = 'button'; del.textContent = '×';
    del.setAttribute('aria-label', 'Remover ' + f.name);
    del.addEventListener('click', () => { files.splice(n, 1); render(); });
    li.append(img, name, del); list.appendChild(li);
  });
}
function add(found) {
  for (const f of found) if (f.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name)) files.push(f);
  render(); status.textContent = ''; status.className = '';
}
drop.addEventListener('click', () => pick.click());
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick.click(); } });
pick.addEventListener('change', () => { add(pick.files); pick.value = ''; });
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => add(e.dataTransfer.files));
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => e.preventDefault());

const asBase64 = f => new Promise((ok, bad) => {
  const r = new FileReader();
  r.onload = () => ok(String(r.result).split(',')[1]);
  r.onerror = () => bad(new Error('não foi possível ler ' + f.name));
  r.readAsDataURL(f);
});
function fail(text) { status.className = 'warn'; status.textContent = text; go.disabled = false; }

// ---- analyse ----
go.addEventListener('click', async () => {
  if (!form.hidden && tanks.length) {
    const v = typed();
    if (editing) return fail('Salve as alterações do tanque, ou clique em Cancelar, antes de analisar.');
    if (v.name || v.diameter || v.height) return fail('Salve o tanque novo, ou clique em Cancelar, antes de analisar.');
    closeForm();
  }
  const t = chosen();
  if (!t) return fail(tanks.length ? 'Escolha o tanque antes de analisar.'
    : 'Adicione o tanque antes de analisar: digite o nome e as medidas e clique em Salvar tanque.');
  if (!files.length) return fail('Adicione pelo menos uma foto.');
  const level = fill.value.trim();
  if (level) {
    const f = Number(level.replace(',', '.'));
    if (!(f > 0) || f > t.height_m) return fail('O nível do líquido precisa ficar entre zero e a altura do costado (' + t.height_text + ' m).');
  }
  go.disabled = true; status.className = ''; status.textContent = 'Lendo as fotos. Isso leva alguns segundos...';
  try {
    const photos = [];
    for (const f of files) photos.push({name: f.name, data: await asBase64(f)});
    const res = await fetch('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({tank_id: t.id, fill_height: level, mark_always: $('always').checked, photos: photos})});
    if (!res.ok) return fail(await res.text());
    location.href = (await res.json()).next;
  } catch (err) { fail('Algo deu errado: ' + err.message); }
});
</script></body></html>
"""
