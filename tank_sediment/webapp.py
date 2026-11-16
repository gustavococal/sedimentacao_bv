"""The app as a page in the browser.

Start it, and a page opens: drop the photos, type the tank size, press
Analyse. If the app cannot read a photo or cannot tell where the photos were
taken, the next page asks. The last page shows the report.

Everything runs on this computer. The server listens on 127.0.0.1 only, and
the photos never leave the machine.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from . import __version__
from .analysis import PhotoOptions, PhotoResult, analyse_photo, build_model, needs_help
from .detect import DetectionError
from .marking import apply_marks, marking_page, parse_marks
from .placement import placement_page
from .registration import Registration, register_views
from .report import MODEL_FILE, REPORT_FILE, write_outputs
from .text import fmt

MAX_UPLOAD = 150_000_000  # bytes of JSON per request
_TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".json": "application/json",
          ".obj": "text/plain; charset=utf-8", ".mtl": "text/plain; charset=utf-8"}


class TankApp:
    """One analysis at a time, walked through its steps: home, mark, place, done."""

    def __init__(self, out_root: str | Path = "resultados") -> None:
        self.out_root = Path(out_root)
        self.lock = threading.Lock()
        self.step = "home"
        self.photos: list[PhotoResult] = []
        self.reasons: dict[int, list[str]] = {}
        self.registration: Registration | None = None
        self.run_dir: Path | None = None
        self.settings: dict = {}
        self.summary: dict = {}

    # ---- steps -------------------------------------------------------------

    def path_for_step(self) -> str:
        return {"home": "/", "mark": "/mark", "place": "/place", "done": "/result"}[self.step]

    def start(self, body: dict) -> str:
        """Save the uploaded photos, read them, and say which page comes next."""
        diameter, height = float(body["diameter"]), float(body["height"])
        if not (diameter > 0 and height > 0):
            raise ValueError("O diâmetro e a altura precisam ser maiores que zero.")
        fill = body.get("fill_height")
        fill = float(fill) if fill not in (None, "") else None
        if fill is not None and not 0 < fill <= height:
            raise ValueError("O nível do líquido precisa ficar entre zero e a altura do costado.")
        uploads = body.get("photos") or []
        if not uploads:
            raise ValueError("Adicione pelo menos uma foto.")

        run_dir = self.out_root / time.strftime("%Y-%m-%d_%H%M%S")
        (run_dir / "fotos").mkdir(parents=True, exist_ok=True)
        photos = []
        for n, item in enumerate(uploads, 1):
            name = re.sub(r"[^\w.\- ]", "_", Path(str(item["name"])).name) or f"foto{n}"
            path = run_dir / "fotos" / f"{n:02d}_{name}"
            path.write_bytes(base64.b64decode(item["data"]))
            try:
                photos.append(analyse_photo(path, PhotoOptions(), diameter=diameter, height=height))
            except ValueError:
                raise ValueError(f"{item['name']} não é uma imagem que o app consiga abrir. Use PNG, JPG ou WebP.") from None

        self.run_dir, self.photos = run_dir, photos
        self.settings = {"diameter": diameter, "height": height, "fill_height": fill}
        self.registration, self.summary = None, {}
        reasons = {i: needs_help(p) for i, p in enumerate(photos)}
        reasons = {i: r for i, r in reasons.items() if r}
        if body.get("mark_always"):
            reasons = {i: reasons.get(i) or ["Você escolheu marcar todas as fotos."] for i in range(len(photos))}
        return self._after_reading(reasons)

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
        write_outputs(self.run_dir, self.photos, model)
        self.summary = model.summary()
        self.step = "done"
        return "/result"

    # ---- pages -------------------------------------------------------------

    def page(self, path: str) -> str | None:
        """HTML for a path, or None if the person belongs on another page."""
        if path == "/":
            return _HOME.replace("__VERSION__", __version__)
        if path == "/mark" and self.step == "mark":
            return marking_page(self.photos, self.reasons)
        if path == "/place" and self.step == "place":
            return placement_page(self.photos, self.registration)
        if path == "/result" and self.step == "done":
            s = self.summary
            return (
                _RESULT.replace("__FOLDER__", _escape(str(self.run_dir.resolve())))
                .replace("__SEDIMENT__", fmt(s["sediment_pct_of_contents"], 1))
                .replace("__LIQUID__", fmt(s["liquid_pct_of_contents"], 1))
                .replace("__FILL__", f"{s['fill_pct_of_shell_height']:.0f}")
                .replace("__REPORT__", REPORT_FILE)
                .replace("__MODEL__", MODEL_FILE)
            )
        return None

    def file(self, name: str) -> Path | None:
        """A file of the current result, by bare name."""
        if self.run_dir is None or "/" in name or "\\" in name or name.startswith("."):
            return None
        path = self.run_dir / name
        return path if path.is_file() else None

    def open_folder(self) -> bool:
        if self.run_dir is None or not hasattr(os, "startfile"):
            return False
        os.startfile(str(self.run_dir.resolve()))  # Windows only: shows the folder in File Explorer
        return True


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_server(app: TankApp, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, data: bytes, kind: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path.startswith("/files/"):
                found = app.file(path[len("/files/"):])
                if found is None:
                    self._send(404, b"not found", "text/plain")
                else:
                    self._send(200, found.read_bytes(), _TYPES.get(found.suffix.lower(), "application/octet-stream"))
                return
            if path not in ("/", "/mark", "/place", "/result"):
                self._send(404, b"not found", "text/plain")
                return
            with app.lock:
                html = app.page(path)
                target = app.path_for_step()
            if html is None:  # wrong page for this step: send the person where they belong
                self._send(302, b"", "text/plain", {"Location": target})
            else:
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_UPLOAD:
                    raise ValueError("As fotos são grandes demais para enviar de uma vez. Use menos arquivos ou arquivos menores.")
                body = json.loads(self.rfile.read(length)) if length else {}
                with app.lock:
                    if path == "/api/start":
                        self._json(200, {"ok": True, "next": app.start(body)})
                    elif path == "/submit":
                        self._json(200, {"ok": True, "next": app.submit(body)})
                    elif path == "/api/open-folder":
                        self._json(200, {"ok": app.open_folder()})
                    else:
                        self._send(404, b"not found", "text/plain")
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def run_app(
    port: int = 8765,
    out_root: str | Path = "resultados",
    open_browser: bool = True,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Start the app and keep it running until Ctrl+C or the window closes."""
    app = TankApp(out_root)
    try:
        server = make_server(app, port)
    except OSError:  # the usual port is taken, perhaps by a copy that is already open
        server = make_server(app, 0)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Analisador de sedimento de tanques {__version__} rodando em {url}")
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


_STYLE = """
:root{--ink:#1c2329;--muted:#5b6770;--line:#dde2e6;--bg:#f5f6f7;--accent:#1f6fb4}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
button{font:inherit;cursor:pointer}
.primary{font-weight:600;padding:11px 22px;border:0;border-radius:8px;background:var(--accent);color:#fff}
.primary:disabled{background:#8a97a1;cursor:default}
.plain{padding:8px 14px;border:1px solid #b9c1c7;border-radius:8px;background:#fff;color:var(--ink);text-decoration:none;display:inline-block}
"""

_HOME = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Analisador de sedimento de tanques</title>
<style>""" + _STYLE + """
main{max-width:760px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 22px}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}
h2{font-size:17px;margin:0 0 10px}
#drop{border:2px dashed #9aa5ad;border-radius:10px;padding:26px 14px;text-align:center;color:var(--muted);cursor:pointer;background:#fafbfc}
#drop.over{border-color:var(--accent);background:#eef5fb;color:var(--ink)}
#drop b{color:var(--accent)}
#list{list-style:none;margin:12px 0 0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
#list li{border:1px solid var(--line);border-radius:8px;padding:6px;font-size:13px;position:relative;background:#fff}
#list img{width:100%;height:84px;object-fit:cover;border-radius:5px;display:block;background:#111}
#list span{display:block;margin-top:4px;overflow-wrap:anywhere}
#list button{position:absolute;top:2px;right:2px;border:0;border-radius:50%;width:24px;height:24px;background:rgba(0,0,0,.65);color:#fff;line-height:1}
.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
label{display:block;font-size:14px;color:var(--muted)}
input[type=number]{display:block;width:100%;margin-top:4px;padding:9px 10px;font:inherit;color:var(--ink);border:1px solid #b9c1c7;border-radius:8px}
.check{display:flex;gap:8px;align-items:flex-start;margin-top:14px;color:var(--ink);font-size:15px}
.go{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
#status{color:var(--muted)}#status.warn{color:#a23b00}
.hint{color:var(--muted);font-size:14px;margin:10px 0 0}
footer{color:var(--muted);font-size:13px;margin-top:18px}
</style></head><body><main>
<h1>Analisador de sedimento de tanques</h1>
<p class="sub">Mede o sedimento decantado em um tanque a partir de fotos infravermelhas.</p>

<div class="card">
  <h2>1. Fotos do tanque</h2>
  <div id="drop" tabindex="0" role="button" aria-label="Escolher fotos">Solte as fotos aqui, ou <b>clique para escolher</b></div>
  <input id="pick" type="file" accept="image/*" multiple hidden>
  <ul id="list"></ul>
  <p class="hint">Um arquivo para cada lugar de onde você fotografou o tanque. Um arquivo pode ter a mesma imagem em várias paletas.</p>
</div>

<div class="card">
  <h2>2. Tamanho do tanque</h2>
  <div class="fields">
    <label>Diâmetro (m)<input id="diameter" type="number" min="0" step="any" inputmode="decimal"></label>
    <label>Altura do costado (m)<input id="height" type="number" min="0" step="any" inputmode="decimal"></label>
    <label>Nível do líquido (m), se souber<input id="fill" type="number" min="0" step="any" inputmode="decimal" placeholder="lido nas fotos"></label>
  </div>
  <label class="check"><input id="always" type="checkbox"> <span>Quero marcar eu mesmo a borda, a linha de nível, a linha de sedimento e a base em todas as fotos</span></label>
</div>

<div class="go"><button id="go" class="primary" type="button">Analisar</button><span id="status" role="status"></span></div>
<footer>Versão __VERSION__. As fotos ficam neste computador.</footer>
</main>
<script>
const files = [];
const drop = document.getElementById('drop'), pick = document.getElementById('pick'), list = document.getElementById('list');
const go = document.getElementById('go'), status = document.getElementById('status');
const fields = {diameter: document.getElementById('diameter'), height: document.getElementById('height'), fill: document.getElementById('fill')};

try {  // remember the tank size between visits
  for (const k of ['diameter', 'height']) { const v = localStorage.getItem('tank-' + k); if (v) fields[k].value = v; }
} catch (e) {}

function render() {
  list.innerHTML = '';
  files.forEach((f, n) => {
    const li = document.createElement('li');
    const img = document.createElement('img'); img.src = URL.createObjectURL(f); img.alt = '';
    const name = document.createElement('span'); name.textContent = 'Foto ' + (n + 1) + ': ' + f.name;
    const del = document.createElement('button'); del.type = 'button'; del.textContent = '\\u00d7';
    del.setAttribute('aria-label', 'Remover ' + f.name);
    del.addEventListener('click', () => { files.splice(n, 1); render(); });
    li.append(img, name, del); list.appendChild(li);
  });
}
function add(found) {
  for (const f of found) if (f.type.startsWith('image/') || /\\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name)) files.push(f);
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
  r.onerror = () => bad(new Error('could not read ' + f.name));
  r.readAsDataURL(f);
});
function fail(text) { status.className = 'warn'; status.textContent = text; go.disabled = false; }

go.addEventListener('click', async () => {
  const d = parseFloat(fields.diameter.value), h = parseFloat(fields.height.value);
  if (!files.length) return fail('Adicione pelo menos uma foto.');
  if (!(d > 0) || !(h > 0)) return fail('Digite o diâmetro do tanque e a altura do costado em metros.');
  go.disabled = true; status.className = ''; status.textContent = 'Lendo as fotos. Isso leva alguns segundos...';
  try {
    try { localStorage.setItem('tank-diameter', d); localStorage.setItem('tank-height', h); } catch (e) {}
    const photos = [];
    for (const f of files) photos.push({name: f.name, data: await asBase64(f)});
    const res = await fetch('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({diameter: d, height: h, fill_height: fields.fill.value, mark_always: document.getElementById('always').checked, photos})});
    if (!res.ok) return fail(await res.text());
    location.href = (await res.json()).next;
  } catch (err) { fail('Algo deu errado: ' + err.message); }
});
</script></body></html>
"""

_RESULT = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resultado - Analisador de sedimento de tanques</title>
<style>""" + _STYLE + """
html,body{height:100%}
body{display:flex;flex-direction:column}
header{background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px 18px;align-items:center;flex-wrap:wrap}
header strong{font-size:17px}
header .where{color:var(--muted);font-size:13px;overflow-wrap:anywhere;flex:1 1 240px}
iframe{flex:1;width:100%;border:0;min-height:480px}
</style></head><body>
<header>
  <strong>Sedimento __SEDIMENT__% &middot; Líquido __LIQUID__% &middot; Tanque cheio até __FILL__%</strong>
  <a class="primary" href="/" style="text-decoration:none">Nova análise</a>
  <a class="plain" href="/files/__REPORT__" target="_blank" rel="noopener">Abrir o relatório em outra aba</a>
  <a class="plain" href="/files/__MODEL__" download>Baixar o modelo 3D</a>
  <button class="plain" id="folder" type="button">Mostrar os arquivos</button>
  <span class="where">Salvo em __FOLDER__</span>
</header>
<iframe src="/files/__REPORT__" title="Relatório de sedimento do tanque"></iframe>
<script>
document.getElementById('folder').addEventListener('click', async () => {
  const res = await fetch('/api/open-folder', {method: 'POST'});
  const ok = res.ok && (await res.json()).ok;
  if (!ok) alert('Abra esta pasta manualmente:\\n' + document.querySelector('.where').textContent.replace('Salvo em ', ''));
});
</script></body></html>
"""
