"""Ask the person what the app could not work out from a photo.

Two questions, on one page in the browser:

1. How many pictures does the file hold? Thermal exports often put the same
   scene side by side in several palettes.
2. Where are the tank's limits? The person clicks along the rim, along the
   sediment line and along the base on the first picture.

The answers go back into the normal analysis, so the app can give a result
for photos its own detector cannot read.
"""

from __future__ import annotations

import base64
import json
from typing import Callable

import cv2
import numpy as np

from .analysis import needs_help
from .imageio import grid_cells, load_image
from .palette import PALETTE_CHOICES
from .webform import serve_form

_LINES = ("top", "fill", "sediment", "base")


def _file_image(photo) -> np.ndarray:
    img = load_image(photo.path)
    if photo.options.crop is not None:
        x0, y0, x1, y1 = photo.options.crop
        img = img[y0:y1, x0:x1]
    return img


def _guess_grid(photo) -> tuple[int, int]:
    """Pictures across and down, from the automatic split."""
    if photo.options.grid:
        return tuple(photo.options.grid)
    boxes = [p.panel.box for p in photo.panels]
    rows = len({b[1] // 8 for b in boxes}) if boxes else 1
    return max(1, len(boxes) // max(rows, 1)), max(1, rows)


def _guess_lines(photo, shape, cols: int, rows: int) -> dict[str, list[list[float]]]:
    """Starting lines for the page, taken from the app's own best attempt."""
    empty = {name: [] for name in _LINES}
    good = [p for p in photo.panels if p.ok]
    if not good:
        return empty
    p = good[0]
    cells = grid_cells(shape, cols, rows)
    if p.panel.index >= len(cells):
        return empty
    ox, oy = 0, 0
    if photo.options.crop is not None:
        ox, oy = photo.options.crop[0], photo.options.crop[1]
    dx = p.panel.box[0] - ox - cells[p.panel.index][0]
    dy = p.panel.box[1] - oy - cells[p.panel.index][1]
    d = p.detection
    pick = np.flatnonzero(d.valid)[[0, int(d.valid.sum()) // 2, -1]]
    out = dict(empty)
    lines = [("top", d.top), ("sediment", d.interface), ("base", d.bottom)]
    if d.upper_lines:
        lines.append(("fill", d.upper_lines[-1]))
    for name, ys in lines:
        out[name] = [[round(d.x[i] / p.panel.scale + dx, 1), round(float(ys[i]) / p.panel.scale + dy, 1)]
                     for i in pick if not np.isnan(ys[i])]
    return out


def marking_data(photos, reasons: dict[int, list[str]]) -> dict:
    """Everything the page needs for the photos listed in `reasons`."""
    items = []
    for i, why in reasons.items():
        photo = photos[i]
        img = _file_image(photo)
        h, w = img.shape[:2]
        cols, rows = _guess_grid(photo)
        _, buf = cv2.imencode(".png", img)
        items.append(
            {
                "index": i,
                "label": f"Foto {i + 1}",
                "name": photo.path.name,
                "why": why,
                "image": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(),
                "width": w,
                "height": h,
                "cols": cols,
                "rows": rows,
                "palette": photo.options.palette,
                # the app's own lines are a fair start only where it trusts its reading
                "lines": _guess_lines(photo, img.shape, cols, rows) if not needs_help(photo) else {n: [] for n in _LINES},
            }
        )
    return {"photos": items, "palettes": list(PALETTE_CHOICES)}


def parse_marks(body, valid: set[int]) -> dict[int, dict]:
    """Check the posted answer. Returns {photo index: answers}."""
    out: dict[int, dict] = {}
    for item in body["photos"]:
        i = int(item["index"])
        cols, rows = int(item["cols"]), int(item["rows"])
        if not (1 <= cols <= 12 and 1 <= rows <= 12):
            raise ValueError("o número de imagens precisa ficar entre 1 e 12 em cada direção")
        palette = str(item.get("palette", "auto"))
        if palette not in PALETTE_CHOICES:
            raise ValueError(f"paleta desconhecida: {palette}")
        lines = {}
        for name in _LINES:
            pts = [(float(x), float(y)) for x, y in item["lines"].get(name, [])]
            if len(pts) > 60 or not all(np.isfinite(v) for pt in pts for v in pt):
                raise ValueError("pontos demais, ou um ponto que não é número")
            lines[name] = sorted(pts)
        out[i] = {"grid": (cols, rows), "palette": palette, **lines}
    if set(out) != valid:
        raise ValueError("as respostas não correspondem às fotos")
    return out


def marking_page(photos, reasons: dict[int, list[str]]) -> str:
    data = json.dumps(marking_data(photos, reasons)).replace("</", "<\\/")
    return _PAGE.replace("__DATA__", data)


def mark_in_browser(
    photos,
    reasons: dict[int, list[str]],
    port: int = 0,
    open_browser: bool = True,
    on_ready: Callable[[str], None] | None = None,
) -> dict[int, dict]:
    """Serve the marking page and wait for the person to submit it.

    Returns, per photo index: grid (pictures across, down), palette, and the
    points of the top, sediment and base lines. Points count in pixels from
    the corner of the first picture's grid cell. Blocks until submitted.
    """
    valid = set(reasons)
    return serve_form(marking_page(photos, reasons), lambda body: parse_marks(body, valid), port, open_browser, on_ready)


def apply_marks(options, marks: dict):
    """Copy the person's answers into a photo's options."""
    options.grid = tuple(marks["grid"])
    options.palette = marks["palette"]
    options.panel = "all"
    options.top_line = marks["top"] or None
    options.bottom_line = marks["base"] or None
    options.sediment_line = marks["sediment"] if len(marks["sediment"]) >= 2 else None
    options.fill_line = marks.get("fill") or None
    return options


_PAGE = r"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Marque o tanque</title>
<style>
:root{--ink:#1c2329;--muted:#5b6770;--line:#dde2e6;--bg:#f5f6f7;--top:#1e9e3c;--fill:#0e9fb0;--sediment:#e02020;--base:#1f7fd6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:22px 16px 90px}
h1{font-size:23px;margin:0 0 6px}h2{font-size:18px;margin:0 0 4px}h3{font-size:15px;margin:18px 0 8px}
.lead{margin:0 0 18px;max-width:780px}
.photo{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:18px}
.photo small{font-weight:400;color:var(--muted);overflow-wrap:anywhere}
.why{color:#a23b00;margin:2px 0 0}
.row{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.row input[type=number]{width:64px;padding:5px 6px;font:inherit;border:1px solid #b9c1c7;border-radius:6px}
.row select{padding:5px 6px;font:inherit;border:1px solid #b9c1c7;border-radius:6px}
.stage{position:relative;margin-top:10px;line-height:0;max-width:100%}
.stage img{width:100%;height:auto;display:block;border-radius:6px}
.mark{display:inline-block}
.mark canvas{display:block;max-width:100%;max-height:70vh;width:auto;height:auto;border-radius:6px}
.stage svg{position:absolute;inset:0;width:100%;height:100%}
.mark svg{cursor:crosshair;touch-action:none}
.mark svg circle{cursor:grab}
.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.tools button{font:inherit;padding:6px 12px;border:2px solid #b9c1c7;border-radius:8px;background:#f5f6f7;cursor:pointer}
.tools button i{display:inline-block;width:14px;height:4px;border-radius:2px;vertical-align:middle;margin-right:7px}
.tools button[aria-pressed=true]{background:#fff;border-color:var(--ink);font-weight:600}
.tools .plain{border-width:1px}
.hint{color:var(--muted);margin:8px 0 0;max-width:780px}
.bar{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:12px 16px}
.bar div{max-width:1040px;margin:0 auto;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
#done{font:inherit;font-weight:600;padding:10px 18px;border:0;border-radius:8px;background:#1f6fb4;color:#fff;cursor:pointer}
#done:disabled{background:#8a97a1;cursor:default}
#status{color:var(--muted)}#status.warn{color:#a23b00}
</style></head><body><main>
<h1>Ajude o app a ler este tanque</h1>
<p class="lead">O app não conseguiu ler todas as fotos sozinho. Responda duas perguntas para cada foto abaixo e depois clique no botão lá embaixo.</p>
<div id="photos"></div>
</main>
<div class="bar"><div><button id="done" type="button">Usar estas marcações</button><span id="status" role="status"></span></div></div>
<script>
const DATA = __DATA__;
const NS = 'http://www.w3.org/2000/svg';
const LINES = [
  ['top', 'Borda', 'var(--top)', 'Clique ao longo da borda de cima da parede do tanque: esquerda, meio e direita.'],
  ['fill', 'Linha de nível', 'var(--fill)', 'Só se o tanque não estiver cheio: clique na superfície do líquido na ponta esquerda da parede e na ponta direita. Deixe vazio para um tanque cheio.'],
  ['sediment', 'Linha de sedimento', 'var(--sediment)', 'Clique na linha de sedimento na ponta esquerda da parede e na ponta direita. Acrescente pontos onde ela faz curva.'],
  ['base', 'Base', 'var(--base)', 'Clique ao longo do pé da parede do tanque: esquerda, meio e direita.'],
];
const el = (name, attrs, parent) => { const n = document.createElementNS(NS, name); for (const k in attrs) n.setAttribute(k, attrs[k]); if (parent) parent.appendChild(n); return n; };
const tag = (name, props, parent) => { const n = Object.assign(document.createElement(name), props || {}); if (parent) parent.appendChild(n); return n; };
const states = [];

DATA.photos.forEach(p => {
  const st = {index: p.index, cols: p.cols, rows: p.rows, palette: p.palette, tool: 'sediment',
              lines: {top: p.lines.top.slice(), fill: (p.lines.fill || []).slice(), sediment: p.lines.sediment.slice(), base: p.lines.base.slice()}};
  states.push(st);
  const sec = tag('section', {className: 'photo'}, document.getElementById('photos'));
  const h = tag('h2', {}, sec); h.append(p.label + ' '); tag('small', {textContent: p.name}, h);
  p.why.forEach(w => tag('p', {className: 'why', textContent: w}, sec));

  // ---- question 1: how many pictures
  tag('h3', {textContent: '1. Quantas imagens há neste arquivo?'}, sec);
  const row = tag('div', {className: 'row'}, sec);
  const num = (text, key) => {
    const lab = tag('label', {textContent: text + ' '}, row);
    const inp = tag('input', {type: 'number', min: 1, max: 12, step: 1, value: st[key]}, lab);
    inp.addEventListener('input', () => {
      const v = Math.round(+inp.value);
      if (!(v >= 1 && v <= 12) || v === st[key]) return;
      st[key] = v;
      st.lines = {top: [], fill: [], sediment: [], base: []};  // the first picture changed size, old marks no longer fit
      drawGrid(); drawFrame(); drawMarks();
    });
  };
  num('Lado a lado', 'cols'); num('Empilhadas', 'rows');
  const plab = tag('label', {textContent: 'Paleta '}, row);
  const sel = tag('select', {}, plab);
  DATA.palettes.forEach(name => tag('option', {value: name, textContent: name === 'auto' ? 'o app decide' : name, selected: name === st.palette}, sel));
  sel.addEventListener('change', () => { st.palette = sel.value; });
  const whole = tag('div', {className: 'stage'}, sec);
  const img = tag('img', {src: p.image, alt: p.label + ', o arquivo inteiro'}, whole);
  const gridSvg = el('svg', {viewBox: `0 0 ${p.width} ${p.height}`, preserveAspectRatio: 'none', 'aria-hidden': 'true'}, whole);
  tag('p', {className: 'hint', textContent: 'As linhas amarelas precisam cair entre as imagens. Uma foto sozinha tem 1 e 1.'}, sec);

  // ---- question 2: the limits
  tag('h3', {textContent: '2. Onde ficam os limites do tanque? Marque na primeira imagem.'}, sec);
  const tools = tag('div', {className: 'tools', role: 'group', 'aria-label': 'Linha a marcar'}, sec);
  const buttons = {};
  LINES.forEach(([key, label, colour]) => {
    const b = tag('button', {type: 'button'}, tools);
    const sw = tag('i', {}, b); sw.style.background = colour; b.append(label);
    b.addEventListener('click', () => { st.tool = key; drawMarks(); });
    buttons[key] = b;
  });
  const undo = tag('button', {type: 'button', className: 'plain', textContent: 'Remover último ponto'}, tools);
  undo.addEventListener('click', () => { st.lines[st.tool].pop(); drawMarks(); });
  const clear = tag('button', {type: 'button', className: 'plain', textContent: 'Apagar esta linha'}, tools);
  clear.addEventListener('click', () => { st.lines[st.tool] = []; drawMarks(); });
  const hint = tag('p', {className: 'hint'}, sec);
  const mark = tag('div', {className: 'stage mark'}, sec);
  const canvas = tag('canvas', {}, mark);
  const svg = el('svg', {role: 'img', 'aria-label': 'Primeira imagem com as linhas marcadas'}, mark);
  tag('p', {className: 'hint', textContent: 'Arraste um ponto para movê-lo. Clique duas vezes num ponto para removê-lo. As linhas já desenhadas são o palpite do app: mova as que estiverem erradas.'}, sec);

  const cell = () => ({w: Math.round(p.width / st.cols), h: Math.round(p.height / st.rows)});

  function drawGrid() {
    gridSvg.innerHTML = '';
    const line = (x1, y1, x2, y2) => el('line', {x1, y1, x2, y2, stroke: '#ffd400', 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke'}, gridSvg);
    for (let c = 1; c < st.cols; c++) line(c * p.width / st.cols, 0, c * p.width / st.cols, p.height);
    for (let r = 1; r < st.rows; r++) line(0, r * p.height / st.rows, p.width, r * p.height / st.rows);
    const c = cell();
    el('rect', {x: 1, y: 1, width: c.w - 2, height: c.h - 2, fill: 'none', stroke: '#ffd400', 'stroke-width': 3,
      'stroke-dasharray': '6 4', 'vector-effect': 'non-scaling-stroke'}, gridSvg);
  }

  function drawFrame() {
    const c = cell();
    const k = Math.max(1, Math.round(960 / c.w));
    canvas.width = c.w * k; canvas.height = c.h * k;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, c.w, c.h, 0, 0, canvas.width, canvas.height);
    svg.setAttribute('viewBox', `0 0 ${c.w} ${c.h}`);
  }

  function drawMarks() {
    svg.innerHTML = '';
    const c = cell(), r = Math.max(c.w / 75, 1.2);
    LINES.forEach(([key, label, colour, help]) => {
      buttons[key].setAttribute('aria-pressed', String(st.tool === key));
      if (st.tool === key) hint.textContent = help;
      const pts = st.lines[key].slice().sort((a, b) => a[0] - b[0]);
      let path = pts;
      if (pts.length === 1) path = [[0, pts[0][1]], [c.w, pts[0][1]]];
      if (path.length > 1) el('polyline', {points: path.map(q => q.join(',')).join(' '), fill: 'none', stroke: colour,
        'stroke-width': key === 'sediment' ? 3.5 : 2.5, 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none'}, svg);
      st.lines[key].forEach((q, n) => {
        const dot = el('circle', {cx: q[0], cy: q[1], r, fill: colour, stroke: '#fff', 'stroke-width': 1.5, 'vector-effect': 'non-scaling-stroke'}, svg);
        dot.addEventListener('pointerdown', ev => { ev.stopPropagation(); ev.preventDefault(); st.tool = key; drag(q); });
        dot.addEventListener('dblclick', ev => { ev.stopPropagation(); st.lines[key].splice(n, 1); drawMarks(); });
      });
    });
  }

  function toFrame(ev) {
    const m = svg.getScreenCTM().inverse(), c = cell();
    const x = ev.clientX * m.a + ev.clientY * m.c + m.e, y = ev.clientX * m.b + ev.clientY * m.d + m.f;
    return [Math.min(Math.max(x, 0), c.w), Math.min(Math.max(y, 0), c.h)];
  }
  function drag(q) {
    const move = e => { const t = toFrame(e); q[0] = +t[0].toFixed(1); q[1] = +t[1].toFixed(1); drawMarks(); };
    const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); };
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up);
  }
  svg.addEventListener('pointerdown', ev => {
    if (ev.button !== 0) return;
    const t = toFrame(ev);
    const q = [+t[0].toFixed(1), +t[1].toFixed(1)];
    st.lines[st.tool].push(q); drawMarks(); drag(q);
  });

  const start = () => { drawGrid(); drawFrame(); drawMarks(); };
  if (img.complete && img.naturalWidth) start(); else img.addEventListener('load', start);
});

const done = document.getElementById('done'), status = document.getElementById('status');
let confirmed = false;
done.addEventListener('click', async () => {
  const bare = DATA.photos.filter((p, n) => states[n].lines.sediment.length < 2).map(p => p.label);
  if (bare.length && !confirmed) {
    confirmed = true; status.className = 'warn';
    status.textContent = bare.join(', ') + ': nenhuma linha de sedimento marcada. O app vai procurá-la sozinho. Clique de novo para continuar.';
    return;
  }
  done.disabled = true; status.className = ''; status.textContent = 'Enviando...';
  try {
    const res = await fetch('/submit', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({photos: states.map(s => ({index: s.index, cols: s.cols, rows: s.rows, palette: s.palette, lines: s.lines}))})});
    if (!res.ok) throw new Error(await res.text());
    const reply = await res.json();
    if (reply.next) { status.textContent = 'Salvo. Lendo as fotos de novo...'; location.href = reply.next; return; }
    status.textContent = 'Salvo. A análise continua na janela preta. Pode fechar esta aba.';
  } catch (err) {
    done.disabled = false; status.className = 'warn';
    status.textContent = 'Não foi possível enviar as marcações: ' + err.message;
  }
});
</script></body></html>
"""
