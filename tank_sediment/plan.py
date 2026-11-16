"""Top-down plan of the tank with the camera positions.

One piece of JavaScript draws the plan in two places: the placement page,
where a person drags each camera to where the photo was taken, and the
report, where the plan is fixed.
"""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np

COLOURS = ["#1f6fb4", "#d9660a", "#23915a", "#a53a9c", "#b08a00", "#0d8f9c", "#c0392b", "#5b6770"]


def _thumbnail(image: np.ndarray, width: int = 440) -> str:
    scale = width / image.shape[1]
    small = cv2.resize(image, (width, max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def plan_data(photos, start=None, placed=None, notes=None, thumbnails: bool = True) -> dict:
    """Everything the plan needs, as plain data for JSON.

    `photos` are PhotoResult objects. Per photo, `start` gives the angle its
    camera is drawn at (default: the photo's own), `placed` says if that angle
    is settled or still waiting for the person, and `notes` gives a line of
    text about where the angle came from.
    """
    from .report import draw_overlay  # local import: report imports this module

    entries = []
    for i, photo in enumerate(photos):
        if not photo.ok:
            continue
        frac = photo.profile.fraction
        rel = [None if np.isnan(frac[d % 360]) else round(float(frac[d % 360]), 4) for d in range(-90, 91)]
        entry = {
            "index": i,
            "label": f"Foto {i + 1}",
            "name": photo.path.name,
            "colour": COLOURS[len(entries) % len(COLOURS)],
            "azimuth": float(photo.azimuth_deg if start is None else start[i]),
            "placed": True if placed is None else bool(placed[i]),
            "fraction": rel,
            "percent": round(100 * photo.fraction, 1),
            "note": "" if notes is None else (notes[i] or ""),
        }
        if thumbnails:
            first = next(p for p in photo.panels if p.ok)
            entry["thumb"] = _thumbnail(draw_overlay(first, min_width=440))
        entries.append(entry)
    return {"photos": entries}


def plan_script(data: dict, target: str, interactive: bool) -> str:
    """A <script> block that draws the plan into the element with id `target`."""
    payload = json.dumps(data).replace("</", "<\\/")
    call = f"tankPlan(document.getElementById({json.dumps(target)}), {payload}, {json.dumps(interactive)});"
    return f"<script>{PLAN_JS}\n{call}</script>"


PLAN_CSS = """
.plan-wrap{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:18px;align-items:start}
.plan-wrap>div:first-child{position:sticky;top:10px}
@media(max-width:820px){.plan-wrap{grid-template-columns:1fr}.plan-wrap>div:first-child{position:static}}
.plan-svg{width:100%;height:auto;display:block;touch-action:none;user-select:none}
.plan-svg .cam{cursor:grab}.plan-svg .cam:active{cursor:grabbing}
.plan-svg .cam:focus{outline:none}.plan-svg .cam:focus .ring{stroke:#111;stroke-width:3}
.plan-cards{display:flex;flex-direction:column;gap:12px}
.plan-card{border:1px solid var(--line,#dde2e6);border-radius:10px;padding:10px;background:#fff}
.plan-card.waiting{border-color:#d9660a;box-shadow:0 0 0 2px rgba(217,102,10,.18)}
.plan-card h3{margin:0 0 6px;font-size:15px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.plan-card h3 i{width:14px;height:14px;border-radius:50%;display:inline-block;flex:none}
.plan-card h3 small{font-weight:400;color:var(--muted,#5b6770);overflow-wrap:anywhere}
.plan-card img{width:100%;border-radius:6px;display:block}
.plan-row{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:14px;flex-wrap:wrap}
.plan-row input{width:84px;padding:5px 6px;font:inherit;border:1px solid #b9c1c7;border-radius:6px}
.plan-row button{font:inherit;padding:4px 9px;border:1px solid #b9c1c7;border-radius:6px;background:#f5f6f7;cursor:pointer}
.plan-note{color:var(--muted,#5b6770);font-size:13px;margin-top:6px}
.plan-check{margin:10px 0 0;padding:0;list-style:none;font-size:14px}
.plan-check li{padding:5px 0;border-top:1px solid var(--line,#dde2e6)}
.plan-check .bad{color:#a23b00;font-weight:600}
"""

PLAN_JS = r"""
function tankPlan(root, data, interactive) {
  const NS = 'http://www.w3.org/2000/svg';
  const C = 300, RT = 150, RC = 236, BAND = 115;
  const photos = data.photos;
  const el = (name, attrs, parent) => {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  // Angle 0 sits at the bottom of the plan. Angles grow counter-clockwise,
  // so a positive angle is to the right for someone at the bottom facing the tank.
  const pt = (r, az) => {
    const a = (az - 90) * Math.PI / 180;
    return [C + r * Math.cos(a), C - r * Math.sin(a)];
  };
  const norm = az => { let a = ((az + 180) % 360 + 360) % 360 - 180; return Math.round(a); };

  root.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = interactive ? 'plan-wrap' : '';
  root.appendChild(wrap);
  const left = document.createElement('div');
  wrap.appendChild(left);
  const svg = el('svg', {viewBox: '0 0 600 600', class: 'plan-svg', role: 'img',
    'aria-label': 'Planta do tanque vista de cima, com as posições da câmera'}, null);
  left.appendChild(svg);
  el('circle', {cx: C, cy: C, r: RT, fill: '#eef1f3', stroke: '#5b6770', 'stroke-width': 3}, svg);
  const tag = el('text', {x: C, y: C + 5, 'text-anchor': 'middle', 'font-size': 15, fill: '#5b6770'}, svg);
  tag.textContent = 'tanque, visto de cima';
  const bands = el('g', {}, svg), sights = el('g', {}, svg), cams = el('g', {}, svg);
  const check = document.createElement('ul');
  check.className = 'plan-check';
  left.appendChild(check);

  const inputs = [], cards = [];

  function arcRange(p) {
    let lo = null, hi = null;
    p.fraction.forEach((f, i) => { if (f !== null) { if (lo === null) lo = i - 90; hi = i - 90; } });
    return [lo, hi];
  }

  function draw() {
    bands.innerHTML = ''; sights.innerHTML = ''; cams.innerHTML = '';
    photos.forEach((p, n) => {
      const [lo, hi] = arcRange(p);
      if (lo !== null) {
        const outer = [], inner = [];
        for (let d = lo; d <= hi; d++) {
          const f = p.fraction[d + 90];
          if (f === null) continue;
          outer.push(pt(RT, p.azimuth + d));
          inner.push(pt(RT - BAND * f, p.azimuth + d));
        }
        const path = 'M' + outer.concat(inner.reverse()).map(q => q[0].toFixed(1) + ',' + q[1].toFixed(1)).join('L') + 'Z';
        const band = el('path', {d: path, fill: p.colour, 'fill-opacity': 0.5, stroke: p.colour, 'stroke-width': 1.5}, bands);
        el('title', {}, band).textContent = p.label + ': sedimento ao longo da parede que ela mostra (mais grosso = mais alto)';
        const cam = pt(RC, p.azimuth);
        [lo, hi].forEach(d => {
          const w = pt(RT, p.azimuth + d);
          el('line', {x1: cam[0], y1: cam[1], x2: w[0], y2: w[1], stroke: p.colour, 'stroke-width': 1.2,
            'stroke-dasharray': '5 4', opacity: 0.8}, sights);
        });
      }
      const [x, y] = pt(RC, p.azimuth);
      const g = el('g', {class: interactive ? 'cam' : '', transform: 'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ')'}, cams);
      if (interactive) {
        g.setAttribute('tabindex', '0');
        g.setAttribute('role', 'slider');
        g.setAttribute('aria-label', p.label + ': posição da câmera em graus');
        g.setAttribute('aria-valuenow', norm(p.azimuth));
        g.addEventListener('pointerdown', ev => startDrag(ev, n, g));
        g.addEventListener('keydown', ev => {
          const step = ev.shiftKey ? 10 : 1;
          if (ev.key === 'ArrowRight' || ev.key === 'ArrowUp') { move(n, p.azimuth + step, true); ev.preventDefault(); }
          if (ev.key === 'ArrowLeft' || ev.key === 'ArrowDown') { move(n, p.azimuth - step, true); ev.preventDefault(); }
        });
      }
      el('circle', {class: 'ring', r: 19, fill: p.colour, stroke: '#fff', 'stroke-width': 2.5}, g);
      const t = el('text', {y: 6, 'text-anchor': 'middle', 'font-size': 17, 'font-weight': 700, fill: '#fff',
        'pointer-events': 'none'}, g);
      t.textContent = String(p.index + 1);
      const [lx, ly] = pt(RC + 38, p.azimuth);
      const lab = el('text', {x: lx, y: ly + 5, 'text-anchor': 'middle', 'font-size': 14, fill: '#1c2329'}, cams);
      lab.textContent = norm(p.azimuth) + '°';
    });
    drawCheck();
    inputs.forEach((inp, n) => { if (document.activeElement !== inp) inp.value = norm(photos[n].azimuth); });
    cards.forEach((c, n) => c.classList.toggle('waiting', !photos[n].placed));
  }

  // Where two photos show the same wall, their sediment lines have to agree.
  function drawCheck() {
    check.innerHTML = '';
    const wall = photos.map(p => {
      const w = new Array(360).fill(null);
      p.fraction.forEach((f, i) => { if (f !== null) w[(((Math.round(p.azimuth) + i - 90) % 360) + 360) % 360] = f; });
      return w;
    });
    for (let a = 0; a < photos.length; a++) for (let b = a + 1; b < photos.length; b++) {
      let n = 0, sq = 0;
      for (let k = 0; k < 360; k++) if (wall[a][k] !== null && wall[b][k] !== null) { n++; sq += (wall[a][k] - wall[b][k]) ** 2; }
      const li = document.createElement('li');
      const pair = photos[a].label + ' e ' + photos[b].label;
      if (n < 5) li.textContent = pair + ' mostram partes diferentes da parede.';
      else {
        const gap = 100 * Math.sqrt(sq / n);
        li.textContent = pair + ' têm ' + n + '° de parede em comum. As linhas de sedimento diferem ' + gap.toFixed(1).replace('.', ',') + ' pontos ali.';
        if (gap > 5) { li.className = 'bad'; li.textContent += ' Isso não combina bem com um único tanque.'; }
      }
      check.appendChild(li);
    }
  }

  function move(n, az, fromUser) {
    photos[n].azimuth = norm(az);
    if (fromUser) photos[n].placed = true;
    draw();
    if (fromUser) { const g = cams.querySelectorAll('g.cam')[n]; if (g && document.activeElement !== inputs[n]) g.focus(); }
  }

  function startDrag(ev, n, g) {
    ev.preventDefault();
    const onMove = e => {
      const m = svg.getScreenCTM().inverse();
      const x = e.clientX * m.a + e.clientY * m.c + m.e, y = e.clientX * m.b + e.clientY * m.d + m.f;
      photos[n].azimuth = norm(Math.atan2(-(y - C), x - C) * 180 / Math.PI + 90);
      photos[n].placed = true;
      draw();
    };
    const onUp = () => { window.removeEventListener('pointermove', onMove); window.removeEventListener('pointerup', onUp); };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }

  if (interactive) {
    const right = document.createElement('div');
    right.className = 'plan-cards';
    wrap.appendChild(right);
    photos.forEach((p, n) => {
      const card = document.createElement('div');
      card.className = 'plan-card';
      const h = document.createElement('h3');
      const dot = document.createElement('i'); dot.style.background = p.colour;
      const name = document.createElement('small'); name.textContent = p.name;
      h.append(dot, document.createTextNode(p.label), name);
      card.appendChild(h);
      if (p.thumb) { const img = document.createElement('img'); img.src = p.thumb; img.alt = p.label + ' com as linhas encontradas'; card.appendChild(img); }
      const row = document.createElement('div'); row.className = 'plan-row';
      const lab = document.createElement('label'); lab.textContent = 'Câmera em ';
      const inp = document.createElement('input');
      inp.type = 'number'; inp.min = -180; inp.max = 180; inp.step = 1; inp.value = norm(p.azimuth);
      inp.setAttribute('aria-label', p.label + ': posição da câmera em graus');
      inp.addEventListener('input', () => { if (inp.value !== '' && !isNaN(+inp.value)) move(n, +inp.value, true); });
      lab.appendChild(inp); lab.appendChild(document.createTextNode(' °'));
      row.appendChild(lab);
      [[-15, '↻ 15°'], [15, '↺ 15°']].forEach(([step, text]) => {
        const b = document.createElement('button'); b.type = 'button'; b.textContent = text;
        b.addEventListener('click', () => move(n, photos[n].azimuth + step, true));
        row.appendChild(b);
      });
      const pct = document.createElement('span'); pct.textContent = 'sedimento ' + String(p.percent).replace('.', ',') + '%';
      row.appendChild(pct);
      card.appendChild(row);
      if (p.note) { const note = document.createElement('div'); note.className = 'plan-note'; note.textContent = p.note; card.appendChild(note); }
      right.appendChild(card);
      inputs.push(inp); cards.push(card);
    });
  }
  draw();
  return { azimuths: () => photos.map(p => ({index: p.index, azimuth: norm(p.azimuth)})),
           unplaced: () => photos.filter(p => !p.placed).map(p => p.label) };
}
"""
