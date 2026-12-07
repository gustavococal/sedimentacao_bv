"""Overlay images, JSON results and the HTML report (in Portuguese)."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np

from .analysis import PanelResult, PhotoResult
from .geometry import N_BINS
from .model3d import TankModel
from .plan import PLAN_CSS, plan_data, plan_script
from .storage import MODEL_FILE, MODEL_PAGE, OVERLAY_PREFIX, REPORT_FILE, RESULTS_FILE, fmt_datetime, now_iso
from .text import fmt, fmt_g, signed_angle

GREEN, RED, BLUE = (80, 220, 80), (40, 40, 235), (235, 150, 40)  # BGR


def draw_overlay(pr: PanelResult, min_width: int = 760) -> np.ndarray:
    """Draw the detected wall lines on one frame."""
    k = max(1, int(np.ceil(min_width / pr.image.shape[1])))
    img = cv2.resize(pr.image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    if not pr.ok:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 34), (0, 0, 0), -1)
        cv2.putText(img, "sem leitura", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2, cv2.LINE_AA)
        return img

    d = pr.detection
    xs = (d.x + 0.5) * k

    def pts(y: np.ndarray) -> np.ndarray:
        return np.column_stack([xs, (y + 0.5) * k]).astype(np.int32)

    # tint the sediment band
    tint = img.copy()
    band = np.vstack([pts(d.interface), pts(d.bottom)[::-1]])
    cv2.fillPoly(tint, [band], (30, 140, 255))
    img = cv2.addWeighted(tint, 0.28, img, 0.72, 0)

    for y in d.upper_lines:
        ok = ~np.isnan(y)
        cv2.polylines(img, [np.column_stack([xs[ok], (y[ok] + 0.5) * k]).astype(np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.polylines(img, [pts(d.top)], False, GREEN, 2, cv2.LINE_AA)
    cv2.polylines(img, [pts(d.bottom)], False, BLUE, 2, cv2.LINE_AA)
    cv2.polylines(img, [pts(d.interface)], False, RED, 3, cv2.LINE_AA)

    label = f"sedimento {fmt(100 * pr.fraction, 1)}% da altura  ({pr.palette.get('palette', '?')})"
    if d.liquid_level is not None:
        label = f"enchimento {fmt(100 * d.liquid_level, 1)}%  " + label
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    y0 = img.shape[0] - 12
    cv2.rectangle(img, (6, y0 - th - 10), (16 + tw, y0 + 6), (0, 0, 0), -1)
    cv2.putText(img, label, (11, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def photo_overlay(photo: PhotoResult) -> np.ndarray:
    """Overlay for a whole file. Frames of a montage sit in a two-column grid."""
    tiles = [draw_overlay(p, 760 if len(photo.panels) == 1 else 560) for p in photo.panels]
    if len(tiles) == 1:
        return tiles[0]
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    if len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], 255))
    gap = np.full((h, 8, 3), 255, np.uint8)
    rows = [np.hstack([tiles[i], gap, tiles[i + 1]]) for i in range(0, len(tiles), 2)]
    vgap = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
    out = rows[0]
    for r in rows[1:]:
        out = np.vstack([out, vgap, r])
    return out


def results_dict(photos: list[PhotoResult], model: TankModel) -> dict:
    """Everything the run measured, ready for json.dump."""
    out = {"tank": model.summary(), "photos": []}
    for photo in photos:
        entry = {
            "file": str(photo.path),
            "camera_azimuth_deg": photo.azimuth_deg,
            "camera_azimuth_source": photo.azimuth_source,
            "ok": photo.ok,
            "frames": [],
        }
        if photo.ok:
            entry["sediment_pct_of_shell_height"] = round(100 * photo.fraction, 1)
            entry["frame_disagreement_pct_points"] = round(100 * photo.spread, 1)
            entry["wall_measured_deg"] = int((~np.isnan(photo.profile.fraction)).sum())
            if photo.liquid_level is not None:
                entry["liquid_surface_pct_of_shell_height"] = round(100 * photo.liquid_level, 1)
        for p in photo.panels:
            frame = {"index": p.panel.index, "palette": p.palette.get("palette"), "ok": p.ok}
            if p.ok:
                d = p.detection
                frame.update(
                    sediment_pct_of_shell_height=round(100 * p.fraction, 1),
                    liquid_zone="mais quente que o sedimento" if d.polarity > 0 else "mais frio que o sedimento",
                    line_contrast=round(d.contrast, 3),
                    contrast_to_noise=round(d.contrast / max(d.noise, 1e-4), 1),
                    columns=[int(d.x[0]), int(d.x[-1])],
                    tank_axis=p.axis.method,
                    camera_distance_over_radius=None if p.axis.distance_ratio is None else round(p.axis.distance_ratio, 2),
                    notes=d.notes,
                )
            else:
                frame["error"] = p.error
            if "warning" in p.palette:
                frame["palette_warning"] = p.palette["warning"]
            entry["frames"].append(frame)
        out["photos"].append(entry)
    out["wall_profile"] = {
        "angle_deg": list(range(N_BINS)),
        "sediment_height_m": [round(float(v), 3) for v in model.wall_height],
        "measured": [bool(v) for v in model.measured],
    }
    return out


def _image_data_uri(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def profile_figure(photos: list[PhotoResult], model: TankModel):
    """Sediment height around the wall, unrolled."""
    import plotly.graph_objects as go

    angle = np.arange(N_BINS)
    fig = go.Figure()
    for i, photo in enumerate(p for p in photos if p.ok):
        fig.add_trace(
            go.Scatter(x=angle, y=photo.wall_profile.fraction * model.height, mode="lines",
                       line=dict(width=1.5), name=f"Foto {i + 1}", connectgaps=False)
        )
    fig.add_trace(
        go.Scatter(x=angle, y=np.where(model.measured, model.wall_height, np.nan), mode="lines",
                   line=dict(color="#e4002b", width=4), name="Medido", connectgaps=False)
    )
    fig.add_trace(
        go.Scatter(x=angle, y=np.where(~model.measured, model.wall_height, np.nan), mode="lines",
                   line=dict(color="#e4002b", width=2, dash="dot"), name="Estimado", connectgaps=False)
    )
    fig.update_layout(
        xaxis=dict(title="Ângulo em volta do tanque (graus)", range=[0, 359], dtick=45),
        yaxis=dict(title="Altura do sedimento na parede (m)", range=[0, model.height]),
        separators=",.",
        height=320, margin=dict(l=60, r=20, t=20, b=50), legend=dict(orientation="h", y=1.12),
        template="plotly_white",
    )
    return fig


_CSS = """
:root{--ink:#1c2329;--muted:#5b6770;--line:#dde2e6;--bg:#f5f6f7;--card:#fff;--accent:#8a5a2b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px}
.sub{color:var(--muted);margin:0 0 20px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media(max-width:640px){.tiles{grid-template-columns:repeat(2,1fr)}}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:26px;line-height:1.2}
.tile span{color:var(--muted);font-size:13px}
.tile.key b{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;overflow:hidden}
img{max-width:100%;height:auto;border-radius:6px;display:block}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:10px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}
td:nth-child(-n+2){white-space:nowrap}
.warn{color:#a23b00}
ul{margin:6px 0 0 18px;padding:0}
.legend span{display:inline-block;margin-right:16px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:18px;height:4px;vertical-align:middle;margin-right:6px;border-radius:2px}
.plan-static{display:grid;grid-template-columns:minmax(0,440px) minmax(0,1fr);gap:20px;align-items:center}
@media(max-width:760px){.plan-static{grid-template-columns:1fr}}
""" + PLAN_CSS


_angle = signed_angle


def _positions_section(photos: list[PhotoResult]) -> list[str]:
    """Plan of the tank with the cameras, for runs with more than one photo."""
    usable = [(i, p) for i, p in enumerate(photos) if p.ok]
    if len(usable) < 2:
        return []
    rows = "".join(
        f"<tr><td>Foto {i + 1}</td><td>{html.escape(p.path.name)}</td><td>{_angle(p.azimuth_deg)}</td>"
        f"<td>{html.escape(p.azimuth_source)}</td></tr>"
        for i, p in usable
    )
    return [
        "<h2>Posições da câmera</h2><div class='card'><div class='plan-static'><div id='plan'></div>",
        "<div><p style='margin-top:0'>Vista de cima. Cada faixa colorida é o sedimento que uma foto mostra na parede. "
        "Faixa mais grossa quer dizer camada mais alta. Fotos da mesma parte da parede devem concordar.</p>",
        f"<table><tr><th>Foto</th><th>Arquivo</th><th>Ângulo</th><th>Origem</th></tr>{rows}</table></div></div>",
        plan_script(plan_data(photos, thumbnails=False), "plan", False),
        "</div>",
    ]


def _run_heading(run: dict | None) -> tuple[str, str]:
    """Title and the start of the subtitle: which tank, and when the analysis ran."""
    run = run or {}
    name = run.get("tank_name")
    name = name.strip() if isinstance(name, str) else ""
    when = fmt_datetime(run.get("created"))
    title = f"Relatório de sedimento: {html.escape(name)}" if name else "Relatório de sedimento do tanque"
    return title, (f"Análise de {when}. " if when else "")


def write_report(path: str | Path, photos: list[PhotoResult], model: TankModel, plotly_js: str = "inline",
                 run: dict | None = None) -> None:
    """Write a self-contained HTML report. run, as in write_outputs, names the tank and the date."""
    s = model.summary()
    title, when = _run_heading(run)
    if any(p.ok and p.liquid_level is not None for p in photos):
        fill_source = "linha de nível lida nas fotos"
    elif s["fill_pct_of_shell_height"] >= 99.95:
        fill_source = "nenhuma linha de nível encontrada, tanque considerado cheio"
    else:
        fill_source = "nível digitado"
    fig3d = model.figure()
    parts = [
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{title}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{title}</h1>",
        f"<p class='sub'>{when}Tanque de {fmt_g(s['diameter_m'])} m de diâmetro × {fmt_g(s['shell_height_m'])} m de altura do costado, "
        f"nível do líquido a {fmt_g(s['fill_height_m'])} m. {len([p for p in photos if p.ok])} foto(s) usada(s).</p>",
        "<div class='tiles'>",
        f"<div class='tile key'><b>{fmt(s['sediment_pct_of_contents'], 1)}%</b><span>sedimento, parte do conteúdo do tanque</span></div>",
        f"<div class='tile'><b>{fmt(s['liquid_pct_of_contents'], 1)}%</b><span>líquido, parte do conteúdo do tanque</span></div>",
        f"<div class='tile'><b>{fmt(s['sediment_volume_m3'], 1)} m³</b><span>volume de sedimento</span></div>",
        f"<div class='tile'><b>{fmt(s['liquid_volume_m3'], 1)} m³</b><span>volume de líquido</span></div>",
        f"<div class='tile'><b>{fmt(s['sediment_height_mean_m'], 2)} m</b><span>altura média do sedimento "
        f"(medida entre {fmt(s['sediment_height_min_m'], 2)} e {fmt(s['sediment_height_max_m'], 2)} m)</span></div>",
        f"<div class='tile'><b>{s['fill_pct_of_shell_height']:.0f}%</b><span>enchimento: líquido a "
        f"{fmt_g(s['fill_height_m'])} m de {fmt_g(s['shell_height_m'])} m ({fill_source})</span></div>",
        f"<div class='tile'><b>{fmt(s['sediment_pct_of_capacity'], 1)}%</b><span>sedimento, parte do tanque inteiro</span></div>",
        f"<div class='tile'><b>{s['wall_measured_deg']}°</b><span>da parede vistos nas fotos, de 360°</span></div>",
        "</div>",
        "<h2>Modelo 3D</h2><div class='card'>",
        fig3d.to_html(full_html=False, include_plotlyjs=plotly_js, config={"displaylogo": False}),
        "</div>",
        *_positions_section(photos),
        "<h2>Altura do sedimento em volta da parede</h2><div class='card'>",
        profile_figure(photos, model).to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False}),
        "</div>",
        "<h2>Detecção em cada foto</h2>",
        "<p class='legend'><span><i style='background:#50dc50'></i>borda (topo do costado)</span>"
        "<span><i style='background:#00e5ff'></i>linha de nível, se o tanque não estiver cheio</span>"
        "<span><i style='background:#eb2828'></i>linha de sedimento</span>"
        "<span><i style='background:#2896eb'></i>base do costado</span></p>",
    ]
    for i, photo in enumerate(photos, 1):
        parts.append(f"<div class='card' style='margin-bottom:16px'><b>Foto {i}: {html.escape(photo.path.name)}</b>")
        if photo.ok:
            parts.append(
                f" &nbsp; sedimento a {fmt(100 * photo.fraction, 1)}% da altura do costado, câmera em {_angle(photo.azimuth_deg)}"
            )
        parts.append(f"<img alt='Linhas encontradas na foto {i}' src='{_image_data_uri(photo_overlay(photo))}' style='margin-top:10px'>")
        parts.append("<table><tr><th>Imagem</th><th>Paleta</th><th>Sedimento, % da altura do costado</th>"
                     "<th>Contraste da linha / ruído</th><th>Observações</th></tr>")
        for p in photo.panels:
            if p.ok:
                d = p.detection
                notes = "; ".join(d.notes + ([p.palette["warning"]] if "warning" in p.palette else [])) or "nenhuma"
                parts.append(
                    f"<tr><td>{p.panel.index + 1}</td><td>{html.escape(str(p.palette.get('palette')))}</td>"
                    f"<td>{fmt(100 * p.fraction, 1)}</td><td>{d.contrast / max(d.noise, 1e-4):.0f}×</td>"
                    f"<td>{html.escape(notes)}</td></tr>"
                )
            else:
                parts.append(
                    f"<tr><td>{p.panel.index + 1}</td><td>{html.escape(str(p.palette.get('palette')))}</td>"
                    f"<td colspan='3' class='warn'>{html.escape(p.error or 'falhou')}</td></tr>"
                )
        parts.append("</table></div>")
    parts += [
        "<h2>Como ler estes números</h2><div class='card'><ul>",
        "<li>A câmera vê o sedimento só onde ele encosta na parede. No meio do tanque o modelo "
        "usa a superfície mais lisa que passa pelas alturas medidas na parede.</li>",
        "<li>A parte da parede que nenhuma foto mostrou recebe a média da parede medida (linha vermelha pontilhada). "
        "Fotos de mais lados reduzem essa estimativa.</li>",
        "<li>O app procura uma linha de nível acima da linha de sedimento. Se encontrar, o líquido vai até "
        "essa linha. Se não encontrar, o tanque conta como cheio, a menos que um nível tenha sido digitado.</li>",
        "<li>Confira as linhas nas fotos acima. As linhas verde e azul precisam ficar na borda e na base do costado "
        "para a porcentagem valer.</li>",
        "</ul></div></main></body></html>",
    ]
    Path(path).write_text("".join(parts), encoding="utf-8")


def write_outputs(out_dir: str | Path, photos: list[PhotoResult], model: TankModel, report: bool = True,
                  plotly_js: str = "inline", run: dict | None = None) -> dict[str, Path]:
    """Write overlays, resultados.json, the OBJ model and the HTML report.

    run says which tank and when: {"created", "tank_id", "tank_name",
    "app_version"} (storage.run_metadata builds it). It goes into the results
    file under "run", with missing keys filled in, and names the tank in the report.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for i, photo in enumerate(photos, 1):
        p = out / f"{OVERLAY_PREFIX}{i}_{photo.path.stem}.png"
        # Encode in memory and let Python write the file: on Windows cv2.imwrite opens the path through
        # the ANSI code page and silently writes nothing under a folder such as "Área de Trabalho".
        ok, buf = cv2.imencode(".png", photo_overlay(photo))
        if ok:
            p.write_bytes(buf.tobytes())
            written[f"overlay_{i}"] = p
    data = results_dict(photos, model)
    if run is not None:
        from . import __version__

        run = {"created": now_iso(), "tank_id": None, "tank_name": None, "app_version": __version__, **run}
        data = {"run": run, **data}
    written["results"] = out / RESULTS_FILE
    written["results"].write_text(json.dumps(data, indent=2), encoding="utf-8")
    written["model_obj"] = out / MODEL_FILE
    model.write_obj(written["model_obj"])
    written["model_html"] = out / MODEL_PAGE
    model.figure("Modelo de sedimento do tanque").write_html(str(written["model_html"]), include_plotlyjs=plotly_js)
    if report:
        written["report"] = out / REPORT_FILE
        write_report(written["report"], photos, model, plotly_js, run=run)
    return written
