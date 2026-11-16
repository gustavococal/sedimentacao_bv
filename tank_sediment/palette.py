"""Convert a false-colour or greyscale thermal frame into a scalar heat map.

Thermal cameras bake a palette into the exported picture. Every later step
works on one number per pixel (0 = coldest, 1 = hottest), so the palette has
to be undone first.
"""

from __future__ import annotations

import cv2
import numpy as np

_CV_MAPS = {
    "rainbow": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "lava": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
    "hot": cv2.COLORMAP_HOT,
}

# Approximate "ironbow" palette used by many handheld cameras (RGB stops).
_IRONBOW_STOPS = [
    (0.00, (0, 0, 0)),
    (0.12, (32, 0, 110)),
    (0.30, (140, 0, 160)),
    (0.50, (215, 50, 90)),
    (0.68, (245, 130, 20)),
    (0.85, (255, 210, 40)),
    (1.00, (255, 255, 255)),
]

GREY_PALETTES = ("white-hot", "black-hot")
PALETTE_CHOICES = ("auto",) + GREY_PALETTES + tuple(_CV_MAPS) + ("ironbow",)


def _lut(name: str) -> np.ndarray:
    """256 x 3 BGR lookup table, cold to hot."""
    if name == "ironbow":
        pos = np.array([p for p, _ in _IRONBOW_STOPS])
        rgb = np.array([c for _, c in _IRONBOW_STOPS], dtype=np.float32)
        t = np.linspace(0, 1, 256)
        out = np.stack([np.interp(t, pos, rgb[:, c]) for c in (2, 1, 0)], axis=1)
        return out.astype(np.float32)
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(ramp, _CV_MAPS[name]).reshape(256, 3).astype(np.float32)


def _nearest_index(pixels: np.ndarray, lut: np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Index of the closest palette colour for each pixel, plus its distance."""
    idx = np.empty(len(pixels), dtype=np.int32)
    dist = np.empty(len(pixels), dtype=np.float32)
    lut_sq = (lut**2).sum(axis=1)
    for s in range(0, len(pixels), chunk):
        p = pixels[s : s + chunk]
        d2 = (p**2).sum(axis=1)[:, None] - 2.0 * p @ lut.T + lut_sq[None, :]
        i = d2.argmin(axis=1)
        idx[s : s + chunk] = i
        dist[s : s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(p)), i], 0.0))
    return idx, dist


def _is_greyscale(bgr: np.ndarray) -> bool:
    spread = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    return float(np.percentile(spread, 95)) < 24


def _sky_is_bright(gray: np.ndarray) -> bool:
    """Outdoors the sky is the coldest thing in frame and sits at the top."""
    h = gray.shape[0]
    top = gray[: max(2, h // 8)]
    return float(np.median(top)) > float(np.median(gray))


def to_thermal(bgr: np.ndarray, palette: str = "auto") -> tuple[np.ndarray, dict]:
    """Return (heat map as float32 in [0, 1], info about the palette used)."""
    if palette not in PALETTE_CHOICES:
        raise ValueError(f"Paleta desconhecida '{palette}'. Escolha entre {PALETTE_CHOICES}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    info: dict = {"requested": palette}

    if palette == "auto" and _is_greyscale(bgr):
        palette = "black-hot" if _sky_is_bright(gray) else "white-hot"
        info["detected"] = palette

    if palette == "white-hot":
        info["palette"] = palette
        return gray, info
    if palette == "black-hot":
        info["palette"] = palette
        return 1.0 - gray, info

    pixels = bgr.reshape(-1, 3).astype(np.float32)
    candidates = [palette] if palette != "auto" else list(_CV_MAPS) + ["ironbow"]

    if len(candidates) > 1:
        rng = np.random.default_rng(0)
        sample = pixels[rng.choice(len(pixels), size=min(6000, len(pixels)), replace=False)]
        scores = {name: float(_nearest_index(sample, _lut(name))[1].mean()) for name in candidates}
        palette = min(scores, key=scores.get)
        info["detected"] = palette
        info["fit_error"] = {k: round(v, 1) for k, v in sorted(scores.items(), key=lambda kv: kv[1])}

    idx, dist = _nearest_index(pixels, _lut(palette))
    info["palette"] = palette
    info["mean_colour_error"] = round(float(dist.mean()), 1)
    if info["mean_colour_error"] > 30:
        # No known palette explains the colours. Brightness is the best guess left.
        info["palette"] = "luminance-fallback"
        info["warning"] = (
            "As cores não batem com nenhuma paleta conhecida. O app usou o brilho no lugar. "
            "Exporte a foto em tons de cinza (white-hot) para uma leitura confiável."
        )
        return gray, info

    thermal = (idx.astype(np.float32) / 255.0).reshape(bgr.shape[:2])
    # Compression speckle lands on the wrong palette entry now and then.
    thermal = cv2.medianBlur((thermal * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
    return thermal, info
