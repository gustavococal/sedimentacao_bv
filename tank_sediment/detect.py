"""Computer vision: find the tank wall and the sediment line in a heat map.

The detector looks for three curves that run across the tank wall:

    top        where the shell meets the sky
    interface  where the wall temperature steps between liquid and sediment
    bottom     where the shell meets the ground

Sediment and liquid store heat differently, so the wall shows a temperature
step at the level where one gives way to the other. A step filter turns that
into a ridge, and a dynamic-programming pass traces the ridge across the wall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


class DetectionError(RuntimeError):
    """Raised when the tank or the sediment line cannot be found."""


@dataclass
class DetectParams:
    min_contrast: float = 0.08  # smallest step that counts, as a share of the thermal range
    step_scale: float = 0.035  # step filter half-height, as a share of image height
    min_run: float = 0.15  # the sediment line must span this share of image width
    skip_lines: int = 0  # thermal lines above the sediment line to ignore (e.g. liquid surface)
    top_line: list[tuple[float, float]] | None = None  # manual override, working pixels
    bottom_line: list[tuple[float, float]] | None = None
    interface_line: list[tuple[float, float]] | None = None  # rough hand-drawn sediment line, snapped to the step
    fill_line: list[tuple[float, float]] | None = None  # rough hand-drawn liquid surface, snapped to the step
    find_fill: bool = True  # look for the liquid surface above the sediment line


@dataclass
class EdgeLine:
    """A near-vertical line, x = slope * y + intercept."""

    slope: float
    intercept: float
    strength: float

    def x_at(self, y: float | np.ndarray) -> float | np.ndarray:
        return self.slope * y + self.intercept


@dataclass
class WallDetection:
    x: np.ndarray  # columns covered by the tank wall
    top: np.ndarray  # y of the shell top at each column
    skyline: np.ndarray  # unsmoothed top of the warm body at each column
    interface: np.ndarray  # y of the sediment line
    bottom: np.ndarray  # y of the shell base
    valid: np.ndarray  # columns with a trustworthy reading
    polarity: int  # +1 liquid zone hotter than sediment zone, -1 colder
    contrast: float  # step height at the sediment line, share of thermal range
    noise: float  # step-filter noise inside the liquid zone, same units
    left_edge: EdgeLine | None = None
    right_edge: EdgeLine | None = None
    upper_lines: list[np.ndarray] = field(default_factory=list)  # lines above the sediment line (y per column). The last is the fill line
    shape: tuple[int, int] = (0, 0)
    notes: list[str] = field(default_factory=list)  # messages for the person, in Portuguese
    hand_marked: bool = False  # the person drew at least one of the lines
    outline_doubt: bool = False  # rim or base uncertain
    fill_doubt: bool = False  # the upper of two lines may be the fill line

    @property
    def fraction(self) -> np.ndarray:
        """Sediment height over shell height at each column."""
        span = np.maximum(self.bottom - self.top, 1e-6)
        return np.clip((self.bottom - self.interface) / span, 0.0, 1.0)

    @property
    def liquid_level(self) -> float | None:
        """Liquid surface height over shell height, when that line was traced."""
        if not self.upper_lines:
            return None
        line = self.upper_lines[-1]
        ok = self.valid & ~np.isnan(line)
        if not ok.any():
            return None
        span = np.maximum(self.bottom - self.top, 1e-6)
        return float(np.clip(np.median(((self.bottom - line) / span)[ok]), 0.0, 1.0))


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _odd(n: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(n)))
    return n if n % 2 else n + 1


def _running_median(v: np.ndarray, window: int) -> np.ndarray:
    window = _odd(window)
    half = window // 2
    padded = np.pad(v, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def _moving_average(v: np.ndarray, window: int) -> np.ndarray:
    window = _odd(window)
    half = window // 2
    padded = np.pad(v, half, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _polyline(points: list[tuple[float, float]], xs: np.ndarray) -> np.ndarray:
    """Evaluate a user-drawn line at the given columns."""
    pts = np.array(sorted(points), dtype=float)
    if len(pts) >= 3:
        return np.polyval(np.polyfit(pts[:, 0], pts[:, 1], 2), xs)
    if len(pts) == 2:
        return np.polyval(np.polyfit(pts[:, 0], pts[:, 1], 1), xs)
    return np.full(xs.shape, pts[0, 1])


def step_response(T: np.ndarray, half: int, width: int) -> np.ndarray:
    """Mean of the `half` rows above each pixel minus the mean of those below.

    Positive where the image is hotter above than below. Averaging over
    `width` columns suppresses vertical streaks such as plate seams.
    """
    h = T.shape[0]
    smooth = cv2.blur(T, (_odd(width), 1), borderType=cv2.BORDER_REPLICATE)
    padded = np.pad(smooth, ((half, half), (0, 0)), mode="edge").astype(np.float64)
    csum = np.vstack([np.zeros((1, T.shape[1])), np.cumsum(padded, axis=0)])
    ys = np.arange(h) + half  # row y of the image sits at index y + half of the padded array
    above = (csum[ys] - csum[ys - half]) / half
    below = (csum[ys + half] - csum[ys]) / half
    return (above - below).astype(np.float32)


def _next_peak(profile: np.ndarray, start: int, stop: int, tau: float, valley: bool = False) -> int:
    """First local peak of `profile` at or above `tau`, searching downward.

    The search first leaves whatever edge it starts on, so the edge that
    bounds the region above is never returned. With `valley` set, a dip
    followed by a clear rise also counts as having left that edge. This
    separates two edges that sit close together, such as a thin sediment
    band above the tank base.
    """
    y = start
    low = np.inf
    while y < stop:
        v = profile[y]
        low = min(low, v)
        if v < 0.5 * tau or (valley and v >= low + 0.35 * tau):
            break
        y += 1
    while y < stop and profile[y] < tau:
        y += 1
    if y >= stop:
        return -1
    # `stop` limits where a peak may begin. The climb to its crest may pass it.
    while y + 1 < len(profile) and profile[y + 1] >= profile[y]:
        y += 1
    return y


def _fit_quadratic_ransac(x: np.ndarray, y: np.ndarray, tol: float, iters: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Robust quadratic fit. Returns (coefficients, inlier mask)."""
    rng = np.random.default_rng(0)
    xm, xs = x.mean(), max(np.ptp(x), 1.0)
    u = (x - xm) / xs
    best_mask, best_count = np.ones(len(x), bool), -1
    if len(x) >= 6:
        for _ in range(iters):
            pick = rng.choice(len(x), 3, replace=False)
            if np.ptp(u[pick]) < 0.25:
                continue
            coef = np.polyfit(u[pick], y[pick], 2)
            if abs(coef[0]) > 0.6 * np.ptp(y) + 8 * tol:
                continue
            mask = np.abs(np.polyval(coef, u) - y) <= tol
            if mask.sum() > best_count:
                best_count, best_mask = int(mask.sum()), mask
    degree = 2 if best_mask.sum() >= 6 else 1
    coef = np.polyfit(u[best_mask], y[best_mask], degree)
    coef = np.r_[np.zeros(3 - len(coef)), coef]
    # express in original x
    a, b, c = coef
    full = np.array([a / xs**2, b / xs - 2 * a * xm / xs**2, a * xm**2 / xs**2 - b * xm / xs + c])
    return full, best_mask


# --------------------------------------------------------------------------
# pipeline stages
# --------------------------------------------------------------------------

def _sky_boundary(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top row of the main warm body (tank plus ground) in each column."""
    h, w = T.shape
    img8 = np.clip(T * 255, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(img8, 0, 255, cv2.THRESH_OTSU)
    warm = (img8 > thr).astype(np.uint8)
    k = _odd(0.016 * min(h, w))
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(warm)
    if n < 2:
        raise DetectionError("Nenhum objeto quente se destaca do fundo.")
    main = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    top0 = np.where(main.any(axis=0), main.argmax(axis=0), -1)
    return top0, main


def _trace_line(
    D: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    tau: float,
    top0: np.ndarray,
    min_run: float,
) -> tuple[int, int, np.ndarray, int] | None:
    """Find one coherent thermal line below `start`.

    Returns (first column, last column, y per column inside that span, sign)
    or None when no line spans enough of the image.
    """
    h, w = D.shape
    absD = np.abs(D)
    yi = np.full(w, -1, dtype=int)
    sign = np.zeros(w, dtype=int)
    for x in range(w):
        if start[x] < 0:
            continue
        y = _next_peak(absD[:, x], int(start[x]), int(stop[x]), tau)
        if y >= 0:
            yi[x] = y
            sign[x] = 1 if D[y, x] > 0 else -1

    jump = max(3.0, 0.012 * h)
    top_jump = 0.06 * h
    min_seg = max(4, int(0.015 * w))
    max_gap = max(8, int(0.10 * w))

    # maximal runs of columns whose candidates join smoothly
    segs: list[list[int]] = []
    for x in range(w):
        if yi[x] < 0:
            continue
        joins = (
            segs
            and segs[-1][1] == x - 1
            and abs(yi[x] - yi[x - 1]) <= jump
            and sign[x] == sign[x - 1]
            and abs(top0[x] - top0[x - 1]) <= top_jump
        )
        if joins:
            segs[-1][1] = x
        else:
            segs.append([x, x])
    segs = [s for s in segs if s[1] - s[0] + 1 >= min_seg]
    if not segs:
        return None

    # Bridge short gaps (pipes, ladders, fittings in front of the wall). A
    # segment joins the nearest earlier chain it lines up with, so clutter
    # segments sitting inside a gap do not break the chain.
    groups: list[list[list[int]]] = []
    for seg in segs:
        for group in reversed(groups):
            prev = group[-1]
            gap = seg[0] - prev[1] - 1
            if gap > max_gap:
                continue
            if (
                sign[seg[0]] == sign[prev[1]]
                and abs(yi[seg[0]] - yi[prev[1]]) <= jump + 0.7 * (gap + 1)
                and abs(top0[seg[0]] - top0[prev[1]]) <= top_jump + 0.5 * (gap + 1)
            ):
                group.append(seg)
                break
        else:
            groups.append([seg])

    def score(group: list[list[int]]) -> float:
        cols = np.concatenate([np.arange(a, b + 1) for a, b in group])
        # A wall line sits well below the skyline and carries real contrast.
        return float(((yi[cols] - top0[cols]) * absD[yi[cols], cols]).sum())

    group = max(groups, key=score)
    cols = np.concatenate([np.arange(a, b + 1) for a, b in group])
    if len(cols) < min_run * w:
        return None
    xa, xb = int(cols[0]), int(cols[-1])
    s = 1 if sign[cols].sum() >= 0 else -1

    # dynamic programming: follow the ridge of the step response across the span
    xs = np.arange(xa, xb + 1)
    centre = _running_median(np.interp(xs, cols, yi[cols].astype(float)), max(5, 0.03 * w))
    band = max(4, int(round(0.03 * h)))
    rows = np.arange(h)
    score_map = np.full((h, len(xs)), -np.inf, dtype=np.float64)
    for j, x in enumerate(xs):
        lo = max(int(start[x]) if start[x] >= 0 else 0, int(centre[j]) - band)
        hi = min(int(stop[x]), int(centre[j]) + band + 1)
        if hi > lo:
            score_map[lo:hi, j] = s * D[lo:hi, x]
    penalty = 0.3 * tau
    acc = score_map[:, 0].copy()
    back = np.zeros((h, len(xs)), dtype=np.int8)
    for j in range(1, len(xs)):
        stay = acc
        up = np.r_[-np.inf, acc[:-1]] - penalty  # came from the row above
        down = np.r_[acc[1:], -np.inf] - penalty  # came from the row below
        stack = np.vstack([stay, up, down])
        choice = stack.argmax(axis=0)
        acc = stack[choice, rows] + score_map[:, j]
        acc[~np.isfinite(score_map[:, j])] = -np.inf
        back[:, j] = np.array([0, -1, 1], dtype=np.int8)[choice]
        if not np.isfinite(acc).any():  # band broke, restart from this column
            acc = score_map[:, j].copy()
            back[:, j] = 0
    path = np.zeros(len(xs), dtype=int)
    path[-1] = int(np.argmax(acc))
    for j in range(len(xs) - 1, 0, -1):
        path[j - 1] = int(np.clip(path[j] + back[path[j], j], 0, h - 1))
    return xa, xb, path.astype(float), s


def _snap_to_step(
    D: np.ndarray, xs: np.ndarray, rough: np.ndarray, band: int, tau: float
) -> tuple[np.ndarray, int, bool]:
    """Move a rough hand-drawn line onto the strongest temperature step near it.

    Returns (y per column, polarity, snapped). Columns with no clear step
    nearby keep the hand-drawn height. If hardly any column has a step, the
    line stays exactly as drawn and `snapped` is False.
    """
    h = D.shape[0]
    lo = np.clip(np.round(rough).astype(int) - band, 1, h - 2)
    hi = np.clip(np.round(rough).astype(int) + band + 1, 2, h - 1)
    peaks = np.zeros(len(xs), int)
    for j, x in enumerate(xs):
        peaks[j] = lo[j] + int(np.argmax(np.abs(D[lo[j] : hi[j], x])))
    signed = D[peaks, xs]
    polarity = 1 if signed.sum() >= 0 else -1
    strong = (polarity * signed) >= tau
    if strong.sum() < 0.2 * len(xs):
        return rough.astype(float), polarity, False
    y = np.where(strong, peaks.astype(float), rough)
    y = _running_median(y, max(5, int(0.08 * len(xs))))
    return _moving_average(y, max(3, int(0.04 * len(xs)))), polarity, True


def _find_bottom(
    D: np.ndarray, xs: np.ndarray, interface: np.ndarray, half: int, tau: float
) -> tuple[np.ndarray, float]:
    """Shell base: the first clear edge under the sediment band, fitted as an arc."""
    h = D.shape[0]
    absD = np.abs(D)
    cand_x, cand_y = [], []
    for x, yi in zip(xs, interface):
        y = _next_peak(absD[:, x], int(yi) + 1, h - 1, tau, valley=True)
        if y >= 0:
            cand_x.append(x)
            cand_y.append(y)
    if len(cand_x) < max(8, 0.3 * len(xs)):
        raise DetectionError(
            "A base do tanque está escondida ou se confunde com o chão. "
            "Marque a base à mão (na linha de comando: --bottom-line)."
        )
    cx, cy = np.array(cand_x, float), np.array(cand_y, float)
    tol = max(2.0, 0.012 * h)
    coef, inliers = _fit_quadratic_ransac(cx, cy, tol)
    return np.polyval(coef, xs.astype(float)), float(inliers.mean())


def _split_thin_band(
    T: np.ndarray, xs: np.ndarray, interface: np.ndarray, sign: int, half: int, tau: float, width: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve a sediment band thinner than the step filter.

    When the sediment line and the tank base sit closer together than the
    filter is tall, their responses fuse and the base goes unseen. A filter
    one third the height can still tell them apart. Returns (sediment line,
    base) per column when most columns show a second step just below the line.
    """
    h = T.shape[0]
    fine = max(2, half // 3)
    D = step_response(T, fine, width)
    absD = np.abs(D)
    reach = int(1.6 * half)
    upper, lower, cols = [], [], []
    for x, yi in zip(xs, interface):
        lo, hi = max(0, int(yi) - half), min(h - 1, int(yi) + half + 1)
        y1 = lo + int(np.argmax(sign * D[lo:hi, x]))
        y2 = _next_peak(absD[:, x], y1 + 1, min(h - 1, y1 + reach), 0.6 * tau, valley=True)
        if y2 > y1 + fine:
            cols.append(x)
            upper.append(y1)
            lower.append(y2)
    if len(cols) < 0.6 * len(xs):
        return None
    cols_a, lower_a = np.array(cols, float), np.array(lower, float)
    tol = max(2.0, 0.012 * h)
    coef, inliers = _fit_quadratic_ransac(cols_a, lower_a, tol)
    if inliers.sum() < 0.5 * len(xs):
        return None  # scattered hits are wall texture, with no common base line behind them
    up = _running_median(np.interp(xs, cols_a, upper), max(5, 0.03 * T.shape[1]))
    return up, np.polyval(coef, xs.astype(float))


def _silhouette(
    T: np.ndarray, x_end: int, side: int, y0: int, y1: int, tau: float, min_rows: float | None = None
) -> EdgeLine | None:
    """Fit the tank's left (side=-1) or right (side=+1) outline as a straight line.

    Searches every line that crosses rows y0 and y1 within a window around
    the end of the wall span and keeps the one with the strongest drop in
    temperature from tank to background.
    """
    h, w = T.shape
    if y1 - y0 < (max(12, 0.08 * h) if min_rows is None else min_rows):
        return None
    g = max(1, int(round(0.006 * w)))
    blur = cv2.blur(T, (2 * g + 1, 3))
    # heat lost when stepping outward by g pixels
    drop = np.zeros_like(T)
    if side > 0:
        drop[:, : w - 2 * g] = blur[:, : w - 2 * g] - blur[:, 2 * g :]
        drop = np.roll(drop, g, axis=1)
    else:
        drop[:, 2 * g :] = blur[:, 2 * g :] - blur[:, : w - 2 * g]
        drop = np.roll(drop, -g, axis=1)

    inward, outward = int(0.04 * w), int(0.16 * w)
    lo = x_end - (inward if side > 0 else outward)
    hi = x_end + (outward if side > 0 else inward)
    lo, hi = max(g + 1, lo), min(w - g - 2, hi)
    if hi - lo < 3:
        return None
    ys = np.arange(y0, y1 + 1)
    t = (ys - y0) / max(y1 - y0, 1)
    cand = np.arange(lo, hi + 1)
    best = (-np.inf, 0, 0)
    for xa in cand:
        for xb in cand:
            if abs(xb - xa) > 0.25 * (y1 - y0):  # more than ~14 degrees off vertical
                continue
            xl = np.round(xa + (xb - xa) * t).astype(int)
            v = float(np.median(drop[ys, xl]))
            if v > best[0]:
                best = (v, xa, xb)
    strength, xa, xb = best
    if strength < tau:
        return None
    slope = (xb - xa) / max(y1 - y0, 1)
    return EdgeLine(slope=float(slope), intercept=float(xa - slope * y0), strength=float(strength))


def _upper_line_is_fill(T: np.ndarray, D: np.ndarray, first, second, half: int, tau: float) -> str:
    """Is the first line on the wall the liquid surface, with the sediment line below it?

    Two lines under the rim can be (fill line, sediment line) on a tank that
    is not full, or (sediment line, tank base) on a full one. The tank's side
    outline tells them apart: it carries on below a line that lies on the
    wall and stops at the base. Returns "yes", "no" or "maybe" (the outline
    cannot be checked, but the temperatures fit a liquid band between two
    cooler or two warmer zones).
    """
    if second is None:
        return "no"
    h, w = T.shape
    (a1, b1, path1, s1), (a2, b2, path2, s2) = first, second
    shared = min(b1, b2) - max(a1, a2) + 1
    if shared < 0.6 * (b1 - a1 + 1):
        return "no"
    lo, hi = max(a1, a2), min(b1, b2)
    gap = np.median(path2[lo - a2 : hi - a2 + 1] - path1[lo - a1 : hi - a1 + 1])
    if gap < half + 2:
        return "no"
    xs2 = np.arange(a2, b2 + 1)
    try:
        base, _ = _find_bottom(D, xs2, path2 + half, half, 0.75 * tau)
    except DetectionError:
        return "no"  # nothing under the second line: it is the base itself
    pad = max(2, half // 3)
    y0 = int(np.percentile(path2, 90)) + pad
    y1 = int(min(np.percentile(base, 10), h - 1)) - pad
    margin = 0.03 * w
    rows = max(6, 0.03 * h)
    checkable = y1 - y0 >= rows and (a2 > margin or b2 < w - 1 - margin)
    if checkable:
        for image in (T, 1.0 - T):  # the band may be warmer or colder than what lies behind the tank
            if a2 > margin and _silhouette(image, a2, -1, y0, y1, tau, rows) is not None:
                return "yes"
            if b2 < w - 1 - margin and _silhouette(image, b2, +1, y0, y1, tau, rows) is not None:
                return "yes"
        return "no"
    return "maybe" if s1 != s2 else "no"


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------

def _detect_with_hand_line(
    T: np.ndarray, D: np.ndarray, p: DetectParams, half: int, tau: float, span: float, notes: list[str]
) -> WallDetection:
    """Read the wall when the person has said roughly where the sediment line runs.

    The hand-drawn points fix the stretch of wall to read and the height of
    the line. Top and base come from hand-drawn lines too, or from the
    detector where those are missing.
    """
    h, w = T.shape
    pts = np.array(sorted(p.interface_line), float)
    xa, xb = int(max(0, np.floor(pts[:, 0].min()))), int(min(w - 1, np.ceil(pts[:, 0].max())))
    if xb - xa < max(10, 0.1 * w):
        raise DetectionError("Desenhe a linha de sedimento de um lado ao outro da parede do tanque (pelo menos dois pontos).")
    xs = np.arange(xa, xb + 1)
    rough = np.interp(xs, pts[:, 0], pts[:, 1]) if len(pts) > 1 else np.full(len(xs), pts[0, 1])
    interface, polarity, snapped = _snap_to_step(D, xs, rough, max(4, int(round(0.06 * h))), tau)
    if snapped:
        notes.append("linha de sedimento marcada à mão, ajustada ao degrau de temperatura mais próximo")
    else:
        notes.append("linha de sedimento marcada à mão. Não há degrau de temperatura perto dela, então foi usada exatamente como desenhada")

    upper = []
    if p.fill_line:
        fill, _, fill_snapped = _snap_to_step(D, xs, _polyline(p.fill_line, xs.astype(float)), max(4, int(round(0.06 * h))), tau)
        upper.append(fill)
        notes.append("linha de nível marcada à mão" + (", ajustada ao degrau de temperatura mais próximo" if fill_snapped else ", usada exatamente como desenhada"))

    top0 = None
    outline_doubt = False
    if p.top_line:
        top = _polyline(p.top_line, xs.astype(float))
        notes.append("linha do topo marcada pelo usuário")
    else:
        top0, _ = _sky_boundary(T)
        top = _moving_average(_running_median(top0[xs].astype(float), max(7, 0.07 * w)), max(5, 0.03 * w))
    if p.bottom_line:
        bottom = _polyline(p.bottom_line, xs.astype(float))
        notes.append("linha da base marcada pelo usuário")
    else:
        bottom, support = _find_bottom(D, xs, interface + half, half, 0.75 * tau)
        if support < 0.5:
            outline_doubt = True
            notes.append(f"só {support:.0%} das colunas concordam sobre a base do tanque. "
                         "Confira as linhas na foto e marque a base à mão se precisar")

    valid = (bottom - top >= max(3 * half, 0.1 * h)) & (interface > top + 1) & (interface < bottom)
    if valid.mean() < 0.5:
        raise DetectionError("As linhas marcadas à mão não batem: a linha de sedimento precisa ficar entre o topo e a base.")
    cols = xs[valid]
    rows_i = np.clip(np.round(interface[valid]).astype(int), 0, h - 1)
    contrast = float(np.median(np.abs(D[rows_i, cols]))) / span
    liquid_rows = np.clip(np.round(0.5 * (top[valid] + interface[valid])).astype(int), 0, h - 1)
    noise = float(np.median(np.abs(D[liquid_rows, cols]))) / span
    y0 = int(np.percentile(top[valid], 90)) + half
    y1 = int(np.percentile(interface[valid], 10)) - half
    return WallDetection(
        x=xs, top=top, skyline=top.copy(), interface=interface, bottom=bottom, valid=valid,
        polarity=polarity, contrast=contrast, noise=noise,
        left_edge=_silhouette(T, xa, -1, y0, y1, tau), right_edge=_silhouette(T, xb, +1, y0, y1, tau),
        upper_lines=upper, shape=(h, w), notes=notes,
        hand_marked=True, outline_doubt=outline_doubt,
    )


def detect_wall(T: np.ndarray, params: DetectParams | None = None) -> WallDetection:
    """Locate the tank wall and the sediment line in a heat map (hot = 1)."""
    p = params or DetectParams()
    h, w = T.shape
    T = cv2.GaussianBlur(T.astype(np.float32), (0, 0), max(0.8, 0.004 * h))
    lo, hi = np.percentile(T, [2, 98])
    span = float(hi - lo)
    if span < 0.05:
        raise DetectionError("A imagem quase não tem contraste térmico.")
    tau = p.min_contrast * span
    half = max(3, int(round(p.step_scale * h)))
    D = step_response(T, half, max(3, 0.02 * w))
    notes: list[str] = []

    if p.interface_line:
        return _detect_with_hand_line(T, D, p, half, tau, span, notes)

    top0, _ = _sky_boundary(T)
    start = np.where(top0 >= 0, top0 + 1, -1)
    stop = np.full(w, h - 1)

    def below(a: int, b: int, path: np.ndarray) -> np.ndarray:
        s = np.full(w, -1)
        s[a : b + 1] = path.astype(int) + 1
        return s

    # Thermal lines on the wall, top to bottom. The sediment line is the first
    # one unless a line above it is the liquid surface of a tank that is not full.
    upper: list[tuple[int, int, np.ndarray]] = []
    if p.fill_line:
        pts = np.array(sorted(p.fill_line), float)
        cols = np.flatnonzero(top0 >= 0)
        fa, fb = int(max(0, np.floor(pts[:, 0].min()))), int(min(w - 1, np.ceil(pts[:, 0].max())))
        if fb - fa < max(10, 0.1 * w) and cols.size:  # one point: a level line across the tank
            fa, fb = int(cols[0]), int(cols[-1])
        fxs = np.arange(fa, fb + 1)
        fill, _, fill_snapped = _snap_to_step(D, fxs, _polyline(p.fill_line, fxs.astype(float)), max(4, int(round(0.06 * h))), tau)
        upper.append((fa, fb, fill))
        start = below(fa, fb, fill)
        notes.append("linha de nível marcada à mão" + (", ajustada ao degrau de temperatura mais próximo" if fill_snapped else ", usada exatamente como desenhada"))
    line = None
    fill_doubt = False
    for k in range(p.skip_lines + 1):
        line = _trace_line(D, start, stop, tau, top0, p.min_run)
        if line is None:
            break
        if k < p.skip_lines:
            xa, xb, path, _ = line
            upper.append((xa, xb, path))
            start = below(xa, xb, path)
    if line is not None and not upper and p.find_fill:
        second = _trace_line(D, below(*line[:3]), stop, tau, top0, p.min_run)
        verdict = _upper_line_is_fill(T, D, line, second, half, tau)
        if verdict == "yes":
            upper.append(line[:3])
            line = second
            notes.append("linha de nível encontrada acima da linha de sedimento")
        elif verdict == "maybe":
            fill_doubt = True
            notes.append("há uma segunda linha na parede abaixo desta, então esta pode ser a linha de nível. "
                         "Marque as linhas à mão para decidir")
    if line is None:
        what = "linha de sedimento" if not upper else f"linha térmica número {len(upper) + 1}"
        raise DetectionError(
            f"Nenhuma {what} encontrada na parede do tanque. O líquido e o sedimento podem estar "
            "na mesma temperatura. Marque a linha à mão, ou fotografe depois que o tanque "
            "esquentar ou esfriar por algumas horas."
        )
    xa, xb, path, polarity = line
    xs = np.arange(xa, xb + 1)
    interface = _moving_average(path, max(3, 0.02 * w))

    # shell top: the skyline with railings, posts and ladders smoothed away
    if p.top_line:
        top = _polyline(p.top_line, xs.astype(float))
        notes.append("linha do topo marcada pelo usuário")
    else:
        top = _moving_average(_running_median(top0[xs].astype(float), max(7, 0.07 * w)), max(5, 0.03 * w))

    # shell base
    split = None if p.bottom_line else _split_thin_band(T, xs, interface, polarity, half, tau, max(3, 0.02 * w))
    if p.bottom_line:
        bottom = _polyline(p.bottom_line, xs.astype(float))
        base_support = 1.0
        notes.append("linha da base marcada pelo usuário")
    elif split is not None:
        interface, bottom = split
        base_support = 1.0
        notes.append("camada fina de sedimento, lida com o filtro fino. Fotografe mais de perto para uma leitura mais firme")
    else:
        bottom, base_support = _find_bottom(D, xs, interface + half, half, 0.75 * tau)
        if base_support < 0.5:
            notes.append(
                f"só {base_support:.0%} das colunas concordam sobre a base do tanque. "
                "Confira as linhas na foto e marque a base à mão se precisar"
            )

    min_wall = max(3 * half, 0.1 * h)
    valid = (bottom - top >= min_wall) & (interface > top + half) & (interface < bottom)
    if valid.mean() < 0.5:
        raise DetectionError("O contorno da parede encontrado não é coerente. Marque o topo e a base à mão.")

    # measurement quality
    cols = xs[valid]
    rows_i = np.clip(np.round(interface[valid]).astype(int), 0, h - 1)
    contrast = float(np.median(np.abs(D[rows_i, cols]))) / span
    liquid_rows = np.clip(np.round(0.5 * (top[valid] + interface[valid])).astype(int), 0, h - 1)
    noise = float(np.median(np.abs(D[liquid_rows, cols]))) / span

    # outline of the tank sides, measured where liquid meets background
    y0 = int(np.percentile(top[valid], 90)) + half
    y1 = int(np.percentile(interface[valid], 10)) - half
    left = _silhouette(T, xa, -1, y0, y1, tau)
    right = _silhouette(T, xb, +1, y0, y1, tau)

    if not p.top_line and np.mean(top0[xs] <= 1) > 0.2:
        notes.append("o topo do tanque sai da imagem, então a leitura fica alta demais. "
                     "Fotografe de novo com a borda visível, ou marque o topo à mão")
    if np.mean(bottom >= h - 2) > 0.2:
        notes.append("a base do tanque sai da imagem. Fotografe de novo com a base visível")
    outline_doubt = (
        (not p.bottom_line and split is None and base_support < 0.5)
        or (not p.top_line and np.mean(top0[xs] <= 1) > 0.2)
        or np.mean(bottom >= h - 2) > 0.2
    )

    det = WallDetection(
        x=xs,
        top=top,
        skyline=top0[xs].astype(float),
        interface=interface,
        bottom=bottom,
        valid=valid,
        polarity=polarity,
        contrast=contrast,
        noise=noise,
        left_edge=left,
        right_edge=right,
        upper_lines=[np.interp(xs, np.arange(a, b + 1), pth, left=np.nan, right=np.nan) for a, b, pth in upper],
        shape=(h, w),
        notes=notes,
        hand_marked=bool(p.top_line or p.bottom_line or p.fill_line),
        outline_doubt=bool(outline_doubt),
        fill_doubt=fill_doubt,
    )
    return det
