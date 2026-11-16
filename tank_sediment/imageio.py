"""Image loading, montage splitting and resizing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Panel:
    """One thermal frame cut out of an input file."""

    image: np.ndarray  # BGR uint8, at working resolution
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the source file
    scale: float  # working pixels per source pixel
    index: int = 0
    hand_offset: tuple[int, int] = (0, 0)  # shift of hand-marked points: grid cell corner to frame corner


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as BGR uint8."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Não foi possível abrir a imagem: {path}")
    return img


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of the True runs in a 1-D mask."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _flat_lines(gray: np.ndarray, axis: int, tol: float = 16.0, share: float = 0.92) -> np.ndarray:
    """True for rows or columns that hold one flat colour (borders, gutters).

    A line is flat when nearly all of its pixels sit close to its median, so
    faint watermarks or compression noise in a gutter do not hide it.
    """
    med = np.median(gray, axis=axis, keepdims=True)
    return (np.abs(gray - med) <= tol).mean(axis=axis) >= share


def _periodic_panels(gray: np.ndarray, max_panels: int = 6) -> list[tuple[int, int]] | None:
    """Find evenly spaced panels separated by thin flat gutters.

    Small or compressed montages have gutters only a pixel or two wide, and
    flat strips of sky inside a frame look the same to a column test. What
    sets a real montage apart is its spacing: the gutters fall at equal
    steps, and each is flat while the columns beside it are busy. Returns
    the (first column, last column) of each panel, or None.
    """
    h, w = gray.shape
    med = np.median(gray, axis=0, keepdims=True)
    share = (np.abs(gray - med) <= 16.0).mean(axis=0)
    reach = max(4, int(0.04 * w))
    for n in range(max_panels, 1, -1):
        step = w / n
        if step < 0.12 * w:
            continue
        centres = []
        for k in range(1, n):
            expected = int(round(k * step))
            lo, hi = max(0, expected - reach), min(w, expected + reach + 1)
            best = lo + int(np.argmax(share[lo:hi]))
            beside = np.r_[share[max(0, best - 14) : max(0, best - 5)], share[best + 6 : best + 15]]
            if share[best] < 0.9 or beside.size < 6 or beside.mean() > 0.75:
                break
            centres.append(best)
        else:
            gaps = np.diff([0, *centres, w])
            if gaps.max() > 1.12 * gaps.min():
                continue
            # widen each gutter over the columns that are nearly as flat
            cuts = []
            for c in centres:
                a = b = c
                while a > 0 and share[a - 1] >= 0.85 and c - a < 12:
                    a -= 1
                while b < w - 1 and share[b + 1] >= 0.85 and b - c < 12:
                    b += 1
                cuts.append((a, b))
            starts = [0] + [b + 1 for _, b in cuts]
            ends = [a - 1 for a, _ in cuts] + [w - 1]
            # trim flat margins on the outer sides
            while starts[0] < ends[0] and share[starts[0]] >= 0.92:
                starts[0] += 1
            while ends[-1] > starts[-1] and share[ends[-1]] >= 0.92:
                ends[-1] -= 1
            return list(zip(starts, ends))
    return None


def split_panels(img: np.ndarray, min_fraction: float = 0.12) -> list[tuple[int, int, int, int]]:
    """Find the frames inside an image.

    A plain photo returns one box (with flat borders trimmed). A montage of
    several frames separated by flat gutters returns one box per frame, left
    to right.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    flat_cols = _flat_lines(gray, axis=0)
    col_runs = _runs(~flat_cols)
    col_runs = [(a, b) for a, b in col_runs if (b - a + 1) >= min_fraction * w]
    if not col_runs:
        return [(0, 0, w, h)]

    # A real gutter separates frames of similar width. Anything else is
    # either one photo or a montage whose gutters are too thin for the plain
    # test, so look for evenly spaced gutters before settling on one photo.
    widths = [b - a + 1 for a, b in col_runs]
    if len(col_runs) == 1 or max(widths) > 1.3 * min(widths):
        periodic = _periodic_panels(gray)
        if periodic is not None:
            col_runs = periodic
            flat_cols = np.zeros(w, bool)  # gutters are too thin to tell the border colour
        elif len(col_runs) > 1:
            col_runs = [(col_runs[0][0], col_runs[-1][1])]

    # Trim border rows at the top and bottom. In a montage a border row has
    # the gutter's colour in every frame. A lone photo falls back to flatness.
    keep = np.concatenate([np.arange(a, b + 1) for a, b in col_runs])
    if len(col_runs) > 1 and flat_cols.any():  # gutters wide enough to give the border colour
        lo, hi = np.percentile(gray[:, flat_cols], [2, 98])
        paper = (gray[:, keep] >= lo - 12) & (gray[:, keep] <= hi + 12)
        border_rows = paper.mean(axis=1) >= 0.97
    else:
        border_rows = _flat_lines(gray[:, keep], axis=1)
    busy_rows = np.flatnonzero(~border_rows)
    if busy_rows.size == 0:
        return [(0, 0, w, h)]
    y0, y1 = int(busy_rows[0]), int(busy_rows[-1]) + 1
    return [(x0, y0, x1 + 1, y1) for x0, x1 in col_runs]


def grid_cells(shape: tuple[int, int], cols: int, rows: int) -> list[tuple[int, int, int, int]]:
    """Equal cells of a file that holds cols x rows pictures, row by row."""
    h, w = shape[:2]
    xs = [round(k * w / cols) for k in range(cols + 1)]
    ys = [round(k * h / rows) for k in range(rows + 1)]
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(rows) for c in range(cols)]


def grid_boxes(img: np.ndarray, cols: int, rows: int) -> list[tuple[tuple[int, int, int, int], tuple[int, int]]]:
    """Frames of a file whose picture count the person gave.

    Each equal cell is tightened to drop the gutter strips at its edges.
    Returns (frame box, shift from the cell's corner to the frame's corner).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = []
    for x0, y0, x1, y1 in grid_cells(img.shape, cols, rows):
        cell = gray[y0:y1, x0:x1]
        flat_c, flat_r = _flat_lines(cell, axis=0), _flat_lines(cell, axis=1)
        limit_c, limit_r = max(1, int(0.06 * cell.shape[1])), max(1, int(0.06 * cell.shape[0]))
        left = right = top = bottom = 0
        while cols > 1 and left < limit_c and flat_c[left]:
            left += 1
        while cols > 1 and right < limit_c and flat_c[-1 - right]:
            right += 1
        while rows > 1 and top < limit_r and flat_r[top]:
            top += 1
        while rows > 1 and bottom < limit_r and flat_r[-1 - bottom]:
            bottom += 1
        out.append(((x0 + left, y0 + top, x1 - right, y1 - bottom), (left, top)))
    return out


def to_working_size(img: np.ndarray, max_side: int = 640) -> tuple[np.ndarray, float]:
    """Shrink large images. Thermal sensors rarely exceed 640 px a side."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def load_panels(
    path: str | Path,
    crop: tuple[int, int, int, int] | None = None,
    panel: str | int = "all",
    max_side: int = 640,
    grid: tuple[int, int] | None = None,
) -> list[Panel]:
    """Load a file and return its thermal frames at working resolution.

    `grid` = (pictures across, pictures down) overrides the automatic split.
    """
    img = load_image(path)
    ox, oy = 0, 0
    offsets = None
    if crop is not None:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
        ox, oy = x0, y0
    if grid is not None:
        found = grid_boxes(img, max(1, int(grid[0])), max(1, int(grid[1])))
        boxes, offsets = [b for b, _ in found], [o for _, o in found]
    elif crop is not None:
        boxes = [(0, 0, img.shape[1], img.shape[0])]
    else:
        boxes = split_panels(img)

    chosen = list(range(len(boxes)))
    if panel != "all":
        i = int(panel)
        if not 0 <= i < len(boxes):
            raise ValueError(f"{path}: panel {i} requested, found {len(boxes)} panel(s)")
        chosen = [i]

    panels = []
    for i in chosen:
        x0, y0, x1, y1 = boxes[i]
        sub, scale = to_working_size(img[y0:y1, x0:x1], max_side)
        offset = offsets[i] if offsets else (0, 0)
        panels.append(Panel(sub, (x0 + ox, y0 + oy, x1 + ox, y1 + oy), scale, i, offset))
    return panels
