"""Work out where each photo was taken around the tank.

Two photos of one tank that share a stretch of wall show the same things on
it: the same paint patches and plate seams, and the same sediment line. This
module slides one photo's wall strip around the tank against another's and
looks for the position where the shared stretch agrees.

A match is accepted only when it is clear. Photos of opposite sides share no
wall, a plain wall looks the same everywhere, and evenly spaced plate seams
repeat. In those cases the caller has to ask the person who took the photos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import N_BINS, ViewProfile
from .text import fmt

MIN_OVERLAP_DEG = 30  # shared wall needed before two photos can be compared at all
SURE_OVERLAP_DEG = 40  # shared wall needed to trust a match without asking
SURE_SCORE = 0.85  # correlation of the wall pattern in the shared stretch
SURE_MARGIN = 0.25  # lead over the best alternative position
MAX_SEDIMENT_GAP = 0.04  # two photos of one wall must agree on the sediment height this well


@dataclass
class Match:
    """How well one photo lines up against wall that is already placed."""

    offset_deg: float  # camera position, degrees counter-clockwise from the reference camera
    score: float  # correlation of the wall pattern in the shared stretch, 1 = identical
    margin: float  # lead over the next best position
    overlap_deg: int  # shared wall at this position
    sediment_gap: float  # RMS difference of the sediment lines in the shared wall

    @property
    def confident(self) -> bool:
        return (
            self.score >= SURE_SCORE
            and self.margin >= SURE_MARGIN
            and self.overlap_deg >= SURE_OVERLAP_DEG
            and self.sediment_gap <= MAX_SEDIMENT_GAP
        )

    def describe(self) -> str:
        return (
            f"concordância do padrão da parede {fmt(self.score, 2)} em {self.overlap_deg} graus de parede em comum, "
            f"vantagem sobre a próxima melhor posição {fmt(self.margin, 2)}"
        )


@dataclass
class Registration:
    azimuths: list[float | None]  # per photo. None where no clear match exists
    hints: list[float | None]  # best guess per photo, for a person to confirm
    matches: list[Match | None] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return all(a is not None for a in self.azimuths)


def _circular_filter(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = len(kernel) // 2
    return np.convolve(np.r_[values[-pad:], values, values[:pad]], kernel, mode="valid")


def _detrend_row(profile: np.ndarray, sigma_deg: float) -> np.ndarray:
    out = np.full(N_BINS, np.nan)
    ok = ~np.isnan(profile)
    if ok.sum() < MIN_OVERLAP_DEG:
        return out
    half = int(3 * sigma_deg)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_deg) ** 2)
    trend = _circular_filter(np.where(ok, profile, 0.0), kernel) / np.maximum(_circular_filter(ok.astype(float), kernel), 1e-9)
    residual = np.where(ok, profile - trend, np.nan)
    spread = np.nanstd(residual)
    return residual / spread if spread > 1e-9 else out


def detrend(texture: np.ndarray | None, sigma_deg: float = 12.0) -> np.ndarray:
    """Remove slow drift along the wall from each height band and scale to unit spread.

    A wall looks darker toward the tank outline, where the camera sees it at
    a glancing angle. That shading belongs to the viewpoint. What is left
    after removing it belongs to the wall. Returns shape (bands, N_BINS).
    """
    if texture is None:
        return np.full((1, N_BINS), np.nan)
    return np.array([_detrend_row(row, sigma_deg) for row in np.atleast_2d(texture)])


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def _agreement(ref_frac, ref_tex, frac, tex, shift: int) -> tuple[float, int, float] | None:
    """(pattern correlation, shared degrees, sediment gap) with the photo `shift` degrees round."""
    f = np.roll(frac, shift)
    t = np.roll(tex, shift, axis=1)
    both = ~np.isnan(ref_frac) & ~np.isnan(f)
    shared = both[None, :] & ~np.isnan(ref_tex) & ~np.isnan(t)
    n = int(shared.any(axis=0).sum())
    if n < MIN_OVERLAP_DEG:
        return None
    gap = float(np.sqrt(np.mean((ref_frac[both] - f[both]) ** 2)))
    return _correlation(ref_tex[shared], t[shared]), n, gap


def _lead(scores: np.ndarray, best: int) -> float:
    """How far the best position leads the other peaks of a score curve.

    Rivals are the other hills of the curve. Walk down both sides of the best
    peak to the foot of its hill. Everything beyond is a rival.
    """
    def foot(step: int) -> int:
        k, low = best, scores[best]
        for _ in range(N_BINS // 2):
            nxt = (k + step) % N_BINS
            if np.isnan(scores[nxt]) or scores[nxt] > low + 0.05:
                break
            low = min(low, scores[nxt])
            k = nxt
        return k

    hill = np.zeros(N_BINS, bool)
    k, end = foot(-1), foot(+1)
    while True:
        hill[k] = True
        if k == end:
            break
        k = (k + 1) % N_BINS
    rivals = scores[~hill & ~np.isnan(scores)]
    return float(scores[best] - rivals.max()) if rivals.size else 0.0


def match_views(reference: ViewProfile, photo: ViewProfile) -> Match | None:
    """Best position for `photo` against wall that is already placed.

    The wall's brightness pattern locates the photo. The sediment line acts
    as a gate: a position where the two photos disagree about the sediment
    height on the same wall is ruled out. Returns None when no position gives
    the two photos enough shared wall to compare.
    """
    ref_tex, tex = detrend(reference.texture), detrend(photo.texture)
    pattern = np.full(N_BINS, np.nan)  # correlation of the wall pattern alone
    gated = np.full(N_BINS, np.nan)  # the same, with sediment-line conflicts ruled out
    detail: dict[int, tuple[int, float]] = {}
    for shift in range(N_BINS):
        result = _agreement(reference.fraction, ref_tex, photo.fraction, tex, shift)
        if result is None:
            continue
        r, n, gap = result
        detail[shift] = (n, gap)
        pattern[shift] = r
        gated[shift] = r if gap <= MAX_SEDIMENT_GAP else -1.0
    if not detail:
        return None
    best = int(np.nanargmax(gated))
    # A repeating pattern (evenly spaced seams) fits at several positions. The
    # sediment gate must not be what singles one of them out, so the lead has
    # to hold on the pattern alone as well.
    margin = min(_lead(gated, best), _lead(pattern, best) + 0.15)
    overlap, gap = detail[best]
    return Match(float((best + 180) % N_BINS - 180), float(gated[best]), margin, overlap, gap)


def _combine(placed: list[ViewProfile]) -> ViewProfile:
    """Wall covered so far: mean sediment line and mean detrended brightness."""
    fractions = np.array([p.fraction for p in placed])
    bands = max(np.atleast_2d(p.texture).shape[0] if p.texture is not None else 1 for p in placed)
    textures = np.array([np.resize(detrend(p.texture), (bands, N_BINS)) for p in placed])
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fraction = np.nanmean(fractions, axis=0)
            texture = np.nanmean(textures, axis=0)
    return ViewProfile(fraction, np.where(np.isnan(fraction), 0.0, 1.0), texture)


def register_views(profiles: list[ViewProfile | None], known: list[float | None] | None = None) -> Registration:
    """Place every photo around the tank, starting from the first.

    `profiles` are camera-relative wall profiles, one per photo (None for a
    photo with no reading). `known` holds positions that are already fixed.
    The first usable photo defines 0 degrees unless `known` says otherwise.
    Photos join one at a time, clearest match first, each compared against
    all the wall placed before it.
    """
    n = len(profiles)
    azimuths: list[float | None] = list(known) if known else [None] * n
    usable = [i for i in range(n) if profiles[i] is not None]
    hints: list[float | None] = list(azimuths)
    matches: list[Match | None] = [None] * n
    if not usable:
        return Registration(azimuths, hints, matches)
    if all(azimuths[i] is None for i in usable):
        azimuths[usable[0]] = 0.0
        hints[usable[0]] = 0.0

    while True:
        placed = [profiles[i].rotated(azimuths[i]) for i in usable if azimuths[i] is not None]
        waiting = [i for i in usable if azimuths[i] is None]
        if not waiting:
            break
        reference = _combine(placed)
        candidates = {i: match_views(reference, profiles[i]) for i in waiting}
        for i, m in candidates.items():
            matches[i] = m
            hints[i] = m.offset_deg if m is not None else None
        sure = {i: m for i, m in candidates.items() if m is not None and m.confident}
        if not sure:
            break
        i = max(sure, key=lambda k: sure[k].score)
        azimuths[i] = sure[i].offset_deg
    return Registration(azimuths, hints, matches)


def overlap_disagreement(a: ViewProfile, b: ViewProfile) -> tuple[int, float] | None:
    """Shared wall (degrees) and RMS sediment-height gap between two placed photos."""
    both = ~np.isnan(a.fraction) & ~np.isnan(b.fraction)
    if both.sum() < 5:
        return None
    return int(both.sum()), float(np.sqrt(np.mean((a.fraction[both] - b.fraction[both]) ** 2)))
