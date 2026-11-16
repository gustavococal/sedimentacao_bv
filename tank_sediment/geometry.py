"""Geometry: from image columns to positions on the tank wall.

A vertical cylinder seen from the side shows about half of its wall. Each
image column between the two outlines of the tank looks at one vertical strip
of that wall. This module works out which strip (its azimuth around the tank)
and merges the strips seen in several photos into one wall profile.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detect import WallDetection

N_BINS = 360  # one wall-profile sample per degree


@dataclass
class TankAxis:
    """Where the tank's centre line and outlines fall in the image."""

    centre_x: float
    radius_px: float
    method: str
    distance_ratio: float | None = None  # camera-to-axis distance over radius, when known


@dataclass
class ViewProfile:
    """What one photo measured, per degree of wall.

    Angles are relative to the camera until `rotated` puts the camera at its
    place around the tank: bin 0 faces the camera, bin 10 lies 10 degrees to
    the right of that as the camera sees it.
    """

    fraction: np.ndarray  # sediment share of shell height, NaN where this photo saw nothing
    weight: np.ndarray  # confidence per bin (frontal strips count more)
    texture: np.ndarray | None = None  # wall brightness above the sediment line, (bands, N_BINS)

    @property
    def measured(self) -> np.ndarray:
        return ~np.isnan(self.fraction)

    def rotated(self, degrees: float) -> "ViewProfile":
        """The same measurements with the camera moved `degrees` around the tank."""
        k = int(round(degrees)) % N_BINS
        texture = None if self.texture is None else np.roll(self.texture, k, axis=-1)
        return ViewProfile(np.roll(self.fraction, k), np.roll(self.weight, k), texture)


# --------------------------------------------------------------------------
# keystone correction
# --------------------------------------------------------------------------

def keystone_matrix(shape: tuple[int, int], pitch_deg: float, vfov_deg: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Homography that undoes the tilt of a camera pitched up or down.

    A tilted camera makes vertical lines converge, which stretches the part
    of the wall nearer the lens. After this warp, heights along the wall scale
    evenly again, so a simple ratio of pixel distances is exact.

    Returns the matrix and the (width, height) of a canvas that holds the
    whole warped frame.
    """
    h, w = shape
    if abs(pitch_deg) < 0.1:
        return np.eye(3), (w, h)
    focal = (h / 2) / np.tan(np.radians(vfov_deg) / 2)
    vy = -focal / np.tan(np.radians(pitch_deg))  # vanishing point of verticals, centred coords
    centre = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]], float)
    warp = np.array([[1, 0, 0], [0, 1, 0], [0, -1 / vy, 1]], float)
    m = warp @ centre
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ m.T
    corners = corners[:, :2] / corners[:, 2:]
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    # cap the growth so an extreme tilt cannot blow the canvas up
    out_w, out_h = int(min(np.ceil(x1 - x0), 2.5 * w)), int(min(np.ceil(y1 - y0), 2.5 * h))
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    return shift @ m, (out_w, out_h)


def apply_keystone(img: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if np.allclose(matrix, np.eye(3)):
        return img
    return cv2.warpPerspective(img, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------
# tank axis in the image
# --------------------------------------------------------------------------

def _arc_misfit(x: np.ndarray, y: np.ndarray, centre: float, radius: float, clip: float) -> float:
    """How badly a rim ellipse with this centre and half-width fits the skyline."""
    u = (x - centre) / radius
    if np.abs(u).max() > 1.03:
        return np.inf
    s = np.sqrt(np.clip(1 - u**2, 0, None))
    A = np.column_stack([np.ones_like(s), s])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = np.abs(A @ coef - y)
    return float(np.minimum(res, clip).mean())


def estimate_axis(
    det: WallDetection,
    radius_over_height: float | None = None,
    distance_ratio: float | None = None,
    edge_strength_min: float = 0.1,
) -> TankAxis:
    """Locate the tank's centre line and apparent radius.

    Uses the tank outlines where they are clear. Otherwise it fits the curve
    of the rim, which is an ellipse arc whose shape gives away where the tank
    sides are even when they fall outside the frame.

    `radius_over_height` (tank radius / shell height) bounds the answer: the
    wall's height in pixels fixes how wide the tank can look. With
    `distance_ratio` (camera-to-axis distance / radius) that width is exact.
    """
    h, w = det.shape
    xs = det.x[det.valid].astype(float)
    top = det.skyline[det.valid]
    span = xs[-1] - xs[0]
    y_mid = float(np.median(0.5 * (det.top + det.interface)))
    margin = 0.012 * w

    def usable(edge) -> float | None:
        if edge is None or edge.strength < edge_strength_min:
            return None
        x = float(edge.x_at(y_mid))
        return x if margin < x < w - margin else None

    left, right = usable(det.left_edge), usable(det.right_edge)
    wall_px = float(np.percentile((det.bottom - det.top)[det.valid], 90))
    if left is not None and right is not None and right - left > 0.8 * span:
        radius = 0.5 * (right - left)
        ratio = distance_ratio
        if ratio is None and radius_over_height:
            # A cylinder at distance ratio k looks sqrt((k-1)/(k+1)) times as
            # wide, relative to its front wall height, as it would from far
            # away. With the true proportions known, that gives k.
            q = (radius / wall_px) / radius_over_height
            if 0.3 < q < 0.95:
                ratio = (1 + q**2) / (1 - q**2)
        return TankAxis(0.5 * (left + right), radius, "both outlines", ratio)

    r_lo, r_hi = 0.5 * span, 3.0 * span
    if radius_over_height:
        far = wall_px * radius_over_height
        if distance_ratio:
            k = max(distance_ratio, 1.05)
            r_lo = r_hi = max(far * np.sqrt((k - 1) / (k + 1)), 0.5 * span)
        else:
            r_lo, r_hi = max(r_lo, 0.5 * far), max(min(r_hi, 1.08 * far), 0.5 * span * 1.02)
    curved = np.ptp(top) > 0.03 * h
    radii = np.linspace(r_lo, max(r_hi, r_lo), 120 if r_hi > r_lo else 1)
    clip = 0.03 * h
    best = (np.inf, None, None)
    if curved:
        if left is not None or right is not None:
            for r in radii:
                c = left + r if left is not None else right - r
                m = _arc_misfit(xs, top, c, r, clip)
                if m < best[0]:
                    best = (m, c, r)
            method = "one outline + rim curve"
        else:
            for r in radii:
                for c in np.linspace(xs[0] - 0.02 * span + r, xs[-1] + 0.02 * span - r, 40) if 2 * r > span else []:
                    m = _arc_misfit(xs, top, c, r, clip)
                    if m < best[0]:
                        best = (m, c, r)
            method = "rim curve"
        if best[1] is not None and best[0] < 0.6 * clip:
            return TankAxis(float(best[1]), float(best[2]), method, distance_ratio)

    # Nothing to go on: treat the detected span as the visible width of the tank.
    if left is not None:
        r = float(np.clip(0.5 * (xs[-1] - left) / 0.95, r_lo, max(r_hi, r_lo)))
        return TankAxis(left + r, r, "one outline + visible span", distance_ratio)
    if right is not None:
        r = float(np.clip(0.5 * (right - xs[0]) / 0.95, r_lo, max(r_hi, r_lo)))
        return TankAxis(right - r, r, "one outline + visible span", distance_ratio)
    return TankAxis(0.5 * (xs[0] + xs[-1]), 0.5 * span / 0.95, "visible span", distance_ratio)


# --------------------------------------------------------------------------
# columns -> wall azimuth
# --------------------------------------------------------------------------

def column_azimuth(u: np.ndarray, distance_ratio: float | None = None) -> np.ndarray:
    """Angle around the tank (radians) seen at normalised column `u`.

    `u` runs from -1 at the left outline to +1 at the right outline.
    `distance_ratio` is camera-to-axis distance over tank radius. Leave it
    out for a distant camera. A close camera sees less than half of the wall,
    and this corrects for it.
    """
    u = np.clip(u, -1, 1)
    if distance_ratio is None or distance_ratio > 50:
        return np.arcsin(u)
    k = max(distance_ratio, 1.05)
    t = u / np.sqrt(k**2 - 1)  # tangent of the viewing angle off the axis
    return np.arcsin(np.clip(t * k / np.sqrt(1 + t**2), -1, 1)) - np.arctan(t)


def _per_degree(theta_deg: np.ndarray, values: np.ndarray, view_azimuth_deg: float) -> np.ndarray:
    """Median of `values` in each one-degree strip of wall.

    Columns near the tank outline cover several degrees each, so strips with
    no column of their own are filled from their neighbours.
    """
    out = np.full(N_BINS, np.nan)
    keep = ~np.isnan(values)
    if keep.sum() < 2:
        return out
    rel = np.round(theta_deg[keep]).astype(int)
    vals = values[keep]
    span = np.arange(rel.min(), rel.max() + 1)
    med = np.array([np.median(vals[rel == r]) if (rel == r).any() else np.nan for r in span])
    known = ~np.isnan(med)
    out[np.round(span + view_azimuth_deg).astype(int) % N_BINS] = np.interp(span, span[known], med[known])
    return out


TEXTURE_BANDS = ((0.12, 0.38), (0.38, 0.64), (0.64, 0.88))  # shares of the wall between sediment line and rim


def _liquid_zone_brightness(thermal: np.ndarray, det: WallDetection) -> np.ndarray:
    """Mean wall temperature above the sediment line, per column, in three height bands.

    Paint patches, plate seams and fittings give each stretch of wall its own
    pattern. That pattern is what lets two photos of one tank be lined up.
    Returns an array of shape (bands, columns).
    """
    h = thermal.shape[0]
    csum = np.vstack([np.zeros((1, thermal.shape[1])), np.cumsum(thermal.astype(np.float64), axis=0)])
    gap = det.interface - det.top
    out = np.full((len(TEXTURE_BANDS), len(det.x)), np.nan)
    for k, (lo, hi) in enumerate(TEXTURE_BANDS):
        y0 = np.clip(np.round(det.interface - hi * gap).astype(int), 0, h - 1)
        y1 = np.clip(np.round(det.interface - lo * gap).astype(int), 0, h)
        ok = y1 - y0 >= 2
        out[k, ok] = (csum[y1[ok], det.x[ok]] - csum[y0[ok], det.x[ok]]) / (y1 - y0)[ok]
    return out


def view_profile(
    det: WallDetection,
    axis: TankAxis,
    view_azimuth_deg: float = 0.0,
    distance_ratio: float | None = None,
    u_max: float = 0.92,
    thermal: np.ndarray | None = None,
) -> ViewProfile:
    """Turn one detection into sediment share per degree of tank wall.

    `view_azimuth_deg` is the position of the camera around the tank. Angles
    grow counter-clockwise seen from above, so the right side of the photo
    maps to larger angles. Pass the heat map as `thermal` to also record the
    wall's brightness pattern, used to match photos of the same tank.
    """
    u = (det.x - axis.centre_x) / axis.radius_px
    ok = det.valid & (np.abs(u) <= u_max)
    theta = np.degrees(column_azimuth(u[ok], distance_ratio))

    fraction = _per_degree(theta, det.fraction[ok], view_azimuth_deg)
    weight = np.nan_to_num(_per_degree(theta, np.cos(np.radians(theta)), view_azimuth_deg))
    texture = None
    if thermal is not None:
        bands = _liquid_zone_brightness(thermal, det)[:, ok]
        texture = np.array([_per_degree(theta, band, view_azimuth_deg) for band in bands])
    return ViewProfile(fraction, weight, texture)


# --------------------------------------------------------------------------
# merging views and filling the unseen wall
# --------------------------------------------------------------------------

def _standardise(v: np.ndarray) -> np.ndarray:
    """Zero mean, unit spread over the measured bins, so palettes compare."""
    if np.isnan(v).all():
        return v
    spread = np.nanstd(v)
    return (v - np.nanmean(v)) / spread if spread > 1e-9 else v - np.nanmean(v)


def median_profile(profiles: list[ViewProfile]) -> ViewProfile:
    """Combine readings of the same view (e.g. one frame in several palettes)."""
    stack = np.array([p.fraction for p in profiles])
    seen = (~np.isnan(stack)).sum(axis=0)
    need = max(1, int(np.ceil(len(profiles) / 2)))
    fraction = np.full(N_BINS, np.nan)
    use = seen >= need
    fraction[use] = np.nanmedian(stack[:, use], axis=0)
    weight = np.where(use, np.nanmean(np.array([p.weight for p in profiles]), axis=0), 0.0)
    texture = None
    textures = [p.texture for p in profiles if p.texture is not None]
    if textures:
        texture = np.full(textures[0].shape, np.nan)
        for band in range(texture.shape[0]):
            tstack = np.array([_standardise(t[band]) for t in textures])
            has = use & (~np.isnan(tstack)).any(axis=0)
            if has.any():
                texture[band, has] = np.nanmedian(tstack[:, has], axis=0)
    return ViewProfile(fraction, weight, texture)


def merge_views(profiles: list[ViewProfile]) -> ViewProfile:
    """Weighted average of photos taken from different sides of the tank."""
    num = np.zeros(N_BINS)
    den = np.zeros(N_BINS)
    for p in profiles:
        ok = ~np.isnan(p.fraction)
        num[ok] += p.fraction[ok] * p.weight[ok]
        den[ok] += p.weight[ok]
    fraction = np.full(N_BINS, np.nan)
    fraction[den > 0] = num[den > 0] / den[den > 0]
    return ViewProfile(fraction, den)


def _circular_smooth(v: np.ndarray, window: int) -> np.ndarray:
    k = np.ones(window) / window
    return np.convolve(np.r_[v[-window:], v, v[:window]], k, mode="same")[window:-window]


def complete_profile(profile: ViewProfile, blend_deg: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Fill the wall no photo covered.

    Unseen wall takes the average of the measured wall, easing in over
    `blend_deg` degrees next to each measured stretch. Returns
    (fraction for all 360 degrees, mask of measured degrees).
    """
    measured = ~np.isnan(profile.fraction)
    if not measured.any():
        raise ValueError("Não há medidas da parede para montar o perfil.")
    mean = float(np.nanmean(profile.fraction))
    if measured.all():
        return _circular_smooth(profile.fraction, 5), measured

    full = profile.fraction.copy()
    idx = np.arange(N_BINS)
    known = np.flatnonzero(measured)
    # distance (deg) to the nearest measured bin on each side, walking the circle
    for b in np.flatnonzero(~measured):
        ahead = (known - b) % N_BINS
        behind = (b - known) % N_BINS
        da, db = ahead.min(), behind.min()
        va, vb = profile.fraction[known[ahead.argmin()]], profile.fraction[known[behind.argmin()]]
        if da + db <= 2 * blend_deg:  # short gap: go straight from one side to the other
            t = db / (da + db)
            full[b] = vb + (va - vb) * 0.5 * (1 - np.cos(np.pi * t))
        else:
            d, v = (da, va) if da < db else (db, vb)
            t = min(d / blend_deg, 1.0)
            full[b] = v + (mean - v) * 0.5 * (1 - np.cos(np.pi * t))
    del idx
    return _circular_smooth(full, 5), measured
