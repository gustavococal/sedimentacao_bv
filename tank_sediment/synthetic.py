"""Render synthetic infrared views of a tank with a known sediment bed.

The renderer is a small ray tracer with a pinhole camera. Its output has a
known ground truth, which makes it the reference for testing the detector
and the geometry, and a way to try the tool without field photos.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


def render_tank(
    width: int = 480,
    height: int = 360,
    diameter: float = 20.0,
    tank_height: float = 10.0,
    sediment: float | Callable[[np.ndarray], np.ndarray] = 0.25,
    camera_azimuth_deg: float = 0.0,
    camera_distance: float = 32.0,
    camera_height: float = 1.7,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    vfov_deg: float = 45.0,
    liquid_temp: float = 0.90,
    sediment_temp: float = 0.60,
    fill: float = 1.0,
    vapour_temp: float = 0.68,
    ground_temp: float = 0.45,
    sky_temp: float = 0.05,
    noise: float = 0.015,
    seed: int = 0,
    wall_pattern: float = 0.0,
    pattern_seed: int = 7,
) -> np.ndarray:
    """Return a heat map (float32, 0 cold to 1 hot) of a cylindrical tank.

    sediment         share of shell height filled with sediment. A number for a
                     level bed, or a function of wall angle (radians) for an
                     uneven one.
    fill             liquid surface as a share of shell height. Below 1, the wall
                     above it shows at `vapour_temp`.
    camera_distance  metres from the camera to the tank axis.
    pitch_deg        camera tilt, positive when aimed upward.
    yaw_deg          pan to the left of the tank axis, to push the tank off centre.
    wall_pattern     strength of an irregular brightness pattern fixed to the wall
                     (paint patches). The same `pattern_seed` gives the same tank.
    """
    rng = np.random.default_rng(seed)
    R, H = diameter / 2, tank_height
    a, p, yw = np.radians(camera_azimuth_deg), np.radians(pitch_deg), np.radians(yaw_deg)
    cam = np.array([camera_distance * np.cos(a), camera_distance * np.sin(a), camera_height])

    heading = a + np.pi + yw  # direction the camera faces, in the ground plane
    fwd = np.array([np.cos(heading) * np.cos(p), np.sin(heading) * np.cos(p), np.sin(p)])
    # looking along +forward with z up, the image's right-hand side is forward x up
    right = np.cross(np.array([np.cos(heading), np.sin(heading), 0.0]), np.array([0.0, 0.0, 1.0]))
    up = np.cross(right, fwd)

    focal = (height / 2) / np.tan(np.radians(vfov_deg) / 2)
    jj, ii = np.meshgrid(np.arange(width) - (width - 1) / 2, np.arange(height) - (height - 1) / 2)
    d = fwd[None, None, :] * focal + right[None, None, :] * jj[..., None] - up[None, None, :] * ii[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)

    img = np.full((height, width), sky_temp, dtype=np.float64)
    img += 0.03 * (ii - ii.min()) / np.ptp(ii)  # sky warms slightly toward the horizon

    # ground plane z = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = np.where(d[..., 2] < -1e-6, -cam[2] / d[..., 2], np.inf)
    gx = cam[0] + t_ground * d[..., 0]
    gy = cam[1] + t_ground * d[..., 1]
    hit_ground = np.isfinite(t_ground)
    streaks = 0.10 * np.sin(0.45 * np.nan_to_num(gx) + 1.3) * np.cos(0.21 * np.nan_to_num(gy))
    img[hit_ground] = (ground_temp + streaks)[hit_ground]

    # cylinder wall x^2 + y^2 = R^2
    A = d[..., 0] ** 2 + d[..., 1] ** 2
    B = 2 * (cam[0] * d[..., 0] + cam[1] * d[..., 1])
    C = cam[0] ** 2 + cam[1] ** 2 - R**2
    disc = B**2 - 4 * A * C
    with np.errstate(divide="ignore", invalid="ignore"):
        t_wall = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), np.inf)
    wz = cam[2] + t_wall * d[..., 2]
    hit_wall = np.isfinite(t_wall) & (t_wall > 0) & (wz >= 0) & (wz <= H) & (t_wall < t_ground)
    phi = np.arctan2(cam[1] + t_wall * d[..., 1], cam[0] + t_wall * d[..., 0])

    level = sediment(phi) if callable(sediment) else np.full_like(phi, float(sediment))
    wall = np.where(wz < level * H, sediment_temp, liquid_temp)
    if fill < 1.0:  # empty space above the liquid surface
        wall = np.where(wz > fill * H, vapour_temp, wall)
    wall = wall + 0.02 * np.sin(14 * phi)  # plate seams
    if wall_pattern:
        # Smooth random brightness around the wall. Two independent patterns,
        # one at the floor and one at the rim, blend with height.
        prng = np.random.default_rng(pattern_seed)
        kernel = np.exp(-0.5 * (np.arange(-12, 13) / 3.5) ** 2)
        deg = np.degrees(phi) % 360
        layers = []
        for _ in range(2):
            raw = prng.normal(size=360)
            smooth = np.convolve(np.r_[raw[-12:], raw, raw[:12]], kernel, mode="valid")
            smooth /= smooth.std()
            layers.append(np.interp(deg, np.arange(361), np.r_[smooth, smooth[0]]))
        up = np.clip(wz / H, 0, 1)
        wall = wall + wall_pattern * ((1 - up) * layers[0] + up * layers[1])
    img[hit_wall] = wall[hit_wall]

    # roof, for cameras above the rim
    with np.errstate(divide="ignore", invalid="ignore"):
        t_roof = np.where(d[..., 2] < -1e-6, (H - cam[2]) / d[..., 2], np.inf)
    rx, ry = cam[0] + t_roof * d[..., 0], cam[1] + t_roof * d[..., 1]
    hit_roof = np.isfinite(t_roof) & (t_roof > 0) & (rx**2 + ry**2 <= R**2) & (cam[2] > H)
    img[hit_roof] = 0.5 * (liquid_temp + ground_temp)

    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def colourise(thermal: np.ndarray, palette: str = "white-hot") -> np.ndarray:
    """Turn a heat map into a BGR picture the way a camera would export it."""
    from .palette import GREY_PALETTES, _lut

    idx = np.clip(np.round(thermal * 255), 0, 255).astype(np.uint8)
    if palette in GREY_PALETTES:
        g = idx if palette == "white-hot" else 255 - idx
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return _lut(palette)[idx].astype(np.uint8)
