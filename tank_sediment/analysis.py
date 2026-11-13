"""End-to-end analysis: photos in, sediment measurements and tank model out."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detect import DetectionError, DetectParams, WallDetection, detect_wall
from .geometry import (
    TankAxis,
    ViewProfile,
    apply_keystone,
    complete_profile,
    estimate_axis,
    keystone_matrix,
    median_profile,
    merge_views,
    view_profile,
)
from .imageio import Panel, load_panels
from .model3d import TankModel
from .palette import GREY_PALETTES, to_thermal


@dataclass
class PhotoOptions:
    azimuth_deg: float | None = None  # where the camera stood around the tank, if known
    distance_m: float | None = None  # camera to nearest point of the tank wall
    pitch_deg: float = 0.0  # camera tilt, positive when aimed upward
    vfov_deg: float = 45.0  # vertical field of view of the lens
    palette: str = "auto"
    panel: str | int = "all"
    crop: tuple[int, int, int, int] | None = None
    top_line: list[tuple[float, float]] | None = None  # source-pixel coordinates
    bottom_line: list[tuple[float, float]] | None = None
    sediment_line: list[tuple[float, float]] | None = None  # rough, pixels of the frame
    fill_line: list[tuple[float, float]] | None = None  # rough liquid surface, pixels of the frame
    grid: tuple[int, int] | None = None  # pictures across and down in the file, when the person says
    min_contrast: float = 0.08
    skip_lines: int = 0


@dataclass
class PanelResult:
    panel: Panel
    image: np.ndarray  # frame as analysed (keystone-corrected when a pitch was given)
    palette: dict
    thermal: np.ndarray | None = None  # heat map of `image`, 0 cold to 1 hot
    detection: WallDetection | None = None
    axis: TankAxis | None = None
    profile: ViewProfile | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.detection is not None

    @property
    def fraction(self) -> float:
        """Mean sediment share of shell height over the wall this frame measured."""
        return float(np.nanmean(self.profile.fraction))


@dataclass
class PhotoResult:
    path: Path
    options: PhotoOptions
    panels: list[PanelResult] = field(default_factory=list)
    profile: ViewProfile | None = None  # wall measurements, angles relative to the camera
    azimuth_deg: float = 0.0  # where the camera stood around the tank
    azimuth_source: str = "default"  # command line, matched, placed by user, default

    def __post_init__(self) -> None:
        if self.options.azimuth_deg is not None:
            self.azimuth_deg = float(self.options.azimuth_deg)
            self.azimuth_source = "command line"

    @property
    def ok(self) -> bool:
        return self.profile is not None

    @property
    def wall_profile(self) -> ViewProfile:
        """Measurements placed on the tank wall, using the camera position."""
        return self.profile.rotated(self.azimuth_deg)

    @property
    def fraction(self) -> float:
        return float(np.nanmean(self.profile.fraction))

    @property
    def liquid_level(self) -> float | None:
        """Liquid surface over shell height, if the photo shows a fill line."""
        values = [p.detection.liquid_level for p in self.panels if p.ok and p.detection.liquid_level is not None]
        return float(np.median(values)) if values else None

    @property
    def spread(self) -> float:
        """Disagreement between the frames of this file (one standard deviation)."""
        values = [p.fraction for p in self.panels if p.ok]
        return float(np.std(values)) if len(values) > 1 else 0.0


def _to_working(points, panel: Panel):
    """Scale hand-drawn points, given in pixels of the frame, to the analysed resolution.

    Frame pixels count from the frame's own top-left corner. A montage's
    frames show one scene, so one set of points fits every frame.
    """
    if not points:
        return None
    dx, dy = panel.hand_offset
    return [((float(x) - dx) * panel.scale, (float(y) - dy) * panel.scale) for x, y in points]


def analyse_photo(
    path: str | Path,
    options: PhotoOptions | None = None,
    diameter: float | None = None,
    height: float | None = None,
) -> PhotoResult:
    """Run palette conversion, detection and wall mapping on one image file.

    The tank's diameter and shell height (metres) are optional here. They
    sharpen the estimate of which part of the wall the photo shows.
    """
    opt = options or PhotoOptions()
    result = PhotoResult(Path(path), opt)
    radius = diameter / 2 if diameter else None
    ratio = (opt.distance_m + radius) / radius if (opt.distance_m is not None and radius) else None
    aspect = radius / height if (radius and height) else None

    panels = load_panels(path, crop=opt.crop, panel=opt.panel, grid=opt.grid)
    prepared = []
    for panel in panels:
        matrix, size = keystone_matrix(panel.image.shape[:2], opt.pitch_deg, opt.vfov_deg)
        image = apply_keystone(panel.image, matrix, size)
        prepared.append((panel, matrix, image, *to_thermal(image, opt.palette)))

    # A greyscale frame cannot say which end is hot. Frames of one montage show
    # the same scene, so a colour frame next to it settles the question.
    if opt.palette == "auto":
        refs = [t for _, _, _, t, info in prepared if info["palette"] not in GREY_PALETTES + ("luminance-fallback",)]
        if refs:
            ref = np.median([cv2.resize(r, (96, 96), interpolation=cv2.INTER_AREA) for r in refs], axis=0)
            for k, (panel, matrix, image, thermal, info) in enumerate(prepared):
                if info["palette"] in GREY_PALETTES:
                    small = cv2.resize(thermal, (96, 96), interpolation=cv2.INTER_AREA)
                    agrees = float(np.corrcoef(small.ravel(), ref.ravel())[0, 1])
                    if agrees < -0.5:  # this frame's heat runs the wrong way round
                        flipped = "black-hot" if info["palette"] == "white-hot" else "white-hot"
                        prepared[k] = (panel, matrix, image, 1.0 - thermal, {**info, "palette": flipped, "detected": flipped})

    for panel, matrix, image, thermal, info in prepared:
        pr = PanelResult(panel, image, info, thermal)
        params = DetectParams(
            min_contrast=opt.min_contrast,
            skip_lines=opt.skip_lines,
            top_line=_to_working(opt.top_line, panel),
            bottom_line=_to_working(opt.bottom_line, panel),
            interface_line=_to_working(opt.sediment_line, panel),
            fill_line=_to_working(opt.fill_line, panel),
        )
        try:
            pr.detection = detect_wall(thermal, params)
            pr.axis = estimate_axis(pr.detection, aspect, ratio)
            pr.profile = view_profile(pr.detection, pr.axis, 0.0, pr.axis.distance_ratio, thermal=thermal)
            if np.isnan(pr.profile.fraction).all():
                raise DetectionError("The sediment line was found only at the very edge of the tank.")
        except DetectionError as exc:
            pr.detection, pr.profile, pr.error = None, None, str(exc)
        result.panels.append(pr)

    good = [p.profile for p in result.panels if p.ok]
    if good:
        result.profile = median_profile(good) if len(good) > 1 else good[0]
        if np.isnan(result.profile.fraction).all():
            result.profile = good[0]
    return result


def needs_help(photo: PhotoResult) -> list[str]:
    """Reasons the automatic reading of a photo should not be trusted. Empty = fine."""
    frames = photo.panels
    good = [p for p in frames if p.ok]
    hand = any(p.ok and any("by hand" in n or "supplied by user" in n for n in p.detection.notes) for p in frames)
    if not good:
        errors = sorted({p.error for p in frames if p.error})
        return ["The app found no sediment line: " + " ".join(errors)]
    if hand:
        return []
    reasons = []
    if len(good) < len(frames) / 2 + 0.01 and len(frames) > 1:
        reasons.append(f"Only {len(good)} of the {len(frames)} pictures in the file gave a reading.")
    if photo.spread > 0.03:
        reasons.append(f"The pictures in the file disagree by {100 * photo.spread:.1f} points.")
    flagged = [p for p in good if any("out of the frame" in n or "agree on the tank base" in n for n in p.detection.notes)]
    if len(flagged) > len(good) / 2:
        reasons.append("The app is unsure where the tank's rim or base is.")
    unsure = [p for p in good if any("may be the fill line" in n for n in p.detection.notes)]
    if len(unsure) > len(good) / 2:
        reasons.append("The wall shows two lines. The app cannot tell if the upper one is the fill line of a tank that is not full.")
    elif photo.liquid_level is None and photo.fraction > 0.5:
        reasons.append(f"The line found sits at {100 * photo.fraction:.0f}% of the shell height. "
                       "It may be the fill line of a tank that is not full.")
    if any(p.palette.get("palette") == "luminance-fallback" for p in frames):
        reasons.append("The colours match no palette the app knows. The file may hold several pictures.")
    return reasons


def build_model(
    photos: list[PhotoResult],
    diameter: float,
    height: float,
    fill_height: float | None = None,
) -> TankModel:
    """Merge every photo into one wall profile and build the tank model."""
    usable = [p for p in photos if p.ok]
    if not usable:
        raise DetectionError("No photo produced a sediment reading.")
    merged = merge_views([p.wall_profile for p in usable])
    fraction, measured = complete_profile(merged)
    if fill_height is None:
        # use the liquid surface seen in the photos, else assume a full tank
        levels = [p.liquid_level for p in usable if p.liquid_level is not None]
        fill_height = height * float(np.mean(levels)) if levels else height
    fill = float(np.clip(fill_height, 0.0, height))
    views = [
        {
            "label": f"Photo {i + 1}",
            "azimuth_deg": p.azimuth_deg,
            "distance_m": None if p.options.distance_m is None else p.options.distance_m + diameter / 2,
        }
        for i, p in enumerate(photos)
        if p.ok
    ]
    return TankModel(
        diameter=diameter,
        height=height,
        fill_height=fill,
        wall_height=np.clip(fraction * height, 0.0, fill),
        measured=measured,
        views=views,
    )
