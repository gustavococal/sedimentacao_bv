"""Measure settled sediment in a tank from infrared photos."""

from .analysis import PhotoOptions, PhotoResult, analyse_photo, build_model
from .detect import DetectionError, DetectParams, WallDetection, detect_wall
from .model3d import TankModel
from .palette import to_thermal
from .registration import register_views

__all__ = [
    "PhotoOptions",
    "PhotoResult",
    "analyse_photo",
    "build_model",
    "DetectionError",
    "DetectParams",
    "WallDetection",
    "detect_wall",
    "TankModel",
    "to_thermal",
    "register_views",
]
__version__ = "0.2.0"
