"""Number formatting for the Portuguese (Brazil) interface."""

from __future__ import annotations


def fmt(value: float, decimals: int = 1) -> str:
    """A number with a decimal comma and dots between thousands: 1.234,5"""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def fmt_g(value: float) -> str:
    """A short number with a decimal comma, without trailing zeros: 18 or 9,5"""
    return f"{value:g}".replace(".", ",")


def signed_angle(deg: float) -> str:
    """An angle for display: 0°, +25° or -40°."""
    return "0°" if round(deg) == 0 else f"{deg:+.0f}°"
