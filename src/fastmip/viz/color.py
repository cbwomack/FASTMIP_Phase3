"""Colour checks for the project palette (host-side, numpy only).

OKLab distances, simulated red-green colour blindness (Machado et al. 2009, full severity) and WCAG contrast.
"""
from __future__ import annotations

import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_CVD = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
}


def linear_rgb(hex_color: str) -> np.ndarray:
    """Linear-light RGB in [0, 1] of a '#rrggbb' colour."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb_linear: np.ndarray) -> np.ndarray:
    """OKLab coordinates (L, a, b) of a linear RGB colour."""
    return _M2 @ np.cbrt(_M1 @ np.clip(rgb_linear, 0.0, 1.0))


def lightness_chroma(hex_color: str) -> tuple[float, float]:
    """OKLCH lightness and chroma."""
    L, a, b = oklab(linear_rgb(hex_color))
    return float(L), float(np.hypot(a, b))


def delta_e(a: str, b: str, vision: str = "normal") -> float:
    """OKLab distance x 100 between two colours, seen with normal, 'protan' or 'deutan' vision."""
    sim = (lambda c: c) if vision == "normal" else (lambda c: _CVD[vision] @ c)
    return float(100 * np.linalg.norm(oklab(sim(linear_rgb(a))) - oklab(sim(linear_rgb(b)))))


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours."""
    lum = sorted((float(np.array([0.2126, 0.7152, 0.0722]) @ linear_rgb(c)) for c in (a, b)), reverse=True)
    return (lum[0] + 0.05) / (lum[1] + 0.05)


def palette_report(colors: list[str], surface: str) -> dict[str, float]:
    """Worst-case numbers for a categorical palette: all pairs, each vision type, contrast and chroma."""
    pairs = [(a, b) for i, a in enumerate(colors) for b in colors[i + 1:]]
    return {
        "min_normal": min(delta_e(a, b) for a, b in pairs),
        "min_cvd": min(delta_e(a, b, v) for a, b in pairs for v in _CVD),
        "min_contrast": min(contrast(c, surface) for c in colors),
        "min_chroma": min(lightness_chroma(c)[1] for c in colors),
    }
