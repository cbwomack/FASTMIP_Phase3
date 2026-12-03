"""Figure specification and writer for standalone 16:9 HTML figures.

A figure has one message, a few HTML controls, and one Plotly view (traces + layout) per combination of control values.
"""
from __future__ import annotations

import base64
import itertools
import json
import shutil
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fastmip import paths
from fastmip.viz import theme

HERE = Path(__file__).parent
FIGURES: Path = paths.REPO_ROOT / "figures"
ASSET_FILES = ("frame.js", "style.css")


@dataclass(frozen=True)
class Control:
    """One HTML control: `options` are (value, label) pairs; `default` is the headline case."""

    id: str
    label: str
    options: tuple[tuple[str, str], ...]
    default: str


@dataclass(frozen=True)
class FigureSpec:
    """One figure. `views` maps a tuple of control values (in control order) to dict(traces, layout[, title, message, tags])."""

    slug: str
    title: str  # the one message, as a sentence
    message: str  # what is plotted and what "good" looks like
    caption: str  # setup details, shown below the stage, not exported
    controls: tuple[Control, ...]
    views: Mapping[tuple[str, ...], Mapping[str, Any]]
    source: str = ""  # where the data come from
    tags: tuple[str, ...] = ()  # short chips above the title (stage, status); a view adds its own after these


def clean(x: Any, digits: int = 5) -> Any:
    """Arrays to JSON-ready lists: rounded to `digits` significant digits, non-finite values to None."""
    if isinstance(x, Mapping):
        return {k: clean(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        if x.dtype.kind != "f":
            return x.tolist()
        return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in x.ravel()] if x.ndim == 1 else [clean(r, digits) for r in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(f"{float(x):.{digits}g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


def line(x: Any, y: Any, name: str, color: str, width: float = 2, dash: str = "solid", **extra: Any) -> dict:
    """One line trace."""
    return dict(type="scatter", mode="lines", x=x, y=y, name=name, line=dict(color=color, width=width, dash=dash), **extra)


def band(x: Any, lo: Any, mid: Any, hi: Any, name: str, color: str, hover: str | None = None) -> list[dict]:
    """Median line with a shaded range (three traces, one legend entry)."""
    quiet = dict(type="scatter", mode="lines", x=x, line=dict(width=0), showlegend=False, hoverinfo="skip", legendgroup=name)
    return [dict(quiet, y=lo), dict(quiet, y=hi, fill="tonexty", fillcolor=f"{color}/0.18"),
            line(x, mid, name, color, legendgroup=name, **({"hovertemplate": hover} if hover else {}))]


def points(x: Any, y: Any, name: str, color: str, err: Any = None, lines: bool = False, size: float = 9, **extra: Any) -> dict:
    """Markers (optionally joined by a line) with symmetric error bars `err`, or `err=(minus, plus)`."""
    trace = dict(type="scatter", mode="lines+markers" if lines else "markers", x=x, y=y, name=name,
                 marker=dict(color=color, size=size, line=dict(color="@bg", width=2)), line=dict(color=color, width=2), **extra)
    if err is not None:
        bar = dict(type="data", color=color, thickness=1.5, width=4)
        trace["error_y"] = dict(bar, symmetric=False, arrayminus=err[0], array=err[1]) if isinstance(err, tuple) else dict(bar, array=err)
    return trace


def box(y: Any, name: str, color: str, x: Any = None, **extra: Any) -> dict:
    """Box of a sample with all its points shown."""
    return dict(type="box", y=y, name=name, **({} if x is None else {"x": x}), boxpoints="all", jitter=0.45, pointpos=0,
                marker=dict(color=color, size=5, opacity=0.75), line=dict(color=color, width=1.5), fillcolor=f"{color}/0.16", **extra)


def bar(x: Any, y: Any, name: str, color: str, err: Any = None, **extra: Any) -> dict:
    """Bars, optionally with error bars."""
    trace = dict(type="bar", x=x, y=y, name=name, marker=dict(color=color, line=dict(width=0)), **extra)
    if err is not None:
        trace["error_y"] = dict(type="data", array=err, color="@ink2", thickness=1.5, width=4)
    return trace


def heatmap(z: Any, x: Sequence[str], y: Sequence[str], diverging: bool = False, zmin: float | None = None, zmax: float | None = None,
            text: Any = None, fmt: str = ".2f", colorbar_title: str = "", **extra: Any) -> dict:
    """Annotated heatmap. Magnitude: one hue (`diverging=False`). Polarity: two hues around a neutral midpoint, symmetric limits.

    `text` replaces the printed cell values (for example values on a log colour scale printed in linear units).
    """
    trace = dict(type="heatmap", z=z, x=list(x), y=list(y), colorscale=theme.DIVERGING if diverging else theme.SEQUENTIAL, xgap=3, ygap=3,
                 texttemplate="%{text}" if text is not None else f"%{{z:{fmt}}}", textfont=dict(family=theme.FONT_MONO, size=14),
                 colorbar=dict(outlinewidth=0, thickness=14, tickfont=dict(family=theme.FONT_MONO, size=13, color="@ink2"),
                               title=dict(text=colorbar_title, side="right", font=dict(size=14, color="@ink2"))), **extra)
    if text is not None:
        trace["text"] = text
    if zmin is not None:
        trace["zmin"] = zmin
    if zmax is not None:
        trace["zmax"] = zmax
    return trace


def wrap(text: str, width: int) -> str:
    """Line breaks for Plotly text."""
    return "<br>".join(textwrap.wrap(text, width))


def check(spec: FigureSpec) -> None:
    """Every combination of control values has a view; defaults exist."""
    for c in spec.controls:
        if c.default not in dict(c.options):
            raise ValueError(f"control '{c.id}': default '{c.default}' is not an option")
    missing = [k for k in itertools.product(*[[v for v, _ in c.options] for c in spec.controls]) if k not in spec.views]
    if missing:
        raise ValueError(f"figure '{spec.slug}': no view for {missing[:3]} ({len(missing)} missing)")


def payload(spec: FigureSpec) -> dict:
    """Everything the page script needs, JSON-ready."""
    views = {}
    for key, v in spec.views.items():
        views["|".join(key)] = clean(dict(traces=list(v["traces"]), layout=dict(v.get("layout", {})),
                                          title=wrap(v.get("title", spec.title), 74), message=wrap(v.get("message", spec.message), 128),
                                          tags=list(spec.tags) + list(v.get("tags", ()))))
    return dict(slug=spec.slug, controls=[dict(id=c.id, label=c.label, options=list(map(list, c.options)), default=c.default) for c in spec.controls],
                views=views, theme=theme.TOKENS, base=theme.base_layout(), scale=theme.EXPORT_SCALE)


def font_faces(fonts: Path, inline: bool) -> str:
    """@font-face rules for the woff2 files present in `fonts` (file name: <family>-<weight>.woff2, e.g. IBMPlexSans-400.woff2)."""
    names = {"IBMPlexSans": "IBM Plex Sans", "IBMPlexMono": "IBM Plex Mono"}
    rules = []
    for f in sorted(fonts.glob("*.woff2")):
        family, _, weight = f.stem.partition("-")
        if family in names and weight.isdigit():
            url = "data:font/woff2;base64," + base64.b64encode(f.read_bytes()).decode() if inline else f"fonts/{f.name}"
            rules.append(f"@font-face{{font-family:'{names[family]}';font-weight:{weight};font-display:swap;src:url({url}) format('woff2')}}")
    return "\n".join(rules)


def css_tokens() -> str:
    """CSS variables for both themes, from theme.TOKENS (dark is the default)."""
    block = lambda mode: ";".join(f"--{k}:{v}" for k, v in theme.TOKENS[mode].items())
    return (f":root{{{block('dark')};color-scheme:dark;--font-text:{theme.FONT_TEXT};--font-mono:{theme.FONT_MONO}}}\n"
            f":root[data-theme='light']{{{block('light')};color-scheme:light}}\n")


def write_assets(directory: Path | None = None) -> Path:
    """Write the shared files (Plotly script, frame script, style sheet with tokens and fonts) to `figures/assets/`."""
    import plotly

    directory = Path(directory or FIGURES / "assets")
    (directory / "fonts").mkdir(parents=True, exist_ok=True)
    target = directory / "plotly.min.js"
    if not target.exists():
        shutil.copyfile(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", target)
    (directory / "frame.js").write_text((HERE / "frame.js").read_text())
    (directory / "style.css").write_text(css_tokens() + font_faces(directory / "fonts", False) + "\n" + (HERE / "style.css").read_text())
    return directory


def write_figure(spec: FigureSpec, path: Path | str | None = None, inline: bool = False) -> Path:
    """Write the figure as HTML. Default: next to `assets/` (shared files). `inline=True`: one self-contained file."""
    check(spec)
    path = Path(path or FIGURES / f"{spec.slug}.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    assets = write_assets(path.parent / "assets")
    if inline:
        style = css_tokens() + font_faces(assets / "fonts", True) + "\n" + (HERE / "style.css").read_text()
        head = f"<style>{style}</style>\n<script>{(assets / 'plotly.min.js').read_text()}</script>"
        tail = f"<script>{(HERE / 'frame.js').read_text()}</script>"
    else:
        head = '<link rel="stylesheet" href="assets/style.css">\n<script src="assets/plotly.min.js"></script>'
        tail = '<script src="assets/frame.js"></script>'
    data = json.dumps(payload(spec), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
    html = (HERE / "frame.html").read_text()
    for k, v in dict(TITLE=esc(spec.title), HEAD=head, CAPTION=esc(spec.caption), SOURCE=esc(spec.source), DATA=data, TAIL=tail).items():
        html = html.replace(f"{{{{{k}}}}}", v)
    path.write_text(html)
    return path


def write_index(directory: Path | None = None) -> Path:
    """Write `index.html`: a list of the figures in the folder, by title."""
    import re

    directory = Path(directory or FIGURES)
    rows = []
    for page in sorted(directory.glob("*.html")):
        title = re.search(r"<title>(.*?)</title>", page.read_text(), re.S)
        if page.name != "index.html" and not page.name.startswith("_") and title:
            rows.append(f'<li><a href="{page.name}">{title.group(1)}</a> <code>{page.stem}</code></li>')
    html = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8"><title>FASTMIP Phase 3 figures</title>'
            '<link rel="stylesheet" href="assets/style.css"><style>body{max-width:60rem;margin:3rem auto;padding:0 1.5rem;'
            'font-family:var(--font-text);background:var(--bg);color:var(--ink);line-height:1.6}a{color:var(--cat1)}'
            'code{font-family:var(--font-mono);color:var(--muted);font-size:.85em}li{margin:.6rem 0}</style></head>'
            f'<body><h1>FASTMIP Phase 3 figures</h1><ul>{"".join(rows)}</ul></body></html>')
    (directory / "index.html").write_text(html)
    return directory / "index.html"
