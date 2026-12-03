"""Project figure style: palette separation and contrast, and the HTML figure writer."""
import json
import re

import numpy as np
import pytest

from fastmip.viz import Control, FigureSpec, band, line, theme, write_figure
from fastmip.viz.color import contrast, palette_report


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_palette_is_separable_and_visible(mode):
    """All pairs of series colours stay apart for normal and red-green colour-blind vision, and stand out from the ground."""
    tokens = theme.TOKENS[mode]
    report = palette_report([tokens[c] for c in theme.CATEGORICAL], tokens["bg"])
    assert report["min_cvd"] >= 8.0, report
    assert report["min_normal"] >= 15.0, report
    assert report["min_contrast"] >= 3.0, report
    assert report["min_chroma"] >= 0.10, report
    assert contrast(tokens["ink"], tokens["bg"]) >= 7.0 and contrast(tokens["ink2"], tokens["bg"]) >= 4.5


def test_themes_define_the_same_tokens():
    assert set(theme.TOKENS["dark"]) == set(theme.TOKENS["light"])
    used = {m.group(1) for m in re.finditer(r"@([a-z0-9]+)", json.dumps([theme.base_layout(), theme.ENTITY_HUE, theme.SEQUENTIAL, theme.DIVERGING]))}
    assert used <= set(theme.TOKENS["dark"])


def spec(views):
    controls = (Control("noise", "Noise", (("process", "Process"), ("observation", "Observation")), "process"),)
    return FigureSpec("demo", "A title", "A message", "A caption", controls, views)


def test_write_figure_round_trip(tmp_path):
    """The written page holds every view, with arrays rounded and non-finite values as null."""
    x = np.arange(4.0)
    view = dict(traces=[*band(x, x - 1, x, x + 1, "median", "@cat1"), line(x, np.array([1.0, np.nan, 1 / 3, 2.0]), "law", "@ink")], layout={})
    for inline in (False, True):
        path = write_figure(spec({("process",): view, ("observation",): view}), tmp_path / "demo.html", inline=inline)
        html = path.read_text()
        data = json.loads(re.search(r'<script id="spec" type="application/json">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
        assert set(data["views"]) == {"process", "observation"}
        assert data["views"]["process"]["traces"][3]["y"] == [1.0, None, 0.33333, 2.0]
        assert ("assets/plotly.min.js" in html) != inline
    assert (tmp_path / "assets" / "style.css").exists()


def test_missing_view_or_default_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no view"):
        write_figure(spec({("process",): dict(traces=[], layout={})}), tmp_path / "x.html")
    bad = FigureSpec("demo", "t", "m", "c", (Control("a", "A", (("x", "X"),), "y"),), {("x",): dict(traces=[], layout={})})
    with pytest.raises(ValueError, match="default"):
        write_figure(bad, tmp_path / "x.html")


def test_tags_reach_the_payload(tmp_path):
    """Figure tags come first in every view; a view's own tags follow; a view without tags gets the figure tags only."""
    views = {("process",): dict(traces=[], layout={}, tags=["Process only"]), ("observation",): dict(traces=[], layout={})}
    figure = FigureSpec("demo", "t", "m", "c", spec(views).controls, views, tags=("Stage 1", "Draft"))
    html = write_figure(figure, tmp_path / "demo.html").read_text()
    data = json.loads(re.search(r'<script id="spec" type="application/json">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    assert data["views"]["process"]["tags"] == ["Stage 1", "Draft", "Process only"]
    assert data["views"]["observation"]["tags"] == ["Stage 1", "Draft"]


def test_frame_script_has_embed_mode(tmp_path):
    """The `#embed` hash token is handled in the source frame script and in the written shared asset."""
    from pathlib import Path

    import fastmip.viz as viz
    from fastmip.viz import write_assets

    source = (Path(viz.__file__).parent / "frame.js").read_text()
    written = (write_assets(tmp_path / "assets") / "frame.js").read_text()
    for js in (source, written):
        assert 'part === "embed"' in js and 'classList.add("embed")' in js
    assert ".embed #back" in (tmp_path / "assets" / "style.css").read_text()
