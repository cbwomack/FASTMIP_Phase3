"""Project visual style: colour tokens for the dark and light themes, fixed hues per entity, base Plotly layout.

Colours in figure specs are tokens ('@ink', '@cat1', '@cat1/0.2' with opacity); the page resolves them per theme.
"""
from __future__ import annotations

FONT_TEXT = "'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace"

CATEGORICAL = ("cat1", "cat2", "cat3", "cat4", "cat5", "cat6")  # cyan, amber, coral, green, violet, pink; fixed order

TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#06141d", "panel": "#0b202c", "grid": "#16303d", "axis": "#2b4a59",
        "ink": "#e6f1f4", "ink2": "#9fb6bf", "muted": "#6f8a95",
        "cat1": "#2ee3f5", "cat2": "#ec9f38", "cat3": "#ee4b60", "cat4": "#68f683", "cat5": "#7566d9", "cat6": "#f274dd",
    },
    "light": {
        "bg": "#f5f8f9", "panel": "#ffffff", "grid": "#dde6e9", "axis": "#a9bac1",
        "ink": "#0c1f29", "ink2": "#3f5560", "muted": "#6b7f88",
        "cat1": "#1c9a9e", "cat2": "#bb8420", "cat3": "#c92d38", "cat4": "#0b7107", "cat5": "#4436ad", "cat6": "#902b74",
    },
}

# one hue per entity in every figure; ESM data are ink, never a series colour
ENTITY_HUE: dict[str, str] = {
    "esm": "@ink", "mesmer_k2": "@cat1", "pattern_scaling": "@cat2", "best_form": "@cat4",
    "memory": "@cat3", "control": "@cat5", "aerosol": "@cat6",
}

SEQUENTIAL = [[0.0, "@grid"], [1.0, "@cat1"]]  # magnitude: one hue
DIVERGING = [[0.0, "@cat3"], [0.5, "@grid"], [1.0, "@cat1"]]  # polarity: two hues, neutral midpoint

WIDTH, HEIGHT, EXPORT_SCALE = 1280, 720, 1.5  # 16:9 stage; export 1920 x 1080


def base_layout() -> dict:
    """Plotly layout shared by all figures (tokens unresolved)."""
    axis = dict(gridcolor="@grid", linecolor="@axis", zeroline=False, showline=True, ticks="outside", tickcolor="@axis",
                ticklen=5, tickfont=dict(family=FONT_MONO, size=14, color="@ink2"),
                title=dict(font=dict(size=17, color="@ink2"), standoff=14), automargin=True)
    return dict(
        width=WIDTH, height=HEIGHT, autosize=False,
        font=dict(family=FONT_TEXT, size=15, color="@ink"),
        paper_bgcolor="@bg", plot_bgcolor="@bg",
        colorway=[f"@{c}" for c in CATEGORICAL],
        margin=dict(l=96, r=48, t=168, b=84),
        title=dict(x=0.0, xref="paper", xanchor="left", y=0.95, yanchor="top", pad=dict(l=0),
                   font=dict(size=27, color="@ink"), subtitle=dict(font=dict(size=16, color="@ink2"))),
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=14, color="@ink2"), itemsizing="constant"),
        hovermode="closest", barcornerradius=4, bargap=0.25, boxgap=0.35,
        hoverlabel=dict(bgcolor="@panel", bordercolor="@axis", font=dict(family=FONT_MONO, size=13, color="@ink")),
    )
