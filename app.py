"""
MedicalImage Navigator — experimental medical image research & visualization console.

Run:            streamlit run app.py
Headless tests: python -m unittest app -v

EXPERIMENTAL RESEARCH SOFTWARE.
All model outputs are experimental research results.
Not for clinical use. No autonomous diagnosis or treatment recommendation.

Everything (app, demo datasets, experiments, tests, docs, recording guide)
lives in this single file by design.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import re
import tempfile
import time
import unittest
import zipfile
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
from scipy import ndimage as ndi
from skimage import data as skdata, exposure, filters, measure, morphology, transform
from skimage.feature import blob_log
from skimage.segmentation import chan_vese, clear_border

try:
    import nibabel as nib
    HAS_NIB = True
except Exception:
    HAS_NIB = False

try:
    import pydicom
    HAS_DCM = True
except Exception:
    HAS_DCM = False

HAS_MONAI = bool(importlib.util.find_spec("monai") and importlib.util.find_spec("torch"))

# Optional graceful cine fallback for very old Streamlit builds
if hasattr(st, "fragment"):
    fragment = st.fragment
else:
    def fragment(**_kw):
        def deco(f):
            return f
        return deco

# ----------------------------------------------------------------------------------
# Palette — radiology console: deep ink fields, scan-cyan dominant, class-coded accents
# ----------------------------------------------------------------------------------
BG, SURF, SURF2, LINE = "#070d15", "#0c1826", "#10233a", "#1b3550"
TXT, MUT = "#dce9f5", "#7e96ac"
CYAN, BLUE, SKY = "#22d3ee", "#60a5fa", "#38bdf8"
MAG, PINK, AMBER = "#e879f9", "#f472b6", "#fbbf24"
GREEN, RED, LIME, VIOLET = "#34d399", "#f87171", "#a3e635", "#a78bfa"

pio.templates["mn_dark"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURF,
    font=dict(color=TXT, family="Space Grotesk, sans-serif", size=12),
    colorway=[CYAN, MAG, AMBER, GREEN, BLUE, PINK, LIME, VIOLET],
    xaxis=dict(gridcolor=LINE, zerolinecolor=LINE),
    yaxis=dict(gridcolor=LINE, zerolinecolor=LINE),
    margin=dict(l=48, r=18, t=44, b=40), height=320,
    legend=dict(bgcolor="rgba(12,24,38,0.6)", bordercolor=LINE, borderwidth=1),
    title=dict(font=dict(size=15, color="#eaf6ff")),
))
pio.templates.default = "mn_dark"
PCFG = {"displayModeBar": False}

SAFETY = ("EXPERIMENTAL RESEARCH PLATFORM — all outputs are experimental research results. "
          "Not validated for clinical use. No autonomous diagnosis or treatment recommendation.")

NAV = ["🎬 Live Viewer", "📥 Ingest & Formats", "🧪 Preprocess", "🗂️ Datasets",
       "🧠 Segmentation Lab", "✏️ Annotate", "📈 Evaluate", "⚖️ Compare",
       "📄 Reports", "🧭 Docs & QA"]

CMAPS = ["gray", "bone", "hot", "viridis", "magma", "inferno"]
MODES = ["Axial cine", "Coronal", "Sagittal", "MIP axial", "Montage 4×4"]

MEDMNIST_URL = "https://zenodo.org/records/10519652/files/{name}.npz?download=1"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root { color-scheme: dark; }
html, body, [class*="css"] { font-family: 'Space Grotesk', ui-sans-serif, sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 520px at 85% -10%, rgba(232,121,249,0.10), transparent 60%),
    radial-gradient(900px 600px at -10% 15%, rgba(34,211,238,0.12), transparent 55%),
    radial-gradient(700px 500px at 55% 110%, rgba(96,165,250,0.08), transparent 60%),
    linear-gradient(180deg, #070d15 0%, #081120 55%, #070d15 100%);
  color: #dce9f5;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0b1420; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#22d3ee,#3b82f6); border-radius: 8px; border: 2px solid #0b1420; }
::-webkit-scrollbar-thumb:hover { background: linear-gradient(180deg,#e879f9,#22d3ee); }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0a1522,#081020); border-right: 1px solid #16324a; }
section[data-testid="stSidebar"] * { color: #cfe2f2; }
h1,h2,h3 { color: #eaf6ff; font-weight: 700; letter-spacing: .2px; }
a { color: #22d3ee; }
.stCaption, [data-testid="stCaptionContainer"] { color: #7e96ac !important; }
.stButton > button, .stDownloadButton > button {
  background: #0e1a28; color: #cfe6f5; border: 1px solid #24455f; border-radius: 10px;
  font-weight: 600; transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #22d3ee; color: #9fe8ff; box-shadow: 0 0 14px rgba(34,211,238,.25); transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(90deg,#22d3ee,#3b82f6); color: #04121c; border: none;
}
.stButton > button[kind="primary"]:hover { box-shadow: 0 0 18px rgba(34,211,238,.5); color:#04121c; }
div[role="radiogroup"] label {
  background: #0c1826; border: 1px solid #16324a; border-radius: 10px;
  padding: 7px 10px; margin: 3px 0; width: 100%; transition: all .15s ease;
}
div[role="radiogroup"] label:hover { border-color: #22d3ee; transform: translateX(3px); }
div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(34,211,238,.16), rgba(232,121,249,.10));
  border-color: #22d3ee; box-shadow: inset 3px 0 0 #22d3ee;
}
div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p { font-weight: 600; font-size: 14px; }
div[role="radiogroup"] > label > div:first-child { display: none; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"] {
  background: #0e1a28 !important; border-color: #24455f !important; border-radius: 10px !important;
}
[data-baseweb="select"] *, input, textarea { color: #e6f1fa !important; }
ul[role="listbox"] { background: #0e1a28 !important; border: 1px solid #24455f; }
ul[role="listbox"] li:hover { background: #14283c !important; }
span[data-baseweb="tag"] { background: #123049 !important; color: #9fe8ff !important; }
[data-baseweb="slider"] > div > div:first-child { background: #14283c !important; }
[data-baseweb="slider"] [role="slider"] { background: #22d3ee !important; box-shadow: 0 0 10px rgba(34,211,238,.6); }
[data-baseweb="checkbox"] div[aria-checked="true"] { background: #22d3ee !important; }
[data-testid="stExpander"] { background: #0c1826; border: 1px solid #16324a; border-radius: 12px; }
[data-testid="stExpander"] summary p { color: #cfe6f5; font-weight: 600; }
[data-testid="stTable"] table { background: #0b1622; color: #d5e5f2; border: 1px solid #1b3550; border-radius: 10px; }
[data-testid="stTable"] th { background: #10233a !important; color: #9fe8ff !important; border-color: #1b3550 !important; font-family:'IBM Plex Mono',monospace; font-size:12px; }
[data-testid="stTable"] td { border-color: #14283c !important; font-family:'IBM Plex Mono',monospace; font-size:12px; }
[data-testid="stAlert"] { background: #0e1a28 !important; border: 1px solid #24455f; border-radius: 12px; }
[data-testid="stAlert"] * { color: #dce9f5 !important; }
[data-testid="stStatusWidget"] { background: #0c1826; border: 1px solid #1b3550; border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] { background: #0b1622 !important; border: 1px dashed #2a4a68 !important; border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid #16324a; }
[data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg,#22d3ee,#e879f9) !important; }
code, pre { font-family: 'IBM Plex Mono', monospace !important; background: #0b1622 !important; color: #9fe8ff !important; border-radius: 8px; }
.mn-brand { font-size: 21px; font-weight: 700; line-height: 1.15;
  background: linear-gradient(90deg,#22d3ee,#60a5fa 45%,#e879f9);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.mn-head { display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding: 4px 0 2px 0; }
.mn-title { font-size: 30px; font-weight: 700;
  background: linear-gradient(90deg,#22d3ee,#60a5fa 45%,#e879f9);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.mn-chip { display:inline-flex; align-items:center; gap:6px; font-family:'IBM Plex Mono',monospace;
  font-size:11px; padding:3px 11px; border-radius:999px; border:1px solid; letter-spacing:.4px; }
.mn-live { color:#34d399; border-color:rgba(52,211,153,.5); background:rgba(52,211,153,.08); }
.mn-live::before { content:""; width:8px; height:8px; border-radius:50%; background:#34d399;
  box-shadow:0 0 8px #34d399; animation: mnpulse 1.2s ease-in-out infinite; }
@keyframes mnpulse { 0%,100%{opacity:1; transform:scale(1);} 50%{opacity:.35; transform:scale(.7);} }
.mn-safety { margin: 8px 0 14px 0; padding: 9px 14px; border-radius: 12px;
  border: 1px solid rgba(251,191,36,.45); border-left: 4px solid #fbbf24;
  background: linear-gradient(90deg, rgba(251,191,36,.10), rgba(248,113,113,.07));
  font-size: 12.5px; color: #ffe9bd; }
.mn-safety b { color:#fbbf24; letter-spacing:.6px; }
.mn-sec { display:flex; gap:12px; align-items:center; margin: 4px 0 14px 0;
  padding: 10px 14px; border-radius: 14px; border: 1px solid #16324a;
  border-left: 4px solid #22d3ee; background: linear-gradient(90deg, rgba(34,211,238,.07), transparent 70%); }
.mn-sec-ico { font-size: 26px; }
.mn-sec-t { font-size: 20px; font-weight: 700; color: #eaf6ff; }
.mn-sec-s { font-size: 12.5px; color: #7e96ac; }
.mn-card { background: linear-gradient(160deg,#0d1b2b,#0a1420); border: 1px solid #1b3550;
  border-left: 3px solid var(--c,#22d3ee); border-radius: 14px; padding: 12px 15px; margin-bottom: 8px; }
.mn-card .l { font-size: 10.5px; text-transform: uppercase; letter-spacing: 1.1px; color: #7e96ac; }
.mn-card .v { font-family:'IBM Plex Mono',monospace; font-size: 24px; font-weight: 600; color: var(--c,#22d3ee); }
.mn-card .s { font-size: 11.5px; color: #9db4c8; font-family:'IBM Plex Mono',monospace; }
.mn-ds { background: linear-gradient(160deg,#0d1b2b,#0a1420); border: 1px solid #1b3550;
  border-radius: 14px; padding: 13px 15px; margin-bottom: 6px; }
.mn-ds .n { font-weight: 700; font-size: 15px; color: #eaf6ff; }
.mn-ds .m { font-family:'IBM Plex Mono',monospace; font-size: 11.5px; color: #8fa9bf; margin-top: 4px; line-height: 1.55; }
.mn-mono { font-family:'IBM Plex Mono',monospace; font-size: 12px; color: #9db4c8; }
.mn-legend { display:flex; gap:8px; flex-wrap:wrap; margin-top:6px; }
</style>
"""

# ----------------------------------------------------------------------------------
# Small UI helpers (version-tolerant width APIs)
# ----------------------------------------------------------------------------------
def show_image(arr, caption=None):
    try:
        st.image(arr, caption=caption, width="stretch")
    except Exception:
        try:
            st.image(arr, caption=caption, use_container_width=True)
        except Exception:
            st.image(arr, caption=caption)


def show_plot(fig, key=None):
    try:
        st.plotly_chart(fig, config=PCFG, key=key, width="stretch")
    except Exception:
        try:
            st.plotly_chart(fig, config=PCFG, key=key, use_container_width=True)
        except Exception:
            st.plotly_chart(fig, config=PCFG, key=key)


def chip(text, color=CYAN):
    return (f'<span class="mn-chip" style="color:{color};border-color:{color}66;'
            f'background:{color}14">{text}</span>')


def card(label, value, sub="", color=CYAN):
    st.markdown(f'<div class="mn-card" style="--c:{color}"><div class="l">{label}</div>'
                f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


def sec(icon, title, sub):
    st.markdown(f'<div class="mn-sec"><div class="mn-sec-ico">{icon}</div><div>'
                f'<div class="mn-sec-t">{title}</div><div class="mn-sec-s">{sub}</div>'
                f'</div></div>', unsafe_allow_html=True)


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def hex_color(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def pick(key, options, default=None):
    """Sanitize a selectbox/radio session value BEFORE the widget is instantiated."""
    cur = st.session_state.get(key)
    if cur not in options:
        st.session_state[key] = default if default in options else (options[0] if options else None)
    return st.session_state.get(key)


def pick_multi(key, options, defaults):
    cur = st.session_state.get(key)
    if cur is None:
        st.session_state[key] = [d for d in defaults if d in options]
    else:
        st.session_state[key] = [c for c in cur if c in options]


def goto(nav_label=None, ds_name=None):
    """Deferred navigation — applied before sidebar widgets on the next run."""
    if nav_label:
        st.session_state._pending_nav = nav_label
    if ds_name:
        st.session_state._pending_ds = ds_name
    st.rerun()


def slice_at(arr, z):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return arr
    z = int(np.clip(z, 0, max(0, arr.shape[0] - 1)))
    return arr[z]


def ensure_2d_bool(arr, shape):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape != shape:
        arr = transform.resize(
            arr.astype(np.uint8),
            shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(bool)
    else:
        arr = arr.astype(bool)
    return arr


def align_2d_label(arr, shape):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape != shape:
        arr = transform.resize(
            arr.astype(np.uint16),
            shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8)
    return arr.astype(np.uint8)


# ----------------------------------------------------------------------------------
# Synthetic open phantom datasets (procedural, CC0 — no download required)
# ----------------------------------------------------------------------------------
def _ellipse_mask(h, w, cy, cx, ry, rx):
    yy, xx = np.ogrid[:h, :w]
    return (((yy - cy) / max(ry, 1e-6)) ** 2 + ((xx - cx) / max(rx, 1e-6)) ** 2) <= 1.0


@st.cache_data(show_spinner=False)
def make_neuro(seed=7, z=48, size=144):
    rng = np.random.default_rng(seed)
    base = transform.resize(skdata.shepp_logan_phantom(), (size, size), anti_aliasing=True)
    vol = np.zeros((z, size, size), np.float32)
    mask = np.zeros((z, size, size), np.uint8)
    c = (size - 1) / 2
    lz, lx, ly, lr = int(z * 0.55), size * 0.66, size * 0.36, size * 0.065
    bias = ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 18)
    bias = 1.0 + 0.22 * (bias - bias.mean()) / (bias.std() + 1e-6)
    for k in range(z):
        t = (k - c) / (z / 2)
        s = float(np.sqrt(max(0.06, 1 - 0.85 * t * t)))
        m = np.array([[1 / s, 0], [0, 1 / s]])
        off = np.array([c, c]) - m @ np.array([c, c])
        img = ndi.affine_transform(base, m, offset=off, order=1, mode="constant")
        vent = (_ellipse_mask(size, size, c - size * 0.02, c - size * 0.075 * s, size * 0.10 * s, size * 0.035 * s)
                | _ellipse_mask(size, size, c - size * 0.02, c + size * 0.075 * s, size * 0.10 * s, size * 0.035 * s))
        rr = np.sqrt(max(0.0, lr ** 2 - ((k - lz) * size / z * 1.15) ** 2))
        lesion = _ellipse_mask(size, size, ly, lx, rr, rr) if rr > 1 else np.zeros((size, size), bool)
        img = img * 0.62 + vent * 0.34 + lesion * 0.26
        img = img * bias
        n1, n2 = rng.normal(0, 0.018, img.shape), rng.normal(0, 0.018, img.shape)
        img = np.sqrt((img + n1) ** 2 + n2 ** 2)
        vol[k] = np.clip(img, 0, 1.2)
        mask[k][vent] = 1
        mask[k][lesion] = 2
    vol = vol / float(vol.max())
    return vol.astype(np.float32), mask


@st.cache_data(show_spinner=False)
def make_thorax(seed=11, z=40, size=160):
    rng = np.random.default_rng(seed)
    vol = np.zeros((z, size, size), np.float32)
    mask = np.zeros((z, size, size), np.uint8)
    c = (size - 1) / 2
    nz, nx, ny, nr = int(z * 0.5), size * 0.34, size * 0.42, size * 0.035
    for k in range(z):
        t = (k - (z - 1) / 2) / (z / 2)
        taper = float(np.sqrt(max(0.35, 1 - 0.35 * t * t)))
        body = _ellipse_mask(size, size, c, c, size * 0.42 * taper, size * 0.46 * taper)
        lungL = _ellipse_mask(size, size, c - size * 0.02, c - size * 0.19, size * 0.27 * taper, size * 0.14 * taper)
        lungR = _ellipse_mask(size, size, c - size * 0.02, c + size * 0.19, size * 0.27 * taper, size * 0.15 * taper)
        heart = _ellipse_mask(size, size, c + size * 0.05, c - size * 0.06, size * 0.16, size * 0.13)
        spine = _ellipse_mask(size, size, c + size * 0.30 * taper, c, size * 0.06, size * 0.055)
        lungs = (lungL | lungR) & body & ~heart
        img = np.full((size, size), -1000.0)
        img[body] = 42 + rng.normal(0, 8)
        vessels = ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 1.4)
        img[lungs] = -800 + 90 * np.clip(vessels[lungs] * 1.6, 0, 1)
        img[heart & body] = 65 + rng.normal(0, 6)
        img[spine] = 620 + rng.normal(0, 25)
        rr = np.sqrt(max(0.0, nr ** 2 - ((k - nz) * size / z * 1.3) ** 2))
        nodule = _ellipse_mask(size, size, ny, nx, rr, rr) & lungs if rr > 0.8 else np.zeros((size, size), bool)
        img[nodule] = 85 + rng.normal(0, 8)
        vol[k] = img + rng.normal(0, 12, (size, size))
        mask[k][lungs] = 1
        mask[k][nodule] = 2
    return vol.astype(np.float32), mask


@st.cache_data(show_spinner=False)
def make_cells(seed=3, z=24, size=128):
    rng = np.random.default_rng(seed)
    vol = np.zeros((z, size, size), np.float32)
    mask = np.zeros((z, size, size), np.uint8)
    n = 13
    centers = rng.uniform(0.14, 0.86, (n, 2)) * size
    drift = rng.normal(0, 0.35, (n, 2))
    rn = rng.uniform(3.5, 6.5, n)
    rc = rn * rng.uniform(1.8, 2.4, n)
    zc = rng.uniform(0.25, 0.75, n) * z
    rz = rng.uniform(3.5, 7.0, n)
    for k in range(z):
        img = np.full((size, size), 0.05) + ndi.gaussian_filter(rng.normal(0, 0.05, (size, size)), 3)
        for i in range(n):
            cy = centers[i, 0] + drift[i, 0] * (k - z / 2)
            cx = centers[i, 1] + drift[i, 1] * (k - z / 2)
            dz = abs(k - zc[i]) / rz[i]
            if dz >= 1:
                continue
            s = float(np.sqrt(1 - dz * dz))
            nuc = _ellipse_mask(size, size, cy, cx, rn[i] * s, rn[i] * s)
            cyt = _ellipse_mask(size, size, cy, cx, rc[i] * s, rc[i] * s)
            img[cyt] = np.maximum(img[cyt], 0.32 + rng.normal(0, 0.02))
            img[nuc] = np.maximum(img[nuc], 0.85 + rng.normal(0, 0.03))
            mask[k][cyt] = 2
            mask[k][nuc] = 1
        vol[k] = np.clip(img + rng.normal(0, 0.02, (size, size)), 0, 1.2)
    vol = vol / float(vol.max())
    return vol.astype(np.float32), mask


def build_dataset(name, volume, mask, modality, modality_short, units, norm_range,
                  spacing, classes, seg_target, source, license_, description,
                  method_defaults=None, external=False, parent=None, pipeline=None,
                  slice_labels=None):
    return {
        "name": name, "volume": np.asarray(volume, np.float32),
        "mask": None if mask is None else np.asarray(mask, np.uint8),
        "modality": modality, "modality_short": modality_short, "units": units,
        "norm_range": tuple(norm_range), "spacing": tuple(float(s) for s in spacing),
        "classes": classes, "seg_target": int(seg_target), "source": source,
        "license": license_, "description": description, "created": now(),
        "method_defaults": method_defaults or {}, "external": external,
        "parent": parent, "pipeline": pipeline, "slice_labels": slice_labels,
    }


def demo_datasets(seed=7):
    ds = {}
    v, m = make_neuro(seed)
    ds["NeuroShepp-3D"] = build_dataset(
        "NeuroShepp-3D", v, m, "MRI · synthetic T2-weighted phantom", "MRI", "a.u.", (0, 1),
        (2.0, 1.0, 1.0),
        {1: {"name": "Ventricle", "rgb": (34, 211, 238)}, 2: {"name": "Lesion", "rgb": (244, 114, 182)}},
        1, "Procedural phantom (Shepp-Logan derived)", "CC0 / synthetic",
        "48-slice T2-like brain phantom with butterfly ventricles and a focal hyperintense lesion; "
        "Rician noise + smooth bias field for realism.",
        {"threshold": {"lo": 0.72, "hi": 1.0, "open": 1, "close": 2, "min": 60, "border": False},
         "otsu": {"phase": "bright", "open": 1, "close": 2, "min": 60, "border": False},
         "chanvese": {"mu": 0.18, "iter": 110, "phase": "bright", "min": 60},
         "blob": {"smin": 1.5, "smax": 5.0, "thr": 0.06, "roi": False, "lo": 0.7, "hi": 1.0}})
    v, m = make_thorax(seed + 4)
    ds["ThoraxCT-Lite"] = build_dataset(
        "ThoraxCT-Lite", v, m, "CT · synthetic axial chest phantom", "CT", "HU", (-1000, 400),
        (2.5, 1.2, 1.2),
        {1: {"name": "Lung field", "rgb": (56, 189, 248)}, 2: {"name": "Nodule", "rgb": (251, 191, 36)}},
        1, "Procedural phantom (HU-calibrated)", "CC0 / synthetic",
        "40-slice chest phantom in Hounsfield-like units: lung fields, heart, spine, vessels and a "
        "small pulmonary nodule. Use CT window presets in the viewer.",
        {"threshold": {"lo": 0.04, "hi": 0.32, "open": 1, "close": 2, "min": 200, "border": True},
         "otsu": {"phase": "dark", "open": 1, "close": 2, "min": 200, "border": True},
         "chanvese": {"mu": 0.12, "iter": 120, "phase": "dark", "min": 200},
         "blob": {"smin": 1.2, "smax": 4.5, "thr": 0.05, "roi": True, "lo": 0.04, "hi": 0.32}})
    v, m = make_cells(seed + 9)
    ds["CellFluor-3D"] = build_dataset(
        "CellFluor-3D", v, m, "Fluorescence microscopy · synthetic", "FM", "a.u.", (0, 1),
        (1.0, 0.65, 0.65),
        {1: {"name": "Nucleus", "rgb": (163, 230, 53)}, 2: {"name": "Cytoplasm", "rgb": (167, 139, 250)}},
        1, "Procedural phantom (Gaussian cell field)", "CC0 / synthetic",
        "24-slice fluorescence-like cell field: bright nuclei inside dimmer cytoplasm halos, "
        "drifting through z with shot noise.",
        {"threshold": {"lo": 0.68, "hi": 1.0, "open": 1, "close": 1, "min": 25, "border": False},
         "otsu": {"phase": "bright", "open": 1, "close": 1, "min": 25, "border": False},
         "chanvese": {"mu": 0.2, "iter": 100, "phase": "bright", "min": 25},
         "blob": {"smin": 1.5, "smax": 5.0, "thr": 0.08, "roi": False, "lo": 0.6, "hi": 1.0}})
    return ds


def norm_slice(ds, z):
    lo, hi = ds["norm_range"]
    z = int(np.clip(z, 0, ds["volume"].shape[0] - 1))
    return np.clip((ds["volume"][z] - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------------
# Metrics (MONAI DiceMetric used when available; numpy reference otherwise)
# ----------------------------------------------------------------------------------
def dice_score(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        b = transform.resize(b.astype(np.uint8), a.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    sa, sb = a.sum(), b.sum()
    if sa + sb == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / (sa + sb))


def iou_score(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        b = transform.resize(b.astype(np.uint8), a.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape:
        g = transform.resize(g.astype(np.uint8), p.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    if not p.any() or not g.any():
        return None
    dg = ndi.distance_transform_edt(~g, sampling=spacing)
    dp = ndi.distance_transform_edt(~p, sampling=spacing)
    sp = p & ~ndi.binary_erosion(p)
    sg = g & ~ndi.binary_erosion(g)
    d = np.concatenate([dg[sp], dp[sg]])
    return float(np.percentile(d, 95)) if d.size else None


def bootstrap_ci(vals, n=300, seed=42):
    v = np.array([x for x in vals if x is not None], float)
    if v.size < 3:
        m = float(v.mean()) if v.size else None
        return m, m
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(v, v.size, replace=True).mean()) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_mask(ds, mask, dices):
    target = ds["seg_target"]
    P = np.asarray(mask, bool)
    if ds["mask"] is None:
        return {"gt": False, "dice": None, "iou": None, "precision": None, "recall": None,
                "hd95": None, "ci_lo": None, "ci_hi": None,
                "coverage": float(P.mean()), "tp": None, "fp": None, "fn": None, "tn": None}
    G = np.asarray(ds["mask"] == target, bool)
    if P.shape != G.shape:
        P = transform.resize(P.astype(np.uint8), G.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    tp = int(np.logical_and(P, G).sum()); fp = int(np.logical_and(P, ~G).sum())
    fn = int(np.logical_and(~P, G).sum()); tn = int(np.logical_and(~P, ~G).sum())
    valid = [d for d in dices if d is not None]
    md = float(np.mean(valid)) if valid else None
    lo, hi = bootstrap_ci(dices)
    return {"gt": True, "dice": md, "iou": iou_score(P, G),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "hd95": hd95(P, G, ds["spacing"]), "ci_lo": lo, "ci_hi": hi,
            "coverage": float(P.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ----------------------------------------------------------------------------------
# Segmentation methods — classical research baselines (deterministic, labelled)
# ----------------------------------------------------------------------------------
def _post(m, p):
    m = m.astype(bool)
    if p.get("open", 0) > 0:
        m = morphology.binary_opening(m, morphology.disk(int(p["open"])))
    if p.get("close", 0) > 0:
        m = morphology.binary_closing(m, morphology.disk(int(p["close"])))
    if p.get("border", False):
        m = clear_border(m)
    if p.get("min", 0) > 0:
        m = morphology.remove_small_objects(m, min_size=int(p["min"]))
    return m.astype(bool)


def seg_threshold(img, p):
    return _post((img >= p["lo"]) & (img <= p["hi"]), p)


def seg_otsu(img, p):
    if float(img.std()) < 1e-6:
        return np.zeros_like(img, bool)
    t = filters.threshold_otsu(img)
    m = img > t if p["phase"] == "bright" else img < t
    return _post(m, p)


def seg_chanvese(img, p):
    if float(img.std()) < 1e-6:
        return np.zeros_like(img, bool)
    try:
        m = chan_vese(img, mu=float(p["mu"]), max_num_iter=int(p["iter"]), tol=1e-3)
    except TypeError:
        m = chan_vese(img, mu=float(p["mu"]), iter_num=int(p["iter"]), tol=1e-3)
    m = np.asarray(m, bool)
    if m.any() and (~m).any():
        inside, outside = float(img[m].mean()), float(img[~m].mean())
        if (p["phase"] == "bright" and inside < outside) or (p["phase"] == "dark" and inside > outside):
            m = ~m
    return _post(m, p)


def seg_blob(img, p):
    roi = ((img >= p["lo"]) & (img <= p["hi"])) if p.get("roi") else np.ones_like(img, bool)
    blobs = blob_log(img * roi, min_sigma=float(p["smin"]), max_sigma=float(p["smax"]),
                     num_sigma=5, threshold=float(p["thr"]))
    m = np.zeros_like(img, bool)
    h, w = img.shape
    for r, c, s in blobs:
        if not roi[int(r), int(c)]:
            continue
        rad = max(1.0, float(np.sqrt(2) * s))
        m |= _ellipse_mask(h, w, r, c, rad, rad)
    return m


METHODS = {
    "threshold": {"label": "Intensity Band + Morphology", "fn": seg_threshold,
                  "desc": "Deterministic intensity-band thresholding with morphological opening/closing, "
                          "border clearing and small-object removal. A transparent classical research baseline."},
    "otsu": {"label": "Otsu + Morphology", "fn": seg_otsu,
             "desc": "Global Otsu histogram threshold with phase selection (bright/dark object) "
                     "and morphological cleanup. Classical research baseline."},
    "chanvese": {"label": "Chan-Vese Active Contour", "fn": seg_chanvese,
                 "desc": "Region-based active contour (Chan-Vese level set). Iteratively evolves a contour "
                         "minimizing piecewise-constant energy — watch it converge live, slice by slice."},
    "blob": {"label": "LoG Blob Detector", "fn": seg_blob,
             "desc": "Multi-scale Laplacian-of-Gaussian blob detection, optionally restricted to an "
                     "intensity ROI band. Useful for focal targets such as nodules or nuclei."},
}


def method_params_ui(method, ds, prefix="lab"):
    d = ds["method_defaults"].get(method, {})
    p = {}
    if method == "threshold":
        c1, c2 = st.columns(2)
        p["lo"] = c1.slider("Band low", 0.0, 1.0, float(d.get("lo", 0.6)), 0.01, key=f"{prefix}_lo")
        p["hi"] = c2.slider("Band high", 0.0, 1.0, float(d.get("hi", 1.0)), 0.01, key=f"{prefix}_hi")
        p["hi"] = max(p["hi"], p["lo"] + 0.02)
        c1, c2, c3 = st.columns(3)
        p["open"] = c1.slider("Open r", 0, 5, int(d.get("open", 1)), key=f"{prefix}_op")
        p["close"] = c2.slider("Close r", 0, 5, int(d.get("close", 2)), key=f"{prefix}_cl")
        p["min"] = c3.number_input("Min size", 0, 5000, int(d.get("min", 60)), key=f"{prefix}_mn")
        p["border"] = st.toggle("Clear border-connected objects", bool(d.get("border", False)), key=f"{prefix}_bd")
    elif method == "otsu":
        p["phase"] = st.selectbox("Object phase", ["bright", "dark"],
                                  index=0 if d.get("phase", "bright") == "bright" else 1, key=f"{prefix}_ph")
        c1, c2, c3 = st.columns(3)
        p["open"] = c1.slider("Open r", 0, 5, int(d.get("open", 1)), key=f"{prefix}_op")
        p["close"] = c2.slider("Close r", 0, 5, int(d.get("close", 2)), key=f"{prefix}_cl")
        p["min"] = c3.number_input("Min size", 0, 5000, int(d.get("min", 60)), key=f"{prefix}_mn")
        p["border"] = st.toggle("Clear border-connected objects", bool(d.get("border", False)), key=f"{prefix}_bd")
    elif method == "chanvese":
        c1, c2 = st.columns(2)
        p["mu"] = c1.slider("Curvature μ", 0.01, 0.5, float(d.get("mu", 0.15)), 0.01, key=f"{prefix}_mu")
        p["iter"] = c2.slider("Iterations", 20, 250, int(d.get("iter", 110)), 10, key=f"{prefix}_it")
        p["phase"] = st.selectbox("Object phase", ["bright", "dark"],
                                  index=0 if d.get("phase", "bright") == "bright" else 1, key=f"{prefix}_ph")
        p["min"] = st.number_input("Min size", 0, 5000, int(d.get("min", 60)), key=f"{prefix}_mn")
        p["open"], p["close"], p["border"] = 0, 1, False
    elif method == "blob":
        c1, c2, c3 = st.columns(3)
        p["smin"] = c1.slider("σ min", 0.5, 5.0, float(d.get("smin", 1.5)), 0.1, key=f"{prefix}_s1")
        p["smax"] = c2.slider("σ max", 2.0, 10.0, float(d.get("smax", 5.0)), 0.5, key=f"{prefix}_s2")
        p["thr"] = c3.slider("Response thr", 0.01, 0.3, float(d.get("thr", 0.06)), 0.01, key=f"{prefix}_th")
        p["roi"] = st.toggle("Restrict to intensity ROI band", bool(d.get("roi", False)), key=f"{prefix}_roi")
        if p["roi"]:
            c1, c2 = st.columns(2)
            p["lo"] = c1.slider("ROI low", 0.0, 1.0, float(d.get("lo", 0.05)), 0.01, key=f"{prefix}_rlo")
            p["hi"] = c2.slider("ROI high", 0.0, 1.0, float(d.get("hi", 0.35)), 0.01, key=f"{prefix}_rhi")
    return p


def compute_segmentation(ds, method, params, cb=None):
    fn = METHODS[method]["fn"]
    Z = ds["volume"].shape[0]
    mask = np.zeros(ds["volume"].shape, np.uint8)
    target = ds["seg_target"]

    gt = ds["mask"]
    if gt is not None:
        gt = np.asarray(gt, np.uint8)
        if gt.shape != ds["volume"].shape:
            zg = np.linspace(0, gt.shape[0] - 1, Z).round().astype(int)
            gt = np.stack([align_2d_label(gt[idx], ds["volume"][z].shape)
                           for z, idx in enumerate(zg)]).astype(np.uint8)

    dices, t0 = [], time.perf_counter()
    for z in range(Z):
        m = fn(norm_slice(ds, z), params)
        mask[z] = m.astype(np.uint8)
        d = dice_score(m, gt[z] == target) if gt is not None else None
        dices.append(d)
        if cb:
            cb(z, m, dices)
    return mask, dices, time.perf_counter() - t0


# ----------------------------------------------------------------------------------
# Experiment registry (pure helpers → unit-testable)
# ----------------------------------------------------------------------------------
def reg_add(reg, counter, ds_name, method, params, mask, dices, metrics, duration, engine, notes=""):
    eid = f"EXP-{counter:03d}"
    tname = METHODS[method]["label"] if method in METHODS else method
    reg[eid] = {"id": eid, "name": f"{eid} · {tname}", "dataset": ds_name, "method": method,
                "params": params, "mask": mask, "dices": dices, "metrics": metrics,
                "duration": duration, "engine": engine, "notes": notes,
                "created": now(), "status": "completed"}
    return eid


def reg_delete(reg, eid):
    return reg.pop(eid, None)


def reg_restore(reg, payload):
    if payload:
        reg[payload["id"]] = payload


def experiments_df(reg):
    rows = []
    for e in reg.values():
        m = e["metrics"]
        rows.append({"ID": e["id"], "Dataset": e["dataset"],
                     "Method": METHODS.get(e["method"], {}).get("label", e["method"]),
                     "Engine": e["engine"], "Dice": f3(m["dice"]), "IoU": f3(m["iou"]),
                     "HD95 mm": f3(m["hd95"]), "Time s": f"{e['duration']:.2f}", "Created": e["created"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Frame compositor — windowing, colormaps, overlays, annotations, DICOM-style HUD
# ----------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _font(size):
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSansMono.ttf")
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def window_norm(arr, ds, w, l):
    lo, hi = ds["norm_range"]
    x = (arr - lo) / max(hi - lo, 1e-6)
    c, ww = l / 100.0, max(w, 1.0) / 100.0
    return np.clip((x - (c - ww / 2.0)) / ww, 0, 1)


def colorize(disp, cmap):
    if cmap == "gray":
        return np.repeat(disp[..., None] * 255.0, 3, axis=2)
    return matplotlib.colormaps[cmap](disp)[..., :3] * 255.0


def draw_annos(pil, annos, ds, draft=False):
    d = ImageDraw.Draw(pil)
    for a in annos:
        col = tuple(ds["classes"].get(a["cls"], {}).get("rgb", (255, 255, 255)))
        if draft:
            col = (255, 255, 255)
        x0, y0 = a["cx"] - a["rx"], a["cy"] - a["ry"]
        d.ellipse([x0, y0, a["cx"] + a["rx"], a["cy"] + a["ry"]], outline=col, width=1)
        d.text((max(1, x0), max(1, y0 - 8)), a["label"][:16], font=_font(7), fill=col)


def hud(pil, ds, pos_text, mode, w, l, playing, z=None, Z=None, spacing_x=1.0, zoom=1.0):
    d = ImageDraw.Draw(pil)
    W, H = pil.size
    cy, am, mut = (34, 211, 238), (251, 191, 36), (150, 175, 195)
    d.rectangle([1, 1, W - 2, H - 2], outline=cy, width=1)
    for (x, y, dx, dy) in [(2, 2, 12, 0), (2, 2, 0, 12), (W - 3, 2, -12, 0), (W - 3, 2, 0, 12),
                           (2, H - 3, 12, 0), (2, H - 3, 0, -12), (W - 3, H - 3, -12, 0), (W - 3, H - 3, 0, -12)]:
        d.line([x, y, x + dx, y + dy], fill=cy, width=2)
    d.text((8, 6), f"{ds['name'][:16].upper()} · {ds['modality_short']}", font=_font(12), fill=cy)
    d.text((W - 8 - len(pos_text) * 7, 6), pos_text, font=_font(12), fill=(230, 245, 255))
    d.text((8, H - 18), f"W {w:.0f}  L {l:.0f} · {ds['units']}", font=_font(11), fill=mut)
    d.text((W - 100, H - 18), "EXPERIMENTAL", font=_font(11), fill=am)
    letters = {"Axial cine": ("A", "P", "R", "L"), "MIP axial": ("A", "P", "R", "L"),
               "Coronal": ("S", "I", "R", "L"), "Sagittal": ("S", "I", "A", "P")}.get(mode)
    if letters:
        t, b, le, ri = letters
        d.text((W // 2 - 4, 20), t, font=_font(12), fill=mut)
        d.text((W // 2 - 4, H - 34), b, font=_font(12), fill=mut)
        d.text((6, H // 2 - 6), le, font=_font(12), fill=mut)
        d.text((W - 16, H // 2 - 6), ri, font=_font(12), fill=mut)
    mm_px = int(20.0 / max(spacing_x, 1e-6) * 3 * zoom)
    if 4 < mm_px < W // 2:
        y = H - 30
        d.line([8, y, 8 + mm_px, y], fill=(230, 245, 255), width=2)
        d.text((10 + mm_px, y - 6), "20 mm", font=_font(10), fill=mut)
    if playing and mode == "Axial cine":
        d.ellipse([W - 78, 24, W - 70, 32], fill=(248, 113, 113))
        d.text((W - 64, 22), "CINE", font=_font(11), fill=(248, 113, 113))
    if z is not None and Z:
        for i in range(Z):
            yy = 40 + int(i * (H - 90) / max(Z - 1, 1))
            ln = 8 if i == z else 4
            d.line([W - 4 - ln, yy, W - 4, yy], fill=cy if i == z else (60, 90, 115), width=1)
    return pil


def render_slice(ds, vol2d, pred2d, gt2d, cfg, annos=None, draft=None,
                 hud_info=None, base_scale=3):
    vol2d = np.asarray(vol2d, np.float32)
    pred2d = ensure_2d_bool(pred2d, vol2d.shape)
    gt2d = align_2d_label(gt2d, vol2d.shape)

    disp = window_norm(vol2d, ds, cfg["w"], cfg["l"])
    rgb = colorize(disp, cfg["cmap"])

    if gt2d is not None and cfg["gt_on"]:
        for cid, info in ds["classes"].items():
            if not cfg["gt_cls"].get(cid, True):
                continue
            g = gt2d == cid
            if g.any():
                edge = g & ~ndi.binary_erosion(g)
                rgb[edge] = rgb[edge] * 0.12 + np.array(info["rgb"], float) * 0.88

    if pred2d is not None and pred2d.any():
        col = np.array(ds["classes"].get(ds["seg_target"], {"rgb": (34, 211, 238)})["rgb"], float)
        a = cfg["opacity"] * 0.55
        rgb[pred2d] = rgb[pred2d] * (1 - a) + col * a
        edge = pred2d & ~ndi.binary_erosion(pred2d)
        rgb[edge] = col

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

    if annos:
        draw_annos(img, annos, ds)
    if draft:
        draw_annos(img, [draft], ds, draft=True)

    H, W = vol2d.shape
    z = max(1.0, float(cfg.get("zoom", 1.0)))
    cw, ch = max(8, int(W / z)), max(8, int(H / z))
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W * base_scale, H * base_scale), Image.NEAREST)

    if cfg.get("cross"):
        d = ImageDraw.Draw(img)
        cxp, cyp = img.size[0] // 2, img.size[1] // 2
        for xx in range(0, img.size[0], 14):
            d.line([xx, cyp, xx + 7, cyp], fill=(34, 211, 238), width=1)
        for yy in range(0, img.size[1], 14):
            d.line([cxp, yy, cxp, yy + 7], fill=(34, 211, 238), width=1)

    if hud_info:
        img = hud(img, ds, **hud_info)

    return np.asarray(img.convert("RGB"))


def anno_sig(ds_name):
    a = [x for x in st.session_state.annotations if x["dataset"] == ds_name]
    return (len(a), a[-1]["id"] if a else "")


def overlay_mask_for(ds_name):
    oid = st.session_state.get("vs_overlay", "None")
    e = st.session_state.experiments.get(oid)
    ds = st.session_state.datasets.get(ds_name)
    if e and ds is not None and e["dataset"] == ds_name:
        m = np.asarray(e["mask"])
        if m.shape == ds["volume"].shape:
            return m.astype(bool), e
    return None, None


def axial_frames(ds, cfg):
    pred, _ = overlay_mask_for(ds["name"])
    annos = [a for a in st.session_state.annotations if a["dataset"] == ds["name"]] if cfg["annos"] else []
    Z = ds["volume"].shape[0]
    frames = []
    for z in range(Z):
        frames.append(render_slice(
            ds, ds["volume"][z], None if pred is None else pred[z],
            slice_at(ds["mask"], z), cfg,
            annos=[a for a in annos if a["z"] == z],
            hud_info=dict(pos_text=f"Z {z + 1:02d}/{Z}", mode="Axial cine", w=cfg["w"], l=cfg["l"],
                          playing=cfg["playing"], z=z, Z=Z, spacing_x=ds["spacing"][2], zoom=cfg["zoom"])))
    return frames


def reslice_frame(ds, cfg, pos):
    pred, _ = overlay_mask_for(ds["name"])
    if pred is not None and pred.shape != ds["volume"].shape:
        pred = None

    if cfg["mode"] == "Coronal":
        vol2d = ds["volume"][:, pos, :][::-1]
        p2 = None if pred is None else pred[:, pos, :][::-1]
        g2 = None if ds["mask"] is None else ds["mask"][:, pos, :][::-1]
        sx, ptxt = ds["spacing"][2], f"ROW {pos}"
    else:
        vol2d = ds["volume"][:, :, pos][::-1]
        p2 = None if pred is None else pred[:, :, pos][::-1]
        g2 = None if ds["mask"] is None else ds["mask"][:, :, pos][::-1]
        sx, ptxt = ds["spacing"][1], f"COL {pos}"

    return render_slice(ds, vol2d, p2, g2, cfg, hud_info=dict(
        pos_text=ptxt, mode=cfg["mode"], w=cfg["w"], l=cfg["l"],
        playing=False, spacing_x=sx, zoom=cfg["zoom"]))


def mip_frame(ds, cfg):
    proj = ds["volume"].max(axis=0)
    return render_slice(ds, proj, None, None, cfg, hud_info=dict(
        pos_text="MIP", mode="MIP axial", w=cfg["w"], l=cfg["l"],
        playing=False, spacing_x=ds["spacing"][2], zoom=cfg["zoom"]))


def montage_frame(ds, cfg):
    Z = ds["volume"].shape[0]
    idxs = np.linspace(0, Z - 1, 16).round().astype(int)
    pred, _ = overlay_mask_for(ds["name"])
    tile, gap = 150, 4
    canvas = Image.new("RGB", (tile * 4 + gap * 5, tile * 4 + gap * 5), (11, 22, 34))
    d = ImageDraw.Draw(canvas)
    for i, z in enumerate(idxs):
        arr = render_slice(ds, ds["volume"][z], None if pred is None else pred[z],
                           slice_at(ds["mask"], z), cfg, base_scale=1)
        th = Image.fromarray(arr).resize((tile, tile), Image.LANCZOS)
        x, y = gap + (i % 4) * (tile + gap), gap + (i // 4) * (tile + gap)
        canvas.paste(th, (x, y))
        d.text((x + 4, y + 3), f"z={z}", font=_font(10), fill=(34, 211, 238))
    d.rectangle([0, 0, canvas.size[0] - 1, canvas.size[1] - 1], outline=(34, 211, 238))
    return np.asarray(canvas)


def frame_cfg():
    s = st.session_state
    ds = s.datasets[s.active_ds]
    return {"w": s.vs_w, "l": s.vs_l, "cmap": s.vs_cmap, "opacity": s.vs_opacity,
            "gt_on": s.vs_gt, "gt_cls": {cid: s.get(f"vs_gtc_{cid}", True)
                                        for cid in ds["classes"]},
            "annos": s.vs_annos, "zoom": s.vs_zoom, "cross": s.vs_cross,
            "mode": s.vs_mode, "playing": s.vs_play, "overlay": s.vs_overlay}


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# Preprocessing pipeline (MONAI transforms when available, skimage fallback)
# ----------------------------------------------------------------------------------
def process_slice(img01, p, engine_fn=None):
    if engine_fn is not None:
        try:
            out = engine_fn(img01)
        except Exception:
            out = None
        if out is not None:
            img = out
        else:
            img = _process_numpy(img01, p)
    else:
        img = _process_numpy(img01, p)

    if p["clahe"]:
        ks = max(8, min(img.shape) // 8)
        img = exposure.equalize_adapthist(img, kernel_size=ks, clip_limit=p["clahe_clip"])

    lo, hi = np.percentile(img, [p["clip_lo"], p["clip_hi"]])
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    img = img ** p["gamma"]

    if p["size"] and p["size"] != img.shape[0]:
        img = transform.resize(img, (p["size"], p["size"]), anti_aliasing=True)

    return np.clip(img, 0, 1).astype(np.float32)


def _process_numpy(img, p):
    img = img.copy()
    if p["bias"]:
        field = ndi.gaussian_filter(img, p["bias_sigma"])
        img = img / (field + 1e-3)
        img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
    if p["denoise"] == "gaussian":
        img = ndi.gaussian_filter(img, p["strength"])
    elif p["denoise"] == "median":
        img = ndi.median_filter(img, size=3 if p["strength"] < 1.5 else 5)
    return img.astype(np.float32)


def make_monai_engine(p):
    if not (HAS_MONAI and p.get("monai")):
        return None
    try:
        import torch
        import monai.transforms as MT
        ops = []
        if p["denoise"] == "gaussian":
            ops.append(MT.GaussianSmooth(sigma=float(p["strength"])))
        elif p["denoise"] == "median" and hasattr(MT, "MedianSmooth"):
            ops.append(MT.MedianSmooth(radius=1 if p["strength"] < 1.5 else 2))
        ops.append(MT.ScaleIntensity())
        comp = MT.Compose(ops)

        def fn(img):
            base = img.copy()
            if p["bias"]:
                field = ndi.gaussian_filter(base, p["bias_sigma"])
                base = base / (field + 1e-3)
                base = (base - base.min()) / max(base.max() - base.min(), 1e-6)
            t = torch.from_numpy(base[None].astype(np.float32))
            out = comp(t)
            return out[0].numpy().astype(np.float32)
        return fn
    except Exception:
        return None


# ----------------------------------------------------------------------------------
# Ingestion — format detection & readers
# ----------------------------------------------------------------------------------
def detect_format(name):
    n = name.lower()
    if n.endswith((".nii", ".nii.gz")):
        return "nifti"
    if n.endswith(".dcm"):
        return "dicom"
    if n.endswith((".npy", ".npz")):
        return "numpy"
    if n.endswith(".zip"):
        return "zip"
    if n.endswith((".tif", ".tiff")):
        return "tiff"
    if n.endswith((".png", ".jpg", ".jpeg", ".bmp")):
        return "image"
    return "unknown"


def _natkey(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _pil_frames(data):
    im = Image.open(io.BytesIO(data))
    frames = []
    try:
        while True:
            frames.append(np.asarray(im.convert("L"), np.float32) / 255.0)
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return frames


def medmnist_gallery_volume(z, n):
    imgs = np.asarray(z["train_images"][:n])
    if imgs.ndim == 4:
        if imgs.shape[-1] == 1:
            imgs = imgs[..., 0]
        else:
            imgs = imgs.mean(axis=-1)
    imgs = np.asarray(imgs, np.float32)
    if imgs.ndim == 2:
        imgs = imgs[None]
    if imgs.ndim != 3:
        raise ValueError("MedMNIST train_images must be 2D or 3D after channel reduction.")
    mx = float(imgs.max())
    if mx > 0:
        imgs = imgs / mx
    labels = z["train_labels"][:n].ravel().tolist() if "train_labels" in z else None
    return imgs, labels


def ingest_files(files, name, modality, spacing, axis_order):
    """Returns (dataset, message). Raises ValueError with a friendly message on failure."""
    fmts = {detect_format(f.name) for f in files}
    if "unknown" in fmts:
        raise ValueError("Unsupported extension. See the format matrix for supported types.")
    if any(f.size > 40 * 1024 * 1024 for f in files):
        raise ValueError("File exceeds the 40 MB lightweight-MVP limit.")

    mask, slice_labels, lic, src = None, None, "User-provided (verify rights)", "Local upload"
    units, nrange = "a.u.", (0.0, 1.0)

    if "dicom" in fmts:
        if not HAS_DCM:
            raise ValueError("pydicom is not installed — run: pip install pydicom")
        slices = []
        for f in files:
            d = pydicom.dcmread(io.BytesIO(f.getvalue()), force=True)
            arr = d.pixel_array.astype(np.float32)
            arr = arr * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))
            slices.append((float(getattr(d, "InstanceNumber", 0)), arr, d))
        slices.sort(key=lambda x: x[0])
        try:
            vol = np.stack([s[1] for s in slices])
        except ValueError as ex:
            raise ValueError("DICOM series slices must have identical pixel dimensions.") from ex
        d0 = slices[0][2]
        ps = getattr(d0, "PixelSpacing", [spacing[1], spacing[2]])
        spacing = (float(getattr(d0, "SliceThickness", spacing[0])), float(ps[0]), float(ps[1]))
        if str(getattr(d0, "Modality", "")).upper() == "CT":
            units, nrange = "HU", (-1000.0, 400.0)
        else:
            nrange = tuple(np.percentile(vol, [0.5, 99.5]))
        src = "DICOM upload"

    elif "nifti" in fmts:
        if not HAS_NIB:
            raise ValueError("nibabel is not installed — run: pip install nibabel")
        f = files[0]
        suffix = ".nii.gz" if f.name.lower().endswith(".gz") else ".nii"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(f.getvalue())
        tmp.close()
        try:
            img = nib.load(tmp.name)
            arr = np.asarray(img.dataobj, np.float32)
            zooms = img.header.get_zooms()
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
        if arr.ndim == 4:
            arr = arr[..., 0]
        if arr.ndim == 2:
            arr = arr[None]
        elif arr.ndim == 3:
            arr = np.transpose(arr, (2, 0, 1))
        vol = arr
        spacing = (float(zooms[2]) if len(zooms) > 2 else spacing[0], float(zooms[0]), float(zooms[1]))
        nrange = tuple(np.percentile(vol, [0.5, 99.5]))
        units, src = "scanner", "NIfTI upload"

    elif "numpy" in fmts:
        f = files[0]
        if f.name.lower().endswith(".npz"):
            z = np.load(io.BytesIO(f.getvalue()), allow_pickle=False)
            if "volume" in z and "meta" in z:  # Navigator export round-trip
                meta = json.loads(str(z["meta"]))
                vol = z["volume"].astype(np.float32)
                mask = z["mask"] if "mask" in z else None
                classes = {int(k): v for k, v in meta.get("classes", {}).items()}
                if not classes:
                    classes = {1: {"name": "Foreground", "rgb": (34, 211, 238)}}
                ds = build_dataset(name, vol, mask, meta.get("modality", modality),
                                   meta.get("modality_short", "IMG"), meta.get("units", "a.u."),
                                   meta.get("norm_range", (0, 1)), meta.get("spacing", spacing),
                                   classes, meta.get("seg_target", 1), "Navigator NPZ export",
                                   meta.get("license", lic), meta.get("description", "Re-imported dataset."))
                return ds, "Navigator export re-imported with metadata & mask."
            if "train_images" in z:  # MedMNIST-style gallery
                vol, slice_labels = medmnist_gallery_volume(z, min(32, len(z["train_images"])))
                lic, src = "CC BY 4.0 (MedMNIST v2)", "MedMNIST NPZ upload"
            else:
                vol = z[list(z.keys())[0]].astype(np.float32)
        else:
            vol = np.load(io.BytesIO(f.getvalue()), allow_pickle=False).astype(np.float32)

        if vol.ndim == 2:
            vol = vol[None]
        if vol.ndim != 3:
            raise ValueError("NumPy volume must be 2D or 3D.")
        if axis_order == "X,Y,Z" and vol.ndim == 3:
            vol = np.transpose(vol, (2, 0, 1))
        if units == "a.u." and (vol.min() < 0 or vol.max() > 1.5):
            nrange = tuple(np.percentile(vol, [0.5, 99.5]))

    elif "zip" in fmts:
        zf = zipfile.ZipFile(io.BytesIO(files[0].getvalue()))
        names = sorted([n for n in zf.namelist()
                        if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))], key=_natkey)
        if len(names) < 2:
            raise ValueError("ZIP must contain at least 2 image slices.")
        frames = [_pil_frames(zf.read(n))[0] for n in names[:96]]
        try:
            vol = np.stack(frames)
        except ValueError as ex:
            raise ValueError("ZIP slice images must have identical dimensions.") from ex
        src = "ZIP slice stack"

    else:
        frames = []
        for f in sorted(files, key=lambda x: _natkey(x.name)):
            frames.extend(_pil_frames(f.getvalue()))
        try:
            vol = np.stack(frames[:96])
        except ValueError as ex:
            raise ValueError("Uploaded images must have identical dimensions.") from ex
        src = "Image upload"

    vol = np.asarray(vol, np.float32)
    ds = build_dataset(name, vol, mask, modality, "IMG", units, nrange, spacing,
                       {1: {"name": "Foreground", "rgb": (34, 211, 238)}}, 1, src, lic,
                       f"Ingested via uploader ({vol.shape[0]} slices). No ground-truth mask unless provided.",
                       {"threshold": {"lo": 0.6, "hi": 1.0, "open": 1, "close": 2, "min": 40, "border": False},
                        "otsu": {"phase": "bright", "open": 1, "close": 2, "min": 40, "border": False}},
                       external=True, slice_labels=slice_labels)
    return ds, f"Ingested {vol.shape[0]}×{vol.shape[1]}×{vol.shape[2]} volume from {src}."


def fetch_medmnist(name, n):
    import urllib.request
    url = MEDMNIST_URL.format(name=name)
    with urllib.request.urlopen(url, timeout=25) as r:
        data = r.read()
    z = np.load(io.BytesIO(data), allow_pickle=False)
    vol, labels = medmnist_gallery_volume(z, int(n))
    pretty = {"breastmnist": "BreastMNIST", "pneumoniamnist": "PneumoniaMNIST"}[name]
    mod = "Breast ultrasound · 2D gallery" if name == "breastmnist" else "Chest X-ray · 2D gallery"
    return build_dataset(
        f"{pretty}-sample", vol, None, mod, "US" if name == "breastmnist" else "XR",
        "a.u.", (0, 1), (1.0, 1.0, 1.0),
        {1: {"name": "Foreground", "rgb": (34, 211, 238)}}, 1,
        f"MedMNIST v2 · {pretty} (zenodo)", "CC BY 4.0 — Yang et al., MedMNIST v2",
        f"{n} real open-data 2D samples stacked as a gallery (z = sample index). Classification labels "
        "stored per slice; no segmentation ground truth, so Dice evaluation is unavailable for this set.",
        {"threshold": {"lo": 0.55, "hi": 1.0, "open": 1, "close": 1, "min": 15, "border": False},
         "otsu": {"phase": "bright", "open": 1, "close": 1, "min": 15, "border": False}},
        external=True, slice_labels=labels)


def export_npz_bytes(ds):
    if "_npz" not in ds:
        meta = {k: ds[k] for k in ("modality", "modality_short", "units", "norm_range", "spacing",
                                   "classes", "seg_target", "license", "description")}
        buf = io.BytesIO()
        if ds["mask"] is not None:
            np.savez(buf, volume=ds["volume"], mask=ds["mask"], meta=json.dumps(meta, default=str))
        else:
            np.savez(buf, volume=ds["volume"], meta=json.dumps(meta, default=str))
        ds["_npz"] = buf.getvalue()
    return ds["_npz"]


# ----------------------------------------------------------------------------------
# Annotations
# ----------------------------------------------------------------------------------
ANN_KEYS = ("dataset", "z", "cx", "cy", "rx", "ry", "cls", "label", "author")


def _coerce_annotation(a):
    rec = {k: a[k] for k in ANN_KEYS}
    rec["id"] = str(a.get("id", ""))
    rec["created"] = str(a.get("created", now()))
    try:
        rec["z"] = int(rec["z"])
    except Exception:
        rec["z"] = 0
    try:
        rec["cls"] = int(rec["cls"])
    except Exception:
        rec["cls"] = 1
    for k in ("cx", "cy", "rx", "ry"):
        try:
            rec[k] = float(rec[k])
        except Exception:
            rec[k] = 0.0
    rec["label"] = str(rec["label"])
    rec["author"] = str(rec["author"])
    rec["dataset"] = str(rec["dataset"])
    return rec


def annos_to_json(annos):
    return json.dumps(annos, indent=2, default=str)


def annos_from_json(text):
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("Annotation file must be a JSON list.")
    out = []
    for a in data:
        if not all(k in a for k in ANN_KEYS):
            raise ValueError("Annotation record missing required fields.")
        out.append(_coerce_annotation(a))
    return out


def suggest_roi(ds, z, mask3d):
    if mask3d is None:
        return None
    sl = slice_at(mask3d, z)
    lab = measure.label(np.asarray(sl, bool))
    if lab.max() == 0:
        return None
    props = max(measure.regionprops(lab), key=lambda r: r.area)
    cy, cx = props.centroid
    r0, c0, r1, c1 = props.bbox
    return dict(cx=float(cx), cy=float(cy), rx=max(3.0, (c1 - c0) / 2), ry=max(3.0, (r1 - r0) / 2))


# ----------------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------------
def _as_experiment_list(exps):
    if exps is None:
        return []
    if isinstance(exps, dict):
        return list(exps.values())
    return list(exps)


def report_figure_png(exps):
    exps = _as_experiment_list(exps)
    plt.figure(figsize=(8.2, 3.4), facecolor=SURF)
    ax = plt.gca(); ax.set_facecolor(SURF)
    colors = [CYAN, MAG, AMBER, GREEN, BLUE, PINK]
    for i, e in enumerate(exps):
        d = [x if x is not None else np.nan for x in e["dices"]]
        ax.plot(d, color=colors[i % len(colors)], lw=1.6, label=e["id"])
    ax.set_xlabel("slice z", color=TXT); ax.set_ylabel("Dice", color=TXT)
    ax.tick_params(colors=MUT); ax.grid(alpha=0.2, color=LINE)
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.legend(facecolor=SURF2, edgecolor=LINE, labelcolor=TXT, fontsize=8)
    ax.set_ylim(0, 1.02)
    buf = io.BytesIO()
    plt.tight_layout(); plt.savefig(buf, format="png", dpi=130, facecolor=SURF); plt.close()
    return buf.getvalue()


def build_report(ds_reg, exps, annos, opts):
    exps = _as_experiment_list(exps)
    lines = ["# MedicalImage Navigator — Research Report", "",
             f"> ⚠ **{SAFETY}**", "", f"Generated: {now()}", "",
             "## 1 · Scope & Safety",
             "This report summarizes **experimental research** segmentation experiments on small open / "
             "synthetic datasets. Metrics describe agreement with reference masks on phantoms or open samples "
             "only. Nothing here constitutes a diagnosis, a clinical measurement, or a treatment recommendation.", ""]
    if opts["datasets"]:
        lines += ["## 2 · Datasets & Provenance", "",
                  "| Dataset | Modality | Shape (Z×H×W) | Spacing mm | Source | License |",
                  "|---|---|---|---|---|---|"]
        seen = []
        for e in exps:
            ds = ds_reg.get(e["dataset"])
            if ds is None or ds["name"] in seen:
                continue
            seen.append(ds["name"])
            s = ds["volume"].shape
            lines.append(f"| {ds['name']} | {ds['modality']} | {s[0]}×{s[1]}×{s[2]} | "
                         f"{ds['spacing'][0]:.2f}×{ds['spacing'][1]:.2f}×{ds['spacing'][2]:.2f} | "
                         f"{ds['source']} | {ds['license']} |")
            if ds.get("parent"):
                lines.append(f"\n*{ds['name']}* derived from **{ds['parent']}** via pipeline: "
                             f"`{json.dumps(ds.get('pipeline', {}), default=str)}`")
        lines.append("")
    lines += ["## 3 · Experiments", ""]
    for e in exps:
        m = e["metrics"]
        lines += [f"### {e['name']}",
                  f"- Dataset: **{e['dataset']}** · Engine: `{e['engine']}` · Runtime: {e['duration']:.2f}s",
                  f"- Parameters: `{json.dumps(e['params'], default=str)}`"]
        if m["gt"]:
            ci = f" [{f3(m['ci_lo'])}, {f3(m['ci_hi'])}]" if m["ci_lo"] is not None else ""
            lines += [f"- Mean slice Dice: **{f3(m['dice'])}** (bootstrap 95% CI{ci})",
                      f"- IoU {f3(m['iou'])} · Precision {f3(m['precision'])} · Recall {f3(m['recall'])} · "
                      f"HD95 {f3(m['hd95'])} mm"]
        else:
            lines += [f"- No ground truth for this dataset — foreground coverage {m['coverage']*100:.2f}% "
                      "(overlap metrics unavailable)."]
        if e["notes"]:
            lines.append(f"- Notes: {e['notes']}")
        lines.append("")
    if opts["compare"] and len(exps) > 1:
        scored = [e for e in exps if e["metrics"]["dice"] is not None]
        lines += ["## 4 · Comparative Summary", ""]
        if scored:
            best = max(scored, key=lambda e: e["metrics"]["dice"])
            fast = min(exps, key=lambda e: e["duration"])
            lines += [f"- Highest mean Dice: **{best['id']}** ({f3(best['metrics']['dice'])}).",
                      f"- Fastest run: **{fast['id']}** ({fast['duration']:.2f}s).",
                      "- Differences on synthetic phantoms **do not imply clinical performance**.", ""]
    if opts["annos"]:
        lines += ["## 5 · Annotations", "",
                  f"{len(annos)} ROI annotation(s) in session.", "",
                  "| ID | Dataset | z | Class | Label | Author |", "|---|---|---|---|---|---|"]
        for a in annos[:40]:
            lines.append(f"| {a['id']} | {a['dataset']} | {a['z']} | {a['cls']} | {a['label']} | {a['author']} |")
        lines.append("")
    lines += ["## 6 · Limitations",
              "- Small synthetic / sample-scale datasets; results are illustrative, not statistically powered.",
              "- Classical baselines and optional research bundles are **not validated models**.",
              "- HD95 uses Euclidean distance transforms with anisotropic sampling; empty masks yield undefined HD95.",
              "- No reader study, no calibration, no regulatory clearance.", "",
              "## 7 · Environment & Reproducibility",
              f"- Engines: MONAI {'available' if HAS_MONAI else 'not installed (classical fallback)'} · "
              f"nibabel {'✓' if HAS_NIB else '✗'} · pydicom {'✓' if HAS_DCM else '✗'}",
              "- All classical methods are deterministic; phantom generators are seed-controlled.",
              "- Embedded QA suite: `python -m unittest app -v`.", "",
              "## 8 · Licensing & Attribution",
              "- Synthetic phantoms: CC0 (procedurally generated in-app).",
              "- MedMNIST v2 samples (if fetched): CC BY 4.0 — Yang et al.",
              "- Optional MONAI spleen bundle (if used): MSD-derived weights, CC-BY-SA research terms; "
              "outputs remain experimental.", "",
              f"> ⚠ {SAFETY}", ""]
    md = "\n".join(lines)
    fig_b64 = base64.b64encode(report_figure_png(exps)).decode()
    body = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>MedicalImage Navigator Report</title>
<style>body{{background:{BG};color:{TXT};font-family:'Space Grotesk',system-ui,sans-serif;max-width:900px;
margin:32px auto;padding:0 20px;line-height:1.6}}h1{{background:linear-gradient(90deg,{CYAN},{MAG});
-webkit-background-clip:text;background-clip:text;color:transparent}}h2{{color:{CYAN};border-bottom:1px solid {LINE};
padding-bottom:4px}}code,pre{{font-family:'IBM Plex Mono',monospace;background:{SURF};color:#9fe8ff;
padding:2px 6px;border-radius:6px}}pre{{white-space:pre-wrap;padding:14px;border:1px solid {LINE}}}
.warn{{border:1px solid {AMBER};border-left:4px solid {AMBER};background:rgba(251,191,36,.08);
padding:10px 14px;border-radius:10px;color:#ffe9bd}}img{{max-width:100%;border-radius:12px;border:1px solid {LINE}}}</style>
</head><body><div class="warn">⚠ {SAFETY}</div><pre>{body}</pre>
<h2>Per-slice Dice</h2><img src="data:image/png;base64,{fig_b64}" alt="dice chart"/>
</body></html>"""
    return md, html


def session_zip(md, html, ds_reg, exps, annos, qa):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.md", md)
        z.writestr("report.html", html)
        z.writestr("metrics.csv", experiments_df(exps).to_csv(index=False))
        z.writestr("experiments.json", json.dumps(
            [{k: e[k] for k in ("id", "name", "dataset", "method", "params", "metrics",
                                "duration", "engine", "notes", "created")} for e in exps.values()],
            indent=2, default=str))
        z.writestr("annotations.json", annos_to_json(annos))
        z.writestr("datasets.json", json.dumps(
            [{k: d[k] for k in ("name", "modality", "units", "norm_range", "spacing", "classes",
                                "seg_target", "source", "license", "parent", "pipeline", "created")}
             for d in ds_reg.values()], indent=2, default=str))
        z.writestr("qa_results.json", json.dumps(qa, indent=2, default=str))
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# Embedded QA suite — also runnable headlessly:  python -m unittest app -v
# ----------------------------------------------------------------------------------
class T01Phantoms(unittest.TestCase):
    def test_shapes_and_labels(self):
        for gen in (make_neuro, make_thorax, make_cells):
            v, m = gen(seed=1, z=8, size=64)
            self.assertEqual(v.shape, (8, 64, 64))
            self.assertEqual(m.shape, v.shape)
            self.assertTrue(np.isfinite(v).all())
            self.assertTrue(set(np.unique(m)).issubset({0, 1, 2}))
            self.assertGreater((m == 1).sum(), 0)


class T02Metrics(unittest.TestCase):
    def test_known_values(self):
        a = np.array([[1, 1], [0, 0]], bool); b = np.array([[1, 0], [0, 0]], bool)
        self.assertAlmostEqual(dice_score(a, b), 2 / 3, places=5)
        self.assertAlmostEqual(iou_score(a, b), 0.5, places=5)
        self.assertAlmostEqual(dice_score(a, a), 1.0)
        self.assertAlmostEqual(dice_score(np.zeros((4, 4), bool), np.zeros((4, 4), bool)), 1.0)

    def test_hd95(self):
        a = np.zeros((20, 20), bool); b = a.copy()
        a[5:10, 5:10] = True; b[5:10, 7:12] = True
        h = hd95(a, b, (1, 1))
        self.assertTrue(1.5 <= h <= 2.5)
        self.assertIsNone(hd95(a, np.zeros_like(a), (1, 1)))


class T03Windowing(unittest.TestCase):
    def test_window_bounds(self):
        ds = {"norm_range": (-1000, 400)}
        x = np.array([[-1000, -600, 400]], np.float32)
        y = window_norm(x, ds, 100, 50)
        self.assertTrue(((y >= 0) & (y <= 1)).all())
        self.assertAlmostEqual(float(y[0, 0]), 0.0)
        self.assertAlmostEqual(float(y[0, 2]), 1.0)


class T04Segmentation(unittest.TestCase):
    def test_disk_recovery_and_determinism(self):
        img = np.zeros((64, 64), np.float32)
        img[_ellipse_mask(64, 64, 32, 32, 10, 10)] = 0.9
        p = {"lo": 0.5, "hi": 1.0, "open": 0, "close": 0, "min": 0, "border": False}
        m1, m2 = seg_threshold(img, p), seg_threshold(img, p)
        self.assertTrue(np.array_equal(m1, m2))
        self.assertGreater(dice_score(m1, img > 0.5), 0.99)

    def test_chanvese_shape(self):
        img = np.zeros((48, 48), np.float32)
        img[12:36, 12:36] = 0.8
        m = seg_chanvese(img, {"mu": 0.2, "iter": 25, "phase": "bright", "min": 5})
        self.assertEqual(m.shape, img.shape)
        self.assertEqual(m.dtype, np.bool_)


class T05Preprocess(unittest.TestCase):
    def test_pipeline(self):
        rng = np.random.default_rng(0)
        img = rng.uniform(0, 1, (64, 64)).astype(np.float32)
        p = dict(clip_lo=1, clip_hi=99, bias=True, bias_sigma=10, denoise="gaussian",
                 strength=1.0, clahe=True, clahe_clip=0.02, gamma=1.1, size=48, monai=False)
        out = process_slice(img, p)
        self.assertEqual(out.shape, (48, 48))
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(0 <= out.min() and out.max() <= 1)


class T06Serialization(unittest.TestCase):
    def test_npz_roundtrip(self):
        v, m = make_neuro(seed=2, z=4, size=32)
        ds = build_dataset("t", v, m, "MRI", "MRI", "a.u.", (0, 1), (1, 1, 1),
                           {1: {"name": "A", "rgb": (1, 2, 3)}}, 1, "test", "CC0", "d")
        z = np.load(io.BytesIO(export_npz_bytes(ds)))
        self.assertTrue(np.array_equal(z["volume"], v))
        self.assertTrue(np.array_equal(z["mask"], m))
        meta = json.loads(str(z["meta"]))
        self.assertEqual(meta["seg_target"], 1)


class T07Registry(unittest.TestCase):
    def test_add_delete_undo(self):
        reg = {}
        eid = reg_add(reg, 1, "ds", "threshold", {}, np.zeros((2, 4, 4), np.uint8),
                      [1.0, 1.0], {"gt": False, "dice": None}, 0.1, "classical")
        self.assertIn(eid, reg)
        payload = reg_delete(reg, eid)
        self.assertNotIn(eid, reg)
        reg_restore(reg, payload)
        self.assertIn(eid, reg)


class T08Formats(unittest.TestCase):
    def test_detection(self):
        cases = {"a.nii.gz": "nifti", "a.NII": "nifti", "s.dcm": "dicom", "v.npz": "numpy",
                 "stack.zip": "zip", "x.tiff": "tiff", "y.png": "image", "z.exe": "unknown"}
        for n, f in cases.items():
            self.assertEqual(detect_format(n), f)

    def test_png_ingest(self):
        buf = io.BytesIO()
        Image.fromarray((np.ones((16, 16)) * 128).astype(np.uint8)).save(buf, format="PNG")

        class F:
            name = "t.png"
            size = len(buf.getvalue())
            def getvalue(self):
                return buf.getvalue()

        ds, _ = ingest_files([F()], "t", "IMG · upload", (1, 1, 1), "Z,H,W")
        self.assertEqual(ds["volume"].shape, (1, 16, 16))


class T09Annotations(unittest.TestCase):
    def test_json_roundtrip(self):
        a = [{"id": "ANN-001", "dataset": "d", "z": 3, "cx": 10.0, "cy": 12.0, "rx": 5.0,
              "ry": 4.0, "cls": 1, "label": "ROI", "author": "r", "created": now()}]
        back = annos_from_json(annos_to_json(a))
        self.assertEqual(len(back), 1)
        self.assertEqual(back[0]["label"], "ROI")
        with self.assertRaises(ValueError):
            annos_from_json('{"not":"a list"}')


class T10Report(unittest.TestCase):
    def test_report_safety_markers(self):
        reg = {}
        reg_add(reg, 1, "ghost", "threshold", {"lo": 0.5}, np.zeros((2, 8, 8), np.uint8),
                [None, None], {"gt": False, "dice": None, "iou": None, "precision": None,
                               "recall": None, "hd95": None, "ci_lo": None, "ci_hi": None,
                               "coverage": 0.0, "tp": None, "fp": None, "fn": None, "tn": None},
                0.1, "classical")
        md, html = build_report({}, reg, [], dict(datasets=True, compare=True, annos=True))
        self.assertIn("EXPERIMENTAL", md)
        self.assertIn("No autonomous diagnosis", md)
        self.assertIn("EXPERIMENTAL", html)


QA_CLASSES = [T01Phantoms, T02Metrics, T03Windowing, T04Segmentation, T05Preprocess,
              T06Serialization, T07Registry, T08Formats, T09Annotations, T10Report]


class _Collector(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows = []

    def addSuccess(self, t):
        super().addSuccess(t)
        self.rows.append((t.id().split(".")[-2] + " · " + t._testMethodName, "PASS", ""))

    def addFailure(self, t, err):
        super().addFailure(t, err)
        self.rows.append((t.id().split(".")[-2] + " · " + t._testMethodName, "FAIL",
                          self._exc_info_to_string(err, t)[-300:]))

    def addError(self, t, err):
        super().addError(t, err)
        self.rows.append((t.id().split(".")[-2] + " · " + t._testMethodName, "ERROR",
                          self._exc_info_to_string(err, t)[-300:]))


def run_self_tests():
    stream = io.StringIO()
    suite = unittest.TestSuite(unittest.TestLoader().loadTestsFromTestCase(c) for c in QA_CLASSES)
    res = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=_Collector).run(suite)
    return {"total": res.testsRun, "failed": len(res.failures) + len(res.errors),
            "passed": res.testsRun - len(res.failures) - len(res.errors),
            "rows": res.rows, "log": stream.getvalue(), "ts": now()}


# ----------------------------------------------------------------------------------
# Session bootstrap — realistic seeded demo, live immediately
# ----------------------------------------------------------------------------------
def seed_experiments():
    s = st.session_state
    specs = [("NeuroShepp-3D", "threshold", None), ("NeuroShepp-3D", "otsu", None),
             ("ThoraxCT-Lite", "threshold", None), ("ThoraxCT-Lite", "blob", {"target": 2})]
    for ds_name, method, extra in specs:
        ds = s.datasets[ds_name]
        params = dict(ds["method_defaults"].get(method, {}))
        notes = ""
        target_backup = ds["seg_target"]
        if extra and extra.get("target"):
            ds["seg_target"] = extra["target"]
            notes = f"Target class overridden to {extra['target']} ({ds['classes'][extra['target']]['name']})."
        mask, dices, dur = compute_segmentation(ds, method, params)
        metrics = evaluate_mask(ds, mask, dices)
        s.exp_counter += 1
        eid = reg_add(s.experiments, s.exp_counter, ds_name, method, params, mask, dices,
                      metrics, dur, "classical", notes or "Seeded demo experiment (deterministic baseline).")
        ds["seg_target"] = target_backup
        if extra and extra.get("target"):
            s.experiments[eid]["target_override"] = extra["target"]
    s.vs_overlay = "EXP-001"


def bootstrap(seed=7):
    s = st.session_state
    s.datasets = demo_datasets(seed)
    s.active_ds = "NeuroShepp-3D"
    s.experiments, s.exp_counter = {}, 0
    s.vs_mode = MODES[0]
    s._vs_mode = MODES[0]
    s._vs_ds = None
    s._fc = None
    s.vs_slice = 0
    s.vs_overlay = "None"
    seed_experiments()
    v = s.datasets["NeuroShepp-3D"]
    z = int(v["volume"].shape[0] * 0.55)
    roi = suggest_roi(v, z, (v["mask"] == 2).astype(np.uint8))
    s.annotations = []
    if roi:
        s.anno_counter = 1
        s.annotations.append({"id": "ANN-001", "dataset": "NeuroShepp-3D",
                              "z": z, "cls": 2,
                              "label": "Lesion ROI (demo)", "author": "demo", "created": now(), **roi})
    s.rep = None
    s.bootstrapped = True


def init_state():
    s = st.session_state
    defaults = dict(boot_ts=time.time(), ticks=0, bootstrapped=False, datasets={},
                    active_ds=None, experiments={}, exp_counter=0, annotations=[],
                    anno_counter=0, trash=None, qa=None, rep=None, nav=NAV[0],
                    vs_slice=0, vs_play=True, vs_speed=1, vs_w=100.0, vs_l=50.0,
                    vs_cmap="gray", vs_opacity=0.55, vs_overlay="None", vs_mode=MODES[0],
                    vs_zoom=1.0, vs_cross=False, vs_annos=True, vs_gt=True,
                    _vs_ds=None, _vs_mode=MODES[0], _fc=None,
                    _pending_nav=None, _pending_ds=None)
    for k, v in defaults.items():
        if k not in s:
            s[k] = v


def cleanup_state():
    s = st.session_state
    if not s.datasets:
        bootstrap(7)
        return
    changed = False
    for eid in list(s.experiments):
        if s.experiments[eid]["dataset"] not in s.datasets:
            del s.experiments[eid]
            changed = True
    before = len(s.annotations)
    s.annotations = [a for a in s.annotations if a.get("dataset") in s.datasets]
    if len(s.annotations) != before:
        changed = True
    if s.active_ds not in s.datasets:
        s.active_ds = list(s.datasets)[0]
        changed = True
    ids = [e["id"] for e in s.experiments.values() if e["dataset"] == s.active_ds]
    if s.vs_overlay not in ids and s.vs_overlay != "None":
        s.vs_overlay = ids[0] if ids else "None"
        changed = True
    if changed:
        s.rep = None
        s._fc = None


# ----------------------------------------------------------------------------------
# PAGE · Live Viewer (auto-playing cine fragment)
# ----------------------------------------------------------------------------------
@fragment(run_every=0.15)
def live_viewer():
    s = st.session_state
    ds = s.datasets[s.active_ds]
    Z, H, W = ds["volume"].shape
    s.ticks += 1

    pick("vs_mode", MODES, MODES[0])
    pick("vs_cmap", CMAPS, "gray")

    if s._vs_ds != ds["name"]:
        s._vs_ds = ds["name"]
        s.vs_slice = Z // 2
        opts = ["None"] + [e["id"] for e in s.experiments.values() if e["dataset"] == ds["name"]]
        s.vs_overlay = opts[1] if len(opts) > 1 else "None"
        for cid in ds["classes"]:
            s[f"vs_gtc_{cid}"] = True
        s._fc = None

    mode_axis_max = {"Axial cine": Z, "Coronal": H, "Sagittal": W, "MIP axial": Z, "Montage 4×4": Z}
    if s._vs_mode != s.vs_mode:
        s._vs_mode = s.vs_mode
        s.vs_slice = mode_axis_max[s.vs_mode] // 2
        s._fc = None
    s.vs_slice = int(np.clip(s.vs_slice, 0, mode_axis_max[s.vs_mode] - 1))

    ctrl, view = st.columns([1, 2.1], gap="large")
    with ctrl:
        st.markdown(chip("CONSOLE · LIVE", GREEN), unsafe_allow_html=True)
        if st.button("↺ Reset view", key="vs_reset"):
            s.vs_w, s.vs_l, s.vs_cmap, s.vs_opacity = 100.0, 50.0, "gray", 0.55
            s.vs_zoom, s.vs_cross, s.vs_gt, s.vs_annos = 1.0, False, True, True
            s._fc = None
        c1, c2 = st.columns(2)
        c1.toggle("▶ Cine", key="vs_play")
        c2.slider("Slices/tick", 1, 4, key="vs_speed")
        if s.vs_play and s.vs_mode == "Axial cine":
            s.vs_slice = (s.vs_slice + s.vs_speed) % Z

        if ds["units"] == "HU":
            st.markdown('<div class="mn-mono">CT WINDOW PRESETS</div>', unsafe_allow_html=True)
            p1, p2, p3, p4 = st.columns(4)
            presets = [("Lung", 107.0, 28.6), ("Soft", 28.6, 74.3), ("Bone", 143.0, 92.9), ("Full", 100.0, 50.0)]
            for btn, (lab, wv, lv) in zip((p1, p2, p3, p4), presets):
                if btn.button(lab, key=f"vs_pre_{lab}"):
                    s.vs_w, s.vs_l = wv, lv
        st.slider("Window", 5.0, 200.0, key="vs_w", step=1.0)
        st.slider("Level", 0.0, 100.0, key="vs_l", step=1.0)
        st.selectbox("View mode", MODES, key="vs_mode")
        axmax = mode_axis_max[s.vs_mode]
        st.slider("Position", 0, axmax - 1, key="vs_slice",
                  disabled=s.vs_mode in ("MIP axial", "Montage 4×4"))
        opts = ["None"] + [e["id"] for e in s.experiments.values()
                           if e["dataset"] == ds["name"] and e["status"] == "completed"]
        pick("vs_overlay", opts, "None")
        st.selectbox("Prediction overlay (experimental)", opts, key="vs_overlay")
        st.slider("Overlay opacity", 0.0, 1.0, key="vs_opacity", step=0.05)
        st.toggle("Ground-truth contours", key="vs_gt")
        if ds["mask"] is not None:
            gc = st.columns(len(ds["classes"]))
            for col, (cid, info) in zip(gc, ds["classes"].items()):
                if f"vs_gtc_{cid}" not in s:
                    s[f"vs_gtc_{cid}"] = True
                col.toggle(info["name"], key=f"vs_gtc_{cid}")
        st.selectbox("Colormap", CMAPS, key="vs_cmap")
        st.slider("Center zoom", 1.0, 4.0, key="vs_zoom", step=0.25)
        c1, c2 = st.columns(2)
        c1.toggle("Crosshair", key="vs_cross")
        c2.toggle("Annotations", key="vs_annos")

    cfg = frame_cfg()
    key = (ds["name"], ds["created"], cfg["overlay"], round(cfg["w"], 2), round(cfg["l"], 2),
           cfg["cmap"], round(cfg["opacity"], 3), cfg["gt_on"],
           tuple(sorted(cfg["gt_cls"].items())), anno_sig(ds["name"]) if cfg["annos"] else None,
           round(cfg["zoom"], 3), cfg["cross"], cfg["mode"], cfg["playing"],
           s.vs_slice if cfg["mode"] in ("Coronal", "Sagittal") else None)
    if s._fc is None or s._fc["key"] != key:
        if cfg["mode"] == "Axial cine":
            data = axial_frames(ds, cfg)
        elif cfg["mode"] in ("Coronal", "Sagittal"):
            data = reslice_frame(ds, cfg, s.vs_slice)
        elif cfg["mode"] == "MIP axial":
            data = mip_frame(ds, cfg)
        else:
            data = montage_frame(ds, cfg)
        s._fc = {"key": key, "data": data}

    with view:
        if cfg["mode"] == "Axial cine":
            frame = s._fc["data"][s.vs_slice]
        else:
            frame = s._fc["data"]
        show_image(frame)
        up = int(time.time() - s.boot_ts)
        state_txt = f"● CINE {1/0.15:.0f} fps" if (cfg["playing"] and cfg["mode"] == "Axial cine") else "◼ STATIC"
        st.markdown(f'<div class="mn-mono">{state_txt} &nbsp;·&nbsp; pos {s.vs_slice + 1}/{axmax} '
                    f'&nbsp;·&nbsp; tick {s.ticks} &nbsp;·&nbsp; session {up//60:02d}:{up%60:02d}</div>',
                    unsafe_allow_html=True)
        legend = []
        e = s.experiments.get(cfg["overlay"])
        if e:
            t = e.get("target_override", ds["seg_target"])
            cname = ds["classes"].get(t, {}).get("name", "Foreground")
            legend.append(chip(f"▨ {cname} · {e['id']} (experimental)", PINK))
        if cfg["gt_on"] and ds["mask"] is not None:
            for cid, info in ds["classes"].items():
                if cfg["gt_cls"].get(cid, True):
                    legend.append(chip(f"─ GT {info['name']}", hex_color(info["rgb"])))
        if cfg["annos"]:
            legend.append(chip("◯ ROI annotations", "#ffffff"))
        st.markdown('<div class="mn-legend">' + "".join(legend) + "</div>", unsafe_allow_html=True)
        if cfg["mode"] in ("Coronal", "Sagittal", "MIP axial"):
            st.caption("Annotations render on axial slices only. MIP shows intensity projection without overlays.")
        st.download_button("⬇ Export current frame (PNG)", png_bytes(frame),
                           file_name=f"navigator_{ds['name']}_{s.vs_slice}.png", mime="image/png",
                           key="vs_dl")
        if not hasattr(st, "fragment"):
            c1, c2 = st.columns(2)
            if c1.button("◀ Prev", key="vs_prev"):
                s.vs_slice = (s.vs_slice - 1) % Z
            if c2.button("Next ▶", key="vs_next"):
                s.vs_slice = (s.vs_slice + 1) % Z
            st.caption("Update Streamlit for automatic live cine playback.")


def page_viewer():
    sec("🎬", "Live Viewer", "Auto-playing cine simulation · windowing · experimental overlays · annotations")
    live_viewer()


# ----------------------------------------------------------------------------------
# PAGE · Ingest & Formats
# ----------------------------------------------------------------------------------
def page_ingest():
    sec("📥", "Ingest & Formats", "Upload real files, generate open phantoms, or fetch tiny CC-BY open samples")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("#### Upload medical images")
        files = st.file_uploader("Drop files (multi-file DICOM series & ZIP slice stacks supported)",
                                 type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "nii", "gz",
                                       "dcm", "npy", "npz", "zip"],
                                 accept_multiple_files=True, key="in_files")
        c1, c2 = st.columns(2)
        name = c1.text_input("Dataset name", "MyUpload-01", key="in_name")
        modality = c2.selectbox("Modality tag", ["MRI · upload", "CT · upload", "US · upload",
                                                 "XR · upload", "Microscopy · upload", "Other"], key="in_mod")
        c1, c2, c3 = st.columns(3)
        sz = c1.number_input("Slice mm", 0.1, 20.0, 1.0, key="in_sz")
        sy = c2.number_input("Row mm", 0.05, 10.0, 1.0, key="in_sy")
        sx = c3.number_input("Col mm", 0.05, 10.0, 1.0, key="in_sx")
        axis = st.selectbox("NumPy axis order", ["Z,H,W", "X,Y,Z"], key="in_axis")
        if st.button("📥 Ingest upload", type="primary", key="in_go", disabled=not files):
            try:
                uname = name.strip() or "MyUpload-01"
                if uname in st.session_state.datasets:
                    uname = f"{uname}-{int(time.time()) % 1000}"
                ds, msg = ingest_files(files, uname, modality, (sz, sy, sx), axis)
                st.session_state.datasets[ds["name"]] = ds
                st.toast(f"✅ {msg}", icon="📥")
                st.success(msg + " Dataset is live in the sidebar selector.")
                goto(ds_name=ds["name"])
            except Exception as ex:
                st.error(f"Ingestion failed: {ex}")
        st.caption("Lightweight MVP guard: ≤ 40 MB per file, ≤ 96 slices per stack. "
                   "Navigator-exported NPZ files re-import with masks & metadata intact.")
    with right:
        st.markdown("#### Supported format matrix (live detection)")
        rows = [
            ("PNG / JPEG / BMP", ".png .jpg .jpeg .bmp", "Pillow", "2D → 1-slice", "✅ ready"),
            ("TIFF (multi-page)", ".tif .tiff", "Pillow", "2D / 3D stack", "✅ ready"),
            ("NIfTI", ".nii .nii.gz", "nibabel", "3D / 4D→first vol", "✅ ready" if HAS_NIB else "⚠ pip install nibabel"),
            ("DICOM", ".dcm", "pydicom", "2D / series stack", "✅ ready" if HAS_DCM else "⚠ pip install pydicom"),
            ("NumPy", ".npy .npz", "numpy", "2D / 3D", "✅ ready"),
            ("ZIP slice stack", ".zip", "Pillow", "3D (natural sort)", "✅ ready"),
            ("MedMNIST gallery", ".npz (remote/upload)", "numpy", "2D gallery", "✅ ready"),
        ]
        st.table(pd.DataFrame(rows, columns=["Format", "Extensions", "Reader", "Dims", "Status"]))
        st.markdown("#### Generate an open phantom")
        c1, c2 = st.columns(2)
        kind = c1.selectbox("Phantom", ["NeuroShepp-3D", "ThoraxCT-Lite", "CellFluor-3D"], key="in_ph")
        seed = c2.number_input("Seed", 0, 9999, 42, key="in_seed")
        c1, c2 = st.columns(2)
        nz = c1.slider("Slices", 16, 64, 32, key="in_nz")
        nsize = c2.selectbox("In-plane size", [96, 128, 160], index=1, key="in_ns")
        if st.button("🧬 Generate phantom dataset", key="in_gen"):
            gen = {"NeuroShepp-3D": make_neuro, "ThoraxCT-Lite": make_thorax, "CellFluor-3D": make_cells}[kind]
            base = st.session_state.datasets.get(kind) or demo_datasets(7)[kind]
            v, m = gen(int(seed), int(nz), int(nsize))
            uname = f"{kind}-s{int(seed)}"
            if uname in st.session_state.datasets:
                uname += f"-{int(time.time()) % 1000}"
            ds = build_dataset(uname, v, m, base["modality"], base["modality_short"], base["units"],
                               base["norm_range"], base["spacing"], base["classes"], base["seg_target"],
                               base["source"], base["license"], base["description"], base["method_defaults"])
            st.session_state.datasets[uname] = ds
            st.toast(f"🧬 {uname} generated with ground truth.", icon="🧬")
            goto(ds_name=uname)
        st.markdown("#### Fetch a tiny real open dataset")
        st.caption("MedMNIST v2 · CC BY 4.0 (Yang et al.) · optional, requires internet. "
                   "Offline? Download the .npz manually and upload it on the left — it is auto-recognized.")
        c1, c2 = st.columns(2)
        mm = c1.selectbox("Dataset", ["breastmnist", "pneumoniamnist"], key="in_mm")
        mn = c2.slider("Samples", 12, 48, 24, key="in_mn")
        if st.button("🌐 Fetch open sample", key="in_fetch"):
            with st.spinner("Contacting Zenodo…"):
                try:
                    ds = fetch_medmnist(mm, int(mn))
                    if ds["name"] in st.session_state.datasets:
                        ds["name"] += f"-{int(time.time()) % 1000}"
                    st.session_state.datasets[ds["name"]] = ds
                    st.toast(f"🌐 {ds['name']} loaded ({mn} real samples).", icon="🌐")
                    goto(ds_name=ds["name"])
                except Exception as ex:
                    st.warning(f"Fetch unavailable ({type(ex).__name__}). The synthetic demo remains fully "
                               "functional offline; you can also upload the MedMNIST .npz manually.")


# ----------------------------------------------------------------------------------
# PAGE · Preprocess
# ----------------------------------------------------------------------------------
def page_preprocess():
    sec("🧪", "Preprocessing Studio", "Live before/after pipeline · MONAI transforms when available")
    s = st.session_state
    names = list(s.datasets)
    pick("pp_ds", names, s.active_ds)
    ds = s.datasets[st.selectbox("Source dataset", names, key="pp_ds")]
    Z, H, W = ds["volume"].shape
    if s.get("_pp_ds") != ds["name"]:
        s._pp_ds = ds["name"]
        s.pp_z = Z // 2
    s.pp_z = int(np.clip(s.get("pp_z", Z // 2), 0, Z - 1))

    ctrl, prev = st.columns([1, 1.9], gap="large")
    with ctrl:
        st.slider("Preview slice", 0, Z - 1, key="pp_z")
        engine = st.toggle("Use MONAI transforms", HAS_MONAI, key="pp_monai", disabled=not HAS_MONAI,
                           help="Auto-falls back to scikit-image when MONAI/torch are absent.")
        c1, c2 = st.columns(2)
        clo = c1.slider("Clip low pct", 0.0, 5.0, 1.0, 0.5, key="pp_clo")
        chi = c2.slider("Clip high pct", 95.0, 100.0, 99.5, 0.5, key="pp_chi")
        bias = st.toggle("Bias-field correction (smooth division)", True, key="pp_bias")
        bsig = st.slider("Bias σ", 5, 30, 12, key="pp_bsig", disabled=not bias)
        den = st.selectbox("Denoise", ["none", "gaussian", "median"], index=1, key="pp_den")
        strength = st.slider("Denoise strength", 0.3, 2.5, 0.8, 0.1, key="pp_str")
        clahe = st.toggle("CLAHE local contrast", False, key="pp_clahe")
        cclip = st.slider("CLAHE clip", 0.005, 0.05, 0.015, 0.005, key="pp_cclip", disabled=not clahe)
        gamma = st.slider("Gamma", 0.4, 2.2, 1.0, 0.05, key="pp_gamma")
        size = st.selectbox("Resample to", ["native", 96, 128, 160], key="pp_size")
        newname = st.text_input("Derived dataset name", f"{ds['name']} · preproc", key="pp_name")
        apply = st.button("⚙ Apply to volume & register dataset", type="primary", key="pp_apply")

    p = dict(clip_lo=clo, clip_hi=max(chi, clo + 1), bias=bias, bias_sigma=bsig, denoise=den,
             strength=strength, clahe=clahe, clahe_clip=cclip, gamma=gamma,
             size=None if size == "native" else int(size), monai=engine)
    engine_fn = make_monai_engine(p)
    badge = chip("ENGINE · MONAI", GREEN) if engine_fn else chip("ENGINE · SCIKIMAGE FALLBACK", BLUE)
    before = norm_slice(ds, s.pp_z)
    after = process_slice(before, p, engine_fn)
    with prev:
        st.markdown(badge, unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("BEFORE")
            show_image((before * 255).astype(np.uint8))
        with c2:
            st.caption("AFTER")
            show_image((after * 255).astype(np.uint8))
        with c3:
            st.caption("|DIFFERENCE| ×3")
            bh = transform.resize(before, after.shape, anti_aliasing=True)
            show_image((np.clip(np.abs(after - bh) * 3, 0, 1) * 255).astype(np.uint8))
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=before.ravel(), nbinsx=60, name="before",
                                   marker_color=CYAN, opacity=0.6))
        fig.add_trace(go.Histogram(x=after.ravel(), nbinsx=60, name="after",
                                   marker_color=MAG, opacity=0.6))
        fig.update_layout(barmode="overlay", title="Intensity histograms", height=260)
        show_plot(fig, key="pp_hist")
        stats = pd.DataFrame({
            "min": [before.min(), after.min()], "max": [before.max(), after.max()],
            "mean": [before.mean(), after.mean()], "std": [before.std(), after.std()]},
            index=["before", "after"]).round(4)
        st.table(stats)

    if apply:
        out = np.zeros((Z, p["size"] or H, p["size"] or W), np.float32)
        prog = st.progress(0.0, text="Preprocessing volume…")
        for z in range(Z):
            out[z] = process_slice(norm_slice(ds, z), p, engine_fn)
            prog.progress((z + 1) / Z, text=f"Preprocessing slice {z + 1}/{Z}")
        prog.empty()
        newmask = None
        if ds["mask"] is not None:
            if p["size"]:
                newmask = np.stack([transform.resize(ds["mask"][z], (p["size"], p["size"]),
                                                     order=0, preserve_range=True,
                                                     anti_aliasing=False).astype(np.uint8) for z in range(Z)])
            else:
                newmask = ds["mask"].copy()
        factor = (H / (p["size"] or H))
        spacing = (ds["spacing"][0], ds["spacing"][1] * factor, ds["spacing"][2] * factor)
        uname = newname.strip() or f"{ds['name']} · preproc"
        if uname in s.datasets:
            uname += f"-{int(time.time()) % 1000}"
        derived = build_dataset(uname, out, newmask, ds["modality"] + " (preprocessed)",
                                ds["modality_short"], "a.u.", (0, 1), spacing, ds["classes"],
                                ds["seg_target"], f"Derived from {ds['name']}", ds["license"],
                                "Preprocessed derivative; provenance chain recorded below.",
                                ds["method_defaults"], parent=ds["name"], pipeline=p)
        s.datasets[uname] = derived
        st.toast(f"⚙ {uname} registered ({out.shape[0]} slices).", icon="⚙")
        goto(nav_label=NAV[3], ds_name=uname)


# ----------------------------------------------------------------------------------
# PAGE · Datasets
# ----------------------------------------------------------------------------------
def page_datasets():
    sec("🗂️", "Dataset Manager", "Search · sort · activate · duplicate · export · delete with undo")
    s = st.session_state
    c1, c2, c3 = st.columns([1.4, 1, 1])
    q = c1.text_input("Search", "", key="ds_q", placeholder="name / modality / source…")
    sort = c2.selectbox("Sort by", ["Newest", "Name", "Largest"], key="ds_sort")
    mods = ["All"] + sorted({d["modality_short"] for d in s.datasets.values()})
    mod = c3.selectbox("Modality filter", mods, key="ds_mod")
    items = [d for d in s.datasets.values()
             if (q.lower() in (d["name"] + d["modality"] + d["source"]).lower())
             and (mod == "All" or d["modality_short"] == mod)]
    if sort == "Name":
        items.sort(key=lambda d: d["name"])
    elif sort == "Largest":
        items.sort(key=lambda d: -d["volume"].size)
    else:
        items.sort(key=lambda d: d["created"], reverse=True)
    total_mb = sum(d["volume"].nbytes + (d["mask"].nbytes if d["mask"] is not None else 0)
                   for d in s.datasets.values()) / 1e6
    st.markdown(chip(f"{len(s.datasets)} DATASETS", CYAN) + " " +
                chip(f"{total_mb:.1f} MB IN SESSION", VIOLET) + " " +
                chip(f"{len(s.experiments)} EXPERIMENTS", MAG), unsafe_allow_html=True)
    st.write("")
    if not items:
        st.info("No datasets match the current filter.")
    cols = st.columns(2, gap="large")
    for i, d in enumerate(items):
        with cols[i % 2]:
            sh = d["volume"].shape
            gt = "GT ✓" if d["mask"] is not None else "no GT"
            active = d["name"] == s.active_ds
            cls_chips = " ".join(chip(info["name"], hex_color(info["rgb"]))
                                 for info in d["classes"].values())
            st.markdown(
                f'<div class="mn-ds"><div class="n">{"🟢 " if active else ""}{d["name"]}</div>'
                f'<div class="m">{d["modality"]}<br>{sh[0]}×{sh[1]}×{sh[2]} · '
                f'{d["spacing"][0]:.2f}×{d["spacing"][1]:.2f}×{d["spacing"][2]:.2f} mm · {gt}<br>'
                f'{d["source"]} · {d["license"]}<br>created {d["created"]}'
                + (f'<br>⛓ derived from {d["parent"]}' if d.get("parent") else "")
                + f'</div><div style="margin-top:6px">{cls_chips}</div></div>',
                unsafe_allow_html=True)
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Activate", key=f"ds_act_{d['name']}", disabled=active):
                goto(ds_name=d["name"])
            b2.download_button("NPZ ⬇", export_npz_bytes(d), file_name=f"{d['name']}.npz",
                               mime="application/octet-stream", key=f"ds_exp_{d['name']}")
            if b3.button("Duplicate", key=f"ds_dup_{d['name']}"):
                cp = dict(d)
                cp.pop("_npz", None)
                cp["name"] = f"{d['name']} (copy)"
                cp["created"] = now()
                s.datasets[cp["name"]] = cp
                st.toast(f"📄 Duplicated as {cp['name']}", icon="📄")
                st.rerun()
            if b4.button("Delete", key=f"ds_del_{d['name']}"):
                exp_ids = [eid for eid, exp in s.experiments.items() if exp["dataset"] == d["name"]]
                deleted_exps = {eid: s.experiments.pop(eid) for eid in exp_ids}
                deleted_annos = [a for a in s.annotations if a["dataset"] == d["name"]]
                s.annotations = [a for a in s.annotations if a["dataset"] != d["name"]]
                s.trash = {
                    "kind": "dataset",
                    "payload": s.datasets.pop(d["name"]),
                    "label": d["name"],
                    "experiments": deleted_exps,
                    "annotations": deleted_annos,
                }
                s._fc = None
                s.rep = None
                if not s.datasets:
                    s.datasets = demo_datasets(int(time.time()) % 999)
                    s.experiments = {}
                    s.exp_counter = 0
                    s.annotations = []
                    st.toast("Last dataset removed — fresh demo phantoms regenerated.", icon="🧬")
                goto(ds_name=list(s.datasets)[0])
    st.divider()
    ds = s.datasets[s.active_ds]
    st.markdown(f"#### Class distribution · {ds['name']}")
    if ds["mask"] is not None:
        names = [info["name"] for info in ds["classes"].values()]
        counts = [int((ds["mask"] == cid).sum()) for cid in ds["classes"]]
        colors = [hex_color(info["rgb"]) for info in ds["classes"].values()]
        fig = go.Figure(go.Bar(x=names, y=counts, marker_color=colors,
                               text=[f"{c:,}" for c in counts], textposition="outside"))
        fig.update_layout(title="Ground-truth voxel counts", height=280)
        show_plot(fig, key="ds_dist")
    else:
        st.caption("This dataset has no ground-truth mask (e.g., open 2D gallery). "
                   "Segmentation experiments still run; overlap metrics are unavailable.")
    if ds.get("pipeline"):
        st.markdown("**Provenance pipeline**")
        st.code(json.dumps(ds["pipeline"], indent=2, default=str), language="json")


# ----------------------------------------------------------------------------------
# PAGE · Segmentation Lab
# ----------------------------------------------------------------------------------
def page_lab():
    sec("🧠", "Segmentation Lab", "Run live experiments · every output is an experimental research result")
    s = st.session_state
    names = list(s.datasets)
    pick("lab_ds", names, s.active_ds)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        ds = s.datasets[st.selectbox("Dataset", names, key="lab_ds")]
        if s.get("_lab_ds") != ds["name"]:
            s._lab_ds = ds["name"]
            for k in list(s.keys()):
                if isinstance(k, str) and k.startswith("lab_") and k not in ("lab_ds", "lab_method", "lab_name", "lab_notes"):
                    del s[k]
        mkeys = list(METHODS)
        pick("lab_method", mkeys, "threshold")
        method = st.selectbox("Method", mkeys, key="lab_method",
                              format_func=lambda k: METHODS[k]["label"])
        params = method_params_ui(method, ds)
        exp_name = st.text_input("Experiment note (optional)", "", key="lab_notes",
                                 placeholder="e.g., tuning ventricle band")
        run = st.button("🚀 Run experiment (live)", type="primary", key="lab_run")
    with right:
        st.markdown(chip("CLASSICAL BASELINE", BLUE) + " " +
                    chip(f"TARGET · {ds['classes'][ds['seg_target']]['name']}", AMBER) + " " +
                    chip("GT ✓" if ds["mask"] is not None else "NO GT", GREEN if ds["mask"] is not None else MUT),
                    unsafe_allow_html=True)
        st.markdown(f'<div class="mn-card" style="--c:{CYAN}"><div class="l">Method</div>'
                    f'<div class="s" style="font-size:13px">{METHODS[method]["desc"]}</div></div>',
                    unsafe_allow_html=True)
        st.caption(SAFETY)
        with st.expander("🧩 Optional · pretrained MONAI bundle (advanced, network required)"):
            st.caption("Attempts the MONAI Model Zoo **spleen_ct_segmentation** bundle "
                       "(MSD-derived weights, CC-BY-SA research terms). The demo phantoms contain no spleen — "
                       "expect empty/low-overlap output; this validates the inference pipeline only. "
                       "Outputs remain experimental research results.")
            ok = st.checkbox("I understand the licensing & research-only scope", key="lab_mm_ok")
            if st.button("⬇ Load bundle & run inference", key="lab_mm_go", disabled=not (ok and HAS_MONAI)):
                if not HAS_MONAI:
                    st.warning("MONAI/torch not installed. Run: pip install monai torch")
                else:
                    run_monai_bundle(ds)

    if run:
        Z = ds["volume"].shape[0]
        status = st.status(f"Running {METHODS[method]['label']} on {ds['name']}…", expanded=True)
        with status:
            prog = st.progress(0.0)
            c1, c2 = st.columns([1, 1.3])
            prev, chart = c1.empty(), c2.empty()
            live_txt = st.empty()

        def cb(z, m, dices):
            if z % 3 == 0 or z == Z - 1:
                prog.progress((z + 1) / Z)
                cfg = dict(w=s.vs_w, l=s.vs_l, cmap="gray", opacity=0.6, gt_on=True,
                           gt_cls={c: True for c in ds["classes"]}, zoom=1.0, cross=False)
                frame = render_slice(ds, ds["volume"][z], m,
                                     slice_at(ds["mask"], z), cfg,
                                     hud_info=dict(pos_text=f"Z {z+1}/{Z}", mode="Axial cine",
                                                   w=cfg["w"], l=cfg["l"], playing=True, z=z, Z=Z,
                                                   spacing_x=ds["spacing"][2]))
                prev.image(frame, caption=f"live slice {z+1}/{Z}")
                valid = [d for d in dices if d is not None]
                if valid:
                    fig = go.Figure(go.Scatter(y=valid, mode="lines", line=dict(color=CYAN, width=2)))
                    fig.update_layout(title="Dice per slice (live)", height=225,
                                      yaxis_range=[0, 1], margin=dict(l=40, r=10, t=40, b=30))
                    chart.plotly_chart(fig, config=PCFG, key=f"lab_live_{z}")
                    live_txt.markdown(f'<div class="mn-mono">slice {z+1}/{Z} · running mean Dice '
                                      f'{np.mean(valid):.3f}</div>', unsafe_allow_html=True)

        mask, dices, dur = compute_segmentation(ds, method, params, cb)
        metrics = evaluate_mask(ds, mask, dices)
        s.exp_counter += 1
        eid = reg_add(s.experiments, s.exp_counter, ds["name"], method, params, mask, dices,
                      metrics, dur, "classical", exp_name)
        s.vs_overlay = eid
        s.rep = None
        status.update(label=f"✅ {eid} complete · Dice {f3(metrics['dice'])} · {dur:.2f}s",
                      state="complete", expanded=False)
        st.toast(f"🧠 {eid} registered — overlay armed in the Live Viewer.", icon="🧠")
        c1, c2, c3, c4 = st.columns(4)
        with c1: card("Mean Dice", f3(metrics["dice"]), f"CI {f3(metrics['ci_lo'])}–{f3(metrics['ci_hi'])}", CYAN)
        with c2: card("IoU", f3(metrics["iou"]), "volume-level", MAG)
        with c3: card("HD95", f3(metrics["hd95"]), "mm", AMBER)
        with c4: card("Runtime", f"{dur:.2f}s", f"{ds['volume'].shape[0]} slices", GREEN)
        if st.button("🎬 Open result in Live Viewer", key="lab_open"):
            goto(nav_label=NAV[0], ds_name=ds["name"])

    st.divider()
    st.markdown("#### Experiment registry")
    if s.experiments:
        st.table(experiments_df(s.experiments))
        ids = list(s.experiments)
        pick("lab_sel", ids, ids[-1])
        c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
        sel = c1.selectbox("Select experiment", ids, key="lab_sel")
        e = s.experiments[sel]
        if c2.button("🎬 View overlay", key="lab_view"):
            s.vs_overlay = sel
            goto(nav_label=NAV[0], ds_name=e["dataset"])
        if c3.button("📈 Evaluate", key="lab_eval"):
            s.eval_sel = sel
            goto(nav_label=NAV[6])
        if c4.button("🗑 Delete", key="lab_del"):
            s.trash = {"kind": "experiment", "payload": reg_delete(s.experiments, sel), "label": sel}
            if s.vs_overlay == sel:
                s.vs_overlay = "None"
            s.rep = None
            st.toast(f"Deleted {sel} — undo available in the sidebar.", icon="🗑")
            st.rerun()
        st.download_button("⬇ Export selected mask (NPZ)", _mask_npz(e),
                           file_name=f"{sel}_mask.npz", key="lab_mexp")
    else:
        st.info("No experiments yet — run one above.")


def _mask_npz(e):
    if "_npz" not in e:
        buf = io.BytesIO()
        np.savez(buf, mask=e["mask"], meta=json.dumps(
            {k: e[k] for k in ("id", "dataset", "method", "params", "metrics", "duration")},
            default=str))
        e["_npz"] = buf.getvalue()
    return e["_npz"]


def run_monai_bundle(ds):
    try:
        import torch
        from monai.bundle import load as bundle_load
        from monai.inferers import sliding_window_inference
        with st.spinner("Downloading pretrained research bundle (first run may take a while)…"):
            bdir = os.path.join(tempfile.gettempdir(), "mn_bundles")
            os.makedirs(bdir, exist_ok=True)
            model = bundle_load(name="spleen_ct_segmentation", bundle_dir=bdir)
            if not hasattr(model, "eval"):
                raise RuntimeError("Bundle did not return a model object (MONAI API drift).")
            model.eval()
            vol = ds["volume"]
            if ds["units"] != "HU":
                lo, hi = ds["norm_range"]
                vol = (vol - lo) / max(hi - lo, 1e-6) * 1400 - 1000
            t = torch.from_numpy(vol[None, None].astype(np.float32))
            with torch.no_grad():
                out = sliding_window_inference(t, (96, 96, 96), 1, model, overlap=0.25)
            pred = (out.argmax(1)[0].numpy() > 0).astype(np.uint8)
        dices = [dice_score(pred[z], ds["mask"][z] == ds["seg_target"])
                 if ds["mask"] is not None else None for z in range(pred.shape[0])]
        metrics = evaluate_mask(ds, pred, dices)
        st.session_state.exp_counter += 1
        eid = reg_add(st.session_state.experiments, st.session_state.exp_counter, ds["name"],
                      "monai_bundle", {"bundle": "spleen_ct_segmentation"}, pred, dices, metrics,
                      0.0, "monai-bundle",
                      "External pretrained research bundle; label semantics (spleen) differ from phantom targets.")
        st.session_state.vs_overlay = eid
        st.success(f"{eid} registered (MONAI bundle). Dice vs phantom target: {f3(metrics['dice'])} — "
                   "expected to be low; this is a pipeline-validation run, not a clinical result.")
    except Exception as ex:
        st.warning(f"MONAI bundle path unavailable: {type(ex).__name__}: {ex}. "
                   "Classical baselines remain fully functional.")


# ----------------------------------------------------------------------------------
# PAGE · Annotate
# ----------------------------------------------------------------------------------
def page_annotate():
    sec("✏️", "Annotation Studio", "Ellipse ROI stamping · auto-suggest from segmentations · JSON import/export")
    s = st.session_state
    ds = s.datasets[s.active_ds]
    Z, H, W = ds["volume"].shape
    if s.get("_ann_ds") != ds["name"]:
        s._ann_ds = ds["name"]
        s.ann_z = Z // 2
        s.ann_cx, s.ann_cy = W / 2, H / 2
        s.ann_rx, s.ann_ry = float(W) / 8, float(H) / 8
    s.ann_z = int(np.clip(s.get("ann_z", Z // 2), 0, Z - 1))
    s.ann_cx = float(np.clip(s.get("ann_cx", W / 2), 0, W - 1))
    s.ann_cy = float(np.clip(s.get("ann_cy", H / 2), 0, H - 1))
    s.ann_rx = float(np.clip(s.get("ann_rx", float(W) / 8), 2.0, max(2.0, float(W) / 2)))
    s.ann_ry = float(np.clip(s.get("ann_ry", float(H) / 8), 2.0, max(2.0, float(H) / 2)))

    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.markdown(chip(f"{ds['name']}", CYAN), unsafe_allow_html=True)
        st.slider("Slice", 0, Z - 1, key="ann_z")
        pred, _ = overlay_mask_for(ds["name"])
        src = pred if pred is not None else (None if ds["mask"] is None else (ds["mask"] == ds["seg_target"]).astype(np.uint8))
        if st.button("✨ Auto-suggest ROI from segmentation", key="ann_suggest"):
            roi = suggest_roi(ds, s.ann_z, src)
            if roi:
                s.ann_cx, s.ann_cy = roi["cx"], roi["cy"]
                s.ann_rx, s.ann_ry = roi["rx"], roi["ry"]
                st.toast("ROI pre-filled from largest connected component.", icon="✨")
            else:
                st.toast("No foreground component on this slice.", icon="⚠")
        cls_ids = list(ds["classes"])
        cls = st.selectbox("Class", cls_ids, key="ann_cls",
                           format_func=lambda c: ds["classes"][c]["name"])
        label = st.text_input("Label", f"{ds['classes'][cls]['name']} ROI", key="ann_label")
        author = st.text_input("Author", "researcher", key="ann_author")
        c1, c2 = st.columns(2)
        c1.slider("Center x", 0.0, float(W - 1), key="ann_cx", step=1.0)
        c2.slider("Center y", 0.0, float(H - 1), key="ann_cy", step=1.0)
        c1, c2 = st.columns(2)
        c1.slider("Radius x", 2.0, float(W) / 2, key="ann_rx", step=1.0)
        c2.slider("Radius y", 2.0, float(H) / 2, key="ann_ry", step=1.0)
        if st.button("➕ Add annotation", type="primary", key="ann_add"):
            s.anno_counter += 1
            s.annotations.append({"id": f"ANN-{s.anno_counter:03d}", "dataset": ds["name"],
                                  "z": int(s.ann_z), "cx": float(s.ann_cx), "cy": float(s.ann_cy),
                                  "rx": float(s.ann_rx), "ry": float(s.ann_ry), "cls": int(cls),
                                  "label": label.strip() or "ROI", "author": author.strip() or "anon",
                                  "created": now()})
            s.rep = None
            st.toast("Annotation added — visible in the Live Viewer.", icon="✏️")
            st.rerun()
    with right:
        draft = {"cx": s.ann_cx, "cy": s.ann_cy, "rx": s.ann_rx, "ry": s.ann_ry,
                 "cls": int(s.get("ann_cls", cls_ids[0])), "label": "draft"}
        annos = [a for a in s.annotations if a["dataset"] == ds["name"] and a["z"] == s.ann_z]
        cfg = dict(w=s.vs_w, l=s.vs_l, cmap="gray", opacity=0.45, gt_on=False,
                   gt_cls={}, zoom=1.0, cross=False)
        pred, _ = overlay_mask_for(ds["name"])
        frame = render_slice(ds, slice_at(ds["volume"], s.ann_z),
                             None if pred is None else slice_at(pred, s.ann_z), None, cfg,
                             annos=annos, draft=draft,
                             hud_info=dict(pos_text=f"Z {s.ann_z+1}/{Z}", mode="Axial cine",
                                           w=cfg["w"], l=cfg["l"], playing=False,
                                           z=s.ann_z, Z=Z, spacing_x=ds["spacing"][2]))
        show_image(frame, caption="White ellipse = live draft · colored = committed annotations")

    st.divider()
    mine = [a for a in s.annotations if a["dataset"] == ds["name"]]
    st.markdown(f"#### Annotations · {ds['name']} ({len(mine)})")
    if mine:
        st.table(pd.DataFrame([{k: a[k] for k in ("id", "z", "cls", "label", "author", "created")}
                               for a in mine]))
        c1, c2 = st.columns([1.4, 1])
        ids = [a["id"] for a in mine]
        pick("ann_del_sel", ids, ids[-1])
        sel = c1.selectbox("Select annotation", ids, key="ann_del_sel")
        if c2.button("🗑 Delete annotation", key="ann_del"):
            payload = next(a for a in s.annotations if a["id"] == sel)
            s.annotations = [a for a in s.annotations if a["id"] != sel]
            s.trash = {"kind": "annotation", "payload": payload, "label": sel}
            s.rep = None
            st.toast(f"Deleted {sel} — undo in sidebar.", icon="🗑")
            st.rerun()
    else:
        st.caption("No annotations on this dataset yet — stamp one above.")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Export all annotations (JSON)", annos_to_json(s.annotations),
                       file_name="navigator_annotations.json", mime="application/json", key="ann_exp")
    up = c2.file_uploader("Import annotations JSON", type=["json"], key="ann_imp")
    if up is not None and st.button("📥 Merge import", key="ann_merge"):
        try:
            incoming = annos_from_json(up.getvalue().decode())
            known = [a for a in incoming if a.get("dataset") in s.datasets]
            skipped = len(incoming) - len(known)
            for a in known:
                s.anno_counter += 1
                a["id"] = f"ANN-{s.anno_counter:03d}"
                s.annotations.append(a)
            if known:
                s.rep = None
            msg = f"Merged {len(known)} annotation(s)."
            if skipped:
                msg += f" Skipped {skipped} unknown dataset(s)."
            st.toast(msg, icon="📥")
            st.rerun()
        except Exception as ex:
            st.error(f"Import failed: {ex}")


# ----------------------------------------------------------------------------------
# PAGE · Evaluate
# ----------------------------------------------------------------------------------
def page_evaluate():
    sec("📈", "Model Evaluation", "Overlap metrics · bootstrap CIs · confusion analysis · threshold sensitivity")
    s = st.session_state
    if not s.experiments:
        st.info("Run an experiment in the Segmentation Lab first.")
        return
    ids = list(s.experiments)
    pick("eval_sel", ids, ids[-1])
    sel = st.selectbox("Experiment", ids, key="eval_sel",
                       format_func=lambda i: f"{i} · {s.experiments[i]['dataset']} · "
                                             f"{METHODS.get(s.experiments[i]['method'], {}).get('label', s.experiments[i]['method'])}")
    e = s.experiments[sel]
    m = e["metrics"]
    ds = s.datasets.get(e["dataset"])
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Mean slice Dice", f3(m["dice"]), f"95% CI {f3(m['ci_lo'])}–{f3(m['ci_hi'])}", CYAN)
    with c2: card("IoU", f3(m["iou"]), "volume-level", MAG)
    with c3: card("HD95", f3(m["hd95"]), "mm · symmetric 95th pct", AMBER)
    with c4: card("Precision / Recall", f"{f3(m['precision'])} / {f3(m['recall'])}",
                  f"coverage {m['coverage']*100:.2f}%", GREEN)
    if not m["gt"]:
        st.warning("This experiment's dataset has no ground-truth mask — overlap metrics are unavailable. "
                   "Showing foreground coverage per slice instead.")
        cov = [float(e["mask"][z].mean()) for z in range(e["mask"].shape[0])]
        fig = go.Figure(go.Scatter(y=cov, mode="lines", line=dict(color=LIME, width=2)))
        fig.update_layout(title="Foreground coverage per slice", yaxis_tickformat=".1%")
        show_plot(fig, key="ev_cov")
    else:
        d = np.array([x if x is not None else np.nan for x in e["dices"]], float)
        x = np.arange(len(d))
        fig = go.Figure()
        if m["ci_lo"] is not None:
            fig.add_hrect(y0=m["ci_lo"], y1=m["ci_hi"], fillcolor=CYAN, opacity=0.10, line_width=0)
        fig.add_trace(go.Scatter(x=x, y=d, mode="lines+markers", name="slice Dice",
                                 line=dict(color=CYAN, width=2), marker=dict(size=4)))
        fig.add_hline(y=float(np.nanmean(d)), line_dash="dash", line_color=MAG,
                      annotation_text=f"mean {np.nanmean(d):.3f}")
        fig.update_layout(title=f"Per-slice Dice · {sel} (band = bootstrap 95% CI of the mean)",
                          yaxis_range=[0, 1.02], xaxis_title="slice z", yaxis_title="Dice")
        show_plot(fig, key="ev_dice")
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], float)
            fig = go.Figure(go.Heatmap(z=np.log1p(counts), text=counts.astype(int),
                                       texttemplate="%{text:,}", showscale=False,
                                       colorscale=[[0, SURF], [0.5, "#155e75"], [1, CYAN]],
                                       x=["Pred −", "Pred +"], y=["GT −", "GT +"]))
            fig.update_layout(title="Voxel confusion (log-scaled color)", height=300,
                              yaxis_autorange="reversed")
            show_plot(fig, key="ev_cm")
        with c2:
            if e["method"] == "threshold" and ds is not None:
                st.markdown("**Threshold sensitivity analysis** — sweep the band's upper bound live.")
                if st.button("🔁 Run sweep (12 points)", key="ev_sweep"):
                    lo = e["params"].get("lo", 0.5)
                    his = np.linspace(max(lo + 0.05, 0.1), 1.0, 12)
                    prog = st.progress(0.0, text="Sweeping…")
                    scores = []
                    ph = st.empty()
                    for i, hi in enumerate(his):
                        p = dict(e["params"]); p["hi"] = float(hi)
                        mk, dd, _ = compute_segmentation(ds, "threshold", p)
                        scores.append(float(np.mean([v for v in dd if v is not None])))
                        prog.progress((i + 1) / 12)
                        f = go.Figure(go.Scatter(x=his[:i + 1], y=scores, mode="lines+markers",
                                                 line=dict(color=AMBER, width=2)))
                        f.update_layout(title="Mean Dice vs band upper bound", height=260,
                                        yaxis_range=[0, 1], margin=dict(l=40, r=10, t=40, b=30))
                        ph.plotly_chart(f, config=PCFG, key=f"ev_sw_{i}")
                    prog.empty()
                    st.toast("Sensitivity sweep complete.", icon="📊")
            else:
                st.caption("Threshold sweep is available for Intensity-Band experiments. "
                           "HD95 is undefined when either mask is empty (shown as —).")
    st.divider()
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Summary metrics CSV (all experiments)",
                       experiments_df(s.experiments).to_csv(index=False).encode(),
                       file_name="navigator_metrics.csv", mime="text/csv", key="ev_csv_all")
    per = pd.DataFrame({"slice": np.arange(len(e["dices"])),
                        "dice": [x if x is not None else "" for x in e["dices"]]})
    c2.download_button(f"⬇ Per-slice CSV ({sel})", per.to_csv(index=False).encode(),
                       file_name=f"{sel}_per_slice.csv", mime="text/csv", key="ev_csv_one")


# ----------------------------------------------------------------------------------
# PAGE · Compare
# ----------------------------------------------------------------------------------
def page_compare():
    sec("⚖️", "Experiment Comparison", "Radar profile · CI bars · synchronized side-by-side overlays")
    s = st.session_state
    if not s.experiments:
        st.info("Run at least two experiments to compare.")
        return

    ds_names = sorted({e["dataset"] for e in s.experiments.values() if e["dataset"] in s.datasets})
    if not ds_names:
        st.info("No comparable experiments attached to existing datasets.")
        return

    pick("cmp_ds", ds_names, ds_names[0])
    cmp_ds = st.selectbox("Dataset for comparison", ds_names, key="cmp_ds")
    ids = [eid for eid, e in s.experiments.items() if e["dataset"] == cmp_ds]

    if len(ids) < 2:
        st.info(f"At least two experiments are required on **{cmp_ds}**. Run more experiments in the Segmentation Lab.")
        return

    pick_multi("cmp_sel", ids, ids[:min(3, len(ids))])
    sel = st.multiselect("Experiments (2–4 recommended)", ids, key="cmp_sel")
    exps = [s.experiments[i] for i in sel if i in s.experiments and s.experiments[i]["dataset"] == cmp_ds][:4]

    if len(exps) < 2:
        st.caption("Select at least two experiments from the chosen dataset.")
        return

    ds = s.datasets[cmp_ds]
    Z = ds["volume"].shape[0]
    if s.get("_cmp_ds") != cmp_ds:
        s._cmp_ds = cmp_ds
        s.cmp_z = Z // 2
    s.cmp_z = int(np.clip(s.get("cmp_z", Z // 2), 0, Z - 1))

    axes = ["Dice", "IoU", "Precision", "Recall", "Speed", "Stability"]
    dmax = max(e["duration"] for e in exps) or 1.0
    fig = go.Figure()
    colors = [CYAN, MAG, AMBER, GREEN]
    for i, e in enumerate(exps):
        m = e["metrics"]
        dice_vals = [d for d in e["dices"] if d is not None]
        stab = 1.0 - float(np.std(dice_vals)) if dice_vals else 0.0
        stab = max(0.0, min(1.0, stab))
        vals = [m["dice"] or 0, m["iou"] or 0, m["precision"] or 0, m["recall"] or 0,
                1.0 - e["duration"] / (dmax * 1.15), stab]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=axes + axes[:1], fill="toself",
                                      name=e["id"], line=dict(color=colors[i % 4], width=2),
                                      opacity=0.85))
    fig.update_layout(title="Research profile (normalized axes)", height=380,
                      polar=dict(bgcolor=SURF, radialaxis=dict(range=[0, 1], gridcolor=LINE),
                                 angularaxis=dict(gridcolor=LINE)))
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        show_plot(fig, key="cmp_radar")
    with c2:
        scored = [e for e in exps if e["metrics"]["dice"] is not None]
        f = go.Figure()
        for i, e in enumerate(exps):
            m = e["metrics"]
            if m["dice"] is None:
                continue
            f.add_trace(go.Bar(x=[e["id"]], y=[m["dice"]], marker_color=colors[i % 4],
                               error_y=dict(type="data", symmetric=False,
                                            array=[max(0, (m["ci_hi"] or m["dice"]) - m["dice"])],
                                            arrayminus=[max(0, m["dice"] - (m["ci_lo"] or m["dice"]))]),
                               name=e["id"]))
        f.update_layout(title="Mean Dice ± bootstrap 95% CI", yaxis_range=[0, 1.05],
                        showlegend=False, height=380)
        show_plot(f, key="cmp_bars")

    st.markdown("#### Synchronized overlay comparison")
    c1, c2 = st.columns([2, 1])
    c1.slider("Shared slice", 0, Z - 1, key="cmp_z")
    gt_on = c2.toggle("GT contours", True, key="cmp_gt")
    cols = st.columns(len(exps))
    for col, e, color in zip(cols, exps, colors):
        cfg = dict(w=s.vs_w, l=s.vs_l, cmap="gray", opacity=0.55, gt_on=gt_on,
                   gt_cls={c: True for c in ds["classes"]}, zoom=1.0, cross=False)
        frame = render_slice(ds, slice_at(ds["volume"], s.cmp_z),
                             slice_at(e["mask"], s.cmp_z),
                             slice_at(ds["mask"], s.cmp_z), cfg,
                             hud_info=dict(pos_text=f"Z {s.cmp_z+1}/{Z}", mode="Axial cine",
                                           w=cfg["w"], l=cfg["l"], playing=False,
                                           z=s.cmp_z, Z=Z, spacing_x=ds["spacing"][2]))
        with col:
            show_image(frame)
            st.markdown(chip(f"{e['id']} · Dice {f3(e['metrics']['dice'])}", color),
                        unsafe_allow_html=True)

    st.markdown("#### Deltas & parameters")
    scored = [e for e in exps if e["metrics"]["dice"] is not None]
    best = max(scored, key=lambda e: e["metrics"]["dice"]) if scored else None
    rows = []
    for e in exps:
        m = e["metrics"]
        rows.append({"Experiment": ("🏆 " if best is not None and e["id"] == best["id"] else "") + e["id"],
                     "Dataset": e["dataset"], "Dice": f3(m["dice"]),
                     "Δ vs best": "—" if (best is None or m["dice"] is None)
                     else f"{m['dice'] - best['metrics']['dice']:+.3f}",
                     "IoU": f3(m["iou"]), "HD95": f3(m["hd95"]),
                     "Time s": f"{e['duration']:.2f}", "Params": json.dumps(e["params"], default=str)})
    st.table(pd.DataFrame(rows))
    if best is not None:
        fast = min(exps, key=lambda e: e["duration"])
        st.markdown(
            f'<div class="mn-card" style="--c:{GREEN}"><div class="l">Comparative verdict (research)</div>'
            f'<div class="s" style="font-size:13px">Highest mean Dice: <b>{best["id"]}</b> '
            f'({f3(best["metrics"]["dice"])}). Fastest: <b>{fast["id"]}</b> ({fast["duration"]:.2f}s). '
            f'Differences measured on small synthetic/open samples — they do <b>not</b> imply clinical '
            f'performance and must not guide diagnosis or treatment.</div></div>',
            unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# PAGE · Reports
# ----------------------------------------------------------------------------------
def page_reports():
    sec("📄", "Research Reports", "Auto-composed Markdown / HTML / session bundle — safety-labelled throughout")
    s = st.session_state
    if not s.experiments:
        st.info("Run experiments first — reports summarize the registry.")
        return
    ids = list(s.experiments)
    pick_multi("rep_sel", ids, ids)
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.multiselect("Experiments to include", ids, key="rep_sel")
    with c2:
        o1 = st.toggle("Dataset provenance", True, key="rep_ds")
        o2 = st.toggle("Comparative summary", True, key="rep_cmp")
        o3 = st.toggle("Annotation appendix", True, key="rep_ann")
    opts = dict(datasets=o1, compare=o2, annos=o3)
    sel = [s.experiments[i] for i in s.rep_sel if i in s.experiments] or list(s.experiments.values())
    if st.button("🧾 Generate report", type="primary", key="rep_go") or s.rep is None:
        md, html = build_report(s.datasets, sel, s.annotations, opts)
        s.rep = {"md": md, "html": html,
                 "zip": session_zip(md, html, s.datasets, s.experiments, s.annotations, s.qa or {}),
                 "ts": now()}
        st.toast("Report generated with experimental-research labelling.", icon="📄")
    rep = s.rep
    st.caption(f"Last generated: {rep['ts']}")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ report.md", rep["md"].encode(), file_name="navigator_report.md",
                       mime="text/markdown", key="rep_md")
    c2.download_button("⬇ report.html (self-contained)", rep["html"].encode(),
                       file_name="navigator_report.html", mime="text/html", key="rep_html")
    c3.download_button("⬇ session bundle.zip", rep["zip"], file_name="navigator_session.zip",
                       mime="application/zip", key="rep_zip")
    with st.expander("Preview report", expanded=True):
        st.markdown(rep["md"])


# ----------------------------------------------------------------------------------
# PAGE · Docs & QA
# ----------------------------------------------------------------------------------
def page_docs():
    sec("🧭", "Documentation & QA", "Architecture · licensing · recording guide · embedded test suite")
    s = st.session_state
    with st.expander("🚀 Quickstart", expanded=True):
        st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
        st.markdown(
            "The console boots **already live**: three seeded phantom datasets, four completed experiments, "
            "a demo annotation, QA results, and an auto-playing cine loop. Optional extras: "
            "`pip install monai torch` enables MONAI transforms + the optional pretrained-bundle path; "
            "MedMNIST fetching needs internet (or upload the `.npz` manually).")
        st.code("python -m unittest app -v", language="bash")
        st.caption("The same QA suite that runs at startup is importable headlessly — app.py is import-safe.")
    with st.expander("🏗 Architecture"):
        st.code(
            "upload / phantom / MedMNIST ─▶ ingest & format readers ─▶ dataset registry\n"
            "        │                            │ (provenance, license, spacing)\n"
            "        ▼                            ▼\n"
            "  preprocessing studio ─────▶ derived datasets (pipeline recorded)\n"
            "        │\n"
            "        ▼\n"
            "  segmentation lab ─▶ experiment registry ─▶ evaluation (Dice/IoU/HD95/CI)\n"
            "        │                    │                     │\n"
            "        ▼                    ▼                     ▼\n"
            "  live cine viewer ◀── overlays + annotations   comparison ─▶ reports (md/html/zip)\n"
            "        │\n"
            "        └── embedded QA suite guards every layer (10 test groups)", language="text")
        st.markdown(
            "**Engines.** Classical deterministic baselines always work. When MONAI + torch are detected, "
            "preprocessing routes core ops through `monai.transforms`, and an optional Model Zoo bundle "
            "(`spleen_ct_segmentation`, MSD-derived, CC-BY-SA research terms) can be loaded explicitly. "
            "All outputs are labelled experimental; nothing performs diagnosis or recommends treatment.")
    with st.expander("📚 Open datasets & licensing"):
        st.table(pd.DataFrame([
            ("NeuroShepp-3D / ThoraxCT-Lite / CellFluor-3D", "in-app procedural", "CC0 / synthetic",
             "Seeded generators; ground truth included; zero download."),
            ("MedMNIST v2 · BreastMNIST (~0.7 MB)", "Zenodo fetch or manual .npz upload", "CC BY 4.0",
             "780 real breast-ultrasound 2D samples; gallery subset used."),
            ("MedMNIST v2 · PneumoniaMNIST (~5 MB)", "Zenodo fetch or manual .npz upload", "CC BY 4.0",
             "Pediatric chest X-ray 2D samples; gallery subset used."),
            ("MONAI spleen_ct_segmentation bundle", "optional explicit download", "MSD CC-BY-SA research",
             "Pipeline-validation inference only; phantom lacks spleen semantics."),
            ("Medical Segmentation Decathlon / BraTS", "compatible via NIfTI upload", "per-dataset terms",
             "Register, download locally, then ingest .nii.gz — respecting each license."),
        ], columns=["Dataset", "Access", "License", "Notes"]))
    with st.expander("🎥 Demo recording guide (make your live simulation video)"):
        st.markdown(
            "**Tools:** OBS Studio (any OS) · macOS `⌘⇧5` · Windows Xbox Game Bar `Win+Alt+R` · "
            "or a browser tab-capture extension. Record the browser tab at 1080p, hide the bookmarks bar, "
            "set browser zoom to ~90%. The cine loop is already running when the app opens — press record "
            "and follow this shot script:")
        st.table(pd.DataFrame([
            ("0:00–0:10", "Open app — live header, safety ribbon, auto-playing brain cine with overlay"),
            ("0:10–0:25", "Viewer: switch CT dataset, click Lung/Soft/Bone presets, drag window/level, toggle classes"),
            ("0:25–0:45", "Segmentation Lab: run Chan-Vese — live slice preview + streaming Dice chart"),
            ("0:45–1:00", "Compare: choose one dataset, radar + CI bars + synchronized triptych, drag shared slice"),
            ("1:00–1:12", "Annotate: auto-suggest ROI, stamp ellipse, see it in the viewer"),
            ("1:12–1:25", "Reports: generate + download HTML; finish on Docs & QA green test table"),
        ], columns=["Time", "Shot"]))
        st.caption("Export MP4 (H.264). The 'EXPERIMENTAL' HUD watermark and safety ribbon stay visible in "
                   "every frame — keep them in the final cut.")
    with st.expander("🛡 Safety & scope", expanded=True):
        st.markdown(f'<div class="mn-safety"><b>⚠ RESEARCH ONLY</b> — {SAFETY}</div>',
                    unsafe_allow_html=True)
        st.markdown(
            "- Every overlay, metric, report and export is labelled **experimental research output**.\n"
            "- No autonomous diagnosis, triage, or treatment recommendation exists anywhere in this app.\n"
            "- Phantom metrics are illustrative; real-data use requires ethics approval and validation.")
    st.markdown("#### ✅ Embedded QA suite")
    qa = s.qa or run_self_tests()
    s.qa = qa
    color = GREEN if qa["failed"] == 0 else RED
    st.markdown(chip(f"{qa['passed']}/{qa['total']} PASSED", color) + " " +
                chip(f"last run {qa['ts']}", MUT), unsafe_allow_html=True)
    if st.button("🔁 Re-run self-tests", key="qa_run"):
        s.qa = run_self_tests()
        qa = s.qa
        st.toast(f"QA: {qa['passed']}/{qa['total']} passed.", icon="✅" if qa["failed"] == 0 else "❌")
    st.table(pd.DataFrame([{"Test": n, "Result": "✅ " + r if r == "PASS" else "❌ " + r,
                            "Detail": d or "—"} for n, r, d in qa["rows"]]))
    with st.expander("Raw unittest log"):
        st.code(qa["log"], language="text")


# ----------------------------------------------------------------------------------
# Sidebar, header, main
# ----------------------------------------------------------------------------------
def render_sidebar():
    s = st.session_state
    with st.sidebar:
        st.markdown('<div class="mn-brand">🧭 MedicalImage<br>Navigator</div>', unsafe_allow_html=True)
        st.markdown(chip("EXPERIMENTAL RESEARCH", AMBER), unsafe_allow_html=True)
        st.write("")
        if s.get("_pending_ds") in s.datasets:
            s.active_ds = s._pending_ds
            s._pending_ds = None
        if s.get("_pending_nav") in NAV:
            s.nav = s._pending_nav
            s._pending_nav = None
        names = list(s.datasets)
        pick("active_ds", names, names[0])
        st.selectbox("Active dataset", names, key="active_ds")
        ds = s.datasets[s.active_ds]
        sh = ds["volume"].shape
        st.caption(f"{ds['modality']} · {sh[0]}×{sh[1]}×{sh[2]} · "
                   f"{'GT ✓' if ds['mask'] is not None else 'no GT'}")
        pick("nav", NAV, NAV[0])
        st.radio("Navigation", NAV, key="nav", label_visibility="collapsed")
        st.divider()
        qa = s.qa or {}
        qcol = GREEN if qa.get("failed", 1) == 0 else RED
        st.markdown(chip(f"QA {qa.get('passed', 0)}/{qa.get('total', 0)}", qcol) + " " +
                    chip(f"{len(s.experiments)} EXP", CYAN) + " " +
                    chip(f"{len(s.annotations)} ROI", MAG), unsafe_allow_html=True)
        up = int(time.time() - s.boot_ts)
        st.caption(f"session {up//60:02d}:{up%60:02d} · engine "
                   f"{'MONAI-ready' if HAS_MONAI else 'classical'}")
        if s.trash:
            st.warning(f"Deleted **{s.trash['label']}**")
            if st.button("↩ Undo delete", key="sb_undo"):
                t = s.trash
                if t["kind"] == "dataset":
                    s.datasets[t["payload"]["name"]] = t["payload"]
                    for exp in t.get("experiments", {}).values():
                        s.experiments[exp["id"]] = exp
                    s.annotations.extend(t.get("annotations", []))
                    s._pending_ds = t["payload"]["name"]
                elif t["kind"] == "experiment":
                    reg_restore(s.experiments, t["payload"])
                elif t["kind"] == "annotation":
                    s.annotations.append(t["payload"])
                s.trash = None
                s.rep = None
                s._fc = None
                st.toast("Restored.", icon="↩")
                st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("🎲 Re-seed", key="sb_reseed"):
            seed = int(np.random.default_rng().integers(0, 9999))
            bootstrap(seed)
            s._pending_ds = s.active_ds
            s._fc = None
            st.toast(f"Demo re-seed {seed}: fresh phantoms + experiments.", icon="🎲")
            st.rerun()
        if c2.button("♻ Reset", key="sb_reset"):
            st.session_state.clear()
            st.rerun()
        st.caption("Not for clinical use. No diagnosis or treatment recommendation.")


def render_header():
    s = st.session_state
    st.markdown(
        f'<div class="mn-head"><div class="mn-title">MedicalImage Navigator</div>'
        f'<span class="mn-chip mn-live">{"LIVE · CINE" if s.get("vs_play", True) else "PAUSED"}</span>'
        f'{chip(s.active_ds or "", CYAN)}{chip(f"{len(s.experiments)} EXPERIMENTS", MAG)}'
        f'{chip("MONAI" if HAS_MONAI else "CLASSICAL ENGINE", BLUE)}</div>',
        unsafe_allow_html=True)
    st.markdown(f'<div class="mn-safety"><b>⚠ EXPERIMENTAL RESEARCH</b> — all outputs are experimental '
                f'research results · not for clinical use · no autonomous diagnosis or treatment '
                f'recommendation.</div>', unsafe_allow_html=True)


PAGES = {NAV[0]: page_viewer, NAV[1]: page_ingest, NAV[2]: page_preprocess, NAV[3]: page_datasets,
         NAV[4]: page_lab, NAV[5]: page_annotate, NAV[6]: page_evaluate, NAV[7]: page_compare,
         NAV[8]: page_reports, NAV[9]: page_docs}


def main():
    st.set_page_config(page_title="MedicalImage Navigator", page_icon="🧭", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    if not st.session_state.bootstrapped:
        with st.spinner("🧭 Preparing live research demo — phantoms, seeded experiments, QA…"):
            bootstrap(7)
            st.session_state.qa = run_self_tests()
    cleanup_state()
    if st.session_state.qa is None:
        st.session_state.qa = run_self_tests()
    if st.session_state.nav not in PAGES:
        st.session_state.nav = NAV[0]
    render_sidebar()
    render_header()
    PAGES[st.session_state.nav]()
    st.divider()
    st.caption(f"MedicalImage Navigator · single-file MVP · {SAFETY}")


if __name__ == "__main__":
    main()