"""
Tourist Leakage Tracker (TLT) — app8_mvp.py
Equip: Ghost District Busters | UPF Mobile Data Challenge (Repte 1)

Versió de concurs:
  - Càrrega unificada de Dataset/movilidad_hut_poblacion_interpolated.csv.
  - Algorisme transparent d'Índex de Fuita Turística (0-100):
      * Normalització diària (elimina biaix de 28/29/30/31 dies).
      * Z-Score robust desestacionalitzat (Mediana + MAD sobre quota causal).
      * Acceleració YoY suavitzada (mitjana mòbil 3 mesos).
      * Integració de densitat/expansió d'HUT i perfil de cap de setmana (is_weekend).
      * Comportes de seguretat de pressió mínima i no contracció.
  - Fitxa "caixa de vidre" amb desglossament dels 5 pilars i acció municipal (PEUAT/operativa).
  - Pestanya de predicció t+1 (XGBoost vs persistència) + importància de variables.

Executar amb:  streamlit run app8_mvp.py
"""
from pathlib import Path
import json
import math
import urllib.request
import calendar

import numpy as np
import pandas as pd
import streamlit as st
import folium
from folium import plugins
from streamlit_folium import st_folium
import plotly.graph_objects as go

st.set_page_config(
    page_title="Tourist Leakage Tracker · Barcelona",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------------------------------------------------------------
# CONSTANTS I PARÀMETRES DE L'ANÀLISI
# -------------------------------------------------------------------------
NOMS_EMISSORS = [
    "el Raval",
    "el Barri Gòtic",
    "la Barceloneta",
    "Sant Pere, Santa Caterina i la Ribera",
    "la Sagrada Família",
    "la Dreta de l'Eixample",
]

LLINDAR_VIG = 38.0       # Llindar d'Índex de Fuita (0-100) per a Vigilància
LLINDAR_RISC = 60.0      # Llindar d'Índex de Fuita (0-100) per a Risc imminent
MIN_FLUX = 300           # Viatges/mes mínims per classificar (filtre de soroll)
MIN_HIST_Z = 4           # Mesos anteriors mínims per calcular el Z-Score causal

# --- Paleta ---
BLANC = "#FFFFFF"
FONS = "#F5F6F8"
LINIA = "#E3E6EA"
GRIS = "#717A85"
TINTA = "#1D2125"
ACCENT = "#3555D9"
ACCENT_SUAU = "#ECF0FD"

ESTATS = {
    "risc":    {"nom": "Risc imminent",    "color": "#E0474C"},
    "vig":     {"nom": "Vigilància",       "color": "#F2A33A"},
    "estable": {"nom": "Estable",          "color": "#3DA672"},
    "nr":      {"nom": "No representatiu", "color": "#BEC4CC"},
}
COLOR_EMISSOR = ACCENT
PAL_EMISSORS = ["#1F3AA8", "#3555D9", "#6F88EA", "#AEBDF4", "#5D6773", "#B3BAC3"]

MESOS_CA = ["Gener", "Febrer", "Març", "Abril", "Maig", "Juny",
            "Juliol", "Agost", "Setembre", "Octubre", "Novembre", "Desembre"]
MESOS_CURT = ["gen", "feb", "mar", "abr", "mai", "jun",
              "jul", "ago", "set", "oct", "nov", "des"]


# -------------------------------------------------------------------------
# UTILITATS
# -------------------------------------------------------------------------
def html(s):
    net = "\n".join(l.strip() for l in s.splitlines() if l.strip())
    st.markdown(net, unsafe_allow_html=True)

def fmt_int(n):
    if pd.isna(n):
        return "0"
    return f"{int(round(float(n))):,}".replace(",", ".")

def fmt_dec(x, d=1):
    if pd.isna(x):
        return "n/d"
    return f"{float(x):.{d}f}".replace(".", ",")

def fmt_pct(x):
    if pd.isna(x):
        return "n/d"
    return f"{float(x):+.1f}%".replace(".", ",")

def fmt_mes(ym):
    a, m = ym.split("-")
    return f"{MESOS_CA[int(m) - 1]} {a}"

def fmt_mes_curt(ym):
    a, m = ym.split("-")
    return f"{MESOS_CURT[int(m) - 1]} {a[2:]}"

def badge(codi):
    e = ESTATS.get(codi, ESTATS["nr"])
    return f'<span class="badge" style="--c:{e["color"]}"><i></i>{e["nom"]}</span>'

def normalitzar_nom(nom):
    return str(nom).strip().lower().replace(" - ", "-").replace("- ", "-").replace(" -", "-")

def calcular_centreide(geometry):
    tipus = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if tipus == "Polygon":
        anells = [coords[0]]
    elif tipus == "MultiPolygon":
        anells = [p[0] for p in coords]
    else:
        return None
    lats = [pt[1] for anell in anells for pt in anell]
    lons = [pt[0] for anell in anells for pt in anell]
    if not lats or not lons:
        return None
    return [float(np.mean(lats)), float(np.mean(lons))]

def caixa(clau):
    try:
        return st.container(border=True, key=clau)
    except TypeError:
        return st.container(border=True)

def barreja_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))

def estil_fig(fig, alcada):
    fig.update_layout(
        height=alcada,
        margin=dict(l=8, r=8, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Montserrat, sans-serif", color="#59626D", size=12),
        legend=dict(orientation="h", y=-0.28, font=dict(size=11)),
        hovermode="x unified",
        hoverlabel=dict(font_family="Montserrat", bgcolor="#FFFFFF", bordercolor=LINIA),
    )
    fig.update_xaxes(showgrid=False, tickangle=-45, linecolor=LINIA, tickfont=dict(size=10))
    fig.update_yaxes(gridcolor="#EEF0F3", zeroline=False, title_font=dict(size=11))
    return fig


# -------------------------------------------------------------------------
# MAPA SVG DE BARCELONA
# -------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def geometria_svg(_geojson, amplada=1000.0, tolerancia=1.2):
    feats = _geojson.get("features", [])

    def anells(geom):
        if geom.get("type") == "Polygon":
            return [geom["coordinates"]]
        if geom.get("type") == "MultiPolygon":
            return geom["coordinates"]
        return []

    lons, lats = [], []
    for f in feats:
        for pol in anells(f.get("geometry", {})):
            for p in pol[0]:
                lons.append(p[0])
                lats.append(p[1])
    lon0, lon1, lat0, lat1 = min(lons), max(lons), min(lats), max(lats)
    kx = math.cos(math.radians((lat0 + lat1) / 2))
    escala = amplada / ((lon1 - lon0) * kx)
    alcada = (lat1 - lat0) * escala

    def proj(lon, lat):
        return ((lon - lon0) * kx * escala, (lat1 - lat) * escala)

    paths, centres = {}, {}
    for f in feats:
        nom = f["properties"].get("NOM", "").strip()
        trossos, millor_area, millor_c = [], -1.0, None
        for pol in anells(f.get("geometry", {})):
            for k, anell in enumerate(pol):
                pts = [proj(*p[:2]) for p in anell]
                net = [pts[0]]
                for x, y in pts[1:]:
                    if math.hypot(x - net[-1][0], y - net[-1][1]) >= tolerancia:
                        net.append((x, y))
                if len(net) < 3:
                    continue
                trossos.append("M" + " ".join(f"{x:.1f} {y:.1f}" for x, y in net) + "Z")
                if k == 0:
                    a = cx = cy = 0.0
                    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                        cr = x1 * y2 - x2 * y1
                        a += cr
                        cx += (x1 + x2) * cr
                        cy += (y1 + y2) * cr
                    if abs(a) > millor_area and a != 0:
                        millor_area = abs(a)
                        millor_c = (cx / (3 * a), cy / (3 * a))
        if trossos:
            paths[nom] = "".join(trossos)
            if millor_c:
                centres[nom] = millor_c
    return paths, centres, amplada, alcada, (lon0, lat1, kx, escala)

def projectar(params, lon, lat):
    lon0, lat1, kx, escala = params
    return ((lon - lon0) * kx * escala, (lat1 - lat) * escala)

def arc_svg(p0, p1, corba=0.22):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    cx, cy = mx - dy * corba, my + dx * corba
    return f"M{x0:.1f} {y0:.1f} Q{cx:.1f} {cy:.1f} {x1:.1f} {y1:.1f}"


# -------------------------------------------------------------------------
# CSS
# -------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700;800&display=swap');
:root{{--blanc:{BLANC};--fons:{FONS};--linia:{LINIA};--linia2:#EEF0F3;--gris:{GRIS};--gris2:#59626D;--tinta:{TINTA};--accent:{ACCENT};--accent-suau:{ACCENT_SUAU};--accent-fosc:#2440B3;--font:'Montserrat',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}}
html,body,.stApp,.stApp *{{font-family:var(--font) !important;}}
.stApp [data-testid="stIconMaterial"],.stApp [class*="material-symbols"],.stApp [class*="material-icons"]{{font-family:'Material Symbols Rounded' !important;}}
.stApp code,.stApp pre,.stApp kbd{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace !important;}}
html,body,.stApp{{color:var(--tinta);}}
.stApp{{background:var(--fons);}}
#MainMenu,footer,header[data-testid="stHeader"]{{visibility:hidden;height:0;}}
[data-testid="stSidebar"],[data-testid="collapsedControl"]{{display:none;}}
.block-container{{max-width:1320px;padding-top:1.2rem;padding-bottom:4rem;}}
html,[data-testid="stMain"],section.main,[data-testid="stAppViewContainer"]{{scroll-behavior:smooth;}}
a:focus-visible,button:focus-visible{{outline:3px solid var(--accent);outline-offset:3px;}}

/* ---------- Portada ---------- */
.hero{{position:relative;overflow:hidden;min-height:86vh;background:var(--blanc);border:1px solid var(--linia);border-radius:28px;display:flex;align-items:center;}}
.hero-map{{position:absolute;top:0;right:0;bottom:0;width:70%;}}
.hero-map svg{{position:absolute;inset:4% 2% 10% 0;width:98%;height:86%;}}
.hero::before{{content:"";position:absolute;inset:0;z-index:1;pointer-events:none;background:linear-gradient(90deg,#FFF 0%,#FFF 30%,rgba(255,255,255,.85) 42%,rgba(255,255,255,0) 62%);}}
.hero-text{{position:relative;z-index:2;max-width:620px;padding:72px 0 96px 64px;}}
.pill{{display:inline-flex;align-items:center;gap:8px;padding:6px 14px 6px 10px;border-radius:999px;background:var(--fons);border:1px solid var(--linia);font-size:.8rem;font-weight:600;color:var(--gris2);margin-bottom:28px;}}
.pill i{{width:8px;height:8px;border-radius:50%;background:var(--accent);}}
.stApp .hero-title{{font-weight:800 !important;font-size:clamp(2.7rem,5.2vw,4.7rem) !important;line-height:.98 !important;letter-spacing:-.04em;color:var(--tinta);margin:0 0 26px 0 !important;padding:0 !important;}}
.lead{{font-size:1.12rem;line-height:1.65;color:var(--gris2);max-width:30em;margin:0;}}
.hero-stats{{display:flex;flex-wrap:nowrap;margin-top:40px;border-top:1px solid var(--linia);padding-top:22px;}}
.hero-stats div{{padding-right:24px;margin-right:24px;border-right:1px solid var(--linia);}}
.hero-stats div:last-child{{border-right:none;margin-right:0;}}
.hero-stats b{{display:block;font-size:2rem;font-weight:700;letter-spacing:-.03em;color:var(--tinta);line-height:1.1;}}
.hero-stats span{{display:block;font-size:.8rem;line-height:1.4;color:var(--gris);margin-top:4px;}}
.cta-row{{display:flex;gap:12px;flex-wrap:wrap;margin-top:36px;}}
.cta{{display:inline-block;padding:14px 26px;border-radius:12px;background:var(--accent);color:#fff !important;font-weight:600;font-size:.95rem;text-decoration:none !important;box-shadow:0 10px 24px -10px rgba(53,85,217,.7);transition:background .2s,transform .2s;}}
.cta:hover{{background:var(--accent-fosc);transform:translateY(-1px);}}
.cta.ghost{{background:transparent;color:var(--tinta) !important;box-shadow:none;border:1px solid var(--linia);}}
.cta.ghost:hover{{background:var(--fons);}}
.hero-legend{{position:absolute;z-index:2;right:28px;bottom:24px;display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:.78rem;color:var(--gris2);background:rgba(255,255,255,.9);backdrop-filter:blur(6px);border:1px solid var(--linia);border-radius:12px;padding:10px 14px;}}
.hero-legend i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-2px;}}
.hero-legend i.ln{{height:3px;width:18px;border-radius:2px;vertical-align:3px;background:var(--accent);}}
.svg-map .b{{fill:#EDEFF2;stroke:#fff;stroke-width:1.3;stroke-linejoin:round;}}
.svg-map .e{{fill:var(--accent);stroke:#fff;stroke-width:1.3;}}
.svg-map .arc{{fill:none;stroke:var(--accent);stroke-linecap:round;opacity:.9;stroke-dasharray:1;stroke-dashoffset:1;animation:dibuix 1.5s cubic-bezier(.6,0,.2,1) forwards;}}
.svg-map .dest{{fill:#fff;stroke:var(--accent);stroke-width:3;opacity:0;animation:apareix .4s ease forwards;}}
.svg-map .lbl{{font-family:var(--font);font-size:21px;font-weight:600;fill:var(--tinta);paint-order:stroke;stroke:#fff;stroke-width:6px;stroke-linejoin:round;opacity:0;animation:apareix .5s ease forwards;}}
.svg-map .lbl tspan.p{{font-weight:700;}}
.svg-map .mar{{font-family:var(--font);font-size:19px;font-weight:500;font-style:italic;fill:#B4BBC4;letter-spacing:.3em;}}
@keyframes dibuix{{to{{stroke-dashoffset:0;}}}}
@keyframes apareix{{to{{opacity:1;}}}}
@media (prefers-reduced-motion:reduce){{.svg-map .arc{{animation:none;stroke-dashoffset:0;}}.svg-map .dest,.svg-map .lbl{{animation:none;opacity:1;}}html,[data-testid="stMain"]{{scroll-behavior:auto;}}}}

/* ---------- Seccions ---------- */
.anchor{{scroll-margin-top:16px;}}
.stApp .sec-title{{font-weight:700 !important;font-size:clamp(1.7rem,2.6vw,2.2rem) !important;letter-spacing:-.03em;line-height:1.15 !important;color:var(--tinta);margin:80px 0 10px 0 !important;padding:0 !important;}}
.sec-sub{{color:var(--gris2);max-width:46em;margin:0 0 26px 0;line-height:1.65;font-size:1rem;}}
.panel{{background:var(--blanc);border:1px solid var(--linia);border-radius:20px;padding:28px;}}
.stApp .panel h3{{font-size:1.15rem !important;font-weight:700 !important;letter-spacing:-.02em;line-height:1.3 !important;margin:0 0 8px 0 !important;padding:0 !important;color:var(--tinta);}}
.panel p{{color:var(--gris2);font-size:.94rem;line-height:1.65;margin:0;}}

/* Com funciona: bloc emissors / receptors */
.nodes{{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:0;padding:0;overflow:hidden;}}
.nodes-map{{background:var(--fons);border-right:1px solid var(--linia);padding:24px;display:flex;flex-direction:column;justify-content:center;}}
.nodes-map svg{{width:100%;height:auto;display:block;}}
.scale{{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;font-size:.76rem;color:var(--gris);margin-top:12px;}}
.scale b{{flex:0 0 120px;height:8px;border-radius:4px;background:linear-gradient(90deg,#F1F3F5,#4F5864);}}
.scale .sq{{width:12px;height:12px;border-radius:3px;background:var(--accent);margin-left:14px;}}
.nodes-txt{{padding:32px 34px;display:flex;flex-direction:column;gap:26px;}}
.tag{{display:inline-flex;align-items:center;gap:8px;font-size:.8rem;font-weight:600;color:var(--accent);background:var(--accent-suau);padding:4px 10px;border-radius:8px;margin-bottom:10px;}}
.tag.gris{{color:var(--gris2);background:var(--fons);}}
.bars{{margin-top:16px;display:flex;flex-direction:column;gap:9px;}}
.bars .cap{{font-size:.78rem;color:var(--gris);margin-bottom:2px;}}
.bar{{display:grid;grid-template-columns:minmax(0,1fr) minmax(90px,40%) 40px;align-items:center;gap:12px;font-size:.86rem;}}
.bar span{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--tinta);}}
.bar em{{display:block;height:8px;border-radius:4px;background:var(--linia2);position:relative;overflow:hidden;}}
.bar em::after{{content:"";position:absolute;left:0;top:0;bottom:0;width:var(--w);background:var(--accent);border-radius:4px;}}
.bar strong{{font-weight:600;text-align:right;font-variant-numeric:tabular-nums;color:var(--gris2);}}

/* Com funciona: semàfor 0-100, 5 pilars i passos */
.duo{{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:18px;margin-top:18px;}}
.gauge{{margin-top:22px;}}
.g-zones{{display:grid;grid-template-columns:38fr 22fr 40fr;gap:4px;}}
.g-zone .nm{{font-weight:700;font-size:.9rem;display:flex;align-items:center;gap:7px;}}
.g-zone .nm i{{width:10px;height:10px;border-radius:50%;background:var(--c);flex-shrink:0;}}
.g-zone .ct{{font-size:.78rem;color:var(--gris);margin:4px 0 10px 0;}}
.g-zone .ct b{{color:var(--tinta);font-weight:700;font-size:1.22rem;letter-spacing:-.02em;margin-right:4px;}}
.g-zone .bk{{height:14px;background:var(--c);}}
.g-zone:first-child .bk{{border-radius:7px 0 0 7px;}}
.g-zone:last-child .bk{{border-radius:0 7px 7px 0;background:linear-gradient(90deg,var(--c) 72%,rgba(224,71,76,.35));}}
.g-ticks{{position:relative;height:20px;font-size:.76rem;color:var(--gris2);font-weight:600;margin-top:6px;}}
.g-ticks span{{position:absolute;transform:translateX(-50%);}}
.g-ticks span:first-child{{transform:none;}}
.g-ticks span:last-child{{transform:translateX(-100%);}}
.pillars{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin-top:18px;}}
.pillar{{background:var(--fons);border:1px solid var(--linia);border-radius:12px;padding:11px 10px;}}
.pillar b{{display:block;font-size:1.05rem;font-weight:800;color:var(--accent);letter-spacing:-.02em;line-height:1.1;}}
.pillar strong{{display:block;font-size:.78rem;font-weight:700;color:var(--tinta);margin-top:5px;line-height:1.25;}}
.pillar span{{display:block;font-size:.71rem;color:var(--gris);margin-top:4px;line-height:1.35;}}
.nr-note{{display:flex;gap:12px;align-items:flex-start;margin-top:16px;padding:13px 15px;border-radius:12px;background:var(--fons);font-size:.84rem;color:var(--gris2);line-height:1.55;}}
.nr-note i{{flex:0 0 10px;height:10px;border-radius:50%;background:{ESTATS['nr']['color']};margin-top:5px;}}
.nr-note b{{color:var(--tinta);}}
.steps{{list-style:none;margin:18px 0 0 0;padding:0;counter-reset:pas;}}
.steps li{{position:relative;padding:0 0 20px 52px;counter-increment:pas;}}
.steps li:last-child{{padding-bottom:0;}}
.steps li::before{{content:counter(pas);position:absolute;left:0;top:-2px;width:34px;height:34px;border-radius:50%;background:var(--accent-suau);color:var(--accent);font-weight:700;display:flex;align-items:center;justify-content:center;font-size:.95rem;}}
.steps li::after{{content:"";position:absolute;left:16.5px;top:38px;bottom:4px;width:1px;background:var(--linia);}}
.steps li:last-child::after{{display:none;}}
.stApp .steps h4{{margin:0 0 4px 0 !important;padding:0 !important;font-size:.96rem !important;font-weight:700 !important;line-height:1.35 !important;color:var(--tinta);}}
.steps p{{margin:0;font-size:.86rem;line-height:1.55;color:var(--gris2);}}
.peuat-box{{margin-top:20px;padding:14px 16px;border-radius:12px;background:var(--accent-suau);border:1px solid color-mix(in srgb,var(--accent) 22%,transparent);font-size:.84rem;line-height:1.55;color:var(--gris2);}}
.peuat-box b{{color:var(--tinta);}}
.peuat-box .pt{{font-size:.72rem;font-weight:700;color:var(--accent);text-transform:uppercase;letter-spacing:.04em;margin-bottom:4px;}}

/* ---------- Producte ---------- */
.stApp [class*="st-key-caixa"]{{background:var(--blanc);border-radius:18px !important;border-color:var(--linia) !important;}}
.stApp [class*="st-key-caixa_ctrl"]{{padding:18px 22px 12px 22px;}}
.kpi{{background:var(--blanc);border-radius:16px;padding:18px 20px;border:1px solid var(--linia);height:100%;}}
.kpi-l{{font-size:.8rem;color:var(--gris2);font-weight:600;display:flex;align-items:center;gap:8px;}}
.kpi-l i{{width:9px;height:9px;border-radius:50%;flex:0 0 9px;}}
.kpi-v{{font-size:1.85rem;font-weight:700;letter-spacing:-.03em;color:var(--tinta);line-height:1.2;margin-top:6px;font-variant-numeric:tabular-nums;}}
.kpi-s{{font-size:.77rem;color:var(--gris);margin-top:2px;}}
.badge{{display:inline-flex;align-items:center;gap:7px;padding:5px 12px 5px 10px;border-radius:999px;background:color-mix(in srgb,var(--c) 14%,#fff);color:color-mix(in srgb,var(--c) 75%,#000);font-size:.8rem;font-weight:700;}}
.badge i{{width:8px;height:8px;border-radius:50%;background:var(--c);}}
.fitxa-head{{background:var(--blanc);border-radius:18px;padding:22px 24px;border:1px solid var(--linia);margin-bottom:12px;position:relative;overflow:hidden;}}
.fitxa-head::before{{content:"";position:absolute;left:0;top:0;bottom:0;width:6px;background:var(--c);}}
.fitxa-head .nom{{font-size:1.85rem;font-weight:700;letter-spacing:-.03em;color:var(--tinta);line-height:1.15;margin:2px 0 12px 0;}}
.fitxa-head .sub{{color:var(--gris);font-size:.82rem;font-weight:500;}}

/* ---------- Fitxa millorada (Índex 0-100 + desglossament + acció) ---------- */
.fitxa-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;}}
.fitxa-score{{text-align:right;flex-shrink:0;padding:10px 14px;border-radius:14px;background:var(--fons);border:1px solid var(--linia);}}
.fitxa-score .sc-v{{font-size:1.75rem;font-weight:800;letter-spacing:-.04em;line-height:1;color:var(--tinta);font-variant-numeric:tabular-nums;}}
.fitxa-score .sc-v small{{font-size:.82rem;font-weight:600;color:var(--gris);}}
.fitxa-score .sc-l{{font-size:.68rem;font-weight:700;color:var(--gris);margin-top:4px;text-transform:uppercase;letter-spacing:.04em;}}
.score-box{{background:var(--blanc);border-radius:16px;padding:18px 22px;border:1px solid var(--linia);margin:12px 0;}}
.stApp .score-box h5{{padding:0 !important;margin:0 0 12px 0 !important;color:var(--tinta);font-size:.95rem;font-weight:700;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;}}
.score-box h5 span{{font-size:.74rem;font-weight:600;color:var(--gris);}}
.sb-list{{display:flex;flex-direction:column;gap:10px;}}
.sb-row{{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(65px,1fr) 56px;align-items:center;gap:10px;font-size:.82rem;}}
.sb-lbl{{color:var(--tinta);font-weight:600;line-height:1.25;}}
.sb-lbl small{{display:block;font-size:.72rem;font-weight:500;color:var(--gris);}}
.sb-row em{{display:block;height:8px;border-radius:4px;background:var(--linia2);overflow:hidden;}}
.sb-row em b{{display:block;height:100%;border-radius:4px;background:var(--c);}}
.sb-row strong{{text-align:right;font-variant-numeric:tabular-nums;color:var(--tinta);font-weight:700;font-size:.8rem;}}
.sb-row strong small{{font-weight:500;color:var(--gris);}}
.accio{{background:var(--accent-suau);border:1px solid color-mix(in srgb,var(--accent) 22%,transparent);border-radius:14px;padding:14px 18px;margin-top:12px;}}
.accio-t{{font-size:.74rem;font-weight:700;color:var(--accent);text-transform:uppercase;letter-spacing:.04em;margin-bottom:4px;}}
.accio-p{{font-size:.88rem;line-height:1.5;color:var(--tinta);margin:0;}}

.just{{background:var(--blanc);border-radius:16px;padding:20px 24px;border:1px solid var(--linia);margin:12px 0;}}
.stApp .just h5{{padding:0 !important;margin:0 0 12px 0 !important;color:var(--tinta);font-size:.95rem;font-weight:700;}}
.stApp .just ul{{margin:0 !important;padding:0 !important;list-style:none;}}
.stApp .just li{{position:relative;padding-left:20px;margin:0 0 9px 0 !important;font-size:.9rem;line-height:1.55;color:var(--gris2);}}
.just li::before{{content:"";position:absolute;left:2px;top:.6em;width:6px;height:6px;border-radius:50%;background:var(--accent);}}
.just li b{{color:var(--tinta);font-weight:600;}}
.legend{{display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:.8rem;color:var(--gris2);margin-top:10px;}}
.legend i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px;}}
.hint{{background:var(--accent-suau);border-radius:12px;padding:12px 16px;font-size:.86rem;line-height:1.55;color:var(--gris2);margin:8px 0;}}
.sub-h{{font-size:1.02rem;font-weight:700;letter-spacing:-.01em;margin:4px 0 10px 0;color:var(--tinta);}}
[data-testid="stCustomComponentV1"],iframe{{border-radius:16px;}}
[data-testid="stExpander"] details{{background:var(--blanc);border:1px solid var(--linia) !important;border-radius:16px !important;}}
[data-testid="stCaptionContainer"]{{color:var(--gris) !important;}}
.foot{{color:var(--gris);font-size:.8rem;margin-top:48px;text-align:center;}}

@media(max-width:1000px){{
.hero{{flex-direction:column;align-items:stretch;min-height:auto;}}
.hero::before{{display:none;}}
.hero-text{{padding:40px 26px 8px 26px;max-width:none;}}
.hero-map{{position:relative;width:100%;height:360px;order:2;}}
.svg-map .lbl{{display:none;}}
.hero-map svg{{inset:0;width:100%;height:100%;}}
.hero-legend{{position:static;order:3;margin:0 20px 22px 20px;}}
.hero-stats div{{padding-right:16px;margin-right:16px;}}
.hero-stats b{{font-size:1.6rem;}}
.nodes,.duo{{grid-template-columns:minmax(0,1fr);}}
.nodes-map{{border-right:none;border-bottom:1px solid var(--linia);}}
.nodes-txt{{padding:26px 22px;}}
.pillars{{grid-template-columns:repeat(2,minmax(0,1fr));}}
.panel{{padding:22px;}}
}}

/* ---------- Pestanyes ---------- */
.stTabs [role="tablist"]{{gap:6px;background:var(--blanc);border:1px solid var(--linia);border-radius:14px;padding:6px;width:fit-content;max-width:100%;margin-top:64px;border-bottom:1px solid var(--linia) !important;}}
.stTabs [role="tab"]{{height:auto;padding:10px 20px !important;border-radius:10px;font-weight:600;color:var(--gris2);background:transparent;border:none !important;box-shadow:none !important;}}
.stTabs [role="tab"] p{{font-size:.95rem !important;font-weight:600 !important;margin:0;}}
.stTabs [role="tab"]:hover{{background:var(--fons);}}
.stTabs [role="tab"][aria-selected="true"]{{background:var(--accent-suau) !important;color:var(--accent) !important;}}
.stTabs [role="tab"][aria-selected="true"] p{{color:var(--accent) !important;}}
.stTabs [role="tab"]::after,.stTabs [role="tab"]::before{{display:none !important;}}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{{display:none !important;}}
.stTabs [role="tabpanel"]{{padding-top:0;}}

/* ---------- Pestanya de predicció ---------- */
.ml-falta ul{{margin:10px 0 0 0;padding-left:20px;color:var(--gris2);font-size:.92rem;line-height:1.7;}}
.ml-falta .err{{margin-top:14px;font-family:ui-monospace,Menlo,monospace !important;font-size:.8rem;color:{ESTATS['risc']['color']};}}
.split-note{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:.86rem;color:var(--gris2);margin:12px 2px 0 2px;}}
.split-note b{{padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:700;background:color-mix(in srgb,var(--c) 15%,#fff);color:color-mix(in srgb,var(--c) 70%,#000);}}
.map-title{{font-weight:700;font-size:1.02rem;margin:6px 8px 0 8px;color:var(--tinta);}}
.map-sub{{font-size:.8rem;color:var(--gris);margin:2px 8px 4px 8px;}}
.stApp [class*="st-key-caixa_pmap"]{{padding:10px 10px 6px 10px;}}
.legend .conf-sw{{background:linear-gradient(90deg,#F6D2D3,{ESTATS['risc']['color']});width:22px;}}
.legend .err-sw{{background:transparent;border:2px dotted var(--tinta);border-radius:3px;}}
.conf{{font-size:.84rem;color:var(--gris2);font-weight:600;margin-left:10px;}}
.res-row{{display:flex;align-items:center;gap:10px;margin-top:14px;font-size:.9rem;color:var(--gris2);}}
.res{{padding:4px 12px;border-radius:8px;font-weight:700;font-size:.8rem;}}
.res.ok{{background:color-mix(in srgb,{ESTATS['estable']['color']} 15%,#fff);color:color-mix(in srgb,{ESTATS['estable']['color']} 70%,#000);}}
.res.ko{{background:color-mix(in srgb,{ESTATS['risc']['color']} 13%,#fff);color:color-mix(in srgb,{ESTATS['risc']['color']} 75%,#000);}}
.res-t b{{color:var(--tinta);}}
.tiles-wrap{{background:var(--blanc);border:1px solid var(--linia);border-radius:18px;padding:18px 20px;}}
.tiles-title{{font-weight:700;font-size:.92rem;margin:0 0 12px 0;color:var(--tinta);}}
.traj{{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}}
.traj .st{{display:flex;flex-direction:column;gap:4px;padding:8px 12px;border-radius:10px;background:var(--fons);}}
.traj .st small{{font-size:.7rem;color:var(--gris);font-weight:600;}}
.traj .st span{{display:flex;align-items:center;gap:6px;font-weight:700;font-size:.82rem;color:var(--tinta);white-space:nowrap;}}
.traj .st span i{{width:9px;height:9px;border-radius:50%;}}
.traj .st.pred{{background:var(--accent-suau);box-shadow:inset 0 0 0 1.5px var(--accent);}}
.traj .arr{{color:var(--gris);font-size:1.1rem;font-weight:600;}}
.probs{{display:flex;flex-direction:column;gap:9px;}}
.pb{{display:grid;grid-template-columns:130px minmax(0,1fr) 44px;align-items:center;gap:12px;font-size:.86rem;color:var(--gris2);}}
.pb span{{display:flex;align-items:center;gap:8px;white-space:nowrap;}}
.pb span i{{width:9px;height:9px;border-radius:50%;}}
.pb em{{display:block;height:10px;border-radius:5px;background:var(--linia2);overflow:hidden;}}
.pb em b{{display:block;height:100%;border-radius:5px;}}
.pb strong{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;}}
.pb.top span,.pb.top strong{{color:var(--tinta);font-weight:700;}}
.mcmp{{margin-bottom:16px;}}
.mcmp-l{{font-size:.8rem;font-weight:600;color:var(--gris2);margin-bottom:6px;}}
.mcmp-r{{display:grid;grid-template-columns:96px minmax(0,1fr) 44px;align-items:center;gap:10px;font-size:.8rem;color:var(--gris2);margin-bottom:4px;}}
.mcmp-r em{{display:block;height:10px;border-radius:5px;background:var(--linia2);overflow:hidden;}}
.mcmp-r em b{{display:block;height:100%;border-radius:5px;}}
.mcmp-r strong{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;}}
.mcmp-r strong.win{{color:var(--tinta);font-weight:800;}}
table.cls{{width:100%;border-collapse:collapse;font-size:.82rem;margin-top:6px;}}
table.cls th{{text-align:right;font-weight:600;color:var(--gris);font-size:.72rem;padding:6px 4px;border-bottom:1px solid var(--linia);}}
table.cls th:first-child,table.cls td:first-child{{text-align:left;}}
table.cls td{{text-align:right;padding:7px 4px;border-bottom:1px solid var(--linia2);font-variant-numeric:tabular-nums;color:var(--gris2);}}
table.cls td b{{color:var(--tinta);}}
table.cls td i{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;}}
.verd-ml{{margin-top:16px;padding:12px 14px;border-radius:12px;background:var(--fons);font-size:.86rem;line-height:1.55;color:var(--gris2);}}
.verd-ml b{{color:var(--tinta);}}
@media(max-width:1000px){{.pb{{grid-template-columns:100px minmax(0,1fr) 40px;}}}}
/* ---------- Pestanya de previsió futura ---------- */
.fut-banner{{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;background:linear-gradient(135deg,var(--accent-suau) 0%,#FFFFFF 65%);border:1px solid color-mix(in srgb,var(--accent) 28%,transparent);border-radius:18px;padding:18px 22px;margin-bottom:18px;}}
.fut-banner .fb-tag{{display:inline-flex;align-items:center;gap:7px;font-size:.74rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--accent);margin-bottom:4px;}}
.fut-banner .fb-tag i{{width:8px;height:8px;border-radius:50%;background:var(--accent);}}
.fut-banner .fb-t{{font-size:1.05rem;font-weight:700;color:var(--tinta);margin:0;}}
.fut-banner .fb-s{{font-size:.84rem;color:var(--gris2);margin:3px 0 0 0;}}
.mov{{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:.76rem;font-weight:700;margin-left:8px;}}
.mov.up{{background:color-mix(in srgb,{ESTATS['risc']['color']} 15%,#fff);color:color-mix(in srgb,{ESTATS['risc']['color']} 78%,#000);}}
.mov.down{{background:color-mix(in srgb,{ESTATS['estable']['color']} 15%,#fff);color:color-mix(in srgb,{ESTATS['estable']['color']} 72%,#000);}}
.mov.eq{{background:var(--fons);color:var(--gris2);}}
.legend .esc-sw{{background:transparent;border:2px dashed var(--tinta);border-radius:3px;}}
.legend .imp-sw{{background:transparent;border:2px dotted {ESTATS['estable']['color']};border-radius:3px;}}
</style>
""",
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------------
# 0. CÀRREGA DEL MAPA REAL DE BARCELONA (GEOJSON 73 BARRIS)
# -------------------------------------------------------------------------
@st.cache_data(show_spinner="Carregant cartografia oficial dels 73 barris de Barcelona...")
def carregar_geojson_barris():
    base_script = Path(__file__).resolve().parent
    ruta_local = base_script / "barris.geojson"

    if ruta_local.exists():
        with open(ruta_local, "r", encoding="utf-8") as f:
            return json.load(f)

    url = "https://raw.githubusercontent.com/martgnz/bcn-geodata/master/barris/barris.geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as response:
            dades_geo = json.loads(response.read().decode("utf-8"))
        try:
            with open(ruta_local, "w", encoding="utf-8") as f:
                json.dump(dades_geo, f, ensure_ascii=False)
        except Exception:
            pass
        return dades_geo
    except Exception:
        return None

geojson_barris = carregar_geojson_barris()
if geojson_barris is None:
    st.error("❌ No s'ha pogut carregar el GeoJSON dels barris. Descarrega 'barris.geojson' i deixa'l al costat de l'script.")
    st.stop()

# --- Noms canònics ---
geo_names = [f["properties"].get("NOM", "").strip() for f in geojson_barris.get("features", [])]
canon = {normalitzar_nom(n): n for n in geo_names}
norm_emis = {normalitzar_nom(n) for n in NOMS_EMISSORS}
emissors_geo = [n for n in geo_names if normalitzar_nom(n) in norm_emis]
receptors = sorted(n for n in geo_names if n not in set(emissors_geo))

centroides = {}
for feat in geojson_barris.get("features", []):
    c = calcular_centreide(feat.get("geometry", {}))
    if c:
        centroides[feat["properties"].get("NOM", "").strip()] = c


# -------------------------------------------------------------------------
# 1. ALGORISME MILLORAT: ÍNDEX COMPOST (0-100) + Z-SCORE ROBUST + HUT + FINDE
# -------------------------------------------------------------------------
@st.cache_data(show_spinner="Processant mètriques dinàmiques i calculant l'Índex de Fuita...")
def carregar_i_processar_dades():
    ruta_csv = Path("Dataset") / "movilidad_hut_poblacion_interpolated.csv"
    if not ruta_csv.exists():
        st.error(f"❌ No s'ha trobat l'arxiu unificat: {ruta_csv}")
        st.stop()

    df = pd.read_csv(ruta_csv)

    # Crear columna year_month a partir de year i month
    df["year_month"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

    # Netejar noms de barris respectant el cànon del GeoJSON
    for col in ["barrio_origen_name", "barrio_destino_name"]:
        df[col] = df[col].astype(str).str.strip().map(lambda x: canon.get(normalitzar_nom(x), x))

    # Conversió segura de is_weekend (accepta bool, 0/1 o text)
    def _a_bool_finde(serie):
        if pd.api.types.is_bool_dtype(serie):
            return serie
        num = pd.to_numeric(serie, errors="coerce")
        if num.notna().all():
            return num > 0
        return serie.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "t", "yes", "si", "sí"])

    # Filtrar viatges de fuita: emissors saturats -> barris receptors
    df_m1 = df[
        (df["barrio_origen_name"].isin(emissors_geo)) &
        (df["barrio_destino_name"].isin(receptors))
    ].copy()

    mesos = sorted(df_m1["year_month"].unique())
    barris_actius = receptors  # Garanteix cobertura completa dels 67 barris receptors

    # 1. Taules mensuals base
    pivot_flux = (
        df_m1.pivot_table(index="year_month", columns="barrio_destino_name", values="viajes", aggfunc="sum")
        .reindex(index=mesos, columns=barris_actius)
        .fillna(0.0)
    )

    # Població i HUT presos de tot el dataset per destí (evita forats si un mes té 0 flux des d'emissors)
    df_dest = df[df["barrio_destino_name"].isin(barris_actius)]
    pivot_pob = (
        df_dest.pivot_table(index="year_month", columns="barrio_destino_name", values="poblacion_en_destino", aggfunc="mean")
        .reindex(index=mesos, columns=barris_actius)
        .ffill().bfill().fillna(1.0)
    )
    pivot_hut = (
        df_dest.pivot_table(index="year_month", columns="barrio_destino_name", values="hut", aggfunc="mean")
        .reindex(index=mesos, columns=barris_actius)
        .ffill().bfill().fillna(0.0)
    )

    # Separació cap de setmana vs laborable
    es_finde = _a_bool_finde(df_m1["is_weekend"])
    pivot_finde = (
        df_m1[es_finde]
        .pivot_table(index="year_month", columns="barrio_destino_name", values="viajes", aggfunc="sum")
        .reindex(index=mesos, columns=barris_actius)
        .fillna(0.0)
    )
    pivot_lab = (
        df_m1[~es_finde]
        .pivot_table(index="year_month", columns="barrio_destino_name", values="viajes", aggfunc="sum")
        .reindex(index=mesos, columns=barris_actius)
        .fillna(0.0)
    )

    # 2. Normalització per dies reals del mes (elimina biaix de 28/29/30/31 dies)
    calendari_mes = {}
    for m in mesos:
        a_int, m_int = map(int, m.split("-"))
        dies_tot = calendar.monthrange(a_int, m_int)[1]
        dates = pd.date_range(f"{a_int}-{m_int:02d}-01", periods=dies_tot, freq="D")
        dies_finde = int((dates.dayofweek >= 5).sum())
        calendari_mes[m] = (dies_tot, dies_finde, dies_tot - dies_finde)

    dies_serie = pd.Series({m: calendari_mes[m][0] for m in mesos}, index=mesos)
    pivot_flux_diari = pivot_flux.div(dies_serie, axis=0)

    # 3. Sèrie desestacionalitzada (quota del flux total diari de fuita a la ciutat)
    total_diari_ciutat = pivot_flux_diari.sum(axis=1).replace(0.0, np.nan)
    pivot_quota = pivot_flux_diari.div(total_diari_ciutat, axis=0).fillna(0.0)

    # 4. Mitjana mòbil de 3 mesos sobre flux diari per a una acceleració YoY suavitzada
    pivot_ma3 = pivot_flux_diari.rolling(window=3, min_periods=3).mean()

    metrics = []

    for mes in mesos:
        any_str, mes_num = mes.split("-")
        any_int = int(any_str)
        mes_2023 = f"2023-{mes_num}"
        mes_anterior = f"{any_int - 1}-{mes_num}"
        dies_mes, dies_finde, dies_lab = calendari_mes[mes]
        mesos_hist = [m for m in mesos if m < mes]  # Estrictament causal (sense autoinclusió)

        for barri in barris_actius:
            flux = float(pivot_flux.at[mes, barri])
            flux_diari = float(pivot_flux_diari.at[mes, barri])
            pob = float(pivot_pob.at[mes, barri])
            hut = float(pivot_hut.at[mes, barri])

            # --- PAS 1: Pressió Turística (viatges/dia per habitant) ---
            presion = (flux_diari / pob) if pob > 0 else 0.0

            # --- PAS 2: Creixement vs 2023 i Acceleració YoY suavitzada (sobre flux diari) ---
            base_2023 = float(pivot_flux.at[mes_2023, barri]) if mes_2023 in pivot_flux.index else flux
            base_2023_diari = float(pivot_flux_diari.at[mes_2023, barri]) if mes_2023 in pivot_flux_diari.index else flux_diari
            crec_base = ((flux_diari - base_2023_diari) / base_2023_diari * 100.0) if base_2023_diari > 0 else 0.0

            if mes_anterior in pivot_flux_diari.index:
                ma3_act = pivot_ma3.at[mes, barri]
                ma3_ant = pivot_ma3.at[mes_anterior, barri]
                if pd.notna(ma3_act) and pd.notna(ma3_ant) and ma3_ant > 0:
                    aceleracion = float((ma3_act - ma3_ant) / ma3_ant * 100.0)
                else:
                    flux_yoy_diari = float(pivot_flux_diari.at[mes_anterior, barri])
                    aceleracion = ((flux_diari - flux_yoy_diari) / flux_yoy_diari * 100.0) if flux_yoy_diari > 0 else 0.0
            else:
                aceleracion = 0.0

            # --- PAS 3: Z-Score Robust Desestacionalitzat (Mediana + MAD sobre quota causal) ---
            quota_act = float(pivot_quota.at[mes, barri])
            if len(mesos_hist) >= MIN_HIST_Z:
                hist_vals = pivot_quota.loc[mesos_hist, barri]
                med = float(hist_vals.median())
                mad = float((hist_vals - med).abs().median())
                escala = 1.4826 * mad
                if escala < 1e-9:
                    escala = float(hist_vals.std())
                if pd.notna(escala) and escala > 1e-9:
                    z_score = float(np.clip((quota_act - med) / escala, -5.0, 5.0))
                else:
                    z_score = 0.0
            else:
                z_score = 0.0

            # --- PAS 4: Senyals de Cap de Setmana (is_weekend) i HUT ---
            flux_d_finde = float(pivot_finde.at[mes, barri]) / dies_finde if dies_finde > 0 else 0.0
            flux_d_lab = float(pivot_lab.at[mes, barri]) / dies_lab if dies_lab > 0 else 0.0
            ratio_finde = (flux_d_finde / flux_d_lab) if flux_d_lab > 0 else 1.0

            hut_per_1k = (hut / pob * 1000.0) if pob > 0 else 0.0
            hut_2023 = float(pivot_hut.at[mes_2023, barri]) if mes_2023 in pivot_hut.index else hut
            crec_hut = ((hut - hut_2023) / max(hut_2023, 5.0)) * 100.0

            # --- PAS 5: Índex Compost (0-100) i Classificació amb comportes ---
            s_crec_base = float(np.clip(crec_base / 60.0, 0.0, 1.0))
            s_acel = float(np.clip(aceleracion / 40.0, 0.0, 1.0))
            s_crec = 0.5 * s_crec_base + 0.5 * s_acel

            s_pres = float(np.clip(presion / 0.0050, 0.0, 1.0))
            s_z = float(np.clip(z_score / 2.5, 0.0, 1.0))
            s_finde = float(np.clip((ratio_finde - 0.85) / 0.65, 0.0, 1.0))
            s_hut = 0.6 * float(np.clip(hut_per_1k / 15.0, 0.0, 1.0)) + 0.4 * float(np.clip(crec_hut / 25.0, 0.0, 1.0))

            score_compost = 100.0 * (
                0.30 * s_crec +
                0.25 * s_pres +
                0.20 * s_z +
                0.15 * s_hut +
                0.10 * s_finde
            )

            if flux < MIN_FLUX:
                codi = "nr"
            elif score_compost >= LLINDAR_RISC and presion >= 0.0015 and (any_int == 2023 or aceleracion > -10.0):
                codi = "risc"
            elif (score_compost >= LLINDAR_VIG and presion >= 0.0008) or score_compost >= LLINDAR_RISC:
                codi = "vig"
            else:
                codi = "estable"

            metrics.append({
                "year_month": mes,
                "barrio_destino_name": barri,
                "flux": flux,
                "base_2023": base_2023,
                "poblacion": pob,
                "presion": presion,
                "crec_base": crec_base,
                "aceleracion": aceleracion,
                "z_score": z_score,
                "codi": codi,
                "flux_diari": flux_diari,
                "quota_diaria": quota_act,
                "ratio_finde": ratio_finde,
                "hut": hut,
                "hut_per_1k": hut_per_1k,
                "crec_hut": crec_hut,
                "score_compost": score_compost,
            })

    df_metrics = pd.DataFrame(metrics).set_index(["year_month", "barrio_destino_name"])
    return df_m1, mesos, df_metrics

df_m1, mesos, df_metrics = carregar_i_processar_dades()

def calcular_taula(mes):
    """Retorna les dades formatades d'un mes concret per pintar la UI."""
    if mes not in df_metrics.index.get_level_values("year_month"):
        return pd.DataFrame()
    mes_data = df_metrics.xs(mes, level="year_month").copy()
    mes_data["Pct"] = mes_data["crec_base"]
    mes_data["Base"] = mes_data["base_2023"]
    mes_data["Flux"] = mes_data["flux"]
    mes_data["Codi"] = mes_data["codi"]
    mes_data["Score"] = mes_data["score_compost"]
    mes_data["Presio1k"] = mes_data["presion"] * 1000.0
    return mes_data


# -------------------------------------------------------------------------
# PREDICCIÓ XGBOOST: CÀRREGA (amb memòria cau) I MAPES PLOTLY
# -------------------------------------------------------------------------
try:
    from prediccio_xgb import (
        carregar_model, carregar_dataset_ml, carregar_dataset_futur,
        predir_files, predir_estat_barri, metriques, ORDRE_ESTATS
    )
    _ERR_MODUL_PRED = None
except Exception as _e:
    _ERR_MODUL_PRED = _e
    ORDRE_ESTATS = ["nr", "estable", "vig", "risc"]

DIR_APP = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Carregant el model XGBoost...")
def carregar_model_cache():
    if _ERR_MODUL_PRED is not None:
        raise _ERR_MODUL_PRED
    return carregar_model(base=DIR_APP)

@st.cache_data(show_spinner="Carregant movilidad_ml_ultimo_mes.csv...")
def carregar_futur_cache():
    if _ERR_MODUL_PRED is not None:
        raise _ERR_MODUL_PRED
    return carregar_dataset_futur(normalitzar=lambda x: canon.get(normalitzar_nom(x), x), base=DIR_APP)


@st.cache_data(show_spinner="Calculant la previsió futura...")
def prediccions_futur():
    """Prediu el mes futur (sense dades reals) a partir de l'últim mes disponible."""
    model, meta = carregar_model_cache()
    return predir_files(carregar_futur_cache(), model, meta)


@st.cache_data(show_spinner="Carregant movilidad_ml_mensual.csv...")
def carregar_ml_cache():
    if _ERR_MODUL_PRED is not None:
        raise _ERR_MODUL_PRED
    return carregar_dataset_ml(normalitzar=lambda x: canon.get(normalitzar_nom(x), x), base=DIR_APP)


@st.cache_data(show_spinner="Calculant les prediccions...")
def prediccions_totes():
    """Prediu totes les files del dataset ML d'un cop i les guarda en memòria."""
    model, meta = carregar_model_cache()
    return predir_files(carregar_ml_cache(), model, meta)


@st.cache_data(show_spinner=False)
def geometria_plotly(_geojson, tol=0.00012, pas=0.0016):
    """Polígons simplificats i graella de punts clicables per als mapes Plotly."""
    feats = _geojson.get("features", [])

    def poligons(geom):
        if geom.get("type") == "Polygon":
            return [geom["coordinates"]]
        if geom.get("type") == "MultiPolygon":
            return geom["coordinates"]
        return []

    lats = [p[1] for f in feats for pol in poligons(f.get("geometry", {})) for p in pol[0]]
    K = math.cos(math.radians((min(lats) + max(lats)) / 2))

    def dins(px, py, anell):
        r = np.asarray(anell, dtype=float)
        x1, y1 = r[:, 0], r[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        res = np.zeros(px.shape, dtype=bool)
        for a, b, c, d in zip(x1, y1, x2, y2):
            if b == d:
                continue
            res ^= ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b) + a)
        return res

    ordre, polis, anells_xy = [], {}, {}
    for f in feats:
        nom = f["properties"].get("NOM", "").strip()
        xs, ys = [], []
        anells_xy[nom] = []
        for pol in poligons(f.get("geometry", {})):
            for k, anell in enumerate(pol):
                pts = [(p[0] * K, p[1]) for p in anell]
                net = [pts[0]]
                for x, y in pts[1:]:
                    if abs(x - net[-1][0]) + abs(y - net[-1][1]) >= tol:
                        net.append((x, y))
                net.append(pts[0])
                xs += [round(x, 6) for x, _ in net] + [None]
                ys += [round(y, 6) for _, y in net] + [None]
                if k == 0:
                    anells_xy[nom].append(net)
        if xs:
            ordre.append(nom)
            polis[nom] = (xs, ys)

    tots = [pt for ll in anells_xy.values() for an in ll for pt in an]
    xmin, xmax = min(p[0] for p in tots), max(p[0] for p in tots)
    ymin, ymax = min(p[1] for p in tots), max(p[1] for p in tots)
    gx, gy = np.meshgrid(np.arange(xmin, xmax, pas), np.arange(ymin, ymax, pas))
    gx, gy = gx.ravel(), gy.ravel()
    etiqueta = np.full(gx.shape, -1)
    for i, nom in enumerate(ordre):
        for an in anells_xy[nom]:
            r = np.asarray(an)
            dins_caixa = (gx >= r[:, 0].min()) & (gx <= r[:, 0].max()) & (gy >= r[:, 1].min()) & (gy <= r[:, 1].max())
            if not dins_caixa.any():
                continue
            sub = np.where(dins_caixa)[0]
            lliures = sub[dins(gx[sub], gy[sub], an) & (etiqueta[sub] < 0)]
            etiqueta[lliures] = i
    ok = etiqueta >= 0
    px, py = gx[ok].round(6).tolist(), gy[ok].round(6).tolist()
    noms = [ordre[j] for j in etiqueta[ok]]
    for nom in ordre:
        if nom not in noms and anells_xy[nom]:
            r = np.asarray(anells_xy[nom][0])
            px.append(round(float(r[:, 0].mean()), 6))
            py.append(round(float(r[:, 1].mean()), 6))
            noms.append(nom)
    rang = ([xmin - 0.002, xmax + 0.002], [ymin - 0.002, ymax + 0.002])
    return {"ordre": ordre, "poligons": polis, "graella": (px, py, noms), "rang": rang}


GEO_PL = geometria_plotly(geojson_barris)
EMISSOR_PL = barreja_color("#FFFFFF", ACCENT, .45)


def mapa_estats(fills, info, hover, contorns, destacat, alcada=520):
    """Mapa de barris en Plotly (sense dependència de tiles externs)."""
    fig = go.Figure()
    for nom in GEO_PL["ordre"]:
        xs, ys = GEO_PL["poligons"][nom]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", fill="toself", fillcolor=fills.get(nom, "#E9ECEF"),
            line=dict(color="#FFFFFF", width=1.1), hoverinfo="skip", showlegend=False
        ))
    for nom, (color, gruix, guio) in contorns.items():
        if nom in GEO_PL["poligons"]:
            xs, ys = GEO_PL["poligons"][nom]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", line=dict(color=color, width=gruix, dash=guio),
                hoverinfo="skip", showlegend=False
            ))
    if destacat in GEO_PL["poligons"]:
        xs, ys = GEO_PL["poligons"][destacat]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color=TINTA, width=3.2),
            hoverinfo="skip", showlegend=False
        ))
    gx, gy, gnom = GEO_PL["graella"]
    amplada = max(len(v) for v in info.values()) if info else 1
    fig.add_trace(go.Scatter(
        x=gx, y=gy, mode="markers", marker=dict(size=12, opacity=0),
        customdata=[info.get(n, [n] + ["—"] * (amplada - 1)) for n in gnom], hovertemplate=hover,
        selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)), showlegend=False
    ))
    rx, ry = GEO_PL["rang"]
    fig.update_xaxes(visible=False, fixedrange=True, range=rx, constrain="domain")
    fig.update_yaxes(visible=False, fixedrange=True, range=ry, scaleanchor="x", scaleratio=1, constrain="domain")
    fig.update_layout(
        height=alcada, margin=dict(l=4, r=4, t=4, b=4), dragmode=False, hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINIA,
                        font=dict(family="Montserrat, sans-serif", size=12, color=TINTA))
    )
    return fig


def mostrar_mapa(fig, clau):
    """Mostra el mapa Plotly i retorna l'esdeveniment de clic (Streamlit >= 1.35)."""
    cfg = {"displayModeBar": False, "scrollZoom": False}
    try:
        return st.plotly_chart(fig, use_container_width=True, config=cfg, key=clau,
                               on_select="rerun", selection_mode="points")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)
        return None


# -------------------------------------------------------------------------
# DADES PER A LA PORTADA I "COM FUNCIONA"
# -------------------------------------------------------------------------
mes_ult = mesos[-1]
tbl_ult = calcular_taula(mes_ult)
df_ult = df_m1[(df_m1["year_month"] == mes_ult) & (df_m1["barrio_destino_name"].isin(receptors))]
flux_od_ult = df_ult.groupby(["barrio_destino_name", "barrio_origen_name"])["viajes"].sum()

paths_svg, centres_svg, W_SVG, H_SVG, proj_svg = geometria_svg(geojson_barris)
VB = f"-20 -20 {W_SVG + 40:.0f} {H_SVG + 40:.0f}"

def svg_portada():
    top = tbl_ult[tbl_ult["Codi"] != "nr"].sort_values(["Score", "Pct"], ascending=[False, False]).head(8)
    capes = []
    for nom, d in paths_svg.items():
        if nom in emissors_geo:
            continue
        if nom in top.index:
            color = ESTATS[top.loc[nom, "Codi"]]["color"]
            capes.append(f'<path d="{d}" class="b" style="fill:{barreja_color("#FFFFFF", color, .38)}"/>')
        else:
            capes.append(f'<path d="{d}" class="b"/>')
    for nom in emissors_geo:
        if nom in paths_svg:
            capes.append(f'<path d="{paths_svg[nom]}" class="e"/>')

    arcs, punts, etiquetes_svg = [], [], []
    max_f = 1.0
    origens = {}
    for nom in top.index:
        if nom in flux_od_ult.index.get_level_values(0):
            s = flux_od_ult.loc[nom]
            origens[nom] = (s.idxmax(), float(s.max()))
            max_f = max(max_f, float(s.max()))
    for k, nom in enumerate(top.index):
        if nom not in origens or nom not in centres_svg:
            continue
        emi, v = origens[nom]
        if emi not in centres_svg:
            continue
        retard = 0.35 + k * 0.16
        gruix = 2.2 + 5.0 * v / max_f
        arcs.append(
            f'<path d="{arc_svg(centres_svg[emi], centres_svg[nom])}" pathLength="1" class="arc" '
            f'style="stroke-width:{gruix:.1f};animation-delay:{retard:.2f}s"/>'
        )
        x, y = centres_svg[nom]
        punts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" class="dest" style="animation-delay:{retard + 1.2:.2f}s"/>')
        if k < 3:
            etiquetes_svg.append(
                f'<text x="{x + 12:.1f}" y="{y - 10:.1f}" class="lbl" style="animation-delay:{retard + 1.4:.2f}s">'
                f'{nom} <tspan class="p" fill="{ESTATS[top.loc[nom, "Codi"]]["color"]}">{top.loc[nom, "Score"]:.0f}/100</tspan></text>'
            )

    mx, my = projectar(proj_svg, 2.214, 41.368)
    mar = f'<text x="{mx:.0f}" y="{my:.0f}" class="mar" transform="rotate(-50 {mx:.0f} {my:.0f})">Mar Mediterrània</text>'
    return (
        f'<svg class="svg-map" viewBox="{VB}" preserveAspectRatio="xMidYMid meet" role="img">'
        f'{"".join(capes)}{mar}{"".join(arcs)}{"".join(punts)}{"".join(etiquetes_svg)}</svg>'
    )

def svg_intensitat():
    vals_r = tbl_ult["Flux"]
    vmax = max(1.0, float(np.sqrt(vals_r.max())))
    capes = []
    for nom, d in paths_svg.items():
        if nom in emissors_geo:
            capes.append(f'<path d="{d}" class="e"/>')
        else:
            t = float(np.sqrt(vals_r.get(nom, 0.0))) / vmax
            capes.append(f'<path d="{d}" class="b" style="fill:{barreja_color("#F1F3F5", "#4F5864", t)}"/>')
    return f'<svg class="svg-map" viewBox="{VB}" role="img">{"".join(capes)}</svg>'


# -------------------------------------------------------------------------
# PORTADA
# -------------------------------------------------------------------------
html(f"""
<div class="hero">
<div class="hero-map">{svg_portada()}</div>
<div class="hero-text">
<div class="pill"><i></i>UPF Mobile Data Challenge, repte 1</div>
<h1 class="hero-title">Tourist Leakage<br>Tracker</h1>
<p class="lead">Detectem i anticipem cap a quins barris s'escampa el turisme que desborda el centre de Barcelona, traduint mobilitat diària, pressió veïnal, HUT i estacionalitat en un Índex de Fuita transparent de 0 a 100.</p>
<div class="hero-stats">
<div><b>{len(receptors)}</b><span>barris receptors vigilats</span></div>
<div><b>{len(emissors_geo)}</b><span>nodes emissors saturats</span></div>
<div><b>{len(mesos)}</b><span>mesos de mobilitat</span></div>
</div>
<div class="cta-row">
<a class="cta" href="#producte" target="_self">Explora el mapa</a>
<a class="cta ghost" href="#com-funciona" target="_self">Com funciona</a>
</div>
</div>
<div class="hero-legend">
<span><i style="background:{ACCENT}"></i>Nodes emissors</span>
<span><i class="ln"></i>Fluxos cap als 8 barris amb més Índex de Fuita, {fmt_mes(mes_ult).lower()}</span>
</div>
</div>
""")


# -------------------------------------------------------------------------
# COM FUNCIONA
# -------------------------------------------------------------------------
sortides = df_ult.groupby("barrio_origen_name")["viajes"].sum().reindex(emissors_geo).fillna(0.0)
tot_sortides = max(1.0, float(sortides.sum()))
sortides = sortides.sort_values(ascending=False)
max_quota = max(1e-9, float(sortides.max()) / tot_sortides)
barres = "".join(
    f'<div class="bar"><span title="{nom}">{nom}</span>'
    f'<em style="--w:{v / tot_sortides / max_quota * 100:.0f}%"></em>'
    f'<strong>{v / tot_sortides * 100:.0f}%</strong></div>'
    for nom, v in sortides.items()
)
recompte = tbl_ult["Codi"].value_counts()
n_est_u, n_vig_u, n_risc_u = (int(recompte.get(c, 0)) for c in ("estable", "vig", "risc"))
mes_ult_txt = fmt_mes(mes_ult).lower()

html(f"""
<div id="com-funciona" class="anchor"></div>
<h2 class="sec-title">Del centre saturat al barri veí</h2>
<p class="sec-sub">El PEUAT regula l'oferta estàtica d'allotjaments; nosaltres monitorem la demanda dinàmica mes a mes. Cada barri rep una puntuació explicable de 0 a 100 lliure de biaixos d'estacionalitat.</p>
<div class="panel nodes">
<div class="nodes-map">
{svg_intensitat()}
<div class="scale"><span>Menys viatges</span><b></b><span>Més viatges</span><i class="sq"></i><span>Emissor</span></div>
</div>
<div class="nodes-txt">
<div>
<div class="tag"><i style="width:8px;height:8px;border-radius:2px;background:{ACCENT}"></i>D'on surten</div>
<h3>{len(emissors_geo)} nodes emissors</h3>
<p>Els barris on el turisme ja està saturat. Hi comença cada viatge que analitzem per mesurar el desbordament real cap a la resta de la ciutat.</p>
<div class="bars"><div class="cap">Part del flux de sortida, {mes_ult_txt}</div>{barres}</div>
</div>
<div>
<div class="tag gris"><i style="width:8px;height:8px;border-radius:2px;background:#8A939E"></i>On arriben</div>
<h3>{len(receptors)} barris receptors</h3>
<p>Totes les mètriques es normalitzen en <b>viatges/dia</b> i en <b>quota de ciutat</b> per no confondre un agost habitual amb una fuga anòmala.</p>
</div>
</div>
</div>
<div class="duo">
<div class="panel">
<h3>Índex de Fuita Turística (0–100)</h3>
<p>Combina 5 senyals complementaris en un model "caixa de vidre". Cap mètrica aïllada pot disparar una falsa alarma sense pressió real sobre els residents.</p>
<div class="gauge">
<div class="g-zones">
<div class="g-zone" style="--c:{ESTATS['estable']['color']}">
<div class="nm"><i></i>Estable</div>
<div class="ct"><b>{n_est_u}</b>barris</div>
<div class="bk"></div>
</div>
<div class="g-zone" style="--c:{ESTATS['vig']['color']}">
<div class="nm"><i></i>Vigilància</div>
<div class="ct"><b>{n_vig_u}</b>barris</div>
<div class="bk"></div>
</div>
<div class="g-zone" style="--c:{ESTATS['risc']['color']}">
<div class="nm"><i></i>Risc imminent</div>
<div class="ct"><b>{n_risc_u}</b>barris</div>
<div class="bk"></div>
</div>
</div>
<div class="g-ticks">
<span style="left:0%">0</span>
<span style="left:38%">38</span>
<span style="left:60%">60</span>
<span style="left:100%">100</span>
</div>
</div>
<div class="pillars">
<div class="pillar"><b>30%</b><strong>Tendència</strong><span>Creixement vs 2023 + acceleració YoY (3m)</span></div>
<div class="pillar"><b>25%</b><strong>Pressió local</strong><span>Viatges/dia per cada 1.000 habitants</span></div>
<div class="pillar"><b>20%</b><strong>Anomalia (Z)</strong><span>Mediana + MAD causal sobre quota diària</span></div>
<div class="pillar"><b>15%</b><strong>Exposició HUT</strong><span>Densitat i expansió de pisos turístics</span></div>
<div class="pillar"><b>10%</b><strong>Cap de setmana</strong><span>Ràtio oci (finde) vs mobilitat laboral</span></div>
</div>
<div class="nr-note"><i></i><span><b>Filtres i comportes de seguretat:</b> menys de {MIN_FLUX} viatges/mes es marca com a <b>No representatiu</b>. Per activar <b>Risc imminent</b> (≥60 pts) cal superar una pressió mínima (≥1,5 viatges/dia per 1.000 veïns) i no estar en contracció (&gt;−10% YoY). Recompte de {mes_ult_txt}.</span></div>
</div>
<div class="panel">
<h3>Com fer servir la plataforma</h3>
<ol class="steps">
<li><h4>Tria el mes</h4><p>Mou el selector entre {fmt_mes(mesos[0]).lower()} i {mes_ult_txt} per observar com es desplaça la pressió.</p></li>
<li><h4>Inspecciona un barri</h4><p>Clica al mapa o al desplegable. Les línies animades revelen quin node saturat alimenta el barri.</p></li>
<li><h4>Llegeix el diagnòstic i l'acció</h4><p>La fitxa desglossa els 5 pilars de l'índex i suggereix resposta municipal. A la pestanya 2 pots anticipar l'estat de t+1 amb XGBoost.</p></li>
</ol>
<div class="peuat-box">
<div class="pt">Del diagnòstic a la decisió municipal</div>
<b>Excursionisme d'oci</b> (ràtio finde alt, pocs HUT) → reforç operatiu de bus, metro i neteja.<br>
<b>Pressió estructural</b> (alta exposició HUT) → inspecció d'allotjaments i revisió preventiva del <b>PEUAT</b>.
</div>
</div>
</div>
""")


# -------------------------------------------------------------------------
# PESTANYES: ANÀLISI ANALÍTICA | PREDICCIÓ t+1
# -------------------------------------------------------------------------
mes_fut_titol = fmt_mes((pd.Period(mesos[-1], "M") + 1).strftime("%Y-%m"))
tab_an, tab_pred, tab_fut = st.tabs([
    "Anàlisi analítica",
    "Predicció t+1 (XGBoost)",
    f"Previsió futura · {mes_fut_titol}",
])

with tab_an:
    # -------------------------------------------------------------------------
    # PRODUCTE
    # -------------------------------------------------------------------------
    html("""
    <div id="producte" class="anchor"></div>
    <h2 class="sec-title">Mapa de fuites turístiques</h2>
    <p class="sec-sub">Clica qualsevol barri del mapa per obrir el desglossament 0–100, el perfil de fuita detectat i l'evolució històrica completa.</p>
    """)

    if "barri_focus" not in st.session_state or st.session_state["barri_focus"] not in receptors:
            st.session_state["barri_focus"] = "Sant Antoni" if "Sant Antoni" in receptors else receptors[0]
    if "barri_focus_pendent" in st.session_state:
        p = st.session_state.pop("barri_focus_pendent")
        if p in receptors:
            st.session_state["barri_focus"] = p

    with caixa("caixa_ctrl"):
        cc1, cc2, cc3, cc4 = st.columns([2.2, 1.6, 1.1, 1.1])
        with cc1:
            mes = st.select_slider(
                "Mes d'anàlisi",
                options=mesos,
                value="2025-08" if "2025-08" in mesos else mesos[-1],
                format_func=fmt_mes,
            )
        with cc2:
            barri_focus = st.selectbox(
                "Barri receptor",
                receptors,
                key="barri_focus",
            )
        with cc3:
            mostrar_fluxos = st.toggle("Fluxos cap al barri", value=True)
        with cc4:
            estil_mapa = st.radio("Mapa", ["Clar", "Fosc"], horizontal=True)

    tbl = calcular_taula(mes)

    # --- KPIs globals del mes ---
    total_flux = tbl["Flux"].sum() if not tbl.empty else 0
    total_base = tbl["Base"].sum() if not tbl.empty else 0
    var_global = (total_flux - total_base) / total_base * 100.0 if total_base > 0 else 0.0
    n_risc = int((tbl["Codi"] == "risc").sum()) if not tbl.empty else 0
    n_vig = int((tbl["Codi"] == "vig").sum()) if not tbl.empty else 0
    n_nr = int((tbl["Codi"] == "nr").sum()) if not tbl.empty else 0

    def kpi(label, valor, sub="", color=None):
        punt = f'<i style="background:{color}"></i>' if color else ""
        return (
            f'<div class="kpi"><div class="kpi-l">{punt}{label}</div>'
            f'<div class="kpi-v">{valor}</div><div class="kpi-s">{sub}</div></div>'
        )

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Flux de fuita total", f"{fmt_int(total_flux)}", f"viatges, {fmt_pct(var_global)} vs mateix mes 2023", ACCENT), unsafe_allow_html=True)
    k2.markdown(kpi("Risc imminent", f"{n_risc}", "barris (≥60 pts confirmats)", ESTATS["risc"]["color"]), unsafe_allow_html=True)
    k3.markdown(kpi("Vigilància", f"{n_vig}", "barris (38–59 pts o comporta)", ESTATS["vig"]["color"]), unsafe_allow_html=True)
    k4.markdown(kpi("No representatius", f"{n_nr}", f"menys de {MIN_FLUX} viatges/mes", ESTATS["nr"]["color"]), unsafe_allow_html=True)
    st.write("")

    if barri_focus in df_m1["barrio_destino_name"].values:
        dfo = (
            df_m1[df_m1["barrio_destino_name"] == barri_focus]
            .groupby(["year_month", "barrio_origen_name"])["viajes"].sum()
            .unstack(fill_value=0.0).reindex(mesos).fillna(0.0)
        )
    else:
        dfo = pd.DataFrame(0.0, index=mesos, columns=emissors_geo)

    col_mapa, col_fitxa = st.columns([1.22, 1], gap="medium")

    # === MAPA ===
    with col_mapa:
        tiles_url = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
            if estil_mapa == "Fosc"
            else "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        )

        m = folium.Map(location=[41.4000, 2.1650], zoom_start=12, tiles=None, scrollWheelZoom=False)
        folium.TileLayer(tiles=tiles_url, attr="Esri", name="Base", control=False).add_to(m)

        features = []
        for feat in geojson_barris.get("features", []):
            nom = feat["properties"].get("NOM", "").strip()
            props = {"NOM": nom}
            if nom in emissors_geo:
                props.update({
                    "Estat": "Node emissor (saturat)",
                    "Index_txt": "—",
                    "Flux_txt": "—",
                    "Fill": COLOR_EMISSOR,
                })
            elif not tbl.empty and nom in tbl.index:
                r = tbl.loc[nom]
                e = ESTATS.get(r["Codi"], ESTATS["nr"])
                props.update({
                    "Estat": e["nom"],
                    "Index_txt": f"{r['Score']:.0f}/100" if r["Codi"] != "nr" else "n/d",
                    "Flux_txt": f"{fmt_int(r['Flux'])} viatges",
                    "Fill": e["color"],
                })
            else:
                props.update({
                    "Estat": "Sense dades",
                    "Index_txt": "—",
                    "Flux_txt": "—",
                    "Fill": ESTATS["nr"]["color"],
                })
            features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

        geo_estats = {"type": "FeatureCollection", "features": features}

        folium.GeoJson(
            geo_estats,
            name="Barris",
            style_function=lambda f: {
                "fillColor": f["properties"]["Fill"],
                "color": "#FFFFFF",
                "weight": 1.0,
                "fillOpacity": 0.55 if f["properties"]["Estat"].startswith("Node") else 0.62,
            },
            highlight_function=lambda f: {"weight": 2.6, "color": TINTA, "fillOpacity": 0.85},
            tooltip=folium.GeoJsonTooltip(
                fields=["NOM", "Estat", "Index_txt", "Flux_txt"],
                aliases=["Barri:", "Estat:", "Índex:", "Rebuts:"],
                sticky=True,
                style="font-family:Montserrat,sans-serif;font-size:12px;border:1px solid #E3E6EA;border-radius:10px;padding:8px;",
            ),
        ).add_to(m)

        feat_focus = [f for f in features if f["properties"]["NOM"] == barri_focus]
        if feat_focus:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": feat_focus},
                name="Barri seleccionat",
                style_function=lambda f: {
                    "fillColor": f["properties"]["Fill"],
                    "color": TINTA,
                    "weight": 3.4,
                    "fillOpacity": 0.0,
                },
            ).add_to(m)

        if mostrar_fluxos and barri_focus in centroides and mes in dfo.index:
            fluxos_mes = dfo.loc[mes]
            max_v = max(1.0, float(fluxos_mes.max()))
            for emi, viatges in fluxos_mes.items():
                if viatges > 0 and emi in centroides:
                    plugins.AntPath(
                        locations=[centroides[emi], centroides[barri_focus]],
                        weight=2.0 + 7.0 * float(viatges) / max_v,
                        color=ACCENT,
                        pulse_color="#FFFFFF",
                        delay=900,
                        opacity=0.9,
                    ).add_to(m)

        sortida = st_folium(
            m,
            use_container_width=True,
            height=640,
            returned_objects=["last_active_drawing", "last_object_clicked"],
            key="mapa_tlt",
        )

        html(f"""
        <div class="legend">
        <span><i style="background:{ESTATS['risc']['color']}"></i>Risc imminent</span>
        <span><i style="background:{ESTATS['vig']['color']}"></i>Vigilància</span>
        <span><i style="background:{ESTATS['estable']['color']}"></i>Estable</span>
        <span><i style="background:{ESTATS['nr']['color']}"></i>No representatiu</span>
        <span><i style="background:{COLOR_EMISSOR}"></i>Node emissor</span>
        </div>
        """)

        nom_clic = (sortida.get("last_active_drawing") or {}).get("properties", {}).get("NOM") if sortida else None
        coord_clic = sortida.get("last_object_clicked") if sortida else None
        clic_id = (
            nom_clic,
            round(coord_clic["lat"], 6) if isinstance(coord_clic, dict) and "lat" in coord_clic else None,
            round(coord_clic["lng"], 6) if isinstance(coord_clic, dict) and "lng" in coord_clic else None,
        )
        if nom_clic and clic_id != st.session_state.get("ultim_clic"):
            st.session_state["ultim_clic"] = clic_id
            if nom_clic in receptors:
                if nom_clic != barri_focus:
                    st.session_state["barri_focus_pendent"] = nom_clic
                    st.rerun()
            else:
                st.toast(f"{nom_clic} és un node emissor.", icon="🔵")

    # === FITXA DEL BARRI ===
    metrics_barri = (
        df_metrics.xs(barri_focus, level="barrio_destino_name").reindex(mesos)
        if barri_focus in df_metrics.index.get_level_values("barrio_destino_name")
        else pd.DataFrame()
    )

    if not metrics_barri.empty and mes in metrics_barri.index:
        m_act = metrics_barri.loc[mes]
        flux_b = float(m_act["flux"])
        flux_diari_b = float(m_act["flux_diari"])
        base_b = float(m_act["base_2023"])
        pct_b = float(m_act["crec_base"])
        acel_b = float(m_act["aceleracion"])
        z_score_b = float(m_act["z_score"])
        presion_b = float(m_act["presion"])
        ratio_finde_b = float(m_act["ratio_finde"])
        hut_b = float(m_act["hut"])
        hut_1k_b = float(m_act["hut_per_1k"])
        crec_hut_b = float(m_act["crec_hut"])
        score_b = float(m_act["score_compost"])
        codi_b = str(m_act["codi"])
    else:
        flux_b = flux_diari_b = base_b = pct_b = acel_b = z_score_b = presion_b = 0.0
        ratio_finde_b = 1.0
        hut_b = hut_1k_b = crec_hut_b = score_b = 0.0
        codi_b = "nr"

    color_b = ESTATS[codi_b]["color"]
    presion_1k = presion_b * 1000.0  # Viatges/dia per cada 1.000 habitants

    # Desglossament exacte dels 5 components de l'índex (suma = score_compost, 0-100)
    pts_crec = 30.0 * (0.5 * float(np.clip(pct_b / 60.0, 0.0, 1.0)) + 0.5 * float(np.clip(acel_b / 40.0, 0.0, 1.0)))
    pts_pres = 25.0 * float(np.clip(presion_b / 0.0050, 0.0, 1.0))
    pts_z = 20.0 * float(np.clip(z_score_b / 2.5, 0.0, 1.0))
    pts_hut = 15.0 * (0.6 * float(np.clip(hut_1k_b / 15.0, 0.0, 1.0)) + 0.4 * float(np.clip(crec_hut_b / 25.0, 0.0, 1.0)))
    pts_finde = 10.0 * float(np.clip((ratio_finde_b - 0.85) / 0.65, 0.0, 1.0))

    components = [
        ("Tendència temporal", f"{fmt_pct(pct_b)} vs 2023 · {fmt_pct(acel_b)} YoY 3m", pts_crec, 30.0),
        ("Pressió poblacional", f"{fmt_dec(presion_1k, 1)} viatges/dia per 1.000 veïns", pts_pres, 25.0),
        ("Anomalia de quota (Z)", f"Z = {fmt_dec(z_score_b, 2)} (desestacionalitzat)", pts_z, 20.0),
        ("Exposició HUT", f"{fmt_int(hut_b)} HUT ({fmt_dec(hut_1k_b, 1)}/1k · {fmt_pct(crec_hut_b)})", pts_hut, 15.0),
        ("Perfil cap de setmana", f"ràtio finde/lab: {fmt_dec(ratio_finde_b, 2)}×", pts_finde, 10.0),
    ]

    # Perfil qualitatiu de fuita i acció municipal recomanada
    alt_hut = (hut_1k_b >= 6.0) or (crec_hut_b >= 10.0)
    alt_finde = ratio_finde_b >= 1.15

    if codi_b == "nr":
        perfil_nom = "Volum insuficient"
        accio_txt = (
            f"Menys de {MIN_FLUX} viatges/mes des del centre saturat. No requereix intervenció; "
            "mantenir el seguiment passiu per detectar una possible entrada futura en vigilància."
        )
    elif codi_b in ("risc", "vig"):
        if alt_hut and alt_finde:
            perfil_nom = "Fuita mixta · Oci + Pressió HUT"
            accio_txt = (
                "Doble pressió d'excursionisme i allotjament turístic. Prioritzar inspeccions de pisos turístics "
                "(PEUAT) i reforçar transport públic i gestió de l'espai públic en cap de setmana."
            )
        elif alt_hut:
            perfil_nom = "Pressió estructural · Allotjament HUT"
            accio_txt = (
                "L'augment de mobilitat coincideix amb una forta presència o expansió d'HUT. Recomanable revisar "
                "la vigència de la zonificació PEUAT i reforçar la inspecció d'allotjaments."
            )
        elif alt_finde:
            perfil_nom = "Excursionisme d'oci · Cap de setmana"
            accio_txt = (
                "Els visitants dormen al centre i es desplacen aquí per passar el dia. La resposta prioritària és "
                "operativa: freqüència de bus/metro, neteja i regulació d'horaris en caps de setmana."
            )
        else:
            perfil_nom = "Desbordament quotidià sostingut"
            accio_txt = (
                "Creixement repartit al llarg de tota la setmana sense biaix exclusiu d'oci. Monitorar si el flux "
                "acaba traslladant-se a preus de lloguer o a noves peticions d'allotjament."
            )
    else:
        if ratio_finde_b < 0.90:
            perfil_nom = "Estable · Predomini laboral"
            accio_txt = "Flux dins la normalitat històrica i concentrat en dies feiners. Sense senyals de fuita turística."
        else:
            perfil_nom = "Estable · Demanda equilibrada"
            accio_txt = "El barri absorbeix visitants dins els marges habituals sense estrès sobre la població resident."

    with col_fitxa:
        score_html = f"{score_b:.0f}<small>/100</small>" if codi_b != "nr" else "n/d"
        html(f"""
        <div class="fitxa-head" style="--c:{color_b}">
        <div class="fitxa-top">
        <div>
        <div class="sub">Diagnòstic de {fmt_mes(mes).lower()}</div>
        <div class="nom">{barri_focus}</div>
        {badge(codi_b)}
        </div>
        <div class="fitxa-score">
        <div class="sc-v">{score_html}</div>
        <div class="sc-l">Índex de fuita</div>
        </div>
        </div>
        </div>
        """)

        f1, f2, f3 = st.columns(3)
        sub_viatges = f"{fmt_int(flux_diari_b)}/dia · {fmt_pct(pct_b)} vs 2023" if codi_b != "nr" else f"mínim {MIN_FLUX}/mes"
        f1.markdown(kpi("Viatges", fmt_int(flux_b), sub_viatges, color_b), unsafe_allow_html=True)
        f2.markdown(kpi("Pressió local", fmt_dec(presion_1k, 1), "viatges/dia per 1.000 veïns", GRIS), unsafe_allow_html=True)
        f3.markdown(kpi("Anomalia (Z)", f"{z_score_b:+.2f}".replace(".", ","), "sobre quota històrica", color_b), unsafe_allow_html=True)

        # --- Desglossament visual de l'Índex Compost ---
        if codi_b != "nr":
            barres_comp = "".join(
                f'<div class="sb-row">'
                f'<div class="sb-lbl">{nom_c}<small>{detall_c}</small></div>'
                f'<em><b style="width:{min(100.0, pts_c / max_c * 100.0):.1f}%;--c:{color_b if pts_c / max_c >= 0.6 else ACCENT}"></b></em>'
                f'<strong>{fmt_dec(pts_c, 1)}<small>/{int(max_c)}</small></strong>'
                f'</div>'
                for nom_c, detall_c, pts_c, max_c in components
            )
            html(f"""
            <div class="score-box">
            <h5>Desglossament de l'Índex <span>Llindars: ≥{int(LLINDAR_VIG)} Vig. · ≥{int(LLINDAR_RISC)} Risc</span></h5>
            <div class="sb-list">{barres_comp}</div>
            </div>
            """)

        # --- Justificació coherent amb l'algorisme i les comportes ---
        punts = []
        if codi_b == "nr":
            punts.append(
                f"El mes seleccionat només registra <b>{fmt_int(flux_b)}</b> viatges des del centre (mínim {MIN_FLUX}). "
                "El volum és massa baix per activar el model compost amb fiabilitat."
            )
        else:
            factor_top = max(components, key=lambda c: c[2] / c[3])
            punts.append(
                f"Assoleix <b>{fmt_dec(score_b, 1)}/100 punts</b>. El principal impulsor aquest mes és "
                f"<b>{factor_top[0].lower()}</b> ({fmt_dec(factor_top[2], 1)}/{int(factor_top[3])} pts)."
            )

            if codi_b == "risc":
                punts.append(
                    f"<b>Alerta confirmada:</b> supera el llindar de {int(LLINDAR_RISC)} punts amb pressió real sobre el veïnat "
                    f"(<b>{fmt_dec(presion_1k, 1)}</b> viatges/dia per 1.000 hab.) i sense contracció interanual."
                )
            elif codi_b == "vig":
                if score_b >= LLINDAR_RISC:
                    motiu_porta = (
                        "la pressió local encara és moderada (<1,5/1.000 veïns)"
                        if presion_b < 0.0015
                        else f"el flux s'està frenant respecte a l'any passat ({fmt_pct(acel_b)} YoY 3m)"
                    )
                    punts.append(
                        f"<b>Comporta de seguretat activa:</b> tot i superar {int(LLINDAR_RISC)} punts, l'estat es modera a "
                        f"<i>Vigilància</i> perquè {motiu_porta}."
                    )
                else:
                    punts.append(
                        f"<b>Vigilància activa:</b> entre {int(LLINDAR_VIG)} i {int(LLINDAR_RISC)} punts amb impacte perceptible "
                        f"sobre la població ({fmt_dec(presion_1k, 1)} viatges/dia per 1.000 hab.)."
                    )
            else:
                if score_b >= LLINDAR_VIG and presion_b < 0.0008:
                    punts.append(
                        "<b>Comporta de pressió mínima:</b> tot i un repunt relatiu, la pressió real sobre els "
                        f"residents ({fmt_dec(presion_1k, 2)}/1.000 veïns) és massa baixa per activar una alerta."
                    )
                else:
                    punts.append(
                        f"Es manté per sota del llindar de vigilància ({int(LLINDAR_VIG)} pts) dins el comportament esperable del barri."
                    )

        fila_o = dfo.loc[mes] if mes in dfo.index else None
        if fila_o is not None and fila_o.sum() > 0:
            punts.append(
                f"El <b>{fila_o.max() / fila_o.sum() * 100:.0f}%</b> del flux entra des de <b>{fila_o.idxmax()}</b>."
            )

        html(f"""
        <div class="just">
        <h5>Justificació del diagnòstic</h5>
        <ul>{"".join(f"<li>{p}</li>" for p in punts)}</ul>
        <div class="accio">
        <div class="accio-t">Perfil detectat · {perfil_nom}</div>
        <p class="accio-p">{accio_txt}</p>
        </div>
        </div>
        """)

    # -------------------------------------------------------------------------
    # HISTORIAL MENSUAL
    # -------------------------------------------------------------------------
    html(f"""
    <h2 class="sec-title">Evolució històrica a {barri_focus}</h2>
    <p class="sec-sub">Sèrie temporal completa ({fmt_mes(mesos[0]).lower()} – {mes_ult_txt}).</p>
    """)

    h1, h2 = st.columns([1.5, 1], gap="medium")

    with h1, caixa("caixa_evol"):
        st.markdown('<div class="sub-h">Viatges rebuts vs Referència base (2023)</div>', unsafe_allow_html=True)
        fig_evol = go.Figure()

        if not metrics_barri.empty:
            etiquetes = [fmt_mes_curt(x) for x in metrics_barri.index]
            fluxos = metrics_barri["flux"].values
            bases = metrics_barri["base_2023"].values
            estats = metrics_barri["codi"].values
            scores = metrics_barri["score_compost"].values
            ymax = max(float(np.nanmax(fluxos)) * 1.15, 10.0)

            fig_evol.add_trace(go.Scatter(
                x=etiquetes, y=bases, mode="lines", name="Mateix mes (Ref 2023)",
                line=dict(color="#9AA3AE", width=2, dash="dash"),
                hovertemplate="%{y:,.0f} (ref. 2023)<extra></extra>",
            ))

            colors_punts = [ESTATS[c]["color"] for c in estats]
            cd_evol = [
                [ESTATS[c]["nom"], f"{s:.0f}/100" if c != "nr" else "n/d"]
                for c, s in zip(estats, scores)
            ]

            fig_evol.add_trace(go.Scatter(
                x=etiquetes, y=fluxos, mode="lines", name="Viatges rebuts",
                line=dict(color=GRIS, width=1.5, shape="spline", smoothing=0.5),
                hoverinfo="skip",
            ))

            fig_evol.add_trace(go.Scatter(
                x=etiquetes, y=fluxos, mode="markers", name="Diagnòstic mensual",
                marker=dict(size=8, color=colors_punts, line=dict(width=1, color="white")),
                customdata=cd_evol,
                hovertemplate="%{y:,.0f} viatges · %{customdata[0]} (Índex %{customdata[1]})<extra></extra>",
            ))

            fig_evol.update_yaxes(range=[0, ymax], title="Viatges / mes")
            estil_fig(fig_evol, 400)
            st.plotly_chart(fig_evol, use_container_width=True)
            st.caption("Punts acolorits segons el diagnòstic de l'Índex Compost (Gris clar = No representatiu).")
        else:
            st.info("No hi ha dades disponibles per mostrar l'historial d'aquest barri.")

    with h2, caixa("caixa_origen"):
        st.markdown('<div class="sub-h">D\'on provenen els visitants</div>', unsafe_allow_html=True)
        fig_stack = go.Figure()
        for i, emi in enumerate(dfo.columns):
            fig_stack.add_trace(go.Bar(
                x=[fmt_mes_curt(x) for x in mesos], y=dfo[emi].values, name=emi,
                marker_color=PAL_EMISSORS[i % len(PAL_EMISSORS)], marker_line_width=0,
                hovertemplate="%{y:,.0f}<extra>" + emi + "</extra>",
            ))
        fig_stack.update_layout(barmode="stack", bargap=0.25)
        fig_stack.update_yaxes(title="Viatges / mes")
        estil_fig(fig_stack, 400)
        st.plotly_chart(fig_stack, use_container_width=True)

    # -------------------------------------------------------------------------
    # RÀNQUING I TAULA MENSUAL
    # -------------------------------------------------------------------------
    st.write("")
    r1, r2 = st.columns([1, 1], gap="medium")

    with r1, caixa("caixa_top"):
        st.markdown(f'<div class="sub-h">Top 10 barris per Índex de Fuita, {fmt_mes(mes).lower()}</div>', unsafe_allow_html=True)
        if not tbl.empty:
            top = tbl[tbl["Codi"] != "nr"].sort_values(["Score", "Presio1k"], ascending=[False, False]).head(10)
            df_top = pd.DataFrame({
                "Barri": top.index,
                "Estat": [ESTATS[c]["nom"] for c in top["Codi"]],
                "Índex": [f"{s:.0f}/100" for s in top["Score"]],
                "Pressió (/1k)": [fmt_dec(p, 1) for p in top["Presio1k"]],
                "Z-Score": [f"{z:+.2f}".replace(".", ",") for z in top["z_score"]],
                "vs 2023": [fmt_pct(x) for x in top["Pct"]],
            })
            st.dataframe(df_top, hide_index=True, use_container_width=True)

    with r2, caixa("caixa_mensual"):
        st.markdown(f'<div class="sub-h">Dades mensuals de {barri_focus}</div>', unsafe_allow_html=True)
        if not metrics_barri.empty:
            df_mensual = pd.DataFrame({
                "Mes": [fmt_mes(x) for x in metrics_barri.index],
                "Índex": [
                    f"{s:.0f}/100" if c != "nr" else "n/d"
                    for s, c in zip(metrics_barri["score_compost"].values, metrics_barri["codi"].values)
                ],
                "Viatges": metrics_barri["flux"].round().astype(int).values,
                "Pressió (/1k)": [fmt_dec(p * 1000.0, 1) for p in metrics_barri["presion"].values],
                "Z-Score": [f"{z:+.2f}".replace(".", ",") for z in metrics_barri["z_score"].values],
                "Estat": [ESTATS[c]["nom"] for c in metrics_barri["codi"].values],
            })
            st.dataframe(df_mensual, hide_index=True, use_container_width=True, height=390)

    html('<div class="foot">Tourist Leakage Tracker · Ghost District Busters · UPF Mobile Data Challenge</div>')


# -------------------------------------------------------------------------
# PESTANYA DE PREDICCIÓ (XGBoost, t+1)
# -------------------------------------------------------------------------
with tab_pred:
    html("""
    <div id="prediccio" class="anchor"></div>
    <h2 class="sec-title">Predicció de l'estat del mes següent</h2>
    <p class="sec-sub">Un model XGBoost llegeix les mètriques de cada barri al mes M−1 (flux, pressió, creixement, z-score,
    tendències i estat recent) i anticipa en quin estat estarà el mes M. Aquí el comparem amb el diagnòstic real i contra la persistència.</p>
    """)

    try:
        model_xgb, meta_xgb = carregar_model_cache()
        df_ml = carregar_ml_cache()
        df_pred_tot = prediccions_totes()
        error_ml = None
    except Exception as e:
        error_ml = e

    if error_ml is not None:
        html(f"""
        <div class="panel ml-falta">
        <h3>Encara no es pot mostrar la predicció</h3>
        <p>L'app necessita aquests fitxers al costat de l'script (o a la carpeta des d'on s'executa):</p>
        <ul>
        <li><code>Models/xgb_tlt.json</code> i <code>Models/xgb_tlt_meta.json</code>: s'exporten amb l'últim pas del notebook (<i>Step #7</i>).</li>
        <li><code>Dataset/movilidad_ml_mensual.csv</code></li>
        <li>El paquet <code>xgboost</code> instal·lat a l'entorn de l'app, i el fitxer <code>prediccio_xgb.py</code>.</li>
        </ul>
        <p class="err">Detall: {type(error_ml).__name__}: {error_ml}</p>
        </div>
        """)
    else:
        noms_cl = meta_xgb["noms_classes"]
        mesos_obj = sorted(df_pred_tot["mes_objetivo"].dropna().unique())
        barris_ml = sorted(set(df_pred_tot["barrio_destino_name"]) & set(receptors)) or sorted(set(df_pred_tot["barrio_destino_name"]))
        entrenat_amb = meta_xgb.get("entrenado_con", ["train", "val"])

        if st.session_state.get("pred_barri") not in barris_ml:
            st.session_state["pred_barri"] = barri_focus if barri_focus in barris_ml else barris_ml[0]
        if "pred_barri_pendent" in st.session_state:
            p = st.session_state.pop("pred_barri_pendent")
            if p in barris_ml:
                st.session_state["pred_barri"] = p

        # --- Controls ---
        with caixa("caixa_ctrl_pred"):
            pc1, pc2, pc3 = st.columns([2.2, 1.6, 1.2])
            with pc1:
                per_defecte = mes if mes in mesos_obj else mesos_obj[-1]
                mes_p = st.select_slider("Mes a predir (M)", options=mesos_obj, value=per_defecte, format_func=fmt_mes)
            with pc2:
                pred_barri = st.selectbox("Barri a examinar", barris_ml, key="pred_barri")
            with pc3:
                marcar_errors = st.toggle("Marcar errors al mapa", value=True)

        pred_m = df_pred_tot[df_pred_tot["mes_objetivo"] == mes_p].set_index("barrio_destino_name")
        amb_real = pred_m[pred_m["real"].notna()]
        splits_mes = pred_m["split"].dropna().unique().tolist()
        split_mes = splits_mes[0] if splits_mes else None
        mes_dades = pred_m["year_month"].iloc[0] if len(pred_m) else None

        if amb_real.empty:
            nota_split = ("Previsió", ACCENT, "Encara no hi ha estat real per comparar: és una previsió pura.")
        elif split_mes in entrenat_amb:
            nota_split = ("Dins de l'entrenament", ESTATS["vig"]["color"],
                          "El model final es va entrenar amb aquest mes: l'encert d'aquí és optimista.")
        elif split_mes == "test":
            nota_split = ("Fora de mostra", ESTATS["estable"]["color"],
                          "El model final no ha vist mai aquest mes: és una avaluació honesta.")
        else:
            nota_split = ("Sense informació de split", GRIS, "")
        html(f"""
        <div class="split-note"><b style="--c:{nota_split[1]}">{nota_split[0]}</b>
        <span>Dades de {fmt_mes(mes_dades).lower() if mes_dades else "—"} per predir {fmt_mes(mes_p).lower()}. {nota_split[2]}</span></div>
        """)

        # --- KPIs del mes ---
        st.write("")
        if not amb_real.empty:
            m_mes = metriques(amb_real["real"], amb_real["pred"])
            encert_txt = f"{m_mes['accuracy'] * 100:.0f}%"
            encert_sub = f"F1 macro {m_mes['f1_macro']:.2f} en {len(amb_real)} barris"
        else:
            encert_txt, encert_sub = "n/d", "sense estat real"
        n_pr = int((pred_m["pred"] == "risc").sum())
        n_pv = int((pred_m["pred"] == "vig").sum())
        n_rr = int((amb_real["real"] == "risc").sum())
        n_rv = int((amb_real["real"] == "vig").sum())
        canvis = int((pred_m["pred"] != pred_m["estat_actual"]).sum())
        q1, q2, q3, q4 = st.columns(4)
        q1.markdown(kpi("Encert del mes", encert_txt, encert_sub, ACCENT), unsafe_allow_html=True)
        q2.markdown(kpi("Predits en risc", f"{n_pr}", f"reals: {n_rr}" if not amb_real.empty else "barris",
                        ESTATS["risc"]["color"]), unsafe_allow_html=True)
        q3.markdown(kpi("Predits en vigilància", f"{n_pv}", f"reals: {n_rv}" if not amb_real.empty else "barris",
                        ESTATS["vig"]["color"]), unsafe_allow_html=True)
        q4.markdown(kpi("Canvis d'estat previstos", f"{canvis}",
                        f"respecte a {fmt_mes(mes_dades).lower()}" if mes_dades else "", GRIS), unsafe_allow_html=True)
        st.write("")

        # --- Els dos mapes ---
        tbl_p = calcular_taula(mes_p) if mes_p in mesos else pd.DataFrame()

        def omplir_estat(codi, t=.62):
            if codi == "nr" or codi not in ESTATS:
                return "#E9ECEF"
            return barreja_color("#FFFFFF", ESTATS[codi]["color"], t)

        fills_a, info_a = {}, {}
        for nom in GEO_PL["ordre"]:
            if nom in emissors_geo:
                fills_a[nom] = EMISSOR_PL
                info_a[nom] = [nom, "Node emissor", "—"]
            elif not tbl_p.empty and nom in tbl_p.index:
                c = tbl_p.loc[nom, "Codi"]
                fills_a[nom] = omplir_estat(c)
                sc_txt = f"Índex {tbl_p.loc[nom, 'Score']:.0f}/100" if c != "nr" else "Volum baix"
                info_a[nom] = [nom, ESTATS[c]["nom"], f"{sc_txt} · {fmt_int(tbl_p.loc[nom, 'Flux'])} viatges"]
            else:
                fills_a[nom] = "#E9ECEF"
                info_a[nom] = [nom, "Sense dades", "—"]

        fills_p, info_p, contorns_p = {}, {}, {}
        for nom in GEO_PL["ordre"]:
            if nom in emissors_geo:
                fills_p[nom] = EMISSOR_PL
                info_p[nom] = [nom, "Node emissor", "—", "—"]
            elif nom in pred_m.index:
                r = pred_m.loc[nom]
                t = .28 + .55 * min(max((r["confianca"] - .25) / .7, 0.0), 1.0)
                fills_p[nom] = omplir_estat(r["pred"], t)
                real_txt = ESTATS[r["real"]]["nom"] if isinstance(r["real"], str) else "sense dada"
                info_p[nom] = [nom, ESTATS[r["pred"]]["nom"], f"{r['confianca'] * 100:.0f}%", real_txt]
                if marcar_errors and isinstance(r["real"], str) and r["real"] != r["pred"]:
                    contorns_p[nom] = (TINTA, 2.2, "dot")
            else:
                fills_p[nom] = "#E9ECEF"
                info_p[nom] = [nom, "Sense predicció", "—", "—"]

        def gestionar_clic(ev):
            try:
                punts_sel = ev.selection.points if ev else []
            except AttributeError:
                punts_sel = (ev or {}).get("selection", {}).get("points", [])
            if punts_sel:
                cd = punts_sel[0].get("customdata")
                nom_c = cd[0] if isinstance(cd, (list, tuple)) and cd else None
                if nom_c in barris_ml and nom_c != pred_barri:
                    st.session_state["pred_barri_pendent"] = nom_c
                    st.rerun()

        mapa1, mapa2 = st.columns(2, gap="medium")
        with mapa1, caixa("caixa_pmap_a"):
            html(f'<div class="map-title">Diagnòstic analític</div>'
                 f'<div class="map-sub">{fmt_mes(mes_p)}, segons l\'Índex de Fuita (0–100)</div>')
            if tbl_p.empty:
                st.info("Aquest mes encara no té dades de mobilitat: no hi ha diagnòstic analític.")
            fig_a = mapa_estats(fills_a, info_a, "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
                                {}, pred_barri)
            gestionar_clic(mostrar_mapa(fig_a, f"pmap_a_{pred_barri}_{mes_p}"))
        with mapa2, caixa("caixa_pmap_p"):
            html(f'<div class="map-title">Predicció XGBoost</div>'
                 f'<div class="map-sub">{fmt_mes(mes_p)}, amb dades fins a {fmt_mes(mes_dades).lower() if mes_dades else "—"}</div>')
            fig_p = mapa_estats(
                fills_p, info_p,
                "<b>%{customdata[0]}</b><br>Predit: %{customdata[1]} (%{customdata[2]})"
                "<br>Real: %{customdata[3]}<extra></extra>",
                contorns_p, pred_barri,
            )
            gestionar_clic(mostrar_mapa(fig_p, f"pmap_p_{pred_barri}_{mes_p}"))

        html(f"""
        <div class="legend">
        <span><i style="background:{omplir_estat('risc')}"></i>Risc imminent</span>
        <span><i style="background:{omplir_estat('vig')}"></i>Vigilància</span>
        <span><i style="background:{omplir_estat('estable')}"></i>Estable</span>
        <span><i style="background:#E9ECEF"></i>No representatiu</span>
        <span><i style="background:{EMISSOR_PL}"></i>Node emissor</span>
        <span><i class="conf-sw"></i>Predicció: color més intens, més confiança</span>
        <span><i class="err-sw"></i>Contorn puntejat: predicció errònia</span>
        </div>
        """)

        if not tbl_p.empty and not amb_real.empty:
            comuns = [b for b in amb_real.index if b in tbl_p.index]
            n_dif = sum(tbl_p.loc[b, "Codi"] != amb_real.loc[b, "real"] for b in comuns)
            if n_dif:
                st.caption(
                    f"En {n_dif} de {len(comuns)} barris, el diagnòstic analític actual no coincideix amb l'etiqueta "
                    "target_estado del dataset ML (regenera el dataset ML amb l'algorisme nou per sincronitzar-los al 100%)."
                )

        # --- Detall del barri ---
        st.write("")
        det1, det2 = st.columns([1, 1.35], gap="medium")
        d = predir_estat_barri(df_ml, model_xgb, meta_xgb, pred_barri, mes_p)

        with det1:
            if d is None:
                st.info(f"No hi ha cap fila de {pred_barri} amb mes_objetivo {mes_p} al dataset ML.")
            else:
                c_pred = ESTATS[d["pred"]]["color"]
                if d["real"]:
                    ok = d["encert"]
                    res = (
                        f'<span class="res {"ok" if ok else "ko"}">{"Encert" if ok else "Error"}</span>'
                        f'<span class="res-t">Estat real: <b>{ESTATS[d["real"]]["nom"]}</b></span>'
                    )
                else:
                    res = '<span class="res-t">Encara no hi ha estat real per comparar.</span>'

                def xip(etiqueta, codi, cls=""):
                    if not codi:
                        return ""
                    return (
                        f'<div class="st{cls}"><small>{etiqueta}</small>'
                        f'<span><i style="background:{ESTATS[codi]["color"]}"></i>{ESTATS[codi]["nom"]}</span></div>'
                    )

                m_ant = (pd.Period(d["mes_dades"], "M") - 1).strftime("%Y-%m")
                traj = [
                    xip(fmt_mes_curt(m_ant), d["estat_anterior"]),
                    xip(fmt_mes_curt(d["mes_dades"]), d["estat_actual"]),
                    xip(f"{fmt_mes_curt(mes_p)} predit", d["pred"], " pred"),
                ]
                if d["real"]:
                    traj.append(xip(f"{fmt_mes_curt(mes_p)} real", d["real"]))
                traj_html = '<span class="arr">›</span>'.join(t for t in traj if t)

                barres_p = "".join(
                    f'<div class="pb{" top" if n == d["pred"] else ""}"><span><i style="background:{ESTATS[n]["color"]}"></i>{ESTATS[n]["nom"]}</span>'
                    f'<em><b style="width:{d["proba"][n] * 100:.1f}%;background:{ESTATS[n]["color"]}"></b></em>'
                    f'<strong>{d["proba"][n] * 100:.0f}%</strong></div>'
                    for n in [c for c in ORDRE_ESTATS if c in d["proba"]]
                )

                html(f"""
                <div class="fitxa-head" style="--c:{c_pred}">
                <div class="sub">Predicció per a {fmt_mes(mes_p).lower()}</div>
                <div class="nom">{pred_barri}</div>
                {badge(d["pred"])}<span class="conf">{d["confianca"] * 100:.0f}% de probabilitat</span>
                <div class="res-row">{res}</div>
                </div>
                <div class="tiles-wrap">
                <div class="tiles-title">Trajectòria</div>
                <div class="traj">{traj_html}</div>
                <div class="tiles-title" style="margin-top:18px">Probabilitat de cada estat</div>
                <div class="probs">{barres_p}</div>
                </div>
                """)

        with det2, caixa("caixa_pred_hist"):
            st.markdown(f'<div class="sub-h">Historial de prediccions de {pred_barri}</div>', unsafe_allow_html=True)
            hist = df_pred_tot[df_pred_tot["barrio_destino_name"] == pred_barri].sort_values("mes_objetivo")
            if hist.empty:
                st.info("Sense prediccions per a aquest barri.")
            else:
                xs = [fmt_mes_curt(m) for m in hist["mes_objetivo"]]
                fig_h = go.Figure()
                colors_split = {"train": "rgba(138,147,158,.08)", "val": "rgba(242,163,58,.10)", "test": "rgba(53,85,217,.08)"}
                noms_split = {"train": "Entrenament", "val": "Validació", "test": "Test"}
                for sp, grp in hist.groupby("split", sort=False):
                    pos = [xs[i] for i, m in enumerate(hist["mes_objetivo"]) if m in set(grp["mes_objetivo"])]
                    if pos:
                        i0, i1 = xs.index(pos[0]), xs.index(pos[-1])
                        fig_h.add_vrect(
                            x0=i0 - .5, x1=i1 + .5, fillcolor=colors_split.get(sp, "rgba(0,0,0,0)"),
                            line_width=0, layer="below",
                            annotation_text=noms_split.get(sp, str(sp)), annotation_position="top left",
                            annotation_font=dict(size=10, color=GRIS),
                        )
                real_ok = hist["real"].apply(lambda v: isinstance(v, str))
                fig_h.add_trace(go.Scatter(
                    x=[x for x, ok in zip(xs, real_ok) if ok], y=["Real"] * int(real_ok.sum()), mode="markers",
                    marker=dict(symbol="square", size=17, color=[ESTATS[v]["color"] for v in hist["real"][real_ok]],
                                line=dict(color="#FFFFFF", width=1.5)),
                    customdata=[ESTATS[v]["nom"] for v in hist["real"][real_ok]],
                    hovertemplate="%{x}: %{customdata}<extra>Real</extra>", showlegend=False,
                ))
                fig_h.add_trace(go.Scatter(
                    x=xs, y=["Predit"] * len(xs), mode="markers",
                    marker=dict(symbol="square", size=17, color=[ESTATS[v]["color"] for v in hist["pred"]],
                                opacity=[.35 + .65 * c for c in hist["confianca"]], line=dict(color="#FFFFFF", width=1.5)),
                    customdata=[[ESTATS[v]["nom"], f"{c * 100:.0f}%"] for v, c in zip(hist["pred"], hist["confianca"])],
                    hovertemplate="%{x}: %{customdata[0]} (%{customdata[1]})<extra>Predit</extra>", showlegend=False,
                ))
                errors = [(x, "Predit") for x, p, r in zip(xs, hist["pred"], hist["real"]) if isinstance(r, str) and p != r]
                if errors:
                    fig_h.add_trace(go.Scatter(
                        x=[e[0] for e in errors], y=[e[1] for e in errors], mode="markers",
                        marker=dict(symbol="x-thin", size=9, line=dict(color=TINTA, width=2)),
                        hoverinfo="skip", showlegend=False,
                    ))
                if fmt_mes_curt(mes_p) in xs:
                    fig_h.add_vline(x=xs.index(fmt_mes_curt(mes_p)), line=dict(color=TINTA, width=1.5, dash="dot"))
                estil_fig(fig_h, 190)
                fig_h.update_layout(hovermode="closest", margin=dict(l=8, r=8, t=26, b=8))
                fig_h.update_yaxes(categoryorder="array", categoryarray=["Predit", "Real"], gridcolor="rgba(0,0,0,0)",
                                   range=[-0.6, 2.0])
                st.plotly_chart(fig_h, use_container_width=True, config={"displayModeBar": False})

                fig_pb = go.Figure()
                for n in [c for c in ORDRE_ESTATS if f"p_{c}" in hist.columns]:
                    fig_pb.add_trace(go.Scatter(
                        x=xs, y=hist[f"p_{n}"] * 100, mode="lines", stackgroup="p", name=ESTATS[n]["nom"],
                        line=dict(width=.5, color=ESTATS[n]["color"]), fillcolor=barreja_color("#FFFFFF", ESTATS[n]["color"], .7),
                        hovertemplate="%{y:.0f}%<extra>" + ESTATS[n]["nom"] + "</extra>",
                    ))
                estil_fig(fig_pb, 230)
                fig_pb.update_yaxes(range=[0, 100], title="Probabilitat (%)", ticksuffix="%")
                fig_pb.update_layout(legend=dict(orientation="h", y=-0.42))
                st.plotly_chart(fig_pb, use_container_width=True, config={"displayModeBar": False})
                st.caption(
                    "Quadrats: estat real i predit cada mes (més transparent, menys confiança; creu = error). "
                    "A sota, com es reparteix la probabilitat entre els quatre estats."
                )

        # --- Mètriques i matriu de confusió ---
        html("""
        <h2 class="sec-title">Com de fiable és el model?</h2>
        <p class="sec-sub">Matriu de confusió i mètriques del notebook, comparades amb la persistència: suposar que el mes
        següent el barri estarà igual que ara. Si el model no supera aquesta línia base, encara no aporta informació nova.</p>
        """)

        metr_nb = meta_xgb.get("metrics", {})
        splits_nb = meta_xgb.get("splits", {})

        def etiqueta_conjunt(nom_split, nom_ca):
            rang = splits_nb.get(nom_split, {}).get("mes_objetivo")
            if not rang:
                sub = df_pred_tot[df_pred_tot["split"] == nom_split]["mes_objetivo"]
                rang = [sub.min(), sub.max()] if len(sub) else None
            return f"{nom_ca} ({fmt_mes_curt(rang[0])}–{fmt_mes_curt(rang[1])})" if rang else nom_ca

        opcions = {etiqueta_conjunt("test", "Test"): "test"}
        if "val" in metr_nb:
            opcions[etiqueta_conjunt("val", "Validació")] = "val"
        opcions[f"Mes seleccionat ({fmt_mes_curt(mes_p)})"] = "mes"

        mc1, mc2 = st.columns([1.5, 1])
        with mc1:
            conj_lbl = st.radio("Conjunt d'avaluació", list(opcions), horizontal=True)
        with mc2:
            model_cm = st.radio("Matriu de", ["XGBoost", "Persistència"], horizontal=True)
        conj = opcions[conj_lbl]

        def avaluar_viu(files):
            files = files[files["real"].notna()]
            if files.empty:
                return None
            return {
                "xgb": metriques(files["real"], files["pred"]),
                "persistencia": metriques(files["real"], files["estat_actual"]),
            }

        origen_m = "notebook"
        if conj == "mes":
            res_m = avaluar_viu(pred_m.reset_index())
            origen_m = "calculat a l'app"
        elif conj in metr_nb:
            res_m = metr_nb[conj]
        else:
            res_m = avaluar_viu(df_pred_tot[df_pred_tot["split"] == "test"])
            origen_m = "calculat a l'app"

        if res_m is None:
            st.info("Aquest conjunt no té estat real per avaluar.")
        else:
            noms_cm = meta_xgb.get("target_names", noms_cl) if origen_m == "notebook" else ORDRE_ESTATS
            clau_m = "xgb" if model_cm == "XGBoost" else "persistencia"
            cm = np.array(res_m[clau_m]["confusion"], dtype=float)
            files_tot = cm.sum(axis=1, keepdims=True)
            cm_pct = np.divide(cm, files_tot, out=np.zeros_like(cm), where=files_tot > 0)
            etiq = [ESTATS[n]["nom"] for n in noms_cm]
            text = [[f"<b>{int(cm[i, j])}</b><br>{cm_pct[i, j] * 100:.0f}%" for j in range(len(etiq))] for i in range(len(etiq))]

            cmc1, cmc2 = st.columns([1.15, 1], gap="medium")
            with cmc1, caixa("caixa_cm"):
                st.markdown(f'<div class="sub-h">Matriu de confusió, {model_cm}</div>', unsafe_allow_html=True)
                fig_cm = go.Figure(go.Heatmap(
                    z=cm_pct * 100, x=etiq, y=etiq, text=text, texttemplate="%{text}",
                    textfont=dict(family="Montserrat, sans-serif", size=13),
                    colorscale=[[0, "#FFFFFF"], [0.5, "#AEBDF4"], [1, ACCENT]], zmin=0, zmax=100,
                    showscale=False, xgap=3, ygap=3,
                    hovertemplate="Real: %{y}<br>Predit: %{x}<br>%{text}<extra></extra>",
                ))
                fig_cm.update_layout(
                    height=400, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Montserrat, sans-serif", color="#59626D"),
                )
                fig_cm.update_xaxes(title="Estat predit", side="top", tickfont=dict(size=12))
                fig_cm.update_yaxes(title="Estat real", autorange="reversed", tickfont=dict(size=12))
                st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})
                st.caption(
                    f"Files: estat real. Columnes: estat predit. La diagonal són encerts; el percentatge és sobre "
                    f"cada fila (record). Font: {origen_m}."
                )

            with cmc2, caixa("caixa_met"):
                x_, p_ = res_m["xgb"], res_m["persistencia"]

                def fila_cmp(nom, vx, vp):
                    guanya = vx >= vp
                    return (
                        f'<div class="mcmp"><div class="mcmp-l">{nom}</div>'
                        f'<div class="mcmp-r"><span>XGBoost</span><em><b style="width:{vx * 100:.0f}%;background:{ACCENT}"></b></em>'
                        f'<strong{" class=win" if guanya else ""}>{vx:.2f}</strong></div>'
                        f'<div class="mcmp-r"><span>Persistència</span><em><b style="width:{vp * 100:.0f}%;background:#AEB5BF"></b></em>'
                        f'<strong{" class=win" if not guanya else ""}>{vp:.2f}</strong></div></div>'
                    )

                files_cls = []
                for n in noms_cm:
                    rx = x_["report"].get(n, {})
                    rp = p_["report"].get(n, {})
                    dif = rx.get("f1-score", 0) - rp.get("f1-score", 0)
                    col_d = ESTATS["estable"]["color"] if dif > 0.005 else ESTATS["risc"]["color"] if dif < -0.005 else GRIS
                    files_cls.append(
                        f'<tr><td><i style="background:{ESTATS[n]["color"]}"></i>{ESTATS[n]["nom"]}</td>'
                        f'<td>{rx.get("precision", 0):.2f}</td><td>{rx.get("recall", 0):.2f}</td>'
                        f'<td><b>{rx.get("f1-score", 0):.2f}</b></td>'
                        f'<td style="color:{col_d}">{dif:+.2f}</td><td>{int(rx.get("support", 0))}</td></tr>'
                    )

                dif_f1 = x_["f1_macro"] - p_["f1_macro"]
                if dif_f1 > 0.005:
                    verd = f"El model supera la persistència en <b>{dif_f1:+.2f}</b> d'F1 macro en aquest conjunt."
                elif dif_f1 < -0.005:
                    verd = (
                        f"La persistència supera el model en <b>{-dif_f1:.2f}</b> d'F1 macro en aquest conjunt: "
                        "repetir l'estat actual encara encerta més que el model."
                    )
                else:
                    verd = "El model i la persistència empaten en F1 macro en aquest conjunt."

                html(f"""
                <div class="sub-h">Mètriques</div>
                {fila_cmp("F1 macro", x_["f1_macro"], p_["f1_macro"])}
                {fila_cmp("Accuracy", x_["accuracy"], p_["accuracy"])}
                <table class="cls">
                <thead><tr><th>Estat</th><th>Precisió</th><th>Record</th><th>F1</th><th>vs pers.</th><th>N</th></tr></thead>
                <tbody>{"".join(files_cls)}</tbody></table>
                <div class="verd-ml">{verd}</div>
                """)

        with st.expander("Detalls del model i importància de variables"):
            bp = meta_xgb.get("best_params", {})
            cv = meta_xgb.get("cv_f1_macro")
            linies = []
            if cv is not None:
                linies.append(f"- **F1 macro a la validació creuada temporal (train):** {cv:.3f}")
            linies.append(f"- **Entrenat amb:** {', '.join(entrenat_amb)}")
            linies.append(f"- **Features ({len(meta_xgb['features'])}):** " + ", ".join(f"`{f}`" for f in meta_xgb["features"]))
            st.markdown("\n".join(linies))

            # Gràfic d'importància de variables (Top 8) si el model l'exposa
            try:
                if hasattr(model_xgb, "feature_importances_") and len(meta_xgb.get("features", [])) == len(model_xgb.feature_importances_):
                    df_imp = (
                        pd.DataFrame({"Feature": meta_xgb["features"], "Importància": model_xgb.feature_importances_})
                        .sort_values("Importància", ascending=True)
                        .tail(8)
                    )
                    fig_imp = go.Figure(go.Bar(
                        x=df_imp["Importància"] * 100.0,
                        y=df_imp["Feature"],
                        orientation="h",
                        marker_color=ACCENT,
                        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                    ))
                    estil_fig(fig_imp, 260)
                    fig_imp.update_xaxes(tickangle=0, title="Pes relatiu (%)", ticksuffix="%")
                    fig_imp.update_yaxes(gridcolor="rgba(0,0,0,0)")
                    st.markdown("**Top 8 variables més influents del model XGBoost**")
                    st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})
            except Exception:
                pass

            if bp:
                st.dataframe(
                    pd.DataFrame({
                        "Hiperparàmetre": list(bp),
                        "Valor": [f"{v:.4g}" if isinstance(v, float) else str(v) for v in bp.values()],
                    }),
                    hide_index=True,
                    use_container_width=True,
                )

    html('<div class="foot">Tourist Leakage Tracker · Ghost District Busters · UPF Mobile Data Challenge</div>')

# -------------------------------------------------------------------------
# PESTANYA DE PREVISIÓ FUTURA (SENSE DADES REALS · EX: SETEMBRE 2025)
# -------------------------------------------------------------------------
with tab_fut:
    html(f"""
    <div id="previsio-futura" class="anchor"></div>
    <h2 class="sec-title">Radar preventiu · {mes_fut_titol}</h2>
    <p class="sec-sub">La funcionalitat clau del Tourist Leakage Tracker: anticipar l'estat de cada barri abans que
    comenci el mes, sense dades reals encara disponibles, per permetre actuar de manera preventiva.</p>
    """)

    try:
        model_f, meta_f = carregar_model_cache()
        df_fut_raw = carregar_futur_cache()
        df_fut_pred = prediccions_futur()
        error_fut = None
    except Exception as e:
        error_fut = e

    if error_fut is not None:
        html(f"""
        <div class="panel ml-falta">
        <h3>Encara no es pot mostrar la previsió futura</h3>
        <p>Aquesta pestanya necessita el fitxer generat pel notebook de dades amb les features de l'últim mes:</p>
        <ul>
        <li><code>Dataset/movilidad_ml_ultimo_mes.csv</code></li>
        <li><code>Models/xgb_tlt.json</code> i <code>Models/xgb_tlt_meta.json</code></li>
        </ul>
        <p class="err">Detall: {type(error_fut).__name__}: {error_fut}</p>
        </div>
        """)
    elif df_fut_pred.empty:
        st.info("El fitxer movilidad_ml_ultimo_mes.csv no conté files per predir.")
    else:
        mes_base_f = str(df_fut_pred["year_month"].iloc[0])
        mes_obj_f = str(df_fut_pred["mes_objetivo"].iloc[0])
        pred_f = df_fut_pred.set_index("barrio_destino_name").copy()
        feat_f = df_fut_raw.set_index("barrio_destino_name").copy()

        nivell_est = {"nr": 0, "estable": 1, "vig": 2, "risc": 3}

        def classificar_moviment(est_act, est_pred):
            if est_act == est_pred:
                return ("eq", "= Es manté")
            na, np_ = nivell_est.get(est_act, 0), nivell_est.get(est_pred, 0)
            if np_ > na and est_pred in ("vig", "risc"):
                return ("up", "↑ Empitjora")
            if est_act in ("vig", "risc") and np_ < na:
                return ("down", "↓ Millora")
            if est_act == "nr" and est_pred == "estable":
                return ("eq", "↗ Actiu (estable)")
            return ("eq", "↘ Baixa volum")

        movs = [classificar_moviment(a, p) for a, p in zip(pred_f["estat_actual"], pred_f["pred"])]
        pred_f["mov_cod"] = [x[0] for x in movs]
        pred_f["mov_txt"] = [x[1] for x in movs]
        pred_f["p_risc_val"] = pred_f["p_risc"] if "p_risc" in pred_f.columns else 0.0

        # Bàner destacat de previsió cega
        html(f"""
        <div class="fut-banner">
        <div>
        <div class="fb-tag"><i></i>Previsió pura fora de dades · Model XGBoost</div>
        <div class="fb-t">Escenari previst per a {fmt_mes(mes_obj_f)} (amb dades tancades fins a {fmt_mes(mes_base_f).lower()})</div>
        <p class="fb-s">No existeixen registres reals de {fmt_mes(mes_obj_f).lower()}. El model estima la probabilitat de cada estat a partir de la dinàmica recent, la pressió, els HUT i l'estacionalitat.</p>
        </div>
        </div>
        """)

        # --- KPIs preventius ---
        n_f_risc = int((pred_f["pred"] == "risc").sum())
        n_b_risc = int((pred_f["estat_actual"] == "risc").sum())
        n_f_vig = int((pred_f["pred"] == "vig").sum())
        n_b_vig = int((pred_f["estat_actual"] == "vig").sum())
        n_emp = int((pred_f["mov_cod"] == "up").sum())
        n_mil = int((pred_f["mov_cod"] == "down").sum())
        conf_mitj = float(pred_f["confianca"].mean() * 100.0)

        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.markdown(kpi(
            "Previstos en risc", f"{n_f_risc}",
            f"{n_f_risc - n_b_risc:+d} respecte a {fmt_mes_curt(mes_base_f)}", ESTATS["risc"]["color"]
        ), unsafe_allow_html=True)
        fk2.markdown(kpi(
            "Previstos en vigilància", f"{n_f_vig}",
            f"{n_f_vig - n_b_vig:+d} respecte a {fmt_mes_curt(mes_base_f)}", ESTATS["vig"]["color"]
        ), unsafe_allow_html=True)
        fk3.markdown(kpi(
            "Noves alertes / empitjoraments", f"{n_emp}",
            f"i {n_mil} barris que milloren", ACCENT
        ), unsafe_allow_html=True)
        fk4.markdown(kpi(
            "Confiança mitjana", f"{conf_mitj:.0f}%",
            f"sobre {len(pred_f)} barris receptors", GRIS
        ), unsafe_allow_html=True)
        st.write("")

        barris_fut = sorted(set(pred_f.index) & set(receptors)) or sorted(pred_f.index)

        # Per defecte obrim un barri que empitjora (o el de més probabilitat de risc) perquè la demo impacti de seguida
        if st.session_state.get("fut_barri") not in barris_fut:
            emp_barris = pred_f[pred_f["mov_cod"] == "up"].sort_values("p_risc_val", ascending=False).index.tolist()
            top_risc_b = pred_f.sort_values("p_risc_val", ascending=False).index.tolist()
            candidat = next((b for b in emp_barris if b in barris_fut), None) or next((b for b in top_risc_b if b in barris_fut), barris_fut[0])
            st.session_state["fut_barri"] = candidat
        if "fut_barri_pendent" in st.session_state:
            p = st.session_state.pop("fut_barri_pendent")
            if p in barris_fut:
                st.session_state["fut_barri"] = p

        with caixa("caixa_ctrl_fut"):
            fc1, fc2 = st.columns([2.2, 1.3])
            with fc1:
                fut_barri = st.selectbox(
                    f"Inspeccionar previsió de {fmt_mes(mes_obj_f).lower()}",
                    barris_fut,
                    key="fut_barri",
                )
            with fc2:
                destacar_canvis = st.toggle("Destacar canvis d'estat al mapa", value=True, key="tog_fut_canvis")

        st.write("")

        def _omplir_fut(codi, t=.62):
            if codi == "nr" or codi not in ESTATS:
                return "#E9ECEF"
            return barreja_color("#FFFFFF", ESTATS[codi]["color"], t)

        fills_f, info_f, contorns_f = {}, {}, {}
        for nom in GEO_PL["ordre"]:
            if nom in emissors_geo:
                fills_f[nom] = EMISSOR_PL
                info_f[nom] = [nom, "Node emissor", "—", "—", "—"]
            elif nom in pred_f.index:
                r = pred_f.loc[nom]
                t = .28 + .55 * min(max((float(r["confianca"]) - .25) / .7, 0.0), 1.0)
                fills_f[nom] = _omplir_fut(r["pred"], t)
                act_nom = ESTATS.get(r["estat_actual"], ESTATS["nr"])["nom"]
                info_f[nom] = [
                    nom,
                    ESTATS[r["pred"]]["nom"],
                    f"{float(r['confianca']) * 100:.0f}%",
                    act_nom,
                    r["mov_txt"],
                ]
                if destacar_canvis:
                    if r["mov_cod"] == "up":
                        contorns_f[nom] = (TINTA, 2.4, "dash")
                    elif r["mov_cod"] == "down":
                        contorns_f[nom] = (ESTATS["estable"]["color"], 2.4, "dot")
            else:
                fills_f[nom] = "#E9ECEF"
                info_f[nom] = [nom, "Sense previsió", "—", "—", "—"]

        col_fm, col_fd = st.columns([1.22, 1], gap="medium")

        with col_fm, caixa("caixa_fmap"):
            html(f'<div class="map-title">Mapa preventiu de {fmt_mes(mes_obj_f)}</div>'
                 f'<div class="map-sub">Clica qualsevol barri per consultar probabilitats i acció recomanada abans d\'entrar a {fmt_mes(mes_obj_f).lower()}.</div>')
            fig_f = mapa_estats(
                fills_f,
                info_f,
                "<b>%{customdata[0]}</b><br>Previsió: %{customdata[1]} (%{customdata[2]})"
                "<br>Últim estat real: %{customdata[3]} · %{customdata[4]}<extra></extra>",
                contorns_f,
                fut_barri,
                alcada=540,
            )
            ev_f = mostrar_mapa(fig_f, f"fmap_{fut_barri}_{mes_obj_f}")
            try:
                pts_f = ev_f.selection.points if ev_f else []
            except AttributeError:
                pts_f = (ev_f or {}).get("selection", {}).get("points", [])
            if pts_f:
                cd_f = pts_f[0].get("customdata")
                nom_cf = cd_f[0] if isinstance(cd_f, (list, tuple)) and cd_f else None
                if nom_cf in barris_fut and nom_cf != fut_barri:
                    st.session_state["fut_barri_pendent"] = nom_cf
                    st.rerun()

            html(f"""
            <div class="legend">
            <span><i style="background:{_omplir_fut('risc')}"></i>Risc imminent</span>
            <span><i style="background:{_omplir_fut('vig')}"></i>Vigilància</span>
            <span><i style="background:{_omplir_fut('estable')}"></i>Estable</span>
            <span><i style="background:#E9ECEF"></i>No representatiu</span>
            <span><i class="conf-sw"></i>Més intens, més confiança</span>
            <span><i class="esc-sw"></i>Empitjora</span>
            <span><i class="imp-sw"></i>Millora</span>
            </div>
            """)

        with col_fd:
            rf = pred_f.loc[fut_barri]
            ff = feat_f.loc[fut_barri] if fut_barri in feat_f.index else pd.Series(dtype=float)
            c_fp = ESTATS[rf["pred"]]["color"]

            def _xip_f(etiqueta, codi, cls=""):
                if not isinstance(codi, str) or codi not in ESTATS:
                    return ""
                return (
                    f'<div class="st{cls}"><small>{etiqueta}</small>'
                    f'<span><i style="background:{ESTATS[codi]["color"]}"></i>{ESTATS[codi]["nom"]}</span></div>'
                )

            m_ant_f = (pd.Period(mes_base_f, "M") - 1).strftime("%Y-%m")
            traj_f = [
                _xip_f(fmt_mes_curt(m_ant_f), rf["estat_anterior"]),
                _xip_f(f"{fmt_mes_curt(mes_base_f)} real", rf["estat_actual"]),
                _xip_f(f"{fmt_mes_curt(mes_obj_f)} previst", rf["pred"], " pred"),
            ]
            traj_f_html = '<span class="arr">›</span>'.join(t for t in traj_f if t)

            barres_fp = "".join(
                f'<div class="pb{" top" if n == rf["pred"] else ""}">'
                f'<span><i style="background:{ESTATS[n]["color"]}"></i>{ESTATS[n]["nom"]}</span>'
                f'<em><b style="width:{float(rf[f"p_{n}"]) * 100:.1f}%;background:{ESTATS[n]["color"]}"></b></em>'
                f'<strong>{float(rf[f"p_{n}"]) * 100:.0f}%</strong></div>'
                for n in ORDRE_ESTATS if f"p_{n}" in pred_f.columns
            )

            # Acció preventiva basada en l'estat previst + senyals estructurals d'agost
            hut_1k_f = float(ff.get("hut_por_1000hab", 0.0)) if pd.notna(ff.get("hut_por_1000hab", np.nan)) else 0.0
            crec_hut_f = float(ff.get("crec_hut", 0.0)) if pd.notna(ff.get("crec_hut", np.nan)) else 0.0
            finde_f = float(ff.get("ratio_finde_laborable", 1.0)) if pd.notna(ff.get("ratio_finde_laborable", np.nan)) else 1.0
            score_f = float(ff.get("score_compost", np.nan)) if pd.notna(ff.get("score_compost", np.nan)) else np.nan
            alt_hut_f = (hut_1k_f >= 6.0) or (crec_hut_f >= 10.0)
            alt_finde_f = finde_f >= 1.15

            if rf["pred"] == "risc":
                if alt_hut_f:
                    acc_f_tit = "Prioritat alta · Prevenció estructural (PEUAT)"
                    acc_f_txt = (
                        f"S'anticipa entrada o permanència en risc a {fmt_mes(mes_obj_f).lower()} amb forta exposició d'HUT "
                        f"({fmt_dec(hut_1k_f, 1)}/1k veïns). Activar inspecció preventiva de pisos turístics abans del pic."
                    )
                else:
                    acc_f_tit = "Prioritat alta · Dispositiu operatiu preventiu"
                    acc_f_txt = (
                        f"Risc imminent previst a {fmt_mes(mes_obj_f).lower()} impulsat per flux de visitants. "
                        "Programar reforç de bus/metro, neteja i gestió de l'espai públic especialment en cap de setmana."
                    )
            elif rf["pred"] == "vig":
                acc_f_tit = "Seguiment preventiu · Zona frontera"
                acc_f_txt = (
                    f"El model situa el barri en vigilància ({float(rf['p_risc_val']) * 100:.0f}% de probabilitat de saltar a risc). "
                    + ("Atenció a la pressió d'oci de cap de setmana." if alt_finde_f else "Vigilar l'evolució setmanal per evitar escalada.")
                )
            elif rf["pred"] == "nr":
                acc_f_tit = "Sense alerta · Volum baix previst"
                acc_f_txt = f"Es preveu menys de {MIN_FLUX} viatges/mes des del centre saturat. No cal cap mesura preventiva."
            else:
                acc_f_tit = "Estabilitat prevista"
                acc_f_txt = f"Sense senyals d'estrès turístic previstos per a {fmt_mes(mes_obj_f).lower()}. Mantenir monitoratge ordinari."

            sub_score = f" · Índex {fmt_mes_curt(mes_base_f)}: {score_f:.0f}/100" if pd.notna(score_f) else ""
            html(f"""
            <div class="fitxa-head" style="--c:{c_fp}">
            <div class="sub">Previsió per a {fmt_mes(mes_obj_f).lower()}{sub_score}</div>
            <div class="nom">{fut_barri}</div>
            {badge(rf["pred"])}<span class="conf">{float(rf["confianca"]) * 100:.0f}% de confiança</span>
            <span class="mov {rf['mov_cod']}">{rf["mov_txt"]}</span>
            </div>
            <div class="tiles-wrap">
            <div class="tiles-title">Trajectòria recent i salt previst</div>
            <div class="traj">{traj_f_html}</div>
            <div class="tiles-title" style="margin-top:18px">Distribució de probabilitat ({fmt_mes(mes_obj_f).lower()})</div>
            <div class="probs">{barres_fp}</div>
            <div class="accio" style="margin-top:18px">
            <div class="accio-t">{acc_f_tit}</div>
            <p class="accio-p">{acc_f_txt}</p>
            </div>
            </div>
            """)

        # --- Taules d'acció: canvis d'estat i top probabilitat de risc ---
        st.write("")
        ft1, ft2 = st.columns([1.15, 1], gap="medium")

        with ft1, caixa("caixa_fut_canvis"):
            st.markdown(f'<div class="sub-h">Canvis d\'estat previstos ({fmt_mes_curt(mes_base_f)} → {fmt_mes_curt(mes_obj_f)})</div>', unsafe_allow_html=True)
            canvis_df = pred_f[pred_f["estat_actual"] != pred_f["pred"]].copy()
            if canvis_df.empty:
                st.info("El model no preveu cap canvi d'estat respecte a l'últim mes real.")
            else:
                ordre_mov = {"up": 0, "down": 1, "eq": 2}
                canvis_df["_ord"] = canvis_df["mov_cod"].map(ordre_mov)
                canvis_df = canvis_df.sort_values(["_ord", "p_risc_val", "confianca"], ascending=[True, False, False])
                taula_canvis = pd.DataFrame({
                    "Barri": canvis_df.index,
                    f"Real ({fmt_mes_curt(mes_base_f)})": [ESTATS.get(c, ESTATS["nr"])["nom"] for c in canvis_df["estat_actual"]],
                    f"Previst ({fmt_mes_curt(mes_obj_f)})": [ESTATS[c]["nom"] for c in canvis_df["pred"]],
                    "Moviment": canvis_df["mov_txt"].values,
                    "Confiança": [f"{c * 100:.0f}%" for c in canvis_df["confianca"]],
                })
                st.dataframe(taula_canvis, hide_index=True, use_container_width=True)

        with ft2, caixa("caixa_fut_risc"):
            st.markdown(f'<div class="sub-h">Top 10 barris per probabilitat de Risc ({fmt_mes_curt(mes_obj_f)})</div>', unsafe_allow_html=True)
            top_f = pred_f.sort_values(["p_risc_val", "confianca"], ascending=[False, False]).head(10)
            taula_top_f = pd.DataFrame({
                "Barri": top_f.index,
                "Estat previst": [ESTATS[c]["nom"] for c in top_f["pred"]],
                "Prob. Risc": [f"{p * 100:.0f}%" for p in top_f["p_risc_val"]],
                "Moviment": top_f["mov_txt"].values,
            })
            st.dataframe(taula_top_f, hide_index=True, use_container_width=True)

    html('<div class="foot">Tourist Leakage Tracker · Ghost District Busters · UPF Mobile Data Challenge</div>')