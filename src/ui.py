"""Habillage de l'application : thème, CSS, gabarit Plotly, composants d'en-tête.
Importer ce module AVANT tout affichage : ui.init() applique le style à toute l'application."""
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

NAVY, BLUE, TEAL, RED, AMBER, SLATE = "#1d2b27", "#0f5c4d", "#e0892b", "#dc3545", "#ffc107", "#6b7068"
COLORWAY = ["#0f5c4d", "#b4570f", "#1e7e34", "#1d2b27", "#8a8c7e", "#d39e00"]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Manrope', 'Segoe UI', system-ui, sans-serif; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Bandeau */
.hero { background: linear-gradient(120deg, #1d2b27 0%, #0f5c4d 60%, #1b7a66 100%);
  border-radius: 16px; padding: 26px 32px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(29,43,39,.18); }
.hero .eyebrow { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; opacity: .7; font-weight: 600; }
.hero h1 { color:#fff; font-size: 1.9rem; font-weight: 700; margin: 4px 0 4px 0; padding: 0; letter-spacing: -.01em; }
.hero p { margin: 0; opacity: .82; font-size: .95rem; max-width: 820px; }
.hero .badges { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
.badge { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color:#fff;
  padding: 4px 12px; border-radius: 999px; font-size: .78rem; font-weight: 500; }
.badge b { font-weight: 700; }

/* Cartes KPI */
[data-testid="stMetric"] { background:#fff; border:1px solid #ddd8ca; border-radius: 12px;
  padding: 14px 16px; min-height: 104px; box-shadow: 0 1px 2px rgba(31,36,33,.04); border-top: 3px solid #0f5c4d; }
[data-testid="stMetricLabel"] p { font-size: .68rem; text-transform: uppercase; letter-spacing: .03em;
  color:#6b7068; font-weight: 600; white-space: normal; line-height: 1.25; }
[data-testid="stMetricLabel"] { overflow: visible; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; color:#1d2b27; }

/* Onglets principaux : segments arrondis, l'actif est plein */
.stTabs.stTabs [role="tablist"] { gap: 4px !important; padding: 5px !important; background: #ebe7dc !important; border-radius: 12px !important; flex-wrap: wrap; border: 0; }
.stTabs.stTabs [role="tab"] { height: 38px !important; padding: 0 13px !important; border-radius: 9px !important; background: transparent !important;
  transition: background .15s, color .15s, box-shadow .15s; }
.stTabs.stTabs [role="tab"] * { color: #4a4f49 !important; font-weight: 600; font-size: .86rem; }
.stTabs.stTabs [role="tab"][aria-selected="false"]:hover { background: rgba(15,92,77,.10) !important; }
.stTabs.stTabs [role="tab"][aria-selected="false"]:hover * { color: #0f5c4d !important; }
.stTabs.stTabs [aria-selected="true"] { background: #0f5c4d !important; box-shadow: 0 2px 8px rgba(15,92,77,.35); }
.stTabs.stTabs [aria-selected="true"] * { color: #ffffff !important; }
.stTabs.stTabs [role="tab"]:focus-visible { outline: none; box-shadow: 0 0 0 3px rgba(15,92,77,.35); }
.stTabs.stTabs [data-baseweb="tab-highlight"], .stTabs.stTabs [data-baseweb="tab-border"] { display: none !important; }
/* Sous-onglets : style « pastille » plus discret */
.stTabs.stTabs .stTabs [role="tablist"] { background: transparent !important; padding: 0 0 10px 0 !important; border-radius: 0 !important; border-bottom: 1px solid #ddd8ca; gap: 6px !important; }
.stTabs.stTabs .stTabs [role="tab"] { height: 34px !important; padding: 0 14px !important; border-radius: 99px !important; background: #fff !important; border: 1px solid #ddd8ca !important; }
.stTabs.stTabs .stTabs [role="tab"] * { font-size: .83rem; }
.stTabs.stTabs .stTabs [role="tab"][aria-selected="false"]:hover { background: #e4f1ed !important; border-color: #a9d3c6 !important; }
.stTabs.stTabs .stTabs [aria-selected="true"] { background: #1d2b27 !important; border-color: #1d2b27 !important; box-shadow: none; }
.stTabs.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs.stTabs [role="tablist"]::after, .stTabs.stTabs [role="tablist"]::before { display: none !important; }
.stTabs.stTabs [role="tab"]::after, .stTabs.stTabs [role="tab"]::before { display: none !important; }
.stTabs.stTabs [role="tab"], .stTabs.stTabs [role="tab"] * { border-bottom-width: 0 !important; text-decoration: none !important; outline: 0 !important; }
.stTabs.stTabs .stTabs [role="tab"] { border-bottom-width: 1px !important; }
.stTabs.stTabs [role="tab"] { cursor: pointer; display: flex; align-items: center; box-shadow: none; }

/* Titres de section */
h2 { font-size: 1.35rem !important; font-weight: 700 !important; color:#1d2b27; letter-spacing:-.01em;
  padding-bottom: .35rem !important; margin-top: .4rem; border-bottom: 2px solid #ddd8ca; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; color:#0f5c4d; margin-top: 1.2rem !important; }

/* Tableaux, graphiques, alertes */
[data-testid="stDataFrame"] { border: 1px solid #ddd8ca; border-radius: 10px; overflow: hidden; }
[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #ddd8ca; border-radius: 12px; padding: 6px; }
[data-testid="stAlert"] { border-radius: 10px; }
.stButton > button, .stDownloadButton > button {
  min-height: 40px; padding: 0 18px; border-radius: 10px; font-weight: 600;
  transition: background .15s, box-shadow .15s, transform .15s; }
.stButton > button[kind="primary"] { color:#fff; border:1px solid transparent;
  background: linear-gradient(180deg,#1b7a66,#0f5c4d); box-shadow: 0 1px 2px rgba(31,36,33,.25), inset 0 1px 0 rgba(255,255,255,.18); }
.stButton > button[kind="primary"]:hover { color:#fff; background: linear-gradient(180deg,#0f5c4d,#0a4538); box-shadow: 0 4px 12px rgba(15,92,77,.35); }
.stButton > button[kind="secondary"] { color:#0f5c4d; background:#fff; border:1px solid #a9d3c6; }
.stButton > button[kind="secondary"]:hover { color:#0f5c4d; background:#e4f1ed; border-color:#0f5c4d; }
.stDownloadButton > button { color:#b4570f; background:#fff; border:1px solid #f3d3a6; }
.stDownloadButton > button:hover { color:#b4570f; background:#fbeedb; border-color:#e0892b; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline:none; box-shadow: 0 0 0 3px rgba(15,92,77,.35); }
.stButton > button:active { transform: translateY(1px); }
.stButton > button:disabled { opacity:.45; cursor:not-allowed; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {
  color:#1d2b27 !important; -webkit-text-fill-color:#1d2b27 !important; background:#fff; font-weight:600; }
[data-testid="stCaptionContainer"] { color:#6b7068; }
code { color:#0f5c4d; background:#ebe7dc; border-radius:5px; }

/* Barre latérale */
section[data-testid="stSidebar"] { background: #1d2b27; }
section[data-testid="stSidebar"] * { color: #ddd8ca; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color:#fff; border:0; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.2); }
section[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#fff !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] * { color:#1f2421 !important; -webkit-text-fill-color:#1f2421; }
section[data-testid="stSidebar"] [data-baseweb="select"] input { opacity:1 !important; -webkit-text-fill-color:#1f2421 !important; color:#1f2421 !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { color:#1f2421 !important; }
section[data-testid="stSidebar"] small, section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#a7a89c; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color:#1f2421 !important; -webkit-text-fill-color:#1f2421 !important; opacity:1 !important; }
.brand { display:flex; align-items:center; gap:10px; margin: 4px 0 18px 0; }
.brand .logo { width:34px; height:34px; border-radius:9px; background: linear-gradient(135deg,#0f5c4d,#e0892b);
  display:flex; align-items:center; justify-content:center; font-weight:700; color:#fff !important; }
.brand .name { font-weight:700; font-size:1rem; color:#fff !important; line-height:1.1; }
.brand .sub { font-size:.72rem; color:#a7a89c !important; }
/* ===== Améliorations design ===== */
:root { --bleu:#0f5c4d; --bleu-2:#1b7a66; --cyan:#e0892b; --vert:#28a745; --ambre:#ffc107; --rouge:#dc3545;
  --fond:#f7f4ec; --gris:#ebe7dc; --bord:#ddd8ca; --texte:#1f2421; --texte-2:#4a4f49; }
.stApp { background: var(--fond); color: var(--texte); }
/* NE PAS masquer [data-testid="stToolbar"] : dans les versions récentes de Streamlit il contient
   aussi le bouton de réouverture de la barre latérale (stExpandSidebarButton). */
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], .stDeployButton { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: flex !important; visibility: visible !important; }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="collapsedControl"] * { color: #1d2b27 !important; }
::selection { background: #a9d3c6; color: #1f2421; }
* { scrollbar-width: thin; scrollbar-color: #a7a89c transparent; }
p, li, label { line-height: 1.6; }
a { color: var(--bleu); } a:hover { color: var(--bleu-2); }

/* Bandeau : lisere cyan + halo discret */
.hero { position: relative; overflow: hidden;
  background: radial-gradient(900px 260px at 100% 0%, rgba(224,137,43,.28), transparent 60%),
              linear-gradient(120deg, #1d2b27 0%, #0f5c4d 62%, #1b7a66 100%); }
.hero::after { content:""; position:absolute; left:0; right:0; bottom:0; height:4px;
  background: linear-gradient(90deg, #e0892b, #28a745 55%, #e0892b); opacity:.9; }
.hero .eyebrow { color:#f3d3a6; opacity:1; }
.badge { background: rgba(255,255,255,.10); backdrop-filter: blur(2px); }
.badge b { color:#fff; }

/* Cartes : relief léger au survol */
[data-testid="stMetric"] { transition: transform .15s, box-shadow .15s, border-color .15s; }
[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(15,92,77,.12); border-color:#a9d3c6; }
[data-testid="stMetricValue"] { color:#0f5c4d; letter-spacing:-.01em; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--bord) !important; border-radius:12px; }
[data-testid="stExpander"] summary:hover { color: var(--bleu); }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { box-shadow: 0 1px 2px rgba(31,36,33,.04); }
[data-testid="stPlotlyChart"] { padding: 10px; }

/* Messages : couleur = sens (info cyan · succès vert · avertissement ambre · erreur rouge) */
[data-testid="stAlert"] { border:1px solid var(--bord); border-left-width:5px; background:#fff; color:var(--texte); }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"])    { border-left-color:#e0892b; background:#fdf1e1; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { border-left-color:#28a745; background:#e9f6ec; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { border-left-color:#ffc107; background:#fff8e1; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"])   { border-left-color:#dc3545; background:#fdecee; }
[data-testid="stAlert"] p { color: var(--texte); }

/* Champs de saisie */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"] { border-radius:10px !important; border-color: var(--bord); }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
  border-color: var(--bleu) !important; box-shadow: 0 0 0 3px rgba(15,92,77,.18) !important; }
[data-testid="stWidgetLabel"] p { font-weight:600; color: var(--texte-2); font-size:.85rem; }
[data-testid="stSlider"] [role="slider"] { background: var(--bleu); box-shadow: 0 0 0 4px rgba(15,92,77,.18); }

/* Barre latérale : rubriques plus nettes */
section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,.06); }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#cfc9b9; text-transform:uppercase; letter-spacing:.06em; font-size:.68rem; }
section[data-testid="stSidebar"] h3 { font-size:.8rem !important; text-transform:uppercase; letter-spacing:.08em; color:#f3d3a6 !important; }

/* Étiquettes d'état (statuts) */
.tag { display:inline-block; padding:2px 10px; border-radius:99px; font-size:.75rem; font-weight:600; }
.tag.ok   { background:#e9f6ec; color:#1e7e34; } .tag.warn { background:#fff8e1; color:#856404; }
.tag.crit { background:#fdecee; color:#b02a37; } .tag.info { background:#fdf1e1; color:#b4570f; }

/* ===== Animations (désactivées si l'utilisateur préfère moins de mouvement) ===== */
@keyframes monter   { from { opacity:0; transform: translateY(14px); } to { opacity:1; transform:none; } }
@keyframes descendre{ from { opacity:0; transform: translateY(-12px); } to { opacity:1; transform:none; } }
@keyframes apparaitre { from { opacity:0; } to { opacity:1; } }
@keyframes glisser  { from { opacity:0; transform: translateX(-16px); } to { opacity:1; transform:none; } }
@keyframes pulsation { 0% { box-shadow: 0 0 0 0 rgba(40,167,69,.55); } 70% { box-shadow: 0 0 0 9px rgba(40,167,69,0); } 100% { box-shadow: 0 0 0 0 rgba(40,167,69,0); } }
@keyframes alerte   { 0%,100% { box-shadow: 0 0 0 0 rgba(220,53,69,.0); } 50% { box-shadow: 0 0 0 5px rgba(220,53,69,.18); } }
@keyframes lisere   { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }

.hero { animation: descendre .55s cubic-bezier(.2,.7,.2,1) both; }
.hero::after { background-size: 200% 100%; animation: lisere 6s linear infinite; }
.hero .eyebrow { animation: apparaitre .8s .15s both; }
.hero h1 { animation: glisser .55s .1s both; }
.hero p { animation: apparaitre .8s .3s both; }
.hero .badge { animation: monter .5s both; }
.hero .badge:nth-child(1) { animation-delay: .30s; } .hero .badge:nth-child(2) { animation-delay: .38s; }
.hero .badge:nth-child(3) { animation-delay: .46s; } .hero .badge:nth-child(4) { animation-delay: .54s; }
.live { display:inline-block; width:9px; height:9px; margin-right:8px; border-radius:50%; background:#28a745;
  vertical-align:middle; animation: pulsation 1.8s infinite; }

/* Cartes de chiffres : entrée en cascade */
[data-testid="stMetric"] { animation: monter .55s cubic-bezier(.2,.7,.2,1) both; }
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] { animation-delay: .05s; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { animation-delay: .12s; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { animation-delay: .19s; }
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] { animation-delay: .26s; }
[data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] { animation-delay: .33s; }
[data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"] { animation-delay: .40s; }

/* Contenu des onglets : fondu + léger glissement à chaque changement */
.stTabs [role="tabpanel"] { animation: monter .38s ease-out both; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stExpander"] { animation: apparaitre .6s ease-out both; }
[data-testid="stAlert"] { animation: glisser .4s ease-out both; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { animation: glisser .4s ease-out both, alerte 2.4s 0.6s ease-in-out infinite; }
.stTabs.stTabs [role="tab"] { transition: background .2s, color .2s, transform .15s, box-shadow .2s; }
.stTabs.stTabs [role="tab"]:hover { transform: translateY(-1px); }
.stTabs.stTabs [aria-selected="true"] { animation: apparaitre .25s ease-out; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
section[data-testid="stSidebar"] > div { animation: glisser .5s ease-out both; }
.brand .logo { transition: transform .3s; } .brand .logo:hover { transform: rotate(-6deg) scale(1.08); }
[data-testid="stProgress"] > div > div > div { transition: width .6s ease; }
[data-testid="stSpinner"] i, [data-testid="stSpinner"] svg { color:#0f5c4d !important; border-top-color:#0f5c4d !important; }

/* ===== Refonte visuelle : angles francs, bandeau clair, accent cuivre ===== */
.hero { background: #fffdf8 !important; color: var(--texte); border-radius: 4px; border: 1px solid var(--bord);
  border-left: 10px solid #0f5c4d; box-shadow: none; padding: 22px 28px; }
.hero::after { display:none; }
.hero h1 { color:#0f5c4d; font-weight:800; letter-spacing:-.02em; }
.hero p { color: var(--texte-2); opacity:1; }
.hero .eyebrow { color:#b4570f; }
.badge { background:#ebe7dc; border:1px solid #cfc9b9; color:#1f2421; border-radius:4px; }
.badge b { color:#0f5c4d; }
[data-testid="stMetric"] { border-radius:4px; border:1px solid var(--bord); border-top:1px solid var(--bord); border-left:5px solid #e0892b; background:#fffdf8; }
[data-testid="stMetricValue"] { color:#0f5c4d; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stExpander"], [data-testid="stAlert"] { border-radius:4px !important; }
.stTabs.stTabs [role="tablist"] { background:transparent !important; border-radius:0 !important; border-bottom:2px solid #cfc9b9 !important; padding:0 !important; gap:2px !important; }
.stTabs.stTabs [role="tab"] { border-radius:4px 4px 0 0 !important; height:40px !important; }
.stTabs.stTabs [aria-selected="true"] { background:#0f5c4d !important; box-shadow:none; }
.stTabs.stTabs .stTabs [role="tablist"] { border-bottom:1px solid #ddd8ca !important; }
.stTabs.stTabs .stTabs [role="tab"] { border-radius:4px !important; }
.stTabs.stTabs .stTabs [aria-selected="true"] { background:#b4570f !important; border-color:#b4570f !important; }
h2 { border-bottom:none !important; border-left:6px solid #e0892b; padding-left:12px !important; }
.stButton > button, .stDownloadButton > button, [data-baseweb="select"] > div, [data-baseweb="input"] { border-radius:4px !important; }
section[data-testid="stSidebar"] { background:#10231f; }
.brand .logo { border-radius:4px; background:#e0892b; }

/* Composants des sections 1-3 */
.carte { background:#fffdf8; border:1px solid #ddd8ca; border-top:4px solid #0f5c4d; border-radius:4px; padding:16px 18px; min-height:150px; }
.carte h4 { margin:0 0 6px 0; color:#0f5c4d; font-size:1rem; font-weight:800; }
.carte p { margin:0; color:#4a4f49; font-size:.9rem; }
.carte .num { display:inline-block; background:#e0892b; color:#fff; font-weight:800; font-size:.75rem; padding:1px 9px; border-radius:3px; margin-bottom:8px; }
.carte.cuivre { border-top-color:#b4570f; }
.chapo { font-size:1.08rem; line-height:1.65; color:#1f2421; border-left:4px solid #e0892b; padding:4px 0 4px 16px; margin:4px 0 18px 0; }
.etape { display:flex; gap:14px; align-items:flex-start; background:#fffdf8; border:1px solid #ddd8ca; border-radius:4px; padding:12px 16px; margin-bottom:8px; }
.etape .pastille { flex:0 0 34px; height:34px; border-radius:50%; background:#0f5c4d; color:#fff; display:flex; align-items:center; justify-content:center; font-weight:800; }
.etape .t { font-weight:700; color:#1f2421; } .etape .d { color:#4a4f49; font-size:.88rem; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition-duration: .001ms !important; }
}
"""


def _template():
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Manrope, Segoe UI, sans-serif", size=12, color="#4a4f49"),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=COLORWAY,
        title=dict(font=dict(size=14, color="#1d2b27"), x=0.01, xanchor="left"),
        xaxis=dict(automargin=True, gridcolor="#f0ece2", linecolor="#cfc9b9", zeroline=False, ticks="outside", tickcolor="#cfc9b9"),
        yaxis=dict(automargin=True, gridcolor="#f0ece2", linecolor="#cfc9b9", zeroline=False),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(size=11), itemsizing="constant"),
        bargap=0.22, hovermode="closest", transition=dict(duration=500, easing="cubic-in-out"),
        hoverlabel=dict(bgcolor="#1d2b27", font=dict(color="#fff", family="Manrope, sans-serif")),
        margin=dict(l=48, r=20, t=50, b=40),
    )
    return t


def init():
    """À appeler une fois, juste après st.set_page_config."""
    pio.templates["pro"] = _template()
    pio.templates.default = "pro"
    if not getattr(st, "_pro_patched", False):      # supprime le thème Streamlit des graphiques Plotly
        orig = st.plotly_chart

        def plotly_chart(fig, *a, **k):
            k.setdefault("theme", None)
            k.setdefault("config", {"displaylogo": False})
            return orig(fig, *a, **k)
        st.plotly_chart = plotly_chart
        st._pro_patched = True
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown('<div class="brand"><div class="logo">MP</div><div><div class="name">Maintenance prédictive</div>'
                        '<div class="sub">Cloud · IA · Big Data</div></div></div>', unsafe_allow_html=True)


def hero(title, subtitle, badges):
    chips = "".join(f'<span class="badge">{k} <b>{v}</b></span>' for k, v in badges)
    st.markdown(f'<div class="hero"><div class="eyebrow"><span class="live"></span>Plateforme d\'analyse prédictive</div><h1>{title}</h1>'
                f'<p>{subtitle}</p><div class="badges">{chips}</div></div>', unsafe_allow_html=True)


STATUTS = {  # texte du tableau -> (fond, texte)
    "Fait": ("#e9f6ec", "#1e7e34"), "Surveillance normale": ("#e9f6ec", "#1e7e34"),
    "Non testé": ("#fff8e1", "#856404"), "En cours": ("#fdf1e1", "#b4570f"),
    "Inspecter sous 24 h": ("#fdecee", "#b02a37"),
}


def colorer_statuts(df, colonnes=None):
    """Renvoie un Styler : les cellules dont le texte est un statut connu reçoivent une pastille colorée."""
    def f(v):
        c = STATUTS.get(v) or (("#fdf1e1", "#b4570f") if isinstance(v, str) and v.startswith("À exécuter") else None)
        return f"background-color:{c[0]};color:{c[1]};font-weight:600" if c else ""
    cols = colonnes or [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    return df.style.map(f, subset=cols)
