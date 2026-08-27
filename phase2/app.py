# import os
# import sys
# import time
# import joblib
# import numpy as np
# import pandas as pd
# import streamlit as st

# from sklearn.cluster import KMeans
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import silhouette_score


# # ============================================================
# # PROJECT PATH
# # ============================================================

# PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, PROJECT_ROOT)


# # ============================================================
# # EXISTING DATASET DOCTOR BACKEND (untouched)
# # ============================================================

# from phase2.feature_extractor import (
#     FEATURE_NAMES,
#     extract_finance_features
# )


# # ============================================================
# # MODEL FILES
# # ============================================================

# QUALITY_MODEL_FILE = os.path.join(PROJECT_ROOT, "phase2_models", "finance_quality_model.pkl")
# ISSUE_MODEL_FILE = os.path.join(PROJECT_ROOT, "phase2_models", "finance_issue_classifier.pkl")


# # ============================================================
# # PAGE CONFIG  — no sidebar anywhere in this app
# # ============================================================

# st.set_page_config(
#     page_title="Dataset Doctor",
#     page_icon="✦",
#     layout="wide",
# )


# # ============================================================
# # SESSION STATE DEFAULTS
# # ============================================================

# if "diagnosed" not in st.session_state:
#     st.session_state["diagnosed"] = False

# if "last_summary" not in st.session_state:
#     st.session_state["last_summary"] = None


# # ============================================================
# # DESIGN SYSTEM
# # ============================================================

# st.markdown(
#     """
#     <style>

#     @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

#     :root {
#         --bg: #050;
#         --panel: #12141d;
#         --text: #f6f7fb;
#         --muted: #a3a9b8;
#         --muted2: #7c8293;
#         --line: rgba(255,255,255,.12);
#         --line-soft: rgba(255,255,255,.07);

#         --accent: #d7ff4f;
#         --accent2: #7dfad1;
#         --accent-grad: linear-gradient(135deg, #d7ff4f 0%, #8dff9c 55%, #7dfad1 100%);

#         --violet: #a78bfa;
#         --danger: #ff7474;
#         --danger-soft: rgba(255,107,107,.07);
#         --success: #69e6a5;
#         --success-soft: rgba(105,230,165,.08);
#         --blue: #8fb2ff;
#         --blue-soft: rgba(143,178,255,.08);

#         --shadow-glow: 0 0 40px rgba(215,255,79,.10);
#         --radius-lg: 26px;
#         --radius-md: 18px;
#         --radius-sm: 12px;
#     }

#     html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

#     .stApp {
#         background:
#             radial-gradient(circle at 8% 0%, rgba(215,255,79,.10), transparent 32%),
#             radial-gradient(circle at 92% 12%, rgba(167,139,250,.16), transparent 34%),
#             radial-gradient(circle at 50% 100%, rgba(125,250,209,.07), transparent 42%),
#             linear-gradient(180deg, #05060a, #0a0b11 45%, #05060a);
#         background-size: 200% 200%, 200% 200%, 200% 200%, 100% 100%;
#         animation: drift 26s ease-in-out infinite;
#         color: var(--text);
#     }

#     @keyframes drift {
#         0%   { background-position: 0% 0%, 100% 0%, 50% 100%, 0 0; }
#         50%  { background-position: 18% 8%, 82% 18%, 42% 92%, 0 0; }
#         100% { background-position: 0% 0%, 100% 0%, 50% 100%, 0 0; }
#     }

#     /* No sidebar is used anywhere — this hides the empty collapse
#        control Streamlit otherwise reserves space for. */
#     [data-testid="collapsedControl"] { display: none !important; }
#     section[data-testid="stSidebar"] { display: none !important; }

#     .block-container { max-width: 1240px; padding-top: 1rem; padding-bottom: 7rem; }

#     #MainMenu { visibility: hidden; }
#     footer { visibility: hidden; }
#     header { background: transparent !important; }

#     ::selection { background: var(--accent); color: #090a0c; }

#     .stApp::before {
#         content: "";
#         position: fixed;
#         inset: 0;
#         pointer-events: none;
#         z-index: 0;
#         background-image: radial-gradient(rgba(255,255,255,.025) 1px, transparent 1px);
#         background-size: 3px 3px;
#         opacity: .5;
#     }

#     ::-webkit-scrollbar { width: 10px; height: 10px; }
#     ::-webkit-scrollbar-track { background: transparent; }
#     ::-webkit-scrollbar-thumb { background: rgba(215,255,79,.25); border-radius: 10px; }
#     ::-webkit-scrollbar-thumb:hover { background: rgba(215,255,79,.45); }

#     h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text) !important; }
#     .hero-title, .section-title { font-family: 'Space Grotesk', sans-serif; letter-spacing: -.065em; }

#     /* ================= NAV ================= */

#     .nav {
#         display: flex;
#         justify-content: space-between;
#         align-items: center;
#         padding: 12px 22px;
#         margin-bottom: 18px;
#         border-radius: 999px;
#         border: 1px solid var(--line-soft);
#         background: rgba(255,255,255,.025);
#         backdrop-filter: blur(14px);
#         box-shadow: 0 8px 30px rgba(0,0,0,.25);
#     }

#     .brand { display: flex; align-items: center; gap: 11px; font-family: 'Space Grotesk'; font-weight: 700; font-size: 15px; letter-spacing: -.02em; }

#     .brand-mark {
#         width: 36px; height: 36px; border-radius: 11px;
#         display: grid; place-items: center;
#         background: var(--accent-grad); color: #090a0c; font-weight: 800;
#         box-shadow: 0 0 25px rgba(215,255,79,.35);
#     }

#     .nav-pill {
#         border: 1px solid var(--line); border-radius: 999px; padding: 8px 16px;
#         color: #d7dbe2; font-size: 10px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
#         background: linear-gradient(90deg, rgba(215,255,79,.06), rgba(167,139,250,.08));
#     }

#     /* ================= INLINE STEP BAR (replaces sidebar) ================= */

#     .steps-bar {
#         display: flex;
#         gap: 10px;
#         margin-bottom: 34px;
#         flex-wrap: wrap;
#     }

#     .step-chip {
#         flex: 1;
#         min-width: 210px;
#         display: flex;
#         align-items: center;
#         gap: 12px;
#         padding: 13px 16px;
#         border-radius: var(--radius-md);
#         border: 1px solid var(--line);
#         background: rgba(255,255,255,.025);
#         backdrop-filter: blur(8px);
#         transition: border-color .25s ease, background .25s ease;
#     }

#     .step-chip.done { border-color: rgba(215,255,79,.35); background: rgba(215,255,79,.05); }
#     .step-chip.active { border-color: rgba(167,139,250,.4); background: rgba(167,139,250,.06); }

#     .step-chip-dot {
#         width: 26px; height: 26px; border-radius: 50%;
#         display: grid; place-items: center;
#         font-family: 'Space Grotesk'; font-size: 11px; font-weight: 700;
#         border: 1px solid var(--line); color: var(--muted); flex-shrink: 0;
#     }

#     .step-chip.done .step-chip-dot { background: var(--accent-grad); border-color: transparent; color: #090a0c; box-shadow: 0 0 12px rgba(215,255,79,.5); }
#     .step-chip.active .step-chip-dot { border-color: var(--violet); color: var(--violet); }

#     .step-chip-title { font-family: 'Space Grotesk'; font-size: 13px; font-weight: 600; color: var(--text); }
#     .step-chip-desc { color: var(--muted2); font-size: 11px; margin-top: 1px; }

#     /* ================= HERO ================= */

#     .hero { min-height: 440px; display: flex; flex-direction: column; justify-content: center; position: relative; overflow: hidden; padding: 50px 8px 34px; }

#     .hero:after {
#         content: ""; position: absolute; width: 520px; height: 520px; right: -180px; top: -60px;
#         border: 1px solid rgba(215,255,79,.16); border-radius: 50%;
#         box-shadow: 0 0 0 80px rgba(215,255,79,.025), 0 0 0 160px rgba(167,139,250,.02);
#         animation: float 13s ease-in-out infinite; pointer-events: none;
#     }

#     .hero:before {
#         content: ""; position: absolute; width: 340px; height: 340px; left: -140px; bottom: -120px;
#         border-radius: 50%; background: radial-gradient(circle, rgba(125,250,209,.14), transparent 70%);
#         filter: blur(20px); animation: float 15s ease-in-out infinite reverse; pointer-events: none;
#     }

#     .kicker { display: inline-flex; align-items: center; gap: 8px; color: var(--accent); text-transform: uppercase; letter-spacing: .18em; font-size: 10.5px; font-weight: 700; }
#     .kicker::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }

#     .hero-title { font-size: clamp(44px, 6.6vw, 92px); line-height: .94; margin: 16px 0; max-width: 900px; position: relative; z-index: 1; font-weight: 700; }
#     .hero-title span { background: var(--accent-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }

#     .hero-copy { color: var(--muted); font-size: 17px; line-height: 1.75; max-width: 640px; margin-top: 20px; position: relative; z-index: 1; }

#     .hero-cta-row { display: flex; align-items: center; gap: 18px; margin-top: 32px; position: relative; z-index: 1; flex-wrap: wrap; }

#     .hero-cta {
#         display: inline-flex; align-items: center; gap: 10px;
#         background: var(--accent-grad); color: #090a0c !important; text-decoration: none !important;
#         font-family: 'Space Grotesk'; font-weight: 700; font-size: 14.5px;
#         padding: 15px 26px; border-radius: var(--radius-sm);
#         box-shadow: 0 10px 30px rgba(215,255,79,.25);
#         transition: transform .22s ease, box-shadow .22s ease;
#     }

#     .hero-cta:hover { transform: translateY(-3px); box-shadow: 0 16px 40px rgba(215,255,79,.35); }

#     .pills { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 30px; position: relative; z-index: 1; }

#     .pill { border: 1px solid var(--line); background: rgba(255,255,255,.03); backdrop-filter: blur(8px); border-radius: 999px; padding: 9px 16px; font-size: 12.5px; color: #d3d7de; transition: border-color .2s ease, transform .2s ease; }
#     .pill:hover { border-color: rgba(215,255,79,.4); transform: translateY(-2px); }
#     .pill b { color: var(--accent); font-weight: 700; }

#     /* ================= TIMELINE ================= */

#     .timeline-wrap { position: relative; margin-top: 6px; }
#     .timeline-line { position: absolute; top: 26px; left: 6%; right: 6%; height: 1px; background: linear-gradient(90deg, transparent, rgba(215,255,79,.35), rgba(167,139,250,.35), transparent); z-index: 0; }

#     /* ================= SECTIONS ================= */

#     .section { margin-top: 62px; margin-bottom: 20px; }
#     .section-title { font-size: 38px; line-height: 1.05; margin: 10px 0 10px; font-weight: 700; }
#     .copy { color: var(--muted); line-height: 1.7; font-size: 15px; }

#     /* ================= CARDS ================= */

#     .card {
#         background: linear-gradient(150deg, rgba(255,255,255,.06), rgba(255,255,255,.015));
#         border: 1px solid var(--line); border-radius: var(--radius-lg); padding: 26px; height: 100%;
#         backdrop-filter: blur(10px);
#         transition: transform .28s cubic-bezier(.2,.8,.2,1), border-color .28s ease, box-shadow .28s ease;
#     }

#     .card:hover { transform: translateY(-6px); border-color: rgba(215,255,79,.35); box-shadow: 0 18px 40px rgba(0,0,0,.35), var(--shadow-glow); }

#     .step-badge {
#         width: 42px; height: 42px; border-radius: 50%; display: grid; place-items: center;
#         font-family: 'Space Grotesk'; font-weight: 700; font-size: 14px; background: #0a0b11;
#         border: 1px solid rgba(215,255,79,.4); color: var(--accent); margin-bottom: 14px;
#         box-shadow: 0 0 18px rgba(215,255,79,.12);
#     }

#     .card-title { font-family: 'Space Grotesk'; font-size: 21px; font-weight: 600; margin-bottom: 9px; }
#     .card-copy { color: var(--muted); line-height: 1.7; font-size: 14px; }

#     /* ================= WORKFLOW PANEL ================= */

#     .workflow-panel { border: 1px solid var(--line); border-radius: var(--radius-lg); padding: 30px; background: linear-gradient(160deg, rgba(255,255,255,.035), rgba(255,255,255,.01)); backdrop-filter: blur(10px); margin-top: 18px; }
#     .workflow-subtitle { font-family: 'Space Grotesk'; font-size: 18px; font-weight: 600; margin-bottom: 4px; color: var(--text); }
#     .workflow-hint { color: var(--muted2); font-size: 12.5px; margin-bottom: 16px; }

#     /* ================= UPLOAD ================= */

#     .upload-wrap {
#         padding: 34px; border: 1px dashed rgba(215,255,79,.35); border-radius: var(--radius-lg);
#         background: radial-gradient(circle at 20% 20%, rgba(215,255,79,.06), transparent 60%), rgba(215,255,79,.02);
#         margin-top: 20px; text-align: center; transition: border-color .25s ease;
#     }

#     .upload-wrap:hover { border-color: rgba(215,255,79,.55); }

#     [data-testid="stFileUploaderDropzone"] {
#         border-radius: var(--radius-md) !important; background: rgba(255,255,255,.03) !important;
#         border: 1px dashed rgba(255,255,255,.18) !important; transition: border-color .2s ease, background .2s ease;
#     }

#     [data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(215,255,79,.45) !important; background: rgba(215,255,79,.03) !important; }

#     /* ================= RESULT ================= */

#     .result {
#         background: radial-gradient(circle at 50% 15%, rgba(215,255,79,.16), transparent 48%), linear-gradient(150deg, rgba(255,255,255,.06), rgba(255,255,255,.015));
#         border: 1px solid rgba(215,255,79,.22); border-radius: 30px; padding: 42px; text-align: center; min-height: 250px;
#         display: flex; flex-direction: column; justify-content: center; align-items: center;
#         box-shadow: 0 20px 60px rgba(0,0,0,.35), var(--shadow-glow);
#     }

#     .score { font-family: 'Space Grotesk'; font-size: 84px; line-height: .9; letter-spacing: -.07em; font-weight: 700; background: var(--accent-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
#     .score-label { color: #dfe3e9; margin-top: 12px; font-size: 11.5px; letter-spacing: .12em; font-weight: 600; }
#     .quality-level { color: var(--muted); margin-top: 12px; font-size: 14.5px; padding: 6px 16px; border: 1px solid var(--line); border-radius: 999px; background: rgba(255,255,255,.03); }

#     /* ================= ISSUE / ML CARDS ================= */

#     .issue { border: 1px solid var(--line); background: rgba(255,255,255,.03); border-radius: var(--radius-md); padding: 18px; min-height: 128px; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; }
#     .issue:hover { transform: translateY(-3px); box-shadow: 0 12px 26px rgba(0,0,0,.3); }
#     .issue.bad { border-color: rgba(255,107,107,.35); background: var(--danger-soft); }
#     .issue.good { border-color: rgba(105,230,165,.28); background: var(--success-soft); }

#     .issue-name { font-size: 12px; color: #c1c6cf; line-height: 1.4; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
#     .issue-status { font-family: 'Space Grotesk'; font-size: 17px; font-weight: 600; margin-top: 11px; }
#     .issue-value { color: #8b909b; font-size: 11.5px; margin-top: 8px; }

#     .ml-card { border: 1px solid rgba(143,178,255,.22); background: var(--blue-soft); border-radius: var(--radius-md); padding: 18px; min-height: 128px; transition: transform .2s ease, box-shadow .2s ease; }
#     .ml-card:hover { transform: translateY(-3px); box-shadow: 0 12px 26px rgba(0,0,0,.3); }
#     .ml-card.predicted { border-color: rgba(255,107,107,.32); background: var(--danger-soft); }
#     .ml-label { color: var(--blue); font-size: 9.5px; text-transform: uppercase; letter-spacing: .14em; font-weight: 700; }

#     /* ================= SCAN ================= */

#     .scan { border: 1px solid rgba(215,255,79,.25); border-radius: var(--radius-lg); padding: 26px; background: linear-gradient(120deg, rgba(215,255,79,.05), rgba(167,139,250,.05)); margin-top: 22px; text-align: center; }
#     .scan-line { height: 3px; border-radius: 3px; background: linear-gradient(90deg, transparent, var(--accent), var(--accent2), transparent); animation: scan 1.4s ease-in-out infinite; }
#     .scan-text { margin-top: 14px; color: #e3e7ec; font-family: 'Space Grotesk'; font-size: 14.5px; }
#     .scan-steps { display: flex; justify-content: center; gap: 22px; margin-top: 16px; flex-wrap: wrap; }
#     .scan-step { font-size: 11.5px; color: var(--muted2); font-family: 'Space Grotesk'; }
#     .scan-step.on { color: var(--accent); }

#     /* ================= BUTTONS ================= */

#     .stButton > button {
#         border-radius: var(--radius-sm) !important; background: var(--accent-grad) !important; background-size: 180% 180% !important;
#         color: #090a0c !important; border: 0 !important; font-weight: 700 !important; font-size: 14.5px !important; min-height: 48px !important;
#         box-shadow: 0 6px 24px rgba(215,255,79,.18);
#         transition: transform .22s ease, box-shadow .22s ease, background-position .4s ease !important;
#     }

#     .stButton > button:hover { transform: translateY(-3px); background-position: 100% 100% !important; box-shadow: 0 14px 36px rgba(215,255,79,.28); }
#     .stButton > button:active { transform: translateY(-1px); }

#     .stDownloadButton > button {
#         border-radius: var(--radius-sm) !important; background: rgba(255,255,255,.04) !important; color: var(--text) !important;
#         border: 1px solid var(--line) !important; font-weight: 700 !important; min-height: 48px !important;
#         transition: border-color .2s ease, transform .2s ease, background .2s ease !important;
#     }

#     .stDownloadButton > button:hover { border-color: rgba(215,255,79,.45) !important; background: rgba(215,255,79,.06) !important; transform: translateY(-2px); }

#     /* ================= TABS ================= */

#     .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line-soft); margin-bottom: 22px; }
#     .stTabs [data-baseweb="tab"] { border-radius: 999px 999px 0 0; background: rgba(255,255,255,.02); padding: 10px 18px; color: var(--muted); font-weight: 600; font-size: 13.5px; border: 1px solid transparent; }
#     .stTabs [aria-selected="true"] { background: rgba(215,255,79,.08) !important; color: var(--accent) !important; border: 1px solid rgba(215,255,79,.3) !important; border-bottom: 1px solid transparent !important; }

#     /* ================= RADIO / SELECT ================= */

#     div[data-baseweb="select"] > div { background: rgba(255,255,255,.04) !important; border: 1px solid rgba(255,255,255,.14) !important; border-radius: var(--radius-sm) !important; transition: border-color .2s ease; }
#     div[data-baseweb="select"] > div:hover { border-color: rgba(215,255,79,.4) !important; }

#     div[role="radiogroup"] label { border: 1px solid var(--line); background: rgba(255,255,255,.025); padding: 6px 14px; border-radius: 999px; margin-right: 6px; transition: border-color .2s ease, background .2s ease; }
#     div[role="radiogroup"] label:hover { border-color: rgba(215,255,79,.4); background: rgba(215,255,79,.05); }

#     /* ================= METRICS ================= */

#     [data-testid="stMetric"] { background: linear-gradient(150deg, rgba(255,255,255,.05), rgba(255,255,255,.015)); border: 1px solid var(--line); border-radius: var(--radius-md); padding: 16px; transition: transform .2s ease, border-color .2s ease; }
#     [data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: rgba(215,255,79,.28); }
#     [data-testid="stMetricValue"] { font-family: 'Space Grotesk'; color: var(--accent) !important; }

#     /* ================= TABLE / EXPANDER / ALERTS ================= */

#     [data-testid="stDataFrame"] { border-radius: var(--radius-md); overflow: hidden; border: 1px solid var(--line); }

#     .info-box { background: linear-gradient(120deg, rgba(167,139,250,.06), rgba(215,255,79,.04)); border: 1px solid var(--line); border-radius: var(--radius-md); padding: 20px 22px; color: var(--muted); font-size: 13.5px; line-height: 1.7; }

#     div[data-testid="stAlert"] { border-radius: var(--radius-md) !important; backdrop-filter: blur(8px); }
#     details { border: 1px solid var(--line) !important; border-radius: var(--radius-md) !important; background: rgba(255,255,255,.02) !important; }

#     /* ================= FOOTER ================= */

#     .footer { margin-top: 90px; padding: 22px 4px 0; border-top: 1px solid var(--line); display: flex; justify-content: space-between; color: var(--muted2); font-size: 11px; letter-spacing: .05em; flex-wrap: wrap; gap: 8px; }

#     /* ================= ANIMATIONS ================= */

#     @keyframes float { 0%, 100% { transform: translate(0); } 50% { transform: translate(-25px,20px) rotate(7deg); } }
#     @keyframes scan { 0% { opacity: .25; transform: translateX(-12%); } 50% { opacity: 1; transform: translateX(0); } 100% { opacity: .25; transform: translateX(12%); } }
#     @keyframes fadeInUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }

#     .section, .card, .result, .issue, .ml-card, .upload-wrap, .workflow-panel, .steps-bar { animation: fadeInUp .5s ease both; }

#     /* ================= MOBILE ================= */

#     @media (max-width: 768px) {
#         .hero { min-height: 380px; padding: 32px 4px 18px; }
#         .hero-title { font-size: 46px; }
#         .section-title { font-size: 26px; }
#         .score { font-size: 58px; }
#         .footer { flex-direction: column; gap: 8px; }
#         .nav { flex-direction: column; gap: 10px; border-radius: 20px; }
#         .timeline-line { display: none; }
#         .step-chip { min-width: 100%; }
#     }

#     </style>
#     """,
#     unsafe_allow_html=True
# )


# # ============================================================
# # CONSTANTS
# # ============================================================

# ISSUES = {
#     "missing_values": "Missing Values",
#     "duplicates": "Duplicates",
#     "outliers": "Outliers",
#     "categorical_inconsistency": "Categorical Inconsistency",
#     "class_imbalance": "Class Imbalance",
# }


# # ============================================================
# # MODEL LOADING  (cached — loaded once)
# # ============================================================

# @st.cache_resource
# def load_models():
#     quality_bundle = joblib.load(QUALITY_MODEL_FILE)
#     issue_bundle = joblib.load(ISSUE_MODEL_FILE)
#     return quality_bundle["model"], issue_bundle["model"]


# # ============================================================
# # CSV LOADING
# # ============================================================

# def load_csv(file):
#     encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
#     for encoding in encodings:
#         try:
#             file.seek(0)
#             return pd.read_csv(file, encoding=encoding), encoding
#         except UnicodeDecodeError:
#             continue
#     raise ValueError("Could not decode the CSV file.")


# # ============================================================
# # TASK VALIDATION
# # ============================================================

# def validate_task_target(df, task, target):
#     if task == "EDA / Exploratory":
#         return True, ""

#     if task == "Clustering":
#         return True, ""

#     if target is None:
#         return False, "Please select a target column."

#     if target not in df.columns:
#         return False, "Selected target column does not exist."

#     if task == "Classification":
#         unique_values = df[target].dropna().nunique()
#         if unique_values < 2:
#             return False, "Classification requires at least two target classes."

#     if task == "Regression":
#         if not pd.api.types.is_numeric_dtype(df[target]):
#             return False, "Regression requires a numerical target column."

#     return True, ""


# # ============================================================
# # QUALITY LEVEL
# # ============================================================

# def quality_level(score):
#     if score >= 80:
#         return "High"
#     if score >= 60:
#         return "Moderate"
#     return "Low"


# # ============================================================
# # DIRECT STATISTICAL EVIDENCE
# # ============================================================

# def build_evidence(features, task):
#     evidence = {
#         "missing_values": features["missing_rate"] > 0,
#         "duplicates": features["duplicate_rate"] > 0,
#         "outliers": features["outlier_rate"] > 0.01,
#         "categorical_inconsistency": features["categorical_inconsistency_ratio"] > 0,
#         "class_imbalance": False,
#     }

#     if task == "Classification":
#         evidence["class_imbalance"] = (
#             features["target_class_count"] >= 2
#             and features["class_imbalance_ratio"] < 0.5
#         )

#     return evidence


# # ============================================================
# # RECOMMENDATIONS
# # ============================================================

# def build_recommendations(features, task):
#     recommendations = []

#     missing_cells = int(features["missing_rate"] * features["rows"] * features["columns"])

#     if features["missing_rate"] > 0:
#         recommendations.append(
#             f"Investigate missing values — {missing_cells:,} cells are missing "
#             f"({features['missing_rate'] * 100:.2f}% of all cells)."
#         )

#     if features["duplicate_rate"] > 0:
#         duplicate_rows = int(features["duplicate_rate"] * features["rows"])
#         recommendations.append(f"Review duplicate rows — {duplicate_rows:,} duplicate rows were detected.")

#     if features["outlier_rate"] > 0.01:
#         recommendations.append(
#             f"Inspect extreme numerical values — estimated outlier rate is {features['outlier_rate'] * 100:.2f}%."
#         )

#     if features["categorical_inconsistency_ratio"] > 0:
#         recommendations.append("Standardize categorical values before downstream modeling.")

#     if task == "Classification" and features["class_imbalance_ratio"] < 0.5:
#         recommendations.append(
#             "Review the target-class distribution and consider stratified splitting, class weights, or resampling."
#         )

#     if not recommendations:
#         recommendations.append("No major structural quality concerns were detected.")

#     return recommendations


# # ============================================================
# # CLUSTERING
# # ============================================================

# def run_clustering(df, n_clusters):
#     numeric_df = df.select_dtypes(include=np.number).copy()

#     if numeric_df.empty:
#         return None, "No numerical columns are available for clustering."

#     numeric_df = numeric_df.dropna(axis=1, how="all")

#     if numeric_df.empty:
#         return None, "No usable numerical columns remain."

#     numeric_df = numeric_df.fillna(numeric_df.median())
#     numeric_df = numeric_df.loc[:, numeric_df.nunique() > 1]

#     if numeric_df.empty:
#         return None, "The numerical features do not contain enough variation for clustering."

#     if len(numeric_df) <= n_clusters:
#         return None, "The dataset is too small for the selected number of clusters."

#     scaler = StandardScaler()
#     X = scaler.fit_transform(numeric_df)

#     model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#     labels = model.fit_predict(X)
#     silhouette = silhouette_score(X, labels)

#     output = df.copy()
#     output["Dataset_Doctor_Cluster"] = labels + 1

#     counts = pd.Series(labels + 1).value_counts().sort_index()

#     return {
#         "output": output,
#         "numeric_columns": list(numeric_df.columns),
#         "silhouette": float(silhouette),
#         "counts": counts,
#     }, None


# # ============================================================
# # NAV
# # ============================================================

# st.markdown(
#     """
#     <div class="nav">
#         <div class="brand">
#             <div class="brand-mark">✦</div>
#             DATASET DOCTOR
#         </div>
#         <div class="nav-pill">DATA QUALITY INTELLIGENCE · ML POWERED</div>
#     </div>
#     """,
#     unsafe_allow_html=True
# )


# # ============================================================
# # INLINE STEP BAR — replaces the sidebar. Purely a status
# # readout; does not alter backend flow or state.
# # ============================================================

# uploaded_probe = st.session_state.get("_uploaded_flag", False)
# step2_done = st.session_state["diagnosed"]

# summary = st.session_state["last_summary"]

# step1_cls = "done" if uploaded_probe else "active"
# step2_cls = "done" if step2_done else ("active" if uploaded_probe else "")
# step3_cls = "done" if step2_done else ""

# st.markdown(
#     f"""
#     <div class="steps-bar">

#         <div class="step-chip {step1_cls}">
#             <div class="step-chip-dot">1</div>
#             <div>
#                 <div class="step-chip-title">Upload</div>
#                 <div class="step-chip-desc">Bring in a CSV dataset</div>
#             </div>
#         </div>

#         <div class="step-chip {step2_cls}">
#             <div class="step-chip-dot">2</div>
#             <div>
#                 <div class="step-chip-title">Configure</div>
#                 <div class="step-chip-desc">Task, target, or cluster count</div>
#             </div>
#         </div>

#         <div class="step-chip {step3_cls}">
#             <div class="step-chip-dot">3</div>
#             <div>
#                 <div class="step-chip-title">Diagnose</div>
#                 <div class="step-chip-desc">
#                     {"Score: " + summary["headline"] if summary else "Run the ML-powered analysis"}
#                 </div>
#             </div>
#         </div>

#     </div>
#     """,
#     unsafe_allow_html=True
# )


# # ============================================================
# # HERO
# # ============================================================

# st.markdown(
#     """
#     <div class="hero">

#         <div class="kicker">Dataset intelligence</div>

#         <div class="hero-title">
#             Your dataset<br>
#             deserves a <span>diagnosis.</span>
#         </div>

#         <div class="hero-copy">
#             Turn raw datasets into an interpretable quality audit using
#             engineered statistical features, Random Forest models, issue
#             detection and actionable recommendations.
#         </div>

#         <div class="hero-cta-row">
#             <a class="hero-cta" href="#upload-section">Start Diagnosis →</a>
#         </div>

#         <div class="pills">
#             <div class="pill"><b>32</b> engineered features</div>
#             <div class="pill"><b>5</b> issue categories</div>
#             <div class="pill"><b>2</b> ML models</div>
#             <div class="pill"><b>100</b> point quality scale</div>
#         </div>

#     </div>
#     """,
#     unsafe_allow_html=True
# )


# # ============================================================
# # HOW IT WORKS
# # ============================================================

# st.markdown(
#     """
#     <div class="section">
#         <div class="kicker">Under the hood</div>
#         <div class="section-title">Not just another CSV viewer.</div>
#         <div class="copy">
#             Dataset Doctor exposes the reasoning behind the diagnosis
#             instead of hiding everything behind one number.
#         </div>
#     </div>
#     <div class="timeline-wrap"><div class="timeline-line"></div></div>
#     """,
#     unsafe_allow_html=True
# )

# a, b, c = st.columns(3)

# steps = [
#     (a, "01", "Profile",
#      "Rows, columns, missingness, duplicates, numerical behavior and "
#      "categorical structure are transformed into the engineered feature representation."),
#     (b, "02", "Diagnose",
#      "The trained Random Forest quality model estimates dataset quality "
#      "while the multi-output classifier evaluates five quality issue categories."),
#     (c, "03", "Explain",
#      "Direct statistical evidence, ML predictions and recommendations are "
#      "deliberately separated so the diagnosis remains interpretable."),
# ]

# for column, number, title, description in steps:
#     with column:
#         st.markdown(
#             f"""
#             <div class="card">
#                 <div class="step-badge">{number}</div>
#                 <div class="card-title">{title}</div>
#                 <div class="card-copy">{description}</div>
#             </div>
#             """,
#             unsafe_allow_html=True
#         )


# # ============================================================
# # WORKFLOW HEADER / UPLOAD
# # ============================================================

# st.markdown(
#     """
#     <div class="section" id="upload-section">
#         <div class="kicker">Your workflow</div>
#         <div class="section-title">Bring the data, set the context.</div>
#         <div class="copy">
#             Upload a CSV, tell Dataset Doctor what you're building, and run the diagnosis.
#         </div>
#     </div>
#     """,
#     unsafe_allow_html=True
# )

# uploaded = st.file_uploader("Drop your CSV here", type=["csv"], label_visibility="collapsed")
# st.session_state["_uploaded_flag"] = uploaded is not None

# if uploaded is None:
#     st.markdown(
#         """
#         <div class="upload-wrap">
#             <div class="card-title">Drop a CSV to begin</div>
#             <div class="copy">Loan data · credit data · banking data · customer data · financial datasets</div>
#         </div>
#         """,
#         unsafe_allow_html=True
#     )

# else:

#     # ========================================================
#     # LOAD
#     # ========================================================

#     try:
#         df, encoding = load_csv(uploaded)
#     except Exception as error:
#         st.error(f"Could not read this CSV: {error}")
#         st.stop()

#     st.success(f"{uploaded.name} loaded · {len(df):,} rows · {len(df.columns):,} columns · {encoding}")

#     # ========================================================
#     # WORKFLOW PANEL
#     # ========================================================

#     left, right = st.columns([1.05, 1], gap="large")

#     with left:
#         st.markdown(
#             """
#             <div class="workflow-panel">
#                 <div class="workflow-subtitle">📁 Dataset snapshot</div>
#                 <div class="workflow-hint">Quick stats and a peek at the raw rows.</div>
#             """,
#             unsafe_allow_html=True
#         )

#         x1, x2 = st.columns(2)
#         x3, x4 = st.columns(2)

#         x1.metric("Rows", f"{len(df):,}")
#         x2.metric("Columns", f"{len(df.columns):,}")
#         x3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
#         x4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

#         with st.expander("Preview uploaded dataset", expanded=False):
#             st.dataframe(df.head(12), use_container_width=True, hide_index=True)

#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown(
#             """
#             <div class="workflow-panel">
#                 <div class="workflow-subtitle">🎯 Analysis context</div>
#                 <div class="workflow-hint">Tell the doctor what kind of ML problem this is for.</div>
#             """,
#             unsafe_allow_html=True
#         )

#         task = st.radio(
#             "Analysis type",
#             ["EDA / Exploratory", "Classification", "Regression", "Clustering"],
#             horizontal=True,
#             label_visibility="collapsed"
#         )

#         target = None

#         if task in ["Classification", "Regression"]:
#             target = st.selectbox(
#                 "Target column",
#                 options=["Select a target column..."] + list(df.columns),
#             )
#             if target == "Select a target column...":
#                 target = None

#         n_clusters = 3

#         if task == "Clustering":
#             st.markdown(
#                 """
#                 <div class="info-box" style="margin-top:8px;">
#                     <strong style="color:#f5f6f8;">Exploratory clustering</strong><br><br>
#                     Dataset Doctor will run K-Means on the available numerical features
#                     and report a silhouette score.<br><br>
#                     This is an independent exploratory analysis. It is
#                     <strong style="color:#f5f6f8;">not</strong> presented as a prediction
#                     from the trained Dataset Doctor issue classifier.
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )
#             n_clusters = st.slider("Number of clusters", min_value=2, max_value=8, value=3)

#         q1, q2 = st.columns(2)
#         q1.metric("Selected task", task)
#         q2.metric("Target", target if target else "None")

#         st.markdown("</div>", unsafe_allow_html=True)

#     # ========================================================
#     # VALIDATE
#     # ========================================================

#     valid, validation_message = validate_task_target(df, task, target)

#     if not valid:
#         st.warning(validation_message)

#     # ========================================================
#     # RUN
#     # ========================================================

#     st.write("")

#     if st.button("✦ Run full diagnosis", use_container_width=True, type="primary"):

#         if not valid:
#             st.warning(validation_message)
#             st.stop()

#         # ====================================================
#         # CLUSTERING
#         # ====================================================

#         if task == "Clustering":

#             scan = st.empty()
#             scan.markdown(
#                 """
#                 <div class="scan">
#                     <div class="scan-line"></div>
#                     <div class="scan-text">Scaling numerical features · fitting K-Means · calculating cluster separation</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )

#             time.sleep(0.5)

#             clustering, error = run_clustering(df, n_clusters)
#             scan.empty()

#             if error:
#                 st.error(error)
#                 st.stop()

#             st.markdown(
#                 """
#                 <div class="section">
#                     <div class="kicker">Exploratory analysis complete</div>
#                     <div class="section-title">Patterns found without labels.</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )

#             st.session_state["diagnosed"] = True
#             st.session_state["last_summary"] = {
#                 "headline": f"{clustering['silhouette']:.2f}",
#                 "name": uploaded.name,
#                 "task": "Clustering",
#                 "rows": f"{len(df):,}",
#             }

#             tab_overview, tab_table, tab_data = st.tabs(["📊 Overview", "🧩 Cluster Table", "🗂 Clustered Data"])

#             with tab_overview:
#                 c1, c2, c3 = st.columns(3)
#                 c1.metric("Rows", f"{len(df):,}")
#                 c2.metric("Numerical features", len(clustering["numeric_columns"]))
#                 c3.metric("Silhouette score", f"{clustering['silhouette']:.3f}")

#             with tab_table:
#                 counts = clustering["counts"]
#                 cluster_table = pd.DataFrame({
#                     "Cluster": [f"Cluster {i}" for i in counts.index],
#                     "Rows": [int(value) for value in counts.values],
#                     "Share": [f"{value / len(df) * 100:.1f}%" for value in counts.values],
#                 })
#                 st.dataframe(cluster_table, use_container_width=True, hide_index=True)

#             with tab_data:
#                 st.dataframe(clustering["output"].head(100), use_container_width=True, hide_index=True)

#         # ====================================================
#         # DATASET DOCTOR (quality + issue models)
#         # ====================================================

#         else:

#             scan = st.empty()
#             scan.markdown(
#                 """
#                 <div class="scan">
#                     <div class="scan-line"></div>
#                     <div class="scan-text">Profiling structure · extracting engineered features · running ML diagnostics</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )

#             time.sleep(0.6)

#             try:
#                 quality_model, issue_model = load_models()

#                 features = extract_finance_features(df, task=task, target=target)

#                 X = pd.DataFrame(
#                     [[features[name] for name in FEATURE_NAMES]],
#                     columns=FEATURE_NAMES
#                 )

#                 score = float(np.clip(quality_model.predict(X)[0], 0, 100))

#                 prediction = np.asarray(issue_model.predict(X)[0]).astype(int)

#                 ml_predictions = {
#                     name: bool(prediction[index])
#                     for index, name in enumerate(ISSUES)
#                 }

#                 if task != "Classification":
#                     ml_predictions["class_imbalance"] = False

#                 evidence = build_evidence(features, task)
#                 recommendations = build_recommendations(features, task)

#             except Exception as error:
#                 scan.empty()
#                 st.error(f"Analysis failed: {error}")
#                 st.exception(error)
#                 st.stop()

#             scan.empty()

#             st.session_state["diagnosed"] = True
#             st.session_state["last_summary"] = {
#                 "headline": f"{score:.1f}",
#                 "name": uploaded.name,
#                 "task": task,
#                 "rows": f"{len(df):,}",
#             }

#             st.markdown(
#                 """
#                 <div class="section">
#                     <div class="kicker">Diagnosis complete</div>
#                     <div class="section-title">Here is what we found.</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )

#             actual_missing = int(df.isna().sum().sum())
#             actual_duplicates = int(df.duplicated().sum())

#             (
#                 tab_overview, tab_evidence, tab_ml,
#                 tab_compare, tab_actions, tab_model,
#             ) = st.tabs([
#                 "📊 Overview", "🔍 Evidence", "🤖 ML Predictions",
#                 "⚖️ Evidence vs Model", "✅ Recommendations", "📈 Model Insights",
#             ])

#             # -------------------------------------------------
#             # OVERVIEW TAB
#             # -------------------------------------------------

#             with tab_overview:
#                 r1, r2 = st.columns([1, 2])

#                 with r1:
#                     st.markdown(
#                         f"""
#                         <div class="result">
#                             <div class="kicker">Overall diagnosis</div>
#                             <div class="score">{score:.1f}</div>
#                             <div class="score-label">/ 100 · QUALITY SCORE</div>
#                             <div class="quality-level">{quality_level(score)} quality</div>
#                         </div>
#                         """,
#                         unsafe_allow_html=True
#                     )

#                 with r2:
#                     m1, m2 = st.columns(2)
#                     m1.metric("Rows", f"{len(df):,}")
#                     m2.metric("Columns", f"{len(df.columns):,}")
#                     m1.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
#                     m2.metric("Outlier rate", f"{features['outlier_rate'] * 100:.2f}%")

#                     st.markdown(
#                         """
#                         <div class="info-box" style="margin-top:14px;">
#                             The quality score is generated by the trained Dataset Doctor
#                             Random Forest quality model from the engineered dataset feature
#                             representation.<br><br>
#                             It represents an estimate of
#                             <strong style="color:#f5f6f8;">dataset quality</strong>.
#                             It is <strong style="color:#f5f6f8;">not</strong> a direct
#                             prediction of downstream model accuracy.
#                         </div>
#                         """,
#                         unsafe_allow_html=True
#                     )

#             # -------------------------------------------------
#             # EVIDENCE TAB
#             # -------------------------------------------------

#             with tab_evidence:
#                 st.markdown(
#                     """
#                     <div class="copy" style="margin-bottom:16px;">
#                         These measurements come directly from statistical analysis of the uploaded dataset.
#                     </div>
#                     """,
#                     unsafe_allow_html=True
#                 )

#                 evidence_cards = [
#                     (
#                         "Missing Values",
#                         "issue bad" if evidence["missing_values"] else "issue good",
#                         "⚠ Detected" if evidence["missing_values"] else "✓ OK",
#                         f"{actual_missing:,} cells",
#                         f"{features['missing_rate'] * 100:.2f}% of dataset cells",
#                     ),
#                     (
#                         "Duplicates",
#                         "issue bad" if evidence["duplicates"] else "issue good",
#                         "⚠ Detected" if evidence["duplicates"] else "✓ OK",
#                         f"{actual_duplicates:,} rows",
#                         f"{features['duplicate_rate'] * 100:.2f}% of rows",
#                     ),
#                     (
#                         "Outliers",
#                         "issue bad" if evidence["outliers"] else "issue good",
#                         "⚠ Detected" if evidence["outliers"] else "✓ OK",
#                         f"{features['outlier_rate'] * 100:.2f}%",
#                         "estimated numerical outlier rate",
#                     ),
#                     (
#                         "Categorical Inconsistency",
#                         "issue bad" if evidence["categorical_inconsistency"] else "issue good",
#                         "⚠ Detected" if evidence["categorical_inconsistency"] else "✓ OK",
#                         f"{features['categorical_inconsistency_ratio'] * 100:.2f}%",
#                         "inconsistent categorical values",
#                     ),
#                     (
#                         "Class Imbalance",
#                         "issue bad" if evidence["class_imbalance"] else "issue good",
#                         ("⚠ Detected" if evidence["class_imbalance"] else "✓ OK") if task == "Classification" else "— Not evaluated",
#                         f"{features['class_imbalance_ratio']:.4f}" if task == "Classification" else "N/A",
#                         "target imbalance ratio" if task == "Classification" else "classification target not selected",
#                     ),
#                 ]

#                 evidence_columns = st.columns(5)

#                 for column, card in zip(evidence_columns, evidence_cards):
#                     name, css_class, status, value, description = card
#                     with column:
#                         st.markdown(
#                             f"""
#                             <div class="{css_class}">
#                                 <div class="issue-name">{name}</div>
#                                 <div class="issue-status">{status}</div>
#                                 <div class="issue-value">{value}</div>
#                                 <div class="issue-value">{description}</div>
#                             </div>
#                             """,
#                             unsafe_allow_html=True
#                         )

#             # -------------------------------------------------
#             # ML PREDICTIONS TAB
#             # -------------------------------------------------

#             with tab_ml:
#                 st.markdown(
#                     """
#                     <div class="info-box">
#                         The multi-output Random Forest classifier learned relationships
#                         between engineered dataset-level features and quality issue labels
#                         from its training corpus.<br><br>
#                         Therefore these values are <strong style="color:#f5f6f8;">model
#                         predictions</strong>, not direct measurements of the uploaded dataset.
#                     </div>
#                     """,
#                     unsafe_allow_html=True
#                 )

#                 st.write("")

#                 ml_columns = st.columns(5)

#                 for column, issue in zip(ml_columns, ISSUES):
#                     predicted = ml_predictions[issue]
#                     with column:
#                         st.markdown(
#                             f"""
#                             <div class="ml-card {'predicted' if predicted else ''}">
#                                 <div class="ml-label">Random Forest</div>
#                                 <div class="issue-name" style="margin-top:12px;">{ISSUES[issue]}</div>
#                                 <div class="issue-status">{"⚠ Predicted" if predicted else "✓ Not predicted"}</div>
#                             </div>
#                             """,
#                             unsafe_allow_html=True
#                         )

#             # -------------------------------------------------
#             # EVIDENCE VS ML TAB
#             # -------------------------------------------------

#             with tab_compare:
#                 st.markdown(
#                     """
#                     <div class="copy" style="margin-bottom:16px;">
#                         Statistical evidence is what we directly observe. ML output is
#                         what the classifier learned to predict.
#                     </div>
#                     """,
#                     unsafe_allow_html=True
#                 )

#                 comparison = []

#                 for issue in ISSUES:
#                     evidence_value = evidence[issue]
#                     ml_value = ml_predictions[issue]

#                     if issue == "class_imbalance" and task != "Classification":
#                         evidence_text = "Not evaluated"
#                         ml_text = "Not evaluated"
#                         agreement = "—"
#                     else:
#                         evidence_text = "Detected" if evidence_value else "Not detected"
#                         ml_text = "Predicted" if ml_value else "Not predicted"
#                         agreement = "Yes" if evidence_value == ml_value else "No"

#                     comparison.append({
#                         "Issue": ISSUES[issue],
#                         "Statistical Evidence": evidence_text,
#                         "ML Prediction": ml_text,
#                         "Agreement": agreement,
#                     })

#                 st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

#             # -------------------------------------------------
#             # RECOMMENDATIONS TAB
#             # -------------------------------------------------

#             with tab_actions:
#                 for index, recommendation in enumerate(recommendations, 1):
#                     st.markdown(
#                         f"""
#                         <div class="card" style="margin-bottom:10px; padding:17px 22px;">
#                             <div class="card-copy">
#                                 <b style="color:#d7ff4f;">{index:02d}</b>&nbsp;&nbsp;{recommendation}
#                             </div>
#                         </div>
#                         """,
#                         unsafe_allow_html=True
#                     )

#                 st.write("")

#                 report = {
#                     "dataset": uploaded.name,
#                     "rows": len(df),
#                     "columns": len(df.columns),
#                     "task": task,
#                     "target": target,
#                     "quality_score": round(score, 2),
#                     "quality_level": quality_level(score),
#                     "missing_cells": actual_missing,
#                     "missing_rate_percent": round(features["missing_rate"] * 100, 2),
#                     "duplicate_rows": actual_duplicates,
#                     "duplicate_rate_percent": round(features["duplicate_rate"] * 100, 2),
#                     "outlier_rate_percent": round(features["outlier_rate"] * 100, 2),
#                     "categorical_inconsistency_percent": round(features["categorical_inconsistency_ratio"] * 100, 2),
#                     "class_imbalance_ratio": (
#                         round(features["class_imbalance_ratio"], 4) if task == "Classification" else None
#                     ),
#                 }

#                 for issue in ISSUES:
#                     report["evidence_" + issue] = int(evidence[issue])
#                     report["ml_prediction_" + issue] = int(ml_predictions[issue])

#                 st.download_button(
#                     "↓ Download diagnosis report",
#                     pd.DataFrame([report]).to_csv(index=False),
#                     "dataset_doctor_report.csv",
#                     "text/csv",
#                     use_container_width=True
#                 )

#             # -------------------------------------------------
#             # MODEL INSIGHTS TAB
#             # -------------------------------------------------

#             with tab_model:
#                 st.markdown(
#                     """
#                     <div class="copy" style="margin-bottom:12px;">
#                         Feature importance from the trained Random Forest quality model.
#                     </div>
#                     """,
#                     unsafe_allow_html=True
#                 )

#                 importance = pd.DataFrame({
#                     "Feature": FEATURE_NAMES,
#                     "Importance": quality_model.feature_importances_,
#                 }).sort_values("Importance", ascending=False)

#                 st.bar_chart(importance.head(10).set_index("Feature"), height=350)

#                 with st.expander("Inspect all 32 engineered features"):
#                     feature_table = pd.DataFrame({
#                         "Feature": FEATURE_NAMES,
#                         "Value": [features[name] for name in FEATURE_NAMES],
#                     })
#                     st.dataframe(feature_table, use_container_width=True, hide_index=True)


# # ============================================================
# # FOOTER
# # ============================================================

# st.markdown(
#     """
#     <div class="footer">
#         <div>DATASET DOCTOR · DATA QUALITY INTELLIGENCE</div>
#         <div>32 FEATURES · RANDOM FOREST · EXPLAINABLE DIAGNOSTICS</div>
#     </div>
#     """,
#     unsafe_allow_html=True
# )
