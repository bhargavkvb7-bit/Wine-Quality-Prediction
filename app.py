import math
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULTS = {
    "fixed_acidity": 0.0,
    "volatile_acidity": 0.0,
    "citric_acid": 0.0,
    "residual_sugar": 0.0,
    "chlorides": 0.0,
    "free_sulfur_dioxide": 0.0,
    "total_sulfur_dioxide": 0.0,
    "density": 0.0,
    "pH": 0.0,
    "sulphates": 0.0,
    "alcohol": 0.0,
}


@st.cache_resource
def load_model():
    with open("wine_model.pkl", "rb") as file:
        return pickle.load(file)


def init_state():
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "prediction" not in st.session_state:
        st.session_state.prediction = None
    if "validation_error" not in st.session_state:
        st.session_state.validation_error = None


def reset_inputs():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.prediction = None
    st.session_state.validation_error = None


def build_gauge_html(score: float | None) -> str:
    """Render an animated luxury SVG semicircular quality gauge (0 to 10)."""
    cx, cy, r = 160, 152, 114
    start_x, start_y = cx - r, cy
    end_x, end_y = cx + r, cy

    ticks_svg = []
    for tick in range(0, 11):
        angle = math.radians(180 - (tick / 10.0) * 180)
        is_threshold = tick in (5, 7)
        is_major = tick in (0, 5, 7, 10)
        inner_r = r - 18 if is_major else r - 14
        outer_r = r - 9
        tx1 = cx + inner_r * math.cos(angle)
        ty1 = cy - inner_r * math.sin(angle)
        tx2 = cx + outer_r * math.cos(angle)
        ty2 = cy - outer_r * math.sin(angle)
        color = "#d4af6a" if is_threshold else "rgba(235, 222, 212, 0.24)"
        width = "2" if is_threshold else "1"
        ticks_svg.append(
            f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )
        if tick in (0, 5, 7, 10):
            lr = r + 18
            lx = cx + lr * math.cos(angle)
            ly = cy - lr * math.sin(angle) + 4
            lcolor = "#ecd093" if is_threshold else "rgba(210, 194, 182, 0.55)"
            ticks_svg.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" '
                f'fill="{lcolor}" font-size="11" font-family="Plus Jakarta Sans, Segoe UI, sans-serif">{tick}</text>'
            )

    if score is None:
        defs_and_arc = ""
        score_text = "—"
        caption_text = "AWAITING ANALYSIS"
        tier_label = "Ready to Predict"
        tier_class = "tier-idle"
        pct = 0.0
        accent = "#d4af6a"
        desc = "Review or adjust the 11 laboratory measurements above, then select Predict Wine Quality to generate the score."
    else:
        clamped = max(0.0, min(10.0, float(score)))
        pct = clamped * 10.0
        rad = math.radians(180 - (clamped / 10.0) * 180)
        mx = cx + r * math.cos(rad)
        my = cy - r * math.sin(rad)

        if score < 5:
            accent = "#dc747b"
            grad_end = "#c25059"
            tier_label = "Low Quality Wine"
            tier_class = "tier-low"
            desc = "Below average sensory profile. Elevated volatile acidity or lower alcohol balance often drives lower ratings."
        elif score < 7:
            accent = "#d8b46d"
            grad_end = "#f0d394"
            tier_label = "Medium Quality Wine"
            tier_class = "tier-medium"
            desc = "Well-rounded everyday profile showing balanced acidity, body, and standard preservation markers."
        else:
            accent = "#7cc79b"
            grad_end = "#a2e0bb"
            tier_label = "High Quality Wine"
            tier_class = "tier-high"
            desc = "Distinguished cellar-worthy profile indicating strong structural balance with optimal alcohol and sulphate levels."

        active_arc = (
            ""
            if clamped <= 0.02
            else (
                f'<path class="gauge-arc-active" pathLength="100" '
                f'd="M {start_x} {start_y} A {r} {r} 0 0 1 {mx:.2f} {my:.2f}" '
                f'fill="none" stroke="url(#gaugeGrad)" stroke-width="13" stroke-linecap="round"/>'
            )
        )
        defs_and_arc = (
            f'<defs><linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
            f'<stop offset="0%" stop-color="#8b2f43"/>'
            f'<stop offset="55%" stop-color="#d4af6a"/>'
            f'<stop offset="100%" stop-color="{grad_end}"/>'
            f'</linearGradient></defs>'
            f'{active_arc}'
            f'<circle class="gauge-dot" cx="{mx:.2f}" cy="{my:.2f}" r="11" fill="{accent}" fill-opacity="0.22"/>'
            f'<circle class="gauge-dot" cx="{mx:.2f}" cy="{my:.2f}" r="5.5" fill="#120e10" stroke="{accent}" stroke-width="2.5"/>'
        )
        score_text = f"{score:.2f}"
        caption_text = "PREDICTED SCORE / 10"

    ticks_joined = "".join(ticks_svg)
    meter_marker = (
        f'<div class="tier-marker" style="left:{pct:.1f}%; border-color:{accent};"></div>'
        if score is not None
        else ""
    )

    lines = [
        '<div class="result-card">',
        '<div class="result-grid">',
        '<div class="gauge-wrap">',
        '<svg viewBox="0 0 320 184" class="gauge-svg" role="img" aria-label="Wine quality gauge">',
        f'<path d="M {start_x} {start_y} A {r} {r} 0 0 1 {end_x} {end_y}" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="13" stroke-linecap="round"/>',
        ticks_joined,
        defs_and_arc,
        f'<text x="{cx}" y="121" text-anchor="middle" fill="#faf2e8" font-size="42" font-weight="600" font-family="Outfit, Segoe UI, sans-serif">{score_text}</text>',
        f'<text x="{cx}" y="145" text-anchor="middle" fill="#bda898" font-size="10" letter-spacing="2.2" font-family="Plus Jakarta Sans, Segoe UI, sans-serif">{caption_text}</text>',
        '</svg>',
        '</div>',
        '<div class="result-details">',
        '<div class="result-eyebrow">Quality Assessment</div>',
        f'<div class="tier-badge {tier_class}">{tier_label}</div>',
        f'<p class="result-desc">{desc}</p>',
        '<div class="meter-section">',
        '<div class="meter-bar">',
        '<div class="meter-seg seg-low" style="width:50%;"></div>',
        '<div class="meter-seg seg-med" style="width:20%;"></div>',
        '<div class="meter-seg seg-high" style="width:30%;"></div>',
        meter_marker,
        '</div>',
        '<div class="meter-labels">',
        '<span>0 · Low (&lt;5)</span>',
        '<span>5 · Medium</span>',
        '<span>7 · High</span>',
        '<span>10</span>',
        '</div>',
        '</div>',
        '</div>',
        '</div>',
        '</div>',
    ]
    return "\n".join(lines)


init_state()
model = load_model()

# Refined, smooth, high-contrast dark luxury CSS
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-base: #0c090b;
    --bg-card: #181316;
    --bg-card-top: #1d161a;
    --bg-input: #0e0b0d;
    --bg-input-focus: #141013;
    --border-subtle: rgba(212, 175, 106, 0.16);
    --border-mid: rgba(212, 175, 106, 0.28);
    --border-strong: rgba(212, 175, 106, 0.56);
    --gold: #d4af6a;
    --gold-bright: #f4d593;
    --burgundy: #7a2638;
    --text-primary: #f5ede4;
    --text-label: #dfd3c9;
    --text-muted: #ae9b8e;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes gaugeDraw {
    from { stroke-dashoffset: 100; }
    to { stroke-dashoffset: 0; }
}

@keyframes dotPop {
    from { opacity: 0; transform: scale(0.75); }
    to { opacity: 1; transform: scale(1); }
}

/* Global canvas */
.stApp {
    background:
        radial-gradient(ellipse 70% 45% at 15% 0%, rgba(112, 34, 52, 0.22) 0%, transparent 62%),
        radial-gradient(ellipse 55% 40% at 88% 95%, rgba(84, 24, 38, 0.18) 0%, transparent 62%),
        linear-gradient(170deg, #110c0f 0%, #0c090b 55%, #100b0e 100%) !important;
    color: var(--text-primary);
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.stApp button, .stApp input, .stApp label, .stApp p {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2.1rem;
    padding-bottom: 3.2rem;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #140f12 0%, #0d0a0c 100%) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.75rem;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
    padding: 0 2px;
}

.sb-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(145deg, rgba(122, 38, 56, 0.65), rgba(45, 15, 22, 0.95));
    border: 1px solid var(--border-mid);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 19px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
}

.sb-title {
    font-family: 'Outfit', 'Segoe UI', system-ui, sans-serif;
    font-size: 21px;
    font-weight: 600;
    color: var(--gold-bright);
    line-height: 1.1;
    letter-spacing: -0.01em;
}

.sb-subtitle {
    font-size: 10.5px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-top: 3px;
}

.sb-card {
    background: rgba(255, 255, 255, 0.022);
    border: 1px solid rgba(212, 175, 106, 0.14);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 14px;
}

.sb-card-label {
    font-size: 10px;
    letter-spacing: 1.9px;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 10px;
    font-weight: 600;
}

.sb-kv {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
    padding: 6px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.045);
}

.sb-kv:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.sb-k {
    color: var(--text-muted);
}

.sb-v {
    color: var(--text-primary);
    font-weight: 500;
}

.sb-legend-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.5px;
    color: var(--text-primary);
    padding: 5px 0;
}

.sb-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 9px;
}

/* Hero header */
.hero {
    padding: 4px 2px 20px 2px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 26px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14px;
    animation: fadeUp 0.45s var(--ease) both;
}

.hero-eyebrow {
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--gold);
    font-weight: 500;
    margin-bottom: 6px;
}

.hero-title {
    font-family: 'Outfit', 'Segoe UI', system-ui, sans-serif;
    font-size: 40px;
    font-weight: 700;
    line-height: 1.1;
    color: #faf3ea;
    margin: 0;
    letter-spacing: -0.025em;
}

.hero-title span {
    color: var(--gold-bright);
}

.hero-desc {
    font-size: 14.5px;
    color: var(--text-muted);
    margin: 9px 0 0 0;
    max-width: 620px;
    line-height: 1.5;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 15px;
    border-radius: 999px;
    background: rgba(122, 38, 56, 0.22);
    border: 1px solid var(--border-mid);
    color: var(--gold-bright);
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.4px;
}

.section-label {
    font-size: 10.5px;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--gold);
    font-weight: 600;
    margin: 0 0 12px 2px;
}

/* Bordered input card containers */
.st-key-card_acidity,
.st-key-card_sulfites,
.st-key-card_balance {
    background: linear-gradient(180deg, var(--bg-card-top) 0%, var(--bg-card) 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 18px !important;
    padding: 22px 22px 18px 22px !important;
    box-shadow:
        0 14px 36px rgba(0, 0, 0, 0.34),
        inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
    transition: border-color 0.3s var(--ease), transform 0.3s var(--ease), box-shadow 0.3s var(--ease);
    height: 100%;
}

.st-key-card_acidity:hover,
.st-key-card_sulfites:hover,
.st-key-card_balance:hover {
    border-color: var(--border-mid) !important;
    transform: translateY(-2px);
    box-shadow:
        0 18px 42px rgba(0, 0, 0, 0.42),
        inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
}

.card-head {
    display: flex;
    align-items: center;
    gap: 11px;
    padding-bottom: 13px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(212, 175, 106, 0.12);
}

.card-index {
    font-family: 'Outfit', 'Segoe UI', system-ui, sans-serif;
    font-size: 13px;
    font-weight: 600;
    color: var(--gold-bright);
    border: 1px solid rgba(212, 175, 106, 0.32);
    border-radius: 9px;
    width: 30px;
    height: 30px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(212, 175, 106, 0.08);
    flex-shrink: 0;
}

.card-title {
    font-family: 'Outfit', 'Segoe UI', system-ui, sans-serif;
    font-size: 18px;
    font-weight: 600;
    color: #f8f1e8;
    line-height: 1.15;
    letter-spacing: -0.01em;
}

.card-sub {
    font-size: 11.5px;
    color: var(--text-muted);
    margin-top: 2px;
}

.card-note {
    margin-top: 16px;
    padding: 13px 15px;
    border-radius: 12px;
    background: rgba(122, 38, 56, 0.14);
    border: 1px solid rgba(212, 175, 106, 0.14);
    font-size: 12px;
    line-height: 1.55;
    color: #c2afa2;
}

.card-note strong {
    color: var(--gold-bright);
    font-weight: 500;
}

/* Number inputs — high contrast, crisp champagne-gold entered values on obsidian well */
div[data-testid="stNumberInput"] {
    margin-bottom: 4px;
}

div[data-testid="stNumberInput"] label p {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: var(--text-label) !important;
    letter-spacing: 0.15px;
    margin-bottom: 4px;
}

div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
    background-color: var(--bg-input) !important;
    border: 1px solid rgba(212, 175, 106, 0.24) !important;
    border-radius: 11px !important;
    overflow: hidden !important;
    transition: border-color 0.25s var(--ease), box-shadow 0.25s var(--ease), background-color 0.25s var(--ease) !important;
}

div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:hover {
    border-color: rgba(212, 175, 106, 0.48) !important;
}

div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within {
    background-color: var(--bg-input-focus) !important;
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(212, 175, 106, 0.15) !important;
}

div[data-testid="stNumberInput"] div[data-baseweb="input"],
div[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
    background-color: transparent !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

div[data-testid="stNumberInput"] input {
    background-color: transparent !important;
    background: transparent !important;
    color: var(--gold-bright) !important;
    -webkit-text-fill-color: var(--gold-bright) !important;
    caret-color: var(--gold-bright) !important;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
    padding: 9px 12px !important;
}

div[data-testid="stNumberInput"] input::selection {
    background: rgba(212, 175, 106, 0.28) !important;
    color: #ffffff !important;
}

div[data-testid="stNumberInput"] button {
    background-color: rgba(255, 255, 255, 0.02) !important;
    color: #c2aea0 !important;
    border: none !important;
    border-left: 1px solid rgba(255, 255, 255, 0.06) !important;
    transition: background-color 0.2s var(--ease), color 0.2s var(--ease) !important;
}

div[data-testid="stNumberInput"] button:hover {
    background-color: rgba(212, 175, 106, 0.14) !important;
    color: var(--gold-bright) !important;
}

div[data-testid="stNumberInput"] button svg {
    fill: currentColor !important;
}

/* Action buttons */
.st-key-btn_predict button {
    background: linear-gradient(135deg, #8b2e43 0%, #5b1b2a 100%) !important;
    color: #fdf7ef !important;
    border: 1px solid rgba(212, 175, 106, 0.58) !important;
    border-radius: 12px !important;
    height: 52px !important;
    width: 100% !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: 0.8px !important;
    box-shadow: 0 10px 26px rgba(122, 38, 56, 0.32) !important;
    transition: all 0.28s var(--ease) !important;
}

.st-key-btn_predict button:hover {
    background: linear-gradient(135deg, #a23951 0%, #6d2233 100%) !important;
    border-color: var(--gold-bright) !important;
    transform: translateY(-1.5px);
    box-shadow: 0 14px 30px rgba(122, 38, 56, 0.44) !important;
}

.st-key-btn_predict button:active {
    transform: translateY(0);
}

.st-key-btn_reset button {
    background: rgba(255, 255, 255, 0.025) !important;
    color: var(--text-label) !important;
    border: 1px solid rgba(212, 175, 106, 0.24) !important;
    border-radius: 12px !important;
    height: 52px !important;
    width: 100% !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
    letter-spacing: 0.4px !important;
    transition: all 0.25s var(--ease) !important;
}

.st-key-btn_reset button:hover {
    background: rgba(212, 175, 106, 0.1) !important;
    border-color: var(--gold) !important;
    color: var(--gold-bright) !important;
    transform: translateY(-1px);
}

/* Result & Quality Gauge Card */
.result-card {
    margin-top: 4px;
    background:
        radial-gradient(ellipse 55% 80% at 14% 50%, rgba(112, 34, 52, 0.2) 0%, transparent 68%),
        linear-gradient(145deg, #1b1518 0%, #130f11 100%);
    border: 1px solid rgba(212, 175, 106, 0.24);
    border-radius: 20px;
    padding: 28px 34px;
    box-shadow:
        0 18px 46px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255, 255, 255, 0.04);
    animation: fadeUp 0.45s var(--ease) both;
}

.result-grid {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 36px;
    align-items: center;
}

@media (max-width: 820px) {
    .result-grid {
        grid-template-columns: 1fr;
        gap: 20px;
        text-align: center;
    }
    .result-desc {
        margin-left: auto;
        margin-right: auto;
    }
}

.gauge-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
}

.gauge-svg {
    width: 100%;
    max-width: 310px;
    height: auto;
    display: block;
}

.gauge-arc-active {
    stroke-dasharray: 100;
    stroke-dashoffset: 0;
    animation: gaugeDraw 0.75s var(--ease) both;
}

.gauge-dot {
    transform-box: fill-box;
    transform-origin: center;
    animation: dotPop 0.55s 0.25s var(--ease) both;
}

.result-eyebrow {
    font-size: 10.5px;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--gold);
    font-weight: 600;
    margin-bottom: 12px;
}

.tier-badge {
    display: inline-block;
    padding: 7px 17px;
    border-radius: 999px;
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: 0.35px;
    margin-bottom: 14px;
}

.tier-idle {
    background: rgba(212, 175, 106, 0.09);
    color: var(--gold-bright);
    border: 1px solid rgba(212, 175, 106, 0.28);
}

.tier-low {
    background: rgba(194, 80, 89, 0.18);
    color: #f4a8ae;
    border: 1px solid rgba(220, 116, 123, 0.45);
}

.tier-medium {
    background: rgba(212, 175, 106, 0.16);
    color: #f5dda6;
    border: 1px solid rgba(216, 180, 109, 0.48);
}

.tier-high {
    background: rgba(96, 176, 130, 0.16);
    color: #ace6c4;
    border: 1px solid rgba(124, 199, 155, 0.48);
}

.result-desc {
    font-size: 14px;
    line-height: 1.62;
    color: #c9b7aa;
    margin: 0 0 22px 0;
    max-width: 560px;
}

.meter-bar {
    position: relative;
    height: 9px;
    border-radius: 999px;
    display: flex;
    background: rgba(255, 255, 255, 0.05);
}

.meter-seg {
    height: 100%;
}

.seg-low {
    background: linear-gradient(90deg, rgba(138, 46, 58, 0.72), rgba(194, 80, 89, 0.8));
    border-radius: 999px 0 0 999px;
}

.seg-med {
    background: linear-gradient(90deg, rgba(192, 152, 82, 0.82), rgba(216, 180, 109, 0.92));
}

.seg-high {
    background: linear-gradient(90deg, rgba(92, 166, 122, 0.82), rgba(124, 199, 155, 0.92));
    border-radius: 0 999px 999px 0;
}

.tier-marker {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #120e10;
    border: 3px solid var(--gold);
    box-shadow: 0 0 0 4px rgba(0, 0, 0, 0.48);
    transition: left 0.55s var(--ease);
}

.meter-labels {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 10px;
    letter-spacing: 0.3px;
}

/* Expander */
div[data-testid="stExpander"] {
    background: rgba(22, 17, 20, 0.78) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    overflow: hidden;
}

div[data-testid="stExpander"] summary {
    color: var(--gold-bright) !important;
    font-weight: 500 !important;
}

.footer-line {
    text-align: center;
    font-size: 11px;
    letter-spacing: 1.4px;
    color: rgba(174, 155, 142, 0.58);
    margin-top: 28px;
}
</style>
""",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown(
        """
<div class="sb-brand">
<div class="sb-icon">🍷</div>
<div>
<div class="sb-title">Wine Predictor</div>
<div class="sb-subtitle">ML Quality Analysis</div>
</div>
</div>
<div class="sb-card">
<div class="sb-card-label">Model Profile</div>
<div class="sb-kv"><span class="sb-k">Wine Type</span><span class="sb-v">Red Wine</span></div>
<div class="sb-kv"><span class="sb-k">Algorithm</span><span class="sb-v">Random Forest</span></div>
<div class="sb-kv"><span class="sb-k">Features</span><span class="sb-v">11 Properties</span></div>
<div class="sb-kv"><span class="sb-k">Scale</span><span class="sb-v">0 – 10</span></div>
</div>
<div class="sb-card">
<div class="sb-card-label">Quality Tiers</div>
<div class="sb-legend-row"><span><span class="sb-dot" style="background:#dc747b;"></span>Low Quality</span><span class="sb-k">&lt; 5.0</span></div>
<div class="sb-legend-row"><span><span class="sb-dot" style="background:#d8b46d;"></span>Medium Quality</span><span class="sb-k">5.0 – 6.9</span></div>
<div class="sb-legend-row"><span><span class="sb-dot" style="background:#7cc79b;"></span>High Quality</span><span class="sb-k">≥ 7.0</span></div>
</div>
<div class="sb-card">
<div class="sb-card-label">About</div>
<div style="font-size:12.5px; line-height:1.58; color:#b39f92;">
Estimate red wine quality directly from its laboratory physicochemical profile using a trained Random Forest regressor.
</div>
</div>
""",
        unsafe_allow_html=True,
    )

# Hero Header
st.markdown(
    """
<div class="hero">
<div>
<div class="hero-eyebrow">Physicochemical Analysis</div>
<h1 class="hero-title">Wine Quality <span>Prediction</span></h1>
<p class="hero-desc">Evaluate red wine characteristics across 11 chemical measurements to forecast its sensory quality score.</p>
</div>
<div class="hero-pill">Red Wine Dataset · Random Forest</div>
</div>
""",
    unsafe_allow_html=True,
)

# Input Section
st.markdown('<div class="section-label">Laboratory Inputs</div>', unsafe_allow_html=True)

col_a, col_b, col_c = st.columns(3, gap="medium")

with col_a:
    with st.container(border=True, key="card_acidity"):
        st.markdown(
            """
<div class="card-head">
<div class="card-index">01</div>
<div>
<div class="card-title">Acidity &amp; Sugar</div>
<div class="card-sub">Structure, tartness &amp; sweetness</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        fixed_acidity = st.number_input(
            "Fixed Acidity (g/dm³)", min_value=0.0, step=0.1, format="%.2f", key="fixed_acidity"
        )
        volatile_acidity = st.number_input(
            "Volatile Acidity (g/dm³)", min_value=0.0, step=0.01, format="%.2f", key="volatile_acidity"
        )
        citric_acid = st.number_input(
            "Citric Acid (g/dm³)", min_value=0.0, step=0.01, format="%.2f", key="citric_acid"
        )
        residual_sugar = st.number_input(
            "Residual Sugar (g/dm³)", min_value=0.0, step=0.1, format="%.2f", key="residual_sugar"
        )

with col_b:
    with st.container(border=True, key="card_sulfites"):
        st.markdown(
            """
<div class="card-head">
<div class="card-index">02</div>
<div>
<div class="card-title">Sulfur &amp; Density</div>
<div class="card-sub">Salinity, preservation &amp; body</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        chlorides = st.number_input(
            "Chlorides (g/dm³)", min_value=0.0, step=0.001, format="%.3f", key="chlorides"
        )
        free_sulfur_dioxide = st.number_input(
            "Free Sulfur Dioxide (mg/dm³)", min_value=0.0, step=1.0, format="%.1f", key="free_sulfur_dioxide"
        )
        total_sulfur_dioxide = st.number_input(
            "Total Sulfur Dioxide (mg/dm³)", min_value=0.0, step=1.0, format="%.1f", key="total_sulfur_dioxide"
        )
        density = st.number_input(
            "Density (g/cm³)", min_value=0.0, step=0.0001, format="%.4f", key="density"
        )

with col_c:
    with st.container(border=True, key="card_balance"):
        st.markdown(
            """
<div class="card-head">
<div class="card-index">03</div>
<div>
<div class="card-title">Balance &amp; Alcohol</div>
<div class="card-sub">pH level, finish &amp; strength</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        pH = st.number_input(
            "pH (0 – 14)", min_value=0.0, max_value=14.0, step=0.01, format="%.2f", key="pH"
        )
        sulphates = st.number_input(
            "Sulphates (g/dm³)", min_value=0.0, step=0.01, format="%.2f", key="sulphates"
        )
        alcohol = st.number_input(
            "Alcohol (% vol)", min_value=0.0, step=0.1, format="%.2f", key="alcohol"
        )
        st.markdown(
            """
<div class="card-note">
<strong>Tip:</strong> Enter positive readings for fixed acidity, density, and alcohol, then select <strong>Predict Wine Quality</strong>.
</div>
""",
            unsafe_allow_html=True,
        )

st.write("")

# Action bar
btn_col1, btn_col2 = st.columns([2.3, 1.0], gap="small")

with btn_col1:
    predict = st.button("Predict Wine Quality", key="btn_predict")

with btn_col2:
    st.button("Reset Inputs", key="btn_reset", on_click=reset_inputs)

if predict:
    if fixed_acidity <= 0 or alcohol <= 0 or density <= 0:
        st.session_state.validation_error = (
            "Please enter valid positive values for fixed acidity, alcohol, and density."
        )
        st.session_state.prediction = None
    elif pH < 0 or pH > 14:
        st.session_state.validation_error = "Please enter a valid pH value between 0 and 14."
        st.session_state.prediction = None
    else:
        input_data = pd.DataFrame(
            [
                {
                    "fixed acidity": fixed_acidity,
                    "volatile acidity": volatile_acidity,
                    "citric acid": citric_acid,
                    "residual sugar": residual_sugar,
                    "chlorides": chlorides,
                    "free sulfur dioxide": free_sulfur_dioxide,
                    "total sulfur dioxide": total_sulfur_dioxide,
                    "density": density,
                    "pH": pH,
                    "sulphates": sulphates,
                    "alcohol": alcohol,
                }
            ]
        )
        st.session_state.validation_error = None
        st.session_state.prediction = float(model.predict(input_data)[0])

if st.session_state.validation_error:
    st.error(st.session_state.validation_error)

# Prediction Output
st.write("")
st.markdown('<div class="section-label">Prediction Output</div>', unsafe_allow_html=True)
st.markdown(build_gauge_html(st.session_state.prediction), unsafe_allow_html=True)

st.write("")

with st.expander("About This Project"):
    st.markdown(
        """
**Wine Quality Prediction** estimates the sensory quality score of red wine from 11 physicochemical properties.

- **Dataset:** Red Wine Quality Dataset (`cleaned_winequality_red.csv`)
- **Deployed Model:** Random Forest Regressor (`wine_model.pkl`, 100 estimators)
- **Evaluated Algorithms:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting
"""
    )

st.markdown(
    '<div class="footer-line">WINE QUALITY PREDICTION · RED WINE · MACHINE LEARNING PROJECT</div>',
    unsafe_allow_html=True,
)
