"""Dark fintech theme CSS and lightweight SVG logo treatment for Q-FraudX."""

from __future__ import annotations

import streamlit as st

DARK_FINTECH_CSS = """
<style>
    :root {
        --bg-main: #070B14;
        --bg-card: #0E1525;
        --bg-elevated: #141E33;
        --border-subtle: rgba(148, 163, 184, 0.16);
        --text-primary: #F8FAFC;
        --text-muted: #94A3B8;
        --accent-blue: #3B82F6;
        --accent-cyan: #59dfcb;
        --accent-purple: #a696ff;
        --status-ok: #10B981;
        --status-warn: #F59E0B;
        --status-bad: #EF4444;
    }

    .stApp {
        background: radial-gradient(circle at top right, #0F172A 0%, #070B14 55%);
        color: var(--text-primary);
    }

    [data-testid="stSidebar"] {
        background-color: #090F1D;
        border-right: 1px solid var(--border-subtle);
    }

    .qfx-card {
        background: linear-gradient(145deg, rgba(14, 21, 37, 0.96), rgba(10, 15, 29, 0.98));
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    .qfx-metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 0.25rem;
    }

    .qfx-metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }

    .qfx-metric-sub {
        font-size: 0.80rem;
        color: var(--accent-cyan);
        margin-top: 0.3rem;
    }

    .qfx-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    .qfx-badge-ok {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .qfx-badge-warn {
        background: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    .qfx-badge-danger {
        background: rgba(239, 68, 68, 0.16);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.38);
    }

    .qfx-badge-quantum {
        background: rgba(168, 85, 247, 0.16);
        color: #C084FC;
        border: 1px solid rgba(168, 85, 247, 0.38);
    }

    .qfx-logo-box {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.4rem 0 0.8rem 0;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 0.9rem;
    }

    .qfx-logo-title {
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        background: linear-gradient(90deg, #38BDF8, #818CF8, #C084FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .qfx-logo-sub {
        font-size: 0.73rem;
        color: var(--text-muted);
    }

    .qfx-banner-synthetic {
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 4px solid #F59E0B;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        color: #FDE68A;
        font-size: 0.88rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(14, 21, 37, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
    }

    .stApp {background: #0b111b;}
    [data-testid="stHeader"] {background:transparent;}
    [data-testid="stMainBlockContainer"] {max-width:1500px;padding-top:3.7rem;padding-bottom:2rem;}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {background:#0e1724;}
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:2rem;}
    [data-testid="stSidebar"] [role="radiogroup"] label {padding:0.42rem 0.65rem; width:100%;border-radius:7px;margin:0; color:#b5c4d9;}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#19363c;color:#83f3e1;}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1a2939;}
    [data-testid="stSidebar"] [role="radiogroup"] label>div:first-child {display:none;}
    [data-testid="stSidebar"] [role="radiogroup"] label p {font-size:0.94rem;}
    .qfx-logo-title {font-size:1.48rem;letter-spacing:-.04em;background:none;-webkit-text-fill-color:#eaf4fc;}
    .qfx-logo-box {padding-bottom:1.4rem;}
    .qfx-card {background:#131f2e;padding:1rem 1.1rem;border-radius:12px;box-shadow:none;overflow-wrap:anywhere;margin-bottom:0.85rem;}
    .qfx-metric-value {font-size:clamp(1.25rem,2vw,1.85rem);font-variant-numeric:tabular-nums;letter-spacing:-.03em;}
    .qfx-metric-sub {color:#90afc6;}
    .qfx-metric-label {color:#bdcfe4;font-size:0.7rem;}
    .qfx-kicker {color:#59dfcb;letter-spacing:.14em;font-size:.72rem;font-weight:650;text-transform:uppercase;}
    .qfx-title {font-size:clamp(1.9rem,3.1vw,3rem);letter-spacing:-.045em;font-weight:680;line-height:1.12;color:#f1f5fa;margin:.45rem 0;}
    .qfx-deck {color:#aebfd3;font-size:1rem;line-height:1.55;margin-bottom:.45rem;}
    .qfx-note {border-left:3px solid #59dfcb;padding:.5rem 1rem;color:#c7d7e6;font-size:.98rem;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color:#253349;}
    h2,h3 {letter-spacing:-.035em;}
    @media(max-width:760px){[data-testid="stMainBlockContainer"]{padding:3.6rem 1rem 2rem;}}
</style>
"""

LOGO_HTML = """
<div class="qfx-logo-box">
  <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="qfxGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#59dfcb"/>
        <stop offset="55%" stop-color="#3B82F6"/>
        <stop offset="100%" stop-color="#a696ff"/>
      </linearGradient>
    </defs>
    <rect x="2" y="2" width="32" height="32" rx="9" fill="#0B1222" stroke="url(#qfxGrad)" stroke-width="2"/>
    <circle cx="18" cy="17" r="7.5" stroke="#59dfcb" stroke-width="2"/>
    <path d="M22.5 21.5L26.5 25.5" stroke="#a696ff" stroke-width="2.4" stroke-linecap="round"/>
    <circle cx="18" cy="17" r="2.3" fill="#3B82F6"/>
  </svg>
  <div>
    <div class="qfx-logo-title">Q-FraudX</div>
    <div class="qfx-logo-sub">Quantum-Classical Fraud Lab</div>
  </div>
</div>
"""


def apply_dark_fintech_theme() -> None:
    """Inject custom dark fintech styling into the Streamlit page."""
    st.markdown(DARK_FINTECH_CSS, unsafe_allow_html=True)
