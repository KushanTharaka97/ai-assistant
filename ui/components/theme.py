"""Cyber Banking Blue theme, animated holographic bot core, and live thinking orb.

Why: delivers a futuristic enterprise-AI presentation layer using pure CSS and inline
SVG (zero external CDNs or extra Python dependencies) while keeping all untrusted user,
document, and LLM content strictly on Streamlit's safe Markdown renderer.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

_NODE_META: dict[str, tuple[str, str, str]] = {
    # node_name -> (stage_key, human_label, accent_hex)
    "input_guard": ("guard", "Security Shield · Scanning input", "#38BDF8"),
    "load_memory": ("route", "Neural Memory · Loading context", "#38BDF8"),
    "supervisor": ("route", "Supervisor Core · Planning route", "#00D4FF"),
    "retrieval": ("gather", "Hybrid Vector Engine · Searching docs", "#0EA5E9"),
    "research": ("gather", "Deep Research RLM · Synthesizing corpus", "#22D3EE"),
    "tool_executor": ("gather", "MCP Tool Gateway · Querying live systems", "#06B6D4"),
    "human_approval": ("gather", "HITL Gate · Awaiting Admin approval", "#F59E0B"),
    "validator": ("verify", "Evidence Validator · Checking grounding", "#34D399"),
    "failure_handler": ("verify", "Resilience Engine · Handling fallback", "#F59E0B"),
    "response": ("respond", "Synthesis Core · Generating response", "#00E5FF"),
    "memory_update": ("respond", "Neural Memory · Saving session", "#38BDF8"),
}

_PIPELINE_STAGES: tuple[tuple[str, str], ...] = (
    ("guard", "Guard"),
    ("route", "Supervisor"),
    ("gather", "Retrieve / Tools"),
    ("verify", "Validate"),
    ("respond", "Respond"),
)

_CYBER_CSS = """
<style>
/* Cyber Banking Blue global backdrop */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 15% 10%, rgba(0, 212, 255, 0.10), transparent 38%),
        radial-gradient(circle at 85% 15%, rgba(14, 116, 244, 0.12), transparent 42%),
        linear-gradient(180deg, #040914 0%, #061024 55%, #050B18 100%);
}

[data-testid="stHeader"] {
    background: rgba(5, 11, 24, 0.72);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(0, 212, 255, 0.14);
}

/* Sidebar glass panel */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071226 0%, #050D1E 100%);
    border-right: 1px solid rgba(0, 212, 255, 0.18);
}

/* Glassmorphic chat bubbles */
[data-testid="stChatMessage"] {
    background: rgba(11, 24, 48, 0.62);
    border: 1px solid rgba(0, 212, 255, 0.16);
    border-radius: 14px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.7rem;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 20px rgba(0, 12, 36, 0.35);
    animation: cb-fade-in 0.28s ease-out;
}

/* Subtle cyan accent on buttons */
.stButton > button {
    border: 1px solid rgba(0, 212, 255, 0.30);
    background: rgba(10, 28, 58, 0.75);
    color: #E6F1FF;
    border-radius: 10px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: #00D4FF;
    box-shadow: 0 0 14px rgba(0, 212, 255, 0.35);
    color: #FFFFFF;
}

/* Expanders & chat input */
[data-testid="stExpander"] {
    background: rgba(9, 20, 42, 0.65);
    border: 1px solid rgba(0, 212, 255, 0.15);
    border-radius: 10px;
}
[data-testid="stChatInput"] textarea {
    border-radius: 12px !important;
}

/* Holographic Bot Header & Welcome Hero */
.cb-hero {
    display: flex;
    align-items: center;
    gap: 1.15rem;
    padding: 1rem 1.35rem;
    margin-bottom: 1.1rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(8, 24, 54, 0.88), rgba(6, 17, 38, 0.78));
    border: 1px solid rgba(0, 212, 255, 0.28);
    box-shadow:
        0 0 28px rgba(0, 168, 255, 0.12),
        inset 0 1px 0 rgba(0, 212, 255, 0.22);
    position: relative;
    overflow: hidden;
}
.cb-hero-lg {
    padding: 1.85rem 2rem;
    gap: 1.75rem;
    margin-top: 0.75rem;
}
.cb-hero-title {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    color: #F0F8FF;
    margin: 0;
    line-height: 1.25;
}
.cb-hero-lg .cb-hero-title {
    font-size: 1.85rem;
}
.cb-hero-sub {
    font-size: 0.88rem;
    color: #93C5FD;
    margin: 0.25rem 0 0 0;
}
.cb-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    margin-top: 0.55rem;
    padding: 0.2rem 0.65rem;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #00E5FF;
    background: rgba(0, 212, 255, 0.10);
    border: 1px solid rgba(0, 212, 255, 0.32);
    border-radius: 999px;
}
.cb-pill-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #00E5FF;
    box-shadow: 0 0 8px #00E5FF;
    animation: cb-pulse 1.8s ease-in-out infinite;
}

/* Live Thinking / Processing Orb Card */
.cb-orb-card {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.65rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(7, 23, 52, 0.92), rgba(5, 14, 34, 0.88));
    border: 1px solid rgba(0, 212, 255, 0.34);
    box-shadow: 0 0 22px rgba(0, 212, 255, 0.16);
    animation: cb-fade-in 0.2s ease-out;
}
.cb-orb-top {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.cb-orb-text {
    flex: 1;
    min-width: 0;
}
.cb-orb-label {
    font-size: 0.90rem;
    font-weight: 600;
    color: #E6F7FF;
    letter-spacing: 0.01em;
}
.cb-orb-meta {
    font-size: 0.76rem;
    color: #7DD3FC;
    margin-top: 0.12rem;
}

/* Neural equalizer bars */
.cb-bars {
    display: inline-flex;
    align-items: flex-end;
    gap: 3px;
    height: 18px;
    padding-left: 0.25rem;
}
.cb-bars span {
    width: 3px;
    border-radius: 2px;
    background: #00D4FF;
    box-shadow: 0 0 6px rgba(0, 212, 255, 0.7);
    animation: cb-wave 1.05s ease-in-out infinite;
}
.cb-bars span:nth-child(2) { animation-delay: 0.15s; }
.cb-bars span:nth-child(3) { animation-delay: 0.30s; }
.cb-bars span:nth-child(4) { animation-delay: 0.45s; }
.cb-bars span:nth-child(5) { animation-delay: 0.60s; }

/* Pipeline stage pills */
.cb-stages {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.cb-stage {
    font-size: 0.71rem;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #64748B;
    background: rgba(15, 23, 42, 0.55);
}
.cb-stage-done {
    border-color: rgba(52, 211, 153, 0.38);
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.10);
}
.cb-stage-active {
    border-color: rgba(0, 212, 255, 0.70);
    color: #E0F7FF;
    background: rgba(0, 212, 255, 0.18);
    box-shadow: 0 0 12px rgba(0, 212, 255, 0.32);
    animation: cb-pulse 1.4s ease-in-out infinite;
}

/* SVG Animations */
.cb-orbit-cw {
    transform-origin: 50% 50%;
    animation: cb-spin-cw 11s linear infinite;
}
.cb-orbit-ccw {
    transform-origin: 50% 50%;
    animation: cb-spin-ccw 7.5s linear infinite;
}
.cb-orbit-fast {
    transform-origin: 50% 50%;
    animation: cb-spin-cw 2.6s linear infinite;
}
.cb-core-glow {
    transform-origin: 50% 50%;
    animation: cb-core-breathe 2.8s ease-in-out infinite;
}
.cb-eye {
    transform-origin: center;
    animation: cb-eye-blink 4.6s ease-in-out infinite;
}

@keyframes cb-spin-cw {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
@keyframes cb-spin-ccw {
    from { transform: rotate(360deg); }
    to { transform: rotate(0deg); }
}
@keyframes cb-core-breathe {
    0%, 100% { opacity: 0.82; transform: scale(0.96); }
    50% { opacity: 1.0; transform: scale(1.05); }
}
@keyframes cb-eye-blink {
    0%, 44%, 48%, 100% { transform: scaleY(1); opacity: 1; }
    46% { transform: scaleY(0.15); opacity: 0.7; }
}
@keyframes cb-wave {
    0%, 100% { height: 4px; opacity: 0.5; }
    50% { height: 18px; opacity: 1; }
}
@keyframes cb-pulse {
    0%, 100% { opacity: 0.75; }
    50% { opacity: 1; }
}
/* Right-panel Neural Mesh Card */
.cb-neural-card {
    padding: 0.65rem 0.8rem 0.55rem 0.8rem;
    margin-bottom: 0.75rem;
    border-radius: 14px;
    background: linear-gradient(145deg, rgba(6, 20, 46, 0.90), rgba(4, 12, 28, 0.88));
    border: 1px solid rgba(0, 212, 255, 0.26);
    box-shadow: 0 0 20px rgba(0, 180, 255, 0.12);
    overflow: hidden;
}
.cb-neural-card.cb-neural-active {
    border-color: rgba(0, 229, 255, 0.58);
    box-shadow: 0 0 24px rgba(0, 212, 255, 0.26);
}
.cb-neural-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7DD3FC;
    margin-bottom: 0.3rem;
}
.cb-neural-svg {
    display: block;
    width: 100%;
    height: auto;
}
.cb-synapse-base {
    stroke: rgba(14, 165, 233, 0.28);
    stroke-width: 1.2;
}
.cb-synapse-flow {
    stroke: #00E5FF;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-dasharray: 10 46;
    animation: cb-synapse-run var(--cb-flow, 3.2s) linear infinite;
    animation-delay: var(--cb-delay, 0s);
}
.cb-neuron-core {
    fill: #00E5FF;
    animation: cb-neuron-fire var(--cb-fire, 2.8s) ease-in-out infinite;
    animation-delay: var(--cb-delay, 0s);
}
.cb-neuron-ring {
    fill: none;
    stroke: #38BDF8;
    stroke-width: 1.2;
    transform-box: fill-box;
    transform-origin: center;
    animation: cb-neuron-ripple var(--cb-fire, 2.8s) ease-out infinite;
    animation-delay: var(--cb-delay, 0s);
}

@keyframes cb-fade-in {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes cb-synapse-run {
    from { stroke-dashoffset: 56; }
    to { stroke-dashoffset: 0; }
}
@keyframes cb-neuron-fire {
    0%, 100% { opacity: 0.55; }
    50% { opacity: 1; }
}
@keyframes cb-neuron-ripple {
    0% { transform: scale(0.8); opacity: 0.85; }
    100% { transform: scale(2.1); opacity: 0; }
}
</style>
"""


def _compact_html(markup: str) -> str:
    """Strip leading indentation/blank lines so Streamlit Markdown never treats HTML as code."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_cyber_theme() -> None:
    """Inject the Cyber Banking Blue CSS and animation keyframes once per render."""
    st.markdown(_compact_html(_CYBER_CSS), unsafe_allow_html=True)


def _holographic_bot_svg(size: int = 64) -> str:
    """Return an inline SVG holographic bot core with orbital rings and glowing eyes."""
    return _compact_html(
        f"""
        <svg width="{size}" height="{size}" viewBox="0 0 100 100" fill="none"
             xmlns="http://www.w3.org/2000/svg" aria-label="CB-Assist AI Core">
          <defs>
            <radialGradient id="cbCoreGrad" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#67E8F9" stop-opacity="0.95"/>
              <stop offset="55%" stop-color="#0284C7" stop-opacity="0.72"/>
              <stop offset="100%" stop-color="#0B1D3A" stop-opacity="0.1"/>
            </radialGradient>
            <linearGradient id="cbRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#00E5FF"/>
              <stop offset="100%" stop-color="#2563EB"/>
            </linearGradient>
          </defs>
          <g class="cb-orbit-cw">
            <circle cx="50" cy="50" r="44" stroke="url(#cbRingGrad)" stroke-width="1.6"
                    stroke-dasharray="14 8 4 8" opacity="0.8"/>
            <circle cx="94" cy="50" r="3" fill="#00E5FF"/>
          </g>
          <g class="cb-orbit-ccw">
            <circle cx="50" cy="50" r="35" stroke="#38BDF8" stroke-width="1.2"
                    stroke-dasharray="9 10" opacity="0.65"/>
            <circle cx="50" cy="15" r="2.4" fill="#67E8F9"/>
          </g>
          <g class="cb-core-glow">
            <circle cx="50" cy="50" r="27" fill="url(#cbCoreGrad)"/>
          </g>
          <rect x="29" y="34" width="42" height="32" rx="13" fill="#071834"
                stroke="#00D4FF" stroke-width="1.8"/>
          <rect x="34" y="42" width="32" height="14" rx="7" fill="#030D1F"
                stroke="#0EA5E9" stroke-width="1"/>
          <circle class="cb-eye" cx="43" cy="49" r="3.4" fill="#00F0FF"/>
          <circle class="cb-eye" cx="57" cy="49" r="3.4" fill="#00F0FF"/>
          <line x1="50" y1="26" x2="50" y2="34" stroke="#00D4FF" stroke-width="1.8"
                stroke-linecap="round"/>
          <circle cx="50" cy="24" r="2.6" fill="#00F0FF"/>
        </svg>
        """
    )


def render_bot_header(*, signed_in: bool = True, user_role: str = "") -> None:
    """Render the animated holographic bot header (hero size when signed out)."""
    safe_role = html.escape(user_role.upper()) if user_role else ""
    if signed_in:
        role_badge = f" · {safe_role} ACCESS" if safe_role else ""
        markup = _compact_html(
            f"""
            <div class="cb-hero">
              {_holographic_bot_svg(size=66)}
              <div>
                <div class="cb-hero-title">CB-Assist Neural Command</div>
                <div class="cb-hero-sub">
                  Commercial Bank Enterprise Knowledge &amp; Live Operations Assistant
                </div>
                <div class="cb-pill">
                  <span class="cb-pill-dot"></span>
                  ONLINE · CYBER BANKING CORE{role_badge}
                </div>
              </div>
            </div>
            """
        )
    else:
        markup = _compact_html(
            f"""
            <div class="cb-hero cb-hero-lg">
              {_holographic_bot_svg(size=96)}
              <div>
                <div class="cb-hero-title">Welcome to CB-Assist</div>
                <div class="cb-hero-sub">
                  Holographic Enterprise AI for Commercial Bank policies, incident intelligence,
                  and live MCP service operations. Sign in from the sidebar to initialize your
                  role-scoped neural session.
                </div>
                <div class="cb-pill">
                  <span class="cb-pill-dot"></span>
                  ZERO-TRUST RBAC · READY FOR AUTHENTICATION
                </div>
              </div>
            </div>
            """
        )
    st.markdown(markup, unsafe_allow_html=True)


def build_thinking_orb_html(
    node: str,
    *,
    state_label: str = "",
    route: str = "",
) -> str:
    """Build pure-CSS/SVG HTML for the live thinking orb reflecting the active graph node."""
    normalized = (node or "supervisor").strip().lower()
    stage_key, default_label, accent = _NODE_META.get(
        normalized,
        ("route", "Neural Core · Processing request", "#00D4FF"),
    )
    safe_label = html.escape(default_label)
    meta_parts: list[str] = [f"Active node: {html.escape(normalized)}"]
    if route:
        meta_parts.append(f"Route: {html.escape(route)}")
    elif state_label:
        meta_parts.append(html.escape(state_label))
    meta_line = " · ".join(meta_parts)

    stage_order = [key for key, _ in _PIPELINE_STAGES]
    active_idx = stage_order.index(stage_key) if stage_key in stage_order else 0
    stage_pills: list[str] = []
    for idx, (_, title) in enumerate(_PIPELINE_STAGES):
        if idx < active_idx:
            cls = "cb-stage cb-stage-done"
            prefix = "✓ "
        elif idx == active_idx:
            cls = "cb-stage cb-stage-active"
            prefix = "● "
        else:
            cls = "cb-stage"
            prefix = ""
        stage_pills.append(f'<span class="{cls}">{prefix}{html.escape(title)}</span>')

    orb_svg = f"""
    <svg width="42" height="42" viewBox="0 0 60 60" fill="none"
         xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <g class="cb-orbit-fast">
        <circle cx="30" cy="30" r="24" stroke="{accent}" stroke-width="2"
                stroke-dasharray="22 14" opacity="0.9"/>
        <circle cx="54" cy="30" r="3" fill="{accent}"/>
      </g>
      <g class="cb-orbit-ccw">
        <circle cx="30" cy="30" r="17" stroke="#67E8F9" stroke-width="1.4"
                stroke-dasharray="10 10" opacity="0.75"/>
      </g>
      <g class="cb-core-glow">
        <circle cx="30" cy="30" r="9" fill="{accent}" opacity="0.88"/>
        <circle cx="30" cy="30" r="4.2" fill="#E0F7FF"/>
      </g>
    </svg>
    """

    return _compact_html(
        f"""
        <div class="cb-orb-card">
          <div class="cb-orb-top">
            {orb_svg}
            <div class="cb-orb-text">
              <div class="cb-orb-label">{safe_label}</div>
              <div class="cb-orb-meta">{meta_line}</div>
            </div>
            <div class="cb-bars" aria-hidden="true">
              <span></span><span></span><span></span><span></span><span></span>
            </div>
          </div>
          <div class="cb-stages">{"".join(stage_pills)}</div>
        </div>
        """
    )


def render_thinking_orb(
    slot: Any,
    node: str,
    *,
    state_label: str = "",
    route: str = "",
) -> None:
    """Render the live animated thinking orb into a Streamlit `st.empty()` placeholder."""
    slot.markdown(
        build_thinking_orb_html(node, state_label=state_label, route=route),
        unsafe_allow_html=True,
    )


_NEURON_NODES: tuple[tuple[int, int, float], ...] = (
    # (cx, cy, delay_s) — 3-layer neural mesh (input -> hidden -> output)
    (34, 30, 0.0),
    (34, 66, 0.6),
    (34, 102, 1.2),
    (118, 22, 0.3),
    (118, 54, 0.9),
    (118, 86, 1.5),
    (118, 114, 0.5),
    (208, 36, 0.8),
    (208, 72, 1.4),
    (208, 104, 0.2),
    (286, 48, 1.1),
    (286, 86, 0.4),
)

_NEURON_LINKS: tuple[tuple[int, int, float], ...] = (
    # (from_idx, to_idx, delay_s)
    (0, 3, 0.0),
    (0, 4, 0.4),
    (1, 3, 0.8),
    (1, 4, 0.2),
    (1, 5, 1.1),
    (2, 5, 0.5),
    (2, 6, 0.9),
    (3, 7, 0.3),
    (4, 7, 1.0),
    (4, 8, 0.1),
    (5, 8, 0.7),
    (5, 9, 1.3),
    (6, 9, 0.6),
    (7, 10, 0.2),
    (8, 10, 0.9),
    (8, 11, 0.4),
    (9, 11, 1.2),
)


def build_neural_mesh_html(*, active: bool = False, active_node: str = "") -> str:
    """Build pure-CSS/SVG HTML for the right-panel animated linking neuron mesh."""
    flow_dur = "1.4s" if active else "3.4s"
    fire_dur = "1.5s" if active else "3.0s"
    card_cls = "cb-neural-card cb-neural-active" if active else "cb-neural-card"
    status_text = (
        f"ACTIVE · {html.escape(active_node.upper())}"
        if active and active_node
        else ("ACTIVE · STREAMING" if active else "STANDBY · READY")
    )

    base_lines: list[str] = []
    flow_lines: list[str] = []
    for src, dst, delay in _NEURON_LINKS:
        x1, y1, _ = _NEURON_NODES[src]
        x2, y2, _ = _NEURON_NODES[dst]
        base_lines.append(
            f'<line class="cb-synapse-base" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
        )
        flow_lines.append(
            f'<line class="cb-synapse-flow" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'style="--cb-flow:{flow_dur};--cb-delay:-{delay}s"/>'
        )

    dots: list[str] = []
    for cx, cy, delay in _NEURON_NODES:
        dots.append(
            f'<circle class="cb-neuron-ring" cx="{cx}" cy="{cy}" r="5.5" '
            f'style="--cb-fire:{fire_dur};--cb-delay:-{delay}s"/>'
        )
        dots.append(
            f'<circle class="cb-neuron-core" cx="{cx}" cy="{cy}" r="3.4" '
            f'style="--cb-fire:{fire_dur};--cb-delay:-{delay}s"/>'
        )

    return _compact_html(
        f"""
        <div class="{card_cls}">
          <div class="cb-neural-hdr">
            <span>NEURAL MESH</span>
            <span>{status_text}</span>
          </div>
          <svg class="cb-neural-svg" viewBox="0 0 320 132"
               xmlns="http://www.w3.org/2000/svg" aria-label="Animated Neural Mesh">
            {"".join(base_lines)}
            {"".join(flow_lines)}
            {"".join(dots)}
          </svg>
        </div>
        """
    )


def render_neural_mesh(slot: Any, *, active: bool = False, active_node: str = "") -> None:
    """Render the right-panel animated neuron mesh into a Streamlit placeholder."""
    slot.markdown(
        build_neural_mesh_html(active=active, active_node=active_node),
        unsafe_allow_html=True,
    )
