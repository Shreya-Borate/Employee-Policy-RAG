"""All custom CSS and small HTML snippets for the Streamlit UI.

No external fonts, images or scripts are used. Colors rely on translucent
neutrals so the page stays readable in both light and dark themes.
"""

import html

import streamlit as st

ACCENT = "#6c4cff"
ACCENT_2 = "#22b8cf"

_CSS = f"""
<style>
.block-container {{ padding-top: 1.5rem; max-width: 1100px; }}

/* Hero banner (white text on a saturated gradient reads well in both themes) */
.hero {{
    padding: 1.8rem 2rem; border-radius: 20px; color: #fff; margin-bottom: 1.1rem;
    background: linear-gradient(120deg, {ACCENT} 0%, #4f7cff 55%, {ACCENT_2} 100%);
    box-shadow: 0 10px 30px rgba(108, 76, 255, .28);
}}
.hero h1 {{ margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; color: #fff; }}
.hero p  {{ margin: .4rem 0 0; font-size: 1.02rem; opacity: .92; color: #fff; }}

/* How-it-works strip */
.steps {{ display: flex; flex-wrap: wrap; gap: .6rem; margin-bottom: 1.3rem; }}
.step {{
    flex: 1 1 150px; padding: .75rem 1rem; border-radius: 14px; font-size: .9rem; font-weight: 600;
    background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22);
    box-shadow: 0 1px 4px rgba(0,0,0,.08);
}}
.step .n {{
    display: inline-block; width: 1.5rem; height: 1.5rem; line-height: 1.5rem; text-align: center;
    margin-right: .5rem; border-radius: 50%; font-size: .78rem; color: #fff; background: {ACCENT};
}}

/* Sidebar status badges */
.badge {{
    display: inline-block; padding: .25rem .75rem; border-radius: 999px;
    font-size: .8rem; font-weight: 700; margin: .2rem 0 .6rem;
}}
.badge.ok   {{ background: rgba(34,197,94,.16);  color: #16a34a; border: 1px solid rgba(34,197,94,.45); }}
.badge.none {{ background: rgba(245,158,11,.16); color: #d97706; border: 1px solid rgba(245,158,11,.45); }}

/* Chat */
[data-testid="stChatMessage"] {{
    background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.18);
    border-radius: 16px; padding: .9rem 1.1rem; box-shadow: 0 1px 6px rgba(0,0,0,.06);
}}

/* Source chips + retrieved chunks */
.chip {{
    display: inline-block; padding: .2rem .7rem; margin: .2rem .35rem .2rem 0; border-radius: 999px;
    font-size: .78rem; font-weight: 600; color: {ACCENT};
    background: rgba(108,76,255,.12); border: 1px solid rgba(108,76,255,.40);
}}
.chunk {{
    padding: .7rem 1rem; margin: .45rem 0; border-radius: 12px; font-size: .88rem; line-height: 1.55;
    background: rgba(128,128,128,.10); border-left: 4px solid {ACCENT};
}}
.chunk .h {{ font-weight: 700; font-size: .78rem; color: {ACCENT}; margin-bottom: .25rem; }}

/* Buttons + uploader */
.stButton > button {{ border-radius: 12px; transition: transform .15s ease, box-shadow .15s ease; }}
.stButton > button:hover:not(:disabled) {{ transform: translateY(-1px); box-shadow: 0 4px 12px rgba(108,76,255,.25); }}
.stButton > button[kind="primary"] {{ background: linear-gradient(135deg, {ACCENT}, #4f7cff); border: none; color: #fff; }}
[data-testid="stFileUploader"] section {{
    border: 2px dashed rgba(108,76,255,.5); border-radius: 14px; background: rgba(108,76,255,.05);
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero() -> None:
    st.markdown(
        '<div class="hero"><h1>📄 DocuMind</h1>'
        "<p>Ask questions about your PDFs and get answers grounded in the text.</p></div>"
        '<div class="steps">'
        '<div class="step"><span class="n">1</span>Upload</div>'
        '<div class="step"><span class="n">2</span>Index</div>'
        '<div class="step"><span class="n">3</span>Ask</div>'
        '<div class="step"><span class="n">4</span>Get answer with sources</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def status_badge(indexed_names: list[str]) -> None:
    if indexed_names:
        label = f"Indexed: {html.escape(indexed_names[0])}"
        if len(indexed_names) > 1:
            label += f" +{len(indexed_names) - 1} more"
        st.markdown(f'<span class="badge ok">✔ {label}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge none">Not indexed</span>', unsafe_allow_html=True)


def source_chips(sources: list[tuple[str, object]]) -> None:
    chips = "".join(
        f'<span class="chip">📄 {html.escape(name)} · Page {html.escape(str(page))}</span>'
        for name, page in sources
    )
    if chips:
        st.markdown(chips, unsafe_allow_html=True)


def chunk_card(index: int, name: str, page: object, text: str) -> None:
    st.markdown(
        f'<div class="chunk"><div class="h">#{index} · {html.escape(name)} · Page {html.escape(str(page))}</div>'
        f"{html.escape(text)}</div>",
        unsafe_allow_html=True,
    )
