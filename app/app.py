import os

import gradio as gr

from predictor import InputError, Predictor

NAMES = {
    "credit_card": "Credit card",
    "credit_reporting": "Credit reporting",
    "debt_collection": "Debt collection",
    "mortgages_and_loans": "Mortgages and loans",
    "retail_banking": "Retail banking",
}
EXAMPLES = [
    "I was charged twice for the same purchase on my Visa credit card and the bank refuses to refund the duplicate charge.",
    "There is a late payment on my Experian report that is not mine. I disputed it twice and they still did not remove it.",
    "A collection agency keeps calling me at work about a medical debt I already paid in full last year.",
    "My mortgage servicer added fees to my escrow account and now my monthly payment went up by $300.",
    "My checking account was closed without notice and the bank is holding my direct deposit.",
]
PORTFOLIO_URL = os.environ.get("PORTFOLIO_URL", "https://www.remonehab.dev")

predictor = Predictor()


def classify(text):
    try:
        result = predictor.predict(text)
    except InputError as e:
        # a pop-up error left the last answer on screen next to it, so I clear the bars and show the reason instead
        return None, f"**{e}**"
    probs = {NAMES[team]: p for team, p in result["probs"].items()}
    if result["unsure"]:
        first, second = sorted(probs, key=probs.get, reverse=True)[:2]
        note = (f"**Not sure.** Best guesses: {first} ({probs[first]:.0%}) or {second} ({probs[second]:.0%}). "
                "Please check this one by hand.")
    else:
        note = f"**{NAMES[result['team']]}**, {result['confidence']:.0%} sure."
    return probs, note


SURFACE, SURFACE_LOWEST, SURFACE_LOW, SURFACE_HIGH = "#111415", "#0c0f10", "#191c1d", "#282a2b"
ON_SURFACE, ON_SURFACE_VARIANT, OUTLINE, OUTLINE_VARIANT = "#e1e3e4", "#b9cbbb", "#849587", "#3b4b3e"
ACCENT, ACCENT_HOVER = "#00ff99", "#00e187"
GREEN = gr.themes.Color(c50="#e6fff4", c100="#b3ffe0", c200="#80ffcc", c300="#4dffb8", c400="#1affa3", c500=ACCENT,
                        c600=ACCENT_HOVER, c700="#00b36b", c800="#00804d", c900="#004d2e", c950="#00331f")


def dark_only(theme, **values):
    return theme.set(**values, **{f"{k}_dark": v for k, v in values.items() if hasattr(theme, f"{k}_dark")})


THEME = dark_only(
    gr.themes.Base(primary_hue=GREEN, radius_size=gr.themes.sizes.radius_lg,
                   font=[gr.themes.GoogleFont("Geist"), "ui-sans-serif", "system-ui", "sans-serif"],
                   font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"]),
    body_background_fill=SURFACE, body_text_color=ON_SURFACE, body_text_color_subdued=ON_SURFACE_VARIANT,
    background_fill_primary=SURFACE, background_fill_secondary=SURFACE_LOW,
    block_background_fill="rgba(29, 32, 33, 0.6)", block_border_color="rgba(59, 75, 62, 0.3)", block_shadow="none",
    block_label_background_fill=SURFACE_LOW, block_label_text_color=ON_SURFACE_VARIANT, block_label_border_color=OUTLINE_VARIANT,
    block_title_text_color=ON_SURFACE, border_color_primary=OUTLINE_VARIANT, border_color_accent=ACCENT,
    color_accent=ACCENT, color_accent_soft="rgba(0, 255, 153, 0.15)", loader_color=ACCENT,
    input_background_fill=SURFACE_LOWEST, input_border_color=OUTLINE_VARIANT, input_border_color_focus=ACCENT,
    input_placeholder_color=OUTLINE,
    button_primary_background_fill=ACCENT, button_primary_background_fill_hover=ACCENT_HOVER,
    button_primary_text_color=SURFACE_LOWEST, button_primary_text_color_hover=SURFACE_LOWEST,
    button_primary_border_color=ACCENT, button_primary_shadow_hover="0 0 15px rgba(0, 255, 153, 0.3)",
    button_secondary_background_fill=SURFACE_LOW, button_secondary_background_fill_hover=SURFACE_HIGH,
    button_secondary_border_color=OUTLINE_VARIANT, button_secondary_text_color=ON_SURFACE,
    link_text_color=ACCENT, link_text_color_hover=ACCENT_HOVER, link_text_color_visited=ACCENT, link_text_color_active=ACCENT,
    code_background_fill=SURFACE_LOW, error_text_color="#fca5a5",
)

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&display=swap">')

CSS = f"""
body {{
  background-color: {SURFACE} !important;
  background-image: linear-gradient(rgba(255,255,255,.03) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.03) 1px, transparent 1px) !important;
  background-size: 40px 40px !important;
}}
gradio-app, .gradio-container {{ background: transparent !important; }}
.gradio-container {{ max-width: 64rem !important; margin: 0 auto !important; }}
.glass {{ backdrop-filter: blur(12px); }}
#site-nav {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding-top: .5rem; }}
#site-nav .brand {{ font-family: "JetBrains Mono", monospace; font-size: .875rem; color: {ON_SURFACE_VARIANT}; }}
#site-nav .pill {{
  border: 1px solid rgba(0,255,153,.4); border-radius: 9999px; padding: .375rem 1rem;
  color: {ACCENT}; font-size: .875rem; font-weight: 500; text-decoration: none; transition: border-color .15s, box-shadow .15s;
}}
#site-nav .pill:hover {{ border-color: {ACCENT}; box-shadow: 0 0 15px rgba(0,255,153,.3); }}
#site-nav .pill:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
#hero {{ display: flex; flex-direction: column; align-items: center; gap: .75rem; padding: 2.5rem 0 1.5rem; text-align: center; }}
#hero .eyebrow {{ font-family: "JetBrains Mono", monospace; font-size: .75rem; letter-spacing: .1em; text-transform: uppercase; color: {ACCENT}; }}
#hero h1 {{ margin: 0; font-family: "Space Grotesk", sans-serif; font-weight: 700; font-size: clamp(2.25rem, 7vw, 3.75rem);
           line-height: 1.1; letter-spacing: -.02em; color: {ON_SURFACE}; }}
#hero h1 span {{ color: {ACCENT}; }}
#hero p {{ margin: 0; max-width: 36rem; color: {ON_SURFACE_VARIANT}; }}
#verdict {{ font-family: "Space Grotesk", sans-serif; font-size: 1.125rem; min-height: 1.75rem; }}
#verdict strong {{ color: {ACCENT}; }}
.glass h2.output-class {{ font-family: "Space Grotesk", sans-serif; font-weight: 700; letter-spacing: -.01em; }}
#notice {{ border-top: 1px solid rgba(59,75,62,.4); margin-top: .5rem; padding: 1.5rem 0 1rem; text-align: center;
          font-size: .875rem; color: {ON_SURFACE_VARIANT}; }}
#notice p {{ margin: 0 auto .5rem; max-width: 48rem; }}
#notice a {{ color: {ACCENT}; text-decoration: none; }}
#notice a:hover {{ text-decoration: underline; }}
@media (max-width: 767px) {{ .glass {{ backdrop-filter: none; background: rgba(24,27,28,.95) !important; }} }}
"""

HEADER = f"""
<nav id="site-nav" aria-label="Site">
  <span class="brand">complaint classifier</span>
  <a class="pill" href="{PORTFOLIO_URL}" target="_blank" rel="noreferrer">Portfolio ↗</a>
</nav>
<header id="hero">
  <span class="eyebrow">DistilBERT · ONNX Runtime · Gradio</span>
  <h1>Complaint <span>Classifier</span></h1>
  <p>Paste a customer's bank complaint and see which of 5 teams should handle it, and how sure the model is.</p>
</header>
"""

NOTICE = f"""
<footer id="notice">
  <p>DistilBERT fine-tuned on about 98,000 U.S. consumer complaints (CFPB, 2020 to 2021), shrunk to int8 ONNX.
  On complaints it never saw, it picks the right team about 85% of the time. English only.</p>
  <p><a href="{PORTFOLIO_URL}" target="_blank" rel="noreferrer">More projects on my portfolio ↗</a></p>
</footer>
"""

with gr.Blocks(title="Complaint Classifier", analytics_enabled=False) as demo:
    gr.HTML(HEADER, apply_default_css=False, js_on_load=None)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=300):
            text = gr.Textbox(label="Complaint", lines=7, max_lines=20,
                              placeholder="For example: A debt collector keeps calling me about a loan I already paid off.",
                              elem_classes="glass")
            button = gr.Button("Find the team", variant="primary")
            gr.Examples(EXAMPLES, inputs=text, label="Try one")
        with gr.Column(scale=2, min_width=280):
            note = gr.Markdown("The team and how sure the model is appear here.", elem_id="verdict")
            teams = gr.Label(num_top_classes=5, label="Teams", elem_classes="glass")
    gr.HTML(NOTICE, apply_default_css=False, js_on_load=None)
    button.click(classify, inputs=text, outputs=[teams, note], api_name="classify")

# 2 at a time so a burst of requests can't eat all the server's memory, the rest wait in line
demo.queue(max_size=20, default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
                theme=THEME, css=CSS, head=HEAD, footer_links=[])
