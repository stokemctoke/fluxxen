"""Colours, fonts and page scripts."""

import gradio as gr

BACKGROUND = "#000111"
PANEL = "#2B2B2B"
TEXT = "#F4F6F8"
MUTED = "#9CA3AF"
ACCENT = "#FFFF00"
ACCENT_2 = "#00FFFF"
WARNING = "#FAA307"

theme = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill_dark=BACKGROUND,
    body_text_color_dark=TEXT,
    body_text_color_subdued_dark=MUTED,
    background_fill_primary_dark=BACKGROUND,
    background_fill_secondary_dark=PANEL,
    block_background_fill_dark=PANEL,
    block_border_width="0px",
    block_label_background_fill_dark=PANEL,
    block_label_text_color_dark=MUTED,
    border_color_primary_dark="#3A3A3A",
    input_background_fill_dark=PANEL,
    input_border_color_focus_dark=ACCENT,
    input_placeholder_color_dark=MUTED,
    button_primary_background_fill_dark=ACCENT,
    button_primary_background_fill_hover_dark="#E6E600",
    button_primary_text_color_dark=BACKGROUND,
    button_secondary_background_fill_dark=PANEL,
    button_secondary_text_color_dark=TEXT,
    color_accent=ACCENT_2,
    link_text_color_dark=ACCENT_2,
)

css = f"""
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600&display=swap');
.gradio-container {{ width: 100% !important; max-width: 1100px !important; margin: 0 auto !important; }}
#title h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.1rem; font-weight: 600;
  letter-spacing: .14em; text-transform: uppercase; color: {TEXT}; margin: 0; }}
#prompt textarea {{ font-size: 1.1rem; line-height: 1.5; }}
#generate, #stop {{ font-family: 'Space Grotesk', sans-serif; letter-spacing: .08em;
  text-transform: uppercase; min-height: 100%; }}
#result {{ min-height: 320px; }}
#result img {{ max-height: 58vh; object-fit: contain; }}
#setup input[type=radio]:checked {{ background-color: {ACCENT_2} !important; border-color: {ACCENT_2} !important; }}
#setup input[type=number] {{ background: {BACKGROUND}; }}
#setup-note p {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {WARNING}; }}
#info {{ align-self: center; }}
#info p {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {MUTED}; }}
#download {{ flex-grow: 0; }}
:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
"""

# Dark mode keeps the palette the same everywhere, including when the app is embedded.
# Gradio's own multi-line boxes submit on Shift+Enter; this swaps it round.
head = """
<script>
(() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "dark") {
    url.searchParams.set("__theme", "dark");
    window.location.replace(url);
    return;
  }
  const onEnter = (event) => {
    if (event.key !== "Enter" || event.isComposing || !event.target.closest?.("#prompt")) return;
    event.stopImmediatePropagation();
    if (event.shiftKey) return;
    event.preventDefault();
    if (event.type === "keydown" && !event.repeat) document.querySelector("#generate")?.click();
  };
  document.addEventListener("keydown", onEnter, true);
  document.addEventListener("keypress", onEnter, true);
})();
</script>
"""
