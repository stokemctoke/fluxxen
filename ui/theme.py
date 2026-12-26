"""Colours, fonts and page scripts."""

from urllib.parse import quote

import gradio as gr

BACKGROUND = "#000111"
PANEL = "#2B2B2B"
TEXT = "#F4F6F8"
MUTED = "#9CA3AF"
ACCENT = "#FFFF00"
ACCENT_2 = "#00FFFF"
WARNING = "#FAA307"
WAITING = "#1B1C2E"  # slots for images that are still to come

# Borders that show which images were made together, used in turn. Change, add or remove any.
# Yellow, cyan and orange are left out: they mean Generate, selected and warning.
BATCH_COLOURS = [
    "#FF2BD6",  # hot pink
    "#9D5CFF",  # violet
    "#2D7DFF",  # electric blue
    "#39FF14",  # neon green
    "#FF3864",  # neon red
]
BATCH_BORDER = "2px"
THUMBNAIL_BORDER = "4px"  # wider, so that groups stand out at a small size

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


def icon(shapes):
    """A line drawing as a data address, for use in CSS."""
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' "
        f"stroke-linecap='round' stroke-linejoin='round'>{shapes}</svg>"
    )
    return f"data:image/svg+xml,{quote(svg)}"


css = f"""
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600&display=swap');
.gradio-container {{ width: 100% !important; max-width: 1100px !important; margin: 0 auto !important; }}
#title h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.1rem; font-weight: 600;
  letter-spacing: .14em; text-transform: uppercase; color: {TEXT}; margin: 0; }}
#prompt textarea {{ font-size: 1.1rem; line-height: 1.5; padding-right: 60px; }}
/* Icons in the corner of the prompt box, with their names as tooltips. */
#prompt-box {{ position: relative; }}
#prompt-tools {{ position: absolute; top: 8px; right: 16px; width: 36px !important; min-width: 0 !important; gap: 6px; z-index: 2; }}
.tool {{ position: relative; width: 36px; min-width: 36px; height: 36px; padding: 0; font-size: 0; overflow: visible;
  background: {BACKGROUND}; border: 1px solid #4A4A4A; color: {TEXT}; }}
.tool:hover, .tool:focus-visible {{ color: {ACCENT_2}; border-color: {ACCENT_2}; }}
.tool::before {{ content: ""; width: 20px; height: 20px; background: currentColor; mask: var(--icon) center / contain no-repeat; }}
#wand {{ --icon: url("{icon('<path d="M4 20 15 9m-2-2 4 4 2-2-4-4zM19 14v4m-2-2h4M7 3v4M5 5h4"/>')}"); }}
#undo {{ --icon: url("{icon('<path d="M9 7 4 12l5 5M4 12h10a6 6 0 0 1 6 6v1"/>')}"); }}
.tool::after {{ position: absolute; right: calc(100% + 8px); top: 50%; transform: translateY(-50%); padding: 4px 10px;
  border-radius: 4px; background: {BACKGROUND}; color: {TEXT}; font-size: .8rem; white-space: nowrap; pointer-events: none;
  opacity: 0; }}
#wand::after {{ content: "Improve prompt" / ""; }}
#undo::after {{ content: "Undo" / ""; }}
.tool:hover::after, .tool:focus-visible::after {{ opacity: 1; }}
.tool.busy {{ opacity: 1; color: {ACCENT_2}; border-color: {ACCENT_2}; animation: fluxxen-wait 1.2s ease-in-out infinite; }}
#generate, #stop {{ font-family: 'Space Grotesk', sans-serif; letter-spacing: .08em;
  text-transform: uppercase; min-height: 100%; }}
/* Stop fills with the batch's colour as steps finish. The filled part is a second, dark-on-colour copy of the
   button laid over the first, so the word stays readable where the edge crosses it. */
#stop {{ position: relative; overflow: hidden; background: {PANEL}; color: {TEXT};
  border: {BATCH_BORDER} solid var(--job, #4A4A4A); }}
#stop:hover {{ background: #3A3A3A; }}
#stop::after {{ content: "Stop"; content: "Stop" / ""; position: absolute; inset: 0; display: flex;
  align-items: center; justify-content: center; background: var(--job, transparent); color: {BACKGROUND};
  clip-path: inset(0 calc(100% - var(--made, 0%)) 0 0); transition: clip-path .3s ease-out; }}

/* The box fits closely round the image, which is never taller than --tallest. Hugging Face shows the app in a
   frame that grows with the page, so vh alone would let the image and the frame stretch each other. */
#stage {{ --tallest: min(58vh, calc(var(--screen-height, 900px) * .58)); gap: 10px; scroll-margin: 12px; }}
#result {{ min-height: 320px; }}
#result img {{ width: auto; height: auto; max-width: 100%; max-height: var(--tallest); object-fit: contain;
  margin: 0 auto; border: {BATCH_BORDER} solid var(--batch, transparent); border-radius: 4px; }}
#batch .grid-wrap {{ height: auto; max-height: none; min-height: 0; overflow: hidden; }}
#batch .grid-container {{ height: auto; gap: 10px; }}
#batch .gallery-item {{ height: auto; min-width: 0; }}
#batch .thumbnail-item {{ width: 100%; height: auto; aspect-ratio: auto; display: flex; align-items: center;
  justify-content: center; background: none; border: 0; box-shadow: none; overflow: hidden; }}
#batch .thumbnail-item img {{ width: auto; height: auto; max-width: 100%; object-fit: contain;
  max-height: calc(var(--tallest) / var(--rows, 1)); border: {BATCH_BORDER} solid var(--batch, transparent);
  border-radius: 4px; }}
#history .thumbnail-item {{ border: {THUMBNAIL_BORDER} solid transparent; box-shadow: none; }}
@keyframes fluxxen-wait {{ 50% {{ opacity: .45; }} }}
@media (prefers-reduced-motion: reduce) {{ #batch img, .tool.busy {{ animation: none !important; }} }}
#batch-style, #progress-style {{ position: absolute; height: 0; overflow: hidden; }}
#fluxxen-full {{ position: fixed; inset: 0; z-index: 9999; overflow: auto; display: flex; background: {BACKGROUND}; }}
#fluxxen-full img {{ margin: auto; max-width: none; flex: none; cursor: zoom-out; }}
#setup input[type=radio]:checked {{ background-color: {ACCENT_2} !important; border-color: {ACCENT_2} !important; }}
#setup input[type=number], #final-prompt textarea {{ background: {BACKGROUND}; }}
#setup-note p {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {WARNING}; }}
#loras-note p, .lora-hint p {{ font-size: .85rem; color: {MUTED}; }}
.lora-hint {{ padding: 0 12px; }}
.lora-hint:not(:has(p)) {{ display: none; }}
#loras-panel .wrap:has(> .wrap-inner), #loras-panel input[type=number] {{ background: {BACKGROUND}; }}
.lora .remove {{ align-self: flex-end; flex: 0 0 auto; border: 1px solid #4A4A4A; }}
#add-triggers {{ align-self: flex-start; max-width: 260px; border: 1px solid #4A4A4A; }}
#info {{ align-self: center; }}
#info p {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {MUTED}; }}
#actions {{ gap: 8px; flex-wrap: wrap; }}
#actions:not(:has(button)) {{ display: none; }}
#actions button {{ flex: 0 1 auto; min-width: 110px; }}
/* Styles look like chips. The real checkboxes stay in place for keyboards and screen readers. */
#styles label {{ border: 1px solid #4A4A4A; border-radius: 999px; padding: 6px 14px; background: {BACKGROUND}; cursor: pointer; }}
#styles label:hover {{ border-color: {MUTED}; }}
#styles label:has(input:checked) {{ border-color: {ACCENT_2}; color: {ACCENT_2}; }}
#styles label:has(input:focus-visible) {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
#styles label input {{ position: absolute; opacity: 0; }}
#styles label span {{ margin: 0; }}
:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
"""


def batch_css(session):
    """Styles that change as images arrive: batch borders, the open image and the empty slots."""
    rules, position = [], 0
    for batch in session.batches:
        colour = BATCH_COLOURS[batch.colour % len(BATCH_COLOURS)]
        for item in batch.items:
            position += 1
            outline = f" outline: 2px solid {ACCENT_2}; outline-offset: 2px;" if item is session.shown() else ""
            rules.append(f"#history .gallery-item:nth-child({position}) .thumbnail-item {{ border-color: {colour} !important;{outline} }}")
    if session.batch:
        colour = BATCH_COLOURS[session.batch.colour % len(BATCH_COLOURS)]
        rules.append(f"#stage {{ --batch: {colour}; --rows: {2 if session.batch.slots > 2 else 1}; }}")
        waiting = f"#batch .gallery-item:nth-child(n+{len(session.batch.items) + 1})"
        rules.append(f"{waiting} {{ pointer-events: none; }}")
        # An empty slot fills like Stop does, in a softer shade with a bright edge. --slot is how much is done.
        soft = f"color-mix(in srgb, {colour} 35%, {WAITING})"
        rules.append(
            f"{waiting} img {{ animation: fluxxen-wait 1.8s ease-in-out infinite; background: {WAITING} "
            f"linear-gradient(90deg, {soft} calc(100% - 4px), {colour} calc(100% - 4px)) 0 0 / var(--slot, 0%) 100% no-repeat; "
            "transition: background-size .3s ease-out; }"
        )
    if running := session.running():
        rules.append(f"#stop {{ --job: {BATCH_COLOURS[running.colour % len(BATCH_COLOURS)]}; }}")
    return f"<style>{' '.join(rules)}</style>"


def progress_css(fraction, slot=None):
    """How much of the Stop button is filled, and of the image being made: its position and how much is done."""
    if slot and slot[1] > 0:
        position, done = slot
        filled = f"#batch .gallery-item:nth-child({position + 1}) img {{ --slot: {min(done, 1):.1%}; animation: none !important; }}"
        return progress_css(fraction).replace("</style>", f" {filled}</style>")
    return f"<style>#stop {{ --made: {min(fraction, 1):.1%}; }}</style>"


# Dark mode keeps the palette the same everywhere, including when the app is embedded.
# Enter adds a line to the prompt. Shift+Enter, or Ctrl or Cmd with Enter, generates.
head = """
<script>
(() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "dark") {
    url.searchParams.set("__theme", "dark");
    window.location.replace(url);
    return;
  }
  document.documentElement.style.setProperty("--screen-height", `${window.screen.availHeight}px`);
  const onEnter = (event) => {
    if (event.key !== "Enter" || event.isComposing || !event.target.closest?.("#prompt")) return;
    if (!event.shiftKey && !event.ctrlKey && !event.metaKey) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    if (event.type === "keydown" && !event.repeat) document.querySelector("#generate")?.click();
  };
  // Bring the image area into view when a job starts or a thumbnail is opened.
  document.addEventListener("click", (event) => {
    if (!event.target.closest?.("#generate, #history .thumbnail-item")) return;
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    setTimeout(() => document.querySelector("#stage")?.scrollIntoView(
      { block: "nearest", behavior: calm ? "auto" : "smooth" }), 300);
  });
  // The image at its real size, scrolling if it is bigger than the screen. Click or Esc closes it.
  window.fluxxenFullSize = () => {
    const source = document.querySelector("#result img");
    if (!source || document.querySelector("#fluxxen-full")) return;
    const layer = document.createElement("div");
    layer.id = "fluxxen-full";
    const image = new Image();
    image.src = source.src;
    image.alt = "Full size result. Click to close.";
    layer.append(image);
    const close = () => {
      layer.remove();
      document.removeEventListener("keydown", onEscape);
      document.removeEventListener("fullscreenchange", onChange);
      if (document.fullscreenElement) document.exitFullscreen();
    };
    const onEscape = (event) => event.key === "Escape" && close();
    const onChange = () => document.fullscreenElement || close();
    layer.addEventListener("click", close);
    document.addEventListener("keydown", onEscape);
    document.body.append(layer);
    // Some embedded pages may not go full screen; the layer still covers the window.
    layer.requestFullscreen?.().then(() => document.addEventListener("fullscreenchange", onChange)).catch(() => {});
  };
  document.addEventListener("keydown", onEnter, true);
  document.addEventListener("keypress", onEnter, true);
})();
</script>
"""
