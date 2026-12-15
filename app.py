"""Eye check: a local web app. Upload eye photos, get the trained model's result and, if you choose, Claude's review.

Run:  python app.py
A browser tab opens by itself. The address is also printed in the terminal. Nothing is shared publicly.
"""
import base64
import html
import io

import gradio as gr
import numpy as np
from markdown_it import MarkdownIt
from PIL import Image

import eyecheck as ec

LOCAL, SUB, CLAUDE = "local", "subscription", "claude"
MODES = [("🖥️  Trained model only - free, private, runs on this computer", LOCAL),
         ("⭐  Trained model + Claude Opus with my Claude subscription (Pro or Max, through Claude Code)", SUB),
         ("✨  Trained model + Claude with an API account (pay per photo) for things the model wasn't trained on", CLAUDE)]
URGENCY = {"nothing_notable": ("Nothing notable", "good"), "routine_eye_exam": ("Mention at your next eye exam", "blue"),
           "see_eye_doctor_soon": ("See an eye doctor soon", "warn"), "urgent_care_today": ("Seek urgent care today", "bad")}
md = MarkdownIt()
esc = html.escape

CSS = """
.gradio-container {max-width: 980px !important; margin: auto;}
#hero {text-align: center; padding: 18px 0 4px;}
#hero h1 {font-size: 2.3em; margin-bottom: 4px;}
#hero p {opacity: .8; margin: 0;}
.step-title {font-size: 1.15em; font-weight: 600; margin: 6px 0 2px;}
#mode .wrap {flex-direction: column; gap: 8px;}
#mode label {width: 100%; padding: 14px 16px !important; border-radius: 12px !important; font-size: 1.02em;}
#check-btn {font-size: 1.15em; padding: 14px; background: #0f766e !important; color: #fff !important;}
.card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 16px; margin: 14px 0;
       background: var(--block-background-fill);}
.card h3 {margin: 0 0 10px;}
.eye {display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; margin: 10px 0;}
.eye figure {margin: 0; text-align: center; font-size: .8em; opacity: .9;}
.eye img {width: 170px; height: 170px; object-fit: cover; border-radius: 10px; display: block;}
.eye .info {flex: 1; min-width: 240px;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; color: #fff; margin-bottom: 8px;}
.good {background: #2e9e5b;} .warn {background: #d98a1c;} .bad {background: #d64545;} .blue {background: #3a7bd5;}
.muted {background: #7a7f87;}
.bar {display: flex; align-items: center; gap: 8px; font-size: .88em; margin: 3px 0;}
.bar span {flex-shrink: 0;} .bar span:first-child {width: 110px;} .bar span:last-child {width: 40px; text-align: right;}
.bar .track {flex: 1; height: 9px; background: var(--border-color-primary); border-radius: 9px; overflow: hidden;}
.bar .fill {height: 100%; background: #3a7bd5; border-radius: 9px;}
.bar .fill.top {background: #d64545;} .bar .fill.top.normal {background: #2e9e5b;}
.note {font-size: .9em; opacity: .85; margin-top: 6px;}
.claude {border-top: 1px dashed var(--border-color-primary); margin-top: 12px; padding-top: 10px;}
.thumbs {display: flex; gap: 8px; flex-wrap: wrap;}
.thumbs img {width: 84px; height: 84px; object-fit: cover; border-radius: 8px;}
#claude-box, #sub-box {padding: 12px 16px;}
#status-ok {color: #2e9e5b; font-weight: 600;} #status-bad {color: #d64545; font-weight: 600;}
"""


def data_uri(img, side: int = 340) -> str:
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img.copy()
    img = img.convert("RGB"); img.thumbnail((side, side))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heat_overlay(r: ec.EyeResult) -> Image.Image:
    import matplotlib
    heat = (matplotlib.colormaps["jet"](r.heatmap)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray((0.6 * r.model_input * (255 if r.model_input.max() <= 1 else 1) + 0.4 * heat).clip(0, 255).astype(np.uint8))


def eye_html(r: ec.EyeResult) -> str:
    if not r.is_eye:
        badge = f'<span class="badge muted">Not an eye ({r.not_eye_prob:.0%} sure)</span>'
        return (f'<div class="eye"><figure><img src="{data_uri(r.crop)}"><figcaption>your photo</figcaption></figure>'
                f'<div class="info">{badge}<div class="note">This doesn\'t look like an eye. Upload a clear close-up of an '
                f'eye, or a face photo taken from about 30 cm.</div></div></div>')
    p = r.probs[r.top]
    if not r.confident:
        badge = f'<span class="badge warn">Inconclusive - top guess {esc(r.top)} {p:.0%}</span>'
    elif r.top == "normal":
        badge = f'<span class="badge good">Looks normal ({p:.0%})</span>'
    else:
        badge = f'<span class="badge bad">Resembles {esc(r.top)} ({p:.0%})</span>'
    bars = "".join(
        f'<div class="bar"><span>{esc(c)}</span><div class="track"><div class="fill{" top " + c if c == r.top else ""}" '
        f'style="width:{v * 100:.0f}%"></div></div><span>{v:.0%}</span></div>'
        for c, v in sorted(r.probs.items(), key=lambda kv: -kv[1]))
    tip = "" if r.confident else '<div class="note">The model isn\'t sure. Retake the photo in daylight, without flash, eye in focus.</div>'
    return (f'<div class="eye"><figure><img src="{data_uri(r.crop)}"><figcaption>{esc(r.label)}</figcaption></figure>'
            f'<figure><img src="{data_uri(heat_overlay(r))}"><figcaption>where the model looked</figcaption></figure>'
            f'<div class="info">{badge}{bars}{tip}</div></div>')


def review_html(rv: ec.ClaudeReview) -> str:
    text, cls = URGENCY[rv.urgency]
    out = [f'<div class="claude"><b>Claude\'s review</b> <span class="note">(not measured like the trained model)</span><br>'
           f'<span class="badge {cls}">{text}</span> {esc(rv.urgency_reason)}<p>{esc(rv.summary)}</p>']
    if not rv.is_eye_photo:
        out.insert(1, "<p>⚠️ Claude doesn't think this is an eye photo.</p>")
    if rv.findings:
        out.append("<b>What Claude noticed</b><ul>" + "".join(
            f"<li>{esc(f.observation)} <i>({esc(f.location)})</i> - could fit: "
            f"{esc(', '.join(f.possible_conditions) or 'no specific condition')} [{f.confidence} confidence]</li>"
            for f in rv.findings) + "</ul>")
    out.append(f'<div class="note"><b>About the trained model\'s result:</b> {esc(rv.classifier_comment)}<br>'
               f'<b>Photo quality:</b> {esc(rv.photo_quality)} - {esc(rv.photo_quality_notes)}</div></div>')
    return "".join(out)


def check(files, mode, key, progress=gr.Progress()):
    if not files:
        return '<div class="card">Add at least one photo first (step 2).</div>'
    cards = []
    for i, path in enumerate(files):
        name = esc(path.rsplit("/", 1)[-1])
        progress(i / len(files), desc=f"Checking {name}")
        try:
            photo = ec.load_photo(path)
        except Exception:
            cards.append(f'<div class="card"><h3>{name}</h3>Couldn\'t open this file as a photo.</div>')
            continue
        warnings, results = ec.quality_warnings(photo), ec.classify(photo)
        body = "".join(eye_html(r) for r in results)
        if warnings:
            body = f'<div class="note">⚠️ Photo: {esc("; ".join(warnings))}</div>' + body
        if mode in (SUB, CLAUDE) and any(r.is_eye for r in results):
            progress((i + 0.5) / len(files), desc=f"Asking Claude about {name} (up to a minute)")
            try:
                review = (ec.claude_code_review(photo, results) if mode == SUB
                          else ec.claude_review(photo, results, api_key=(key or "").strip() or None))
                body += review_html(review)
            except RuntimeError as e:
                body += f'<div class="claude">⚠️ {esc(str(e).replace("`", ""))}</div>'
        elif mode in (SUB, CLAUDE):
            body += '<div class="claude note">Claude skipped: no eye was recognised, so the photo wasn\'t sent.</div>'
        cards.append(f'<div class="card"><h3>{name}</h3>{body}</div>')
    return "".join(cards)


def preview(files):
    imgs = []
    for f in files or []:
        try:
            imgs.append(f'<img src="{data_uri(ec.load_photo(f), 168)}">')  # load_photo converts HEIC, so it previews too
        except Exception:
            pass
    return f'<div class="thumbs">{"".join(imgs)}</div>' if imgs else ""


def connect(key):
    ok, msg = ec.claude_connection((key or "").strip() or None)
    return f'<span id="status-{"ok" if ok else "bad"}">{"✓" if ok else "✗"} {esc(msg.replace("`", ""))}</span>'


def check_sub():
    ok, msg = ec.claude_code_available()
    return f'<span id="status-{"ok" if ok else "bad"}">{"✓" if ok else "✗"} {esc(msg.replace("`", ""))}</span>'


def show_connection(mode):
    return gr.update(visible=mode == SUB), gr.update(visible=mode == CLAUDE)


with gr.Blocks(title="Eye check") as demo:
    gr.HTML('<div id="hero"><h1>👁️ Eye check</h1><p>Screen a photo of an eye for 5 visible conditions: '
            'cataract, conjunctivitis, pterygium, stye, or normal.</p></div>')

    gr.HTML('<div class="step-title">1 · Choose how to check</div>')
    mode = gr.Radio(MODES, value=LOCAL, show_label=False, elem_id="mode")
    with gr.Group(visible=False, elem_id="sub-box") as sub_box:
        gr.Markdown(
            "**Use your Claude subscription.** Claude Opus looks for things the model wasn't trained on, such as "
            "a blood patch, yellowish whites, eyelid crusting or a drooping lid. It runs through **Claude Code** on "
            "this computer and counts toward your Pro or Max usage limits, with no extra charge. Each photo with an "
            "eye in it is **sent to Anthropic**.\n\n"
            "**One-time setup:** [install Claude Code](https://claude.com/claude-code), run `claude` in a terminal "
            "and choose to sign in with your Claude account. Then click **Check Claude Code**.")
        sub_btn = gr.Button("Check Claude Code")
        sub_status = gr.HTML('<span class="note">Not checked yet.</span>')
    with gr.Group(visible=False, elem_id="claude-box") as claude_box:
        gr.Markdown(
            "**Connect Claude.** Claude looks for things the model wasn't trained on, such as a blood patch, "
            "yellowish whites, eyelid crusting or a drooping lid. Each photo you check is **sent to Anthropic** "
            "and costs a few cents on your **Anthropic Console** account.\n\n"
            "ℹ️ This option uses a Console account (pay as you go), which you can create at "
            "[platform.claude.com](https://platform.claude.com). Have a Pro or Max subscription? Pick the option above instead.\n\n"
            "**Option A: sign in in your browser (recommended).** In a terminal, run `ant auth login`, then click "
            "**Check connection**. ([Install the `ant` tool](https://github.com/anthropics/anthropic-cli))\n\n"
            "**Option B: paste an API key.** Create one on the "
            "[API keys page](https://platform.claude.com/settings/keys) and paste it below. "
            "It stays in this page's memory and is never saved to disk.")
        with gr.Row():
            key_box = gr.Textbox(placeholder="sk-ant-...  (leave empty for Option A)", type="password",
                                 show_label=False, scale=4)
            connect_btn = gr.Button("Check connection", scale=1)
        status = gr.HTML('<span class="note">Not checked yet.</span>')

    gr.HTML('<div class="step-title">2 · Add your eye photos</div>')
    gr.Markdown("Drop photos here or click to browse (JPG, PNG or iPhone HEIC; several at once is fine). "
                "**Best results:** daylight, no flash, eye in focus, eyelids visible. Use either one eye filling "
                "most of the photo, or a face photo from about 30 cm (each eye is checked separately).")
    files = gr.File(file_count="multiple", type="filepath", file_types=["image", ".heic", ".HEIC"],
                    show_label=False, height=170)
    thumbs = gr.HTML()

    gr.HTML('<div class="step-title">3 · Check</div>')
    run = gr.Button("Check my eyes", variant="primary", elem_id="check-btn")
    results = gr.HTML()
    gr.Markdown("**Not a medical device and not a diagnosis.** A phone photo shows only the outside of the eye: "
                "glaucoma and retina problems can't be seen. If anything worries you, or you have pain or vision "
                "changes, see an eye doctor. "
                "[Project page and how it works](https://github.com/pafumat/eye-disease-detector)")

    mode.change(show_connection, mode, [sub_box, claude_box])
    sub_btn.click(check_sub, None, sub_status)
    files.change(preview, files, thumbs)
    connect_btn.click(connect, key_box, status)
    key_box.submit(connect, key_box, status)
    run.click(check, [files, mode, key_box], results)

if __name__ == "__main__":
    print("Loading the eye model...", flush=True)
    ec.load_model()  # download (first run only) and load before the page opens
    theme = gr.themes.Soft(primary_hue="teal", radius_size="lg")
    demo.launch(inbrowser=True, prevent_thread_lock=True, theme=theme, css=CSS, quiet=True, footer_links=["settings"])  # local only: 127.0.0.1, no share link
    print(f"\n  Eye check is running. Open this address if no browser tab appeared:\n\n      {demo.local_url}\n\n"
          "  Keep this window open while you use it. Press Ctrl+C to stop.\n", flush=True)
    demo.block_thread()
