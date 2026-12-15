"""Eye check: a local web app. Upload eye photos, get the trained model's result and, if you choose, an AI review
(Claude or ChatGPT, through your own plan or an API key).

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

LOCAL, CLAUDE_SUB, CHATGPT_SUB, API = "local", "claude_code", "codex", "api"
MODES = [("🖥️  Trained model only", LOCAL),
         ("🟠  Claude subscription", CLAUDE_SUB),
         ("🟢  ChatGPT subscription", CHATGPT_SUB),
         ("🔑  Anthropic API key", API)]
AI_NAME = {CLAUDE_SUB: "Claude", CHATGPT_SUB: "ChatGPT", API: "Claude"}
URGENCY = {"nothing_notable": ("Nothing notable", "good"), "routine_eye_exam": ("Mention at your next eye exam", "blue"),
           "see_eye_doctor_soon": ("See an eye doctor soon", "warn"), "urgent_care_today": ("Seek urgent care today", "bad")}
md = MarkdownIt()
esc = html.escape

CSS = """
.gradio-container {max-width: 920px !important; margin: auto;}
#hero {text-align: center; padding: 34px 20px 26px; border-radius: 22px; margin-bottom: 8px; color: #fff;
       background: linear-gradient(135deg, #0f766e 0%, #155e75 55%, #1e3a8a 100%);}
#hero h1 {font-size: 2.4em; margin: 0 0 6px; color: #fff;}
#hero p {margin: 0 auto; max-width: 620px; opacity: .92; font-size: 1.05em;}
#hero .pills {margin-top: 14px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap;}
#hero .pills span {background: rgba(255,255,255,.16); padding: 5px 12px; border-radius: 999px; font-size: .85em;}
.step-title {display: flex; align-items: center; gap: 10px; font-size: 1.2em; font-weight: 650; margin: 22px 0 4px;}
.step-title b {display: inline-grid; place-items: center; width: 30px; height: 30px; border-radius: 50%;
               background: #0f766e; color: #fff; font-size: .85em;}
.step-sub {opacity: .75; margin: 0 0 8px 40px; font-size: .95em;}
#mode .wrap {display: grid !important; grid-template-columns: repeat(2, 1fr); gap: 10px;}
#mode label {width: 100%; padding: 16px !important; border-radius: 14px !important; font-size: 1.05em; font-weight: 600;}
@media (max-width: 640px) {#mode .wrap {grid-template-columns: 1fr;}}
.setup {padding: 14px 18px 6px !important; border-radius: 14px !important;}
.setup ol {margin: 6px 0 4px; padding-left: 22px;} .setup li {margin: 4px 0;}
.setup code {font-size: .95em;}
#check-btn {font-size: 1.2em; padding: 16px; border-radius: 14px; background: #0f766e !important; color: #fff !important;}
.card {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 18px; margin: 14px 0;
       background: var(--block-background-fill); box-shadow: 0 2px 10px rgba(0,0,0,.05);}
.card h3 {margin: 0 0 10px; font-size: 1.05em; opacity: .8;}
.eye {display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; margin: 10px 0;}
.eye figure {margin: 0; text-align: center; font-size: .8em; opacity: .9;}
.eye img {width: 150px; height: 150px; object-fit: cover; border-radius: 12px; display: block;}
.eye .info {flex: 1; min-width: 240px;}
.badge {display: inline-block; padding: 5px 13px; border-radius: 999px; font-weight: 650; color: #fff; margin-bottom: 8px;}
.good {background: #2e9e5b;} .warn {background: #d98a1c;} .bad {background: #d64545;} .blue {background: #3a7bd5;}
.muted {background: #7a7f87;}
.bar {display: flex; align-items: center; gap: 8px; font-size: .88em; margin: 3px 0;}
.bar span {flex-shrink: 0;} .bar span:first-child {width: 110px;} .bar span:last-child {width: 40px; text-align: right;}
.bar .track {flex: 1; height: 9px; background: var(--border-color-primary); border-radius: 9px; overflow: hidden;}
.bar .fill {height: 100%; background: #3a7bd5; border-radius: 9px;}
.bar .fill.top {background: #d64545;} .bar .fill.top.normal {background: #2e9e5b;}
.note {font-size: .9em; opacity: .8; margin-top: 6px;}
.ai {margin-top: 14px; padding: 14px 16px; border-radius: 12px; background: var(--background-fill-secondary);}
.ai .head {display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px;}
.ai .head .badge {margin: 0;} .ai p {margin: 6px 0;}
.ai ul {margin: 6px 0; padding-left: 20px;} .ai li {margin: 3px 0;}
.ai .conf {font-size: .8em; opacity: .7;}
.ai .ok {color: #2e9e5b; font-size: .92em;}
.ai .meta {font-size: .82em; opacity: .7; margin-top: 8px;}
.thumbs {display: flex; gap: 8px; flex-wrap: wrap;}
.thumbs img {width: 84px; height: 84px; object-fit: cover; border-radius: 10px;}
#status-ok {color: #2e9e5b; font-weight: 600;} #status-bad {color: #d64545; font-weight: 600;}
#foot {font-size: .85em; opacity: .75; text-align: center; margin-top: 18px;}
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


def review_html(rv: ec.ClaudeReview, who: str) -> str:
    text, cls = URGENCY[rv.urgency]
    out = [f'<div class="ai"><div class="head"><b>{who}\'s review</b><span class="badge {cls}">{text}</span></div>']
    if not rv.is_eye_photo:
        out.append(f"<p>⚠️ {who} doesn't think this is an eye photo.</p>")
    out.append(f"<p>{esc(rv.summary)} <i>{esc(rv.urgency_reason)}</i></p>")
    if rv.findings:
        out.append("<ul>" + "".join(
            f"<li><b>{esc(f.observation)}</b> - {esc(f.location)}. Could be "
            f"{esc(', '.join(f.possible_conditions) or 'nothing specific')} <span class=\"conf\">({f.confidence} confidence)</span></li>"
            for f in rv.findings) + "</ul>")
    if rv.looks_normal:
        out.append(f'<div class="ok">✓ Looks fine: {esc(", ".join(rv.looks_normal))}</div>')
    out.append(f'<div class="meta">Trained model: {esc(rv.classifier_comment)}<br>'
               f'Photo: {esc(rv.photo_quality)}. {esc(rv.photo_quality_notes)}<br>'
               f'AI reviews aren\'t measured like the trained model.</div></div>')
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
        if mode != LOCAL and any(r.is_eye for r in results):
            who = AI_NAME[mode]
            progress((i + 0.5) / len(files), desc=f"Asking {who} about {name} (up to a minute)")
            try:
                review = (ec.claude_review(photo, results, api_key=(key or "").strip() or None) if mode == API
                          else ec.subscription_review(mode, photo, results))
                body += review_html(review, who)
            except RuntimeError as e:
                body += f'<div class="ai">⚠️ {esc(str(e).replace("`", ""))}</div>'
        elif mode != LOCAL:
            body += f'<div class="ai note">{AI_NAME[mode]} skipped: no eye was recognised, so the photo wasn\'t sent.</div>'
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


def status_html(ok: bool, msg: str) -> str:
    return f'<span id="status-{"ok" if ok else "bad"}">{"✓" if ok else "✗"} {esc(msg.replace("`", ""))}</span>'


def connect(key):
    return status_html(*ec.claude_connection((key or "").strip() or None))


def show_setup(mode):
    return [gr.update(visible=mode == m) for m in (LOCAL, CLAUDE_SUB, CHATGPT_SUB, API)]


SETUP = {
    LOCAL: "**Nothing to set up.** Your photos never leave this computer. The model checks for cataract, "
           "conjunctivitis, pterygium and stye.",
    CLAUDE_SUB: "**Uses your Claude Pro or Max plan, with Claude Opus.** It also looks for things the model "
                "wasn't trained on, such as a blood patch, yellow whites or a drooping lid. No extra cost: it counts "
                "toward your plan's usage.\n\n**Set up once:**\n"
                "1. Install Claude Code: [claude.com/claude-code](https://claude.com/claude-code)\n"
                "2. Open a terminal, type `claude` and sign in with your Claude account.\n"
                "3. Click **Check setup** below.",
    CHATGPT_SUB: "**Uses your ChatGPT Plus or Pro plan.** It also looks for things the model wasn't trained on, "
                 "such as a blood patch, yellow whites or a drooping lid. No extra cost: it counts toward your plan's "
                 "usage.\n\n**Set up once:**\n"
                 "1. Install Codex, OpenAI's command-line tool: "
                 "[developers.openai.com/codex/cli](https://developers.openai.com/codex/cli)\n"
                 "2. Open a terminal, type `codex login` and sign in with your ChatGPT account.\n"
                 "3. Click **Check setup** below.",
    API: "**Pay per photo (a few cents) with an Anthropic Console account**, for people without a Claude plan. "
         "Create one at [platform.claude.com](https://platform.claude.com).\n\n**Set up once, either:**\n"
         "- Create a key on the [API keys page](https://platform.claude.com/settings/keys) and paste it below "
         "(kept in this page's memory only, never saved), **or**\n"
         "- In a terminal, run `ant auth login` ([install `ant`](https://github.com/anthropics/anthropic-cli)) "
         "and leave the box empty.",
}
PRIVACY = "🔒 Each photo with an eye in it is sent to {co} for the review. Photos that aren't eyes are never sent."


with gr.Blocks(title="Eye check") as demo:
    gr.HTML('<div id="hero"><h1>👁️ Eye check</h1><p>Take a clear photo of an eye and get a quick screening in '
            'seconds. Add an AI review from your own Claude or ChatGPT plan for a deeper look.</p>'
            '<div class="pills"><span>📷 Phone photo</span><span>🧠 Trained model</span>'
            '<span>✨ Optional AI review</span><span>🔒 Private by default</span></div></div>')

    gr.HTML('<div class="step-title"><b>1</b>Choose how to check</div>')
    mode = gr.Radio(MODES, value=LOCAL, show_label=False, elem_id="mode")
    with gr.Group(elem_classes="setup") as local_box:
        gr.Markdown(SETUP[LOCAL])
    with gr.Group(visible=False, elem_classes="setup") as claude_box:
        gr.Markdown(SETUP[CLAUDE_SUB] + "\n\n" + PRIVACY.format(co="Anthropic"))
        claude_btn = gr.Button("Check setup", size="sm")
        claude_status = gr.HTML()
    with gr.Group(visible=False, elem_classes="setup") as chatgpt_box:
        gr.Markdown(SETUP[CHATGPT_SUB] + "\n\n" + PRIVACY.format(co="OpenAI"))
        chatgpt_btn = gr.Button("Check setup", size="sm")
        chatgpt_status = gr.HTML()
    with gr.Group(visible=False, elem_classes="setup") as api_box:
        gr.Markdown(SETUP[API] + "\n\n" + PRIVACY.format(co="Anthropic"))
        with gr.Row():
            key_box = gr.Textbox(placeholder="sk-ant-...  (leave empty if you used ant auth login)", type="password",
                                 show_label=False, scale=4)
            connect_btn = gr.Button("Check setup", scale=1, size="sm")
        status = gr.HTML()

    gr.HTML('<div class="step-title"><b>2</b>Add eye photos</div><div class="step-sub">Daylight, no flash, eye in '
            'focus. One eye filling the photo, or your face from about 30 cm. JPG, PNG or iPhone HEIC.</div>')
    files = gr.File(file_count="multiple", type="filepath", file_types=["image", ".heic", ".HEIC"],
                    show_label=False, height=150)
    thumbs = gr.HTML()

    gr.HTML('<div class="step-title"><b>3</b>Get your results</div>')
    run = gr.Button("Check my eyes", variant="primary", elem_id="check-btn")
    results = gr.HTML()
    gr.HTML('<div id="foot"><b>Not a medical device and not a diagnosis.</b> A phone photo shows only the outside of '
            'the eye; glaucoma and retina problems can\'t be seen. If anything worries you, or you have pain or '
            'vision changes, see an eye doctor. · '
            '<a href="https://github.com/pafumat/eye-disease-detector" target="_blank">How it works</a></div>')

    mode.change(show_setup, mode, [local_box, claude_box, chatgpt_box, api_box])
    claude_btn.click(lambda: status_html(*ec.helper_status(CLAUDE_SUB)), None, claude_status)
    chatgpt_btn.click(lambda: status_html(*ec.helper_status(CHATGPT_SUB)), None, chatgpt_status)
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
