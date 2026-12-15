"""Simple local web app: upload eye photos, get the trained model's result and an optional Claude second opinion.

Run:  python app.py      (opens http://127.0.0.1:7860 in your browser; nothing is shared publicly)
"""
import io

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import eyecheck as ec

DISCLAIMER = ("**Not a medical device and not a diagnosis.** The trained model only knows 5 conditions "
              "(normal, cataract, conjunctivitis, pterygium, stye). It can't see inside the eye (glaucoma, "
              "retina problems). If anything worries you, see an eye doctor.")


def result_figure(name: str, r: ec.EyeResult, warnings: list[str]) -> Image.Image:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].imshow(r.crop); ax[0].axis("off"); ax[0].set_title(f"{name}: {r.label}", fontsize=9)
    ax[1].imshow(r.model_input); ax[1].imshow(r.heatmap, cmap="jet", alpha=0.4); ax[1].axis("off")
    ax[1].set_title("where the model looked", fontsize=9)
    ax[2].barh(list(r.probs), list(r.probs.values()), color=["#E45756" if c == r.top and r.is_eye else "#4C78A8" for c in r.probs])
    ax[2].set_xlim(0, 1); ax[2].axvline(ec.UNSURE_BELOW, ls="--", c="grey"); ax[2].set_title("resemblance to each class", fontsize=9)
    fig.suptitle(r.verdict + ("\nPhoto warnings: " + "; ".join(warnings) if warnings else ""), fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90); plt.close(fig)
    return Image.open(buf)


def check(files, use_claude: bool, api_key: str):
    if not files:
        return [], "Upload one or more eye photos first."
    gallery, report = [], []
    for path in files:
        name = path.rsplit("/", 1)[-1]
        try:
            photo = ec.load_photo(path)
        except Exception:
            report.append(f"### {name}\nCouldn't open this file as an image.")
            continue
        warnings, results = ec.quality_warnings(photo), ec.classify(photo)
        report.append(f"### {name}")
        if warnings:
            report.append("⚠️ Photo: " + "; ".join(warnings))
        for r in results:
            gallery.append((result_figure(name, r, warnings), f"{name}: {r.label}: {r.verdict}"))
            report.append(f"- **Trained model** ({r.label}): {r.verdict}")
        if use_claude and not any(r.is_eye for r in results):
            report.append("\nClaude skipped: no eye was recognised in this photo.")
        elif use_claude:
            try:
                review = ec.claude_review(photo, results, api_key=api_key.strip() or None)
                report.append("\n**Claude second opinion** (not measured like the trained model)\n\n" + ec.review_to_markdown(review))
            except RuntimeError as e:
                report.append(f"\n⚠️ {e}")
        report.append("")
    return gallery, "\n".join(report)


with gr.Blocks(title="Eye check") as demo:
    gr.Markdown("# Eye check\nUpload close-up photos of an eye, or of the whole face (both eyes are then checked). "
                "Use daylight, no flash, and keep the eye in focus.\n\n" + DISCLAIMER)
    files = gr.File(label="Eye photos (JPG, PNG, HEIC)", file_count="multiple", type="filepath",
                    file_types=["image", ".heic", ".HEIC"])
    with gr.Accordion("Claude second opinion (optional)", open=False):
        gr.Markdown("Claude looks for problems outside the 5 trained classes. **Your photos are sent to Anthropic's API** "
                    "and use is billed to your Anthropic Console account (a few cents per photo).\n\n"
                    "Connect your account by running `ant auth login` in a terminal (recommended), "
                    "or paste an API key below. The key stays in this page's memory and is never saved.")
        use_claude = gr.Checkbox(label="Ask Claude for a second opinion", value=False)
        api_key = gr.Textbox(label="Anthropic API key (leave empty if you used `ant auth login`)", type="password")
    run = gr.Button("Check photos", variant="primary")
    gallery = gr.Gallery(label="Results", columns=1, height="auto")
    report = gr.Markdown()
    run.click(check, [files, use_claude, api_key], [gallery, report])

if __name__ == "__main__":
    ec.load_model()  # download / load once before the page opens
    demo.launch(inbrowser=True)  # local only (127.0.0.1); share=False by default
