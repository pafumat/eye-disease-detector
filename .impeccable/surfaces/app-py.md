---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

# Surface brief: app.py (Eye check page)

Scope: the single local page served by `python app.py`. Mode: operate. Audience and job: anyone doing a quick, easy eye screening from a phone photo (see PRODUCT.md). Proof: model card numbers only (96.3% on held-out eye photos); no invented claims. Constraints: no emojis, no external fonts or CDNs, disclaimer always visible, urgent findings redirect clearly to a specialist without frightening wording, not playful or app-like. Build: custom HTML/CSS/JS served by the same Python process (replaces Gradio).

## Direction contract

THESIS: The result reads like an eye chart: the verdict is the big top line, and each line below is a smaller, more detailed answer. It refuses the category default of a centered hero with rounded cards and a blue button.

OWN-WORLD: White ground, near-black ink, hairline rules in ink and light grey, no radius, no shadows. Duochrome red #b3261e and green #1e7b34 (the red-green test from eye exams) appear only as the small brand mark and as result state; amber and blue join only for urgency levels. One sharp grotesk (Hanken Grotesk, self-hosted) at a chart-like scale. Selected controls are solid ink; everything else is outlined.

STORY: The visitor picks how to check (model only by default), drops photos, presses Check my eyes, and reads the top line first: the verdict, then what to do next. Those who want more read down: how sure, where the model looked, AI details. Urgent results say so plainly and say where to go.

FIRST VIEWPORT: Header bar with the name, a red-green duochrome mark and links. Left column (about 440px): headline, one-sentence lead, the four ways to check as a ruled list, setup for the chosen option inline, drop zone, full-width black Check button. Right: the chart. Line one, the verdict, set huge; line two, next step; line three, confidences as right-aligned tabular bars; line four, details. Every line is labelled in a fixed right margin like acuity numbers. Before a check, the chart shows how to take a good photo in the same line structure.

FORM: Eye chart, grounded candidate 7 of 7 in re-roll round 1, seed:224001ff6f7b99dd.

FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
