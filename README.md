# Eye check: phone-photo eye screening with a trained model + Claude

Upload a close-up photo of an eye, or of a whole face, and get:

1. **A trained image model's result** for 5 conditions visible on the outside of the eye: `normal`, `cataract`, `conjunctivitis`, `pterygium`, `stye`. It includes a heat-map of where the model looked. Pictures that aren't eyes (lips, skin, objects, blank images) are rejected instead of being forced into a condition.
2. **An optional second opinion from Claude** (Anthropic's AI). Claude looks for things the model wasn't trained on, such as a blood patch on the white of the eye, yellowish whites, a drooping eyelid, eyelid crusting or growths. It also gives an urgency level.

> ⚠️ **Not a medical device and not a diagnosis.** It's a learning and screening project.
> - A phone photo shows only the **outside** of the eye. Glaucoma, diabetic retinopathy, macular degeneration and other retina problems can't be seen this way.
> - The model was trained on photos collected from the internet, not clinical images. Expect lower accuracy on real phone photos than the test score below.
> - Claude's opinion is **not measured** against labelled data the way the trained model is.
> - If anything worries you (pain, vision changes, a very red eye), **see an eye doctor**.

## Quick start

You need Python 3.12 and about 3 GB of disk space.

```bash
git clone https://github.com/pafumat/eye-disease-detector.git
cd eye-disease-detector
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

A browser tab opens by itself with the app. If it doesn't, copy the address the terminal prints (usually `http://127.0.0.1:7860`) into your browser. The app runs only on your computer, so that address works only while `python app.py` is running, and only on that computer. Keep the terminal open while you use it; press Ctrl+C to stop.

On the first run, the trained model (about 110 MB) and two small face-finding models download into `models/`.

### Using the app

1. **Choose how to check.** Pick one of four options:
   - **Trained model only:** free and private. Nothing leaves your computer.
   - **Claude subscription:** adds a short review by Claude Opus on your Claude Pro or Max plan.
   - **ChatGPT subscription:** adds the same review by ChatGPT on your ChatGPT Plus or Pro plan.
   - **Anthropic API key:** the Claude review, paid per photo, for people without a plan.

   The AI review looks for things the trained model doesn't know, such as a blood patch, yellowish whites, eyelid crusting or a drooping lid. It gives an urgency level, up to four findings, the parts that look fine, and whether it agrees with the model. Each AI option shows its own setup steps and a **Check setup** button.
2. **Add your eye photos.** Drag them in or click to browse. JPG, PNG and iPhone HEIC all work, and several at once is fine.
3. **Click "Check my eyes".** The result reads like an eye chart, from the most important line down:
   - **Verdict:** looks normal, resembles a condition, not sure, or needs urgent care.
   - **Next step:** what to do, from "no action needed" to "see an eye doctor in the next few days" or "get urgent care today".
   - **How sure:** the model's confidence for each condition.
   - **Details:** what the model saw, a heat map of where it looked and, if you chose an AI option, its review.

   With several photos, each one gets a tab. If the AI review finds something more serious than the trained model, the result follows the more cautious of the two and says so.

**For good photos:** use daylight with no flash (flash glare can look like a cataract). Take either one eye filling most of the frame with the eyelids visible, or the whole face from about 30 cm (each eye is then found and checked separately). Make sure the eye is in focus.

## Connecting an AI account

You only do this once. The subscription options work through the company's own command-line tool, which you sign in to with your normal account. The app hands the tool one photo in a temporary folder that only it can read, and deletes the folder afterwards. A review takes about 15 to 60 seconds and counts toward your plan's usage, with no extra charge.

| You have | Set up once | Then in the app |
|---|---|---|
| **Claude Pro or Max** | Install [Claude Code](https://claude.com/claude-code), open a terminal, run `claude` and sign in with your Claude account. | Pick **Claude subscription**, click **Check setup**. |
| **ChatGPT Plus or Pro** | Install [Codex](https://developers.openai.com/codex/cli), OpenAI's command-line tool, then run `codex login` and sign in with your ChatGPT account. | Pick **ChatGPT subscription**, click **Check setup**. |
| **No plan (pay per photo)** | Create an Anthropic Console account at [platform.claude.com](https://platform.claude.com). Then either run `ant auth login` ([install `ant`](https://github.com/anthropics/anthropic-cli); `brew install anthropics/tap/ant` on macOS), or create a key on the [API keys page](https://platform.claude.com/settings/keys). | Pick **Anthropic API key**, paste the key (or leave it empty after `ant auth login`), click **Check setup**. |

**Privacy:** with any AI option, each photo where an eye is found is sent to that company (Anthropic or OpenAI). Photos rejected as "not an eye" are never sent. A pasted API key stays in the page's memory and is never saved. Choose "Trained model only" to keep everything on your computer.

**Status:** the Claude options have been tested end to end. The ChatGPT option follows Codex's documented commands but hasn't been tested with a ChatGPT account yet. If it fails, the error message says what went wrong; please open an issue.

## How it works

| Step | What happens | Where |
|---|---|---|
| Rotation fix | Applies the phone's "rotate me" flag (EXIF) so the eye is upright | `eyecheck.load_photo` |
| Eye finding | If a face is confidently detected (Google MediaPipe), each eye is cropped and framed like the training photos; otherwise the photo is treated as an eye close-up | `eyecheck.find_eyes` |
| Quality checks | Warns about blurry, dark, over-exposed or tiny photos | `eyecheck.quality_warnings` |
| Eye check | A 6th class, `not_an_eye`, trained on everyday photos, close-ups of other face parts (all skin tones) and blank images; the photo is rejected when the model is at least 50% sure it isn't an eye | `eyecheck.classify` |
| Classifier | ConvNeXt-Tiny fine-tuned on the eye photos; averages each photo with its mirror image; below 60% confidence it says "inconclusive" | `eyecheck.classify` |
| Heat-map | Grad-CAM showing which regions drove the answer | `eyecheck.gradcam` |
| AI review | Claude Opus 5.5 (or ChatGPT through Codex) gets the photo and the classifier's output, and returns structured findings, an urgency level and a plain-language summary | `eyecheck.claude_review` |

## The training notebook

[`eye_disease_classifier.ipynb`](eye_disease_classifier.ipynb) walks through every step with explanations and charts: data, duplicate removal, augmentation, training, test scores, heat-maps, checking your own photos (put them in `my_photos/`), and the Claude step. Open it in VS Code or Jupyter (`jupyter lab`). Keep `RETRAIN = False` to use the published model, or set it to `True` to retrain (about 15 minutes on an Apple M-series Mac).

## Model card

- **Data:** [`mostafasmart/fiveClassTryAfterYolo`](https://huggingface.co/datasets/mostafasmart/fiveClassTryAfterYolo) on Hugging Face, 2,252 external eye photos collected from the web. The dataset page states no license, so it isn't redistributed here; the notebook downloads it.
- **"Not an eye" examples** (training only, downloaded by the notebook, not redistributed): everyday photos from [Imagenette](https://github.com/fastai/imagenette) (Hugging Face mirror `LibreYOLO/imagenette160`), close-ups of nose, lips, chin, cheeks and forehead cut from [UTKFace](https://susanqq.github.io/UTKFace/) faces (Hugging Face mirror `py97/UTKFace-Cropped`; the original UTKFace terms allow non-commercial research use only) and [FFHQ](https://github.com/NVlabs/ffhq-dataset) (400 photos via `marcosv/ffhq-dataset`; individual images under their own permissive Flickr licenses, dataset under CC BY-NC-SA 4.0), plus synthetic blank, gradient, noise and blurred images.
- **Cleaning:** near-duplicate photos (perceptual hash) are grouped, so no photo appears in both training and test. The original split had 51 test photos that were copies of training photos.
- **Split:** about 70% train, 15% validation, 15% test, by duplicate group and balanced by class.
- **Test results (322 held-out eye photos + 257 held-out "not an eye" images):** eye photos labelled correctly **96.3%**; real eyes wrongly rejected as "not an eye" **0**; non-eye images correctly rejected **100%** (everyday photos, nose/lips/cheeks/chin/forehead close-ups, blank and noise images).

| Class | Precision (right when it says so) | Recall (cases caught) |
|---|---|---|
| cataract | 98.1% | 92.9% |
| conjunctivitis | 92.2% | 97.3% |
| normal | 94.9% | 96.2% |
| pterygium | 98.5% | 98.5% |
| stye | 100% | 95.8% |
| not_an_eye | 100% | 100% |

With the 60% "inconclusive" rule, it answers 97% of eye photos, and 97.4% of those answers are correct.
- **Eye check, tested on a different source:** close-ups of nose, lips and cheeks cut from the eye dataset's own face photos (never used for training): 19 of 20 rejected. One pink cheek patch still passed as "conjunctivitis". Expect occasional misses on close-ups of bare skin.
- **Robustness:** training uses zoom (for close phone shots) and fake light reflections. The first version mistook the window reflection on a real iris for cataract clouding; the heat-maps showed it, and the reflection augmentation fixed it.

- **Known limits:** web photos (stock-style "normal" eyes, some watermarks) differ from phone photos. There's a single photo source per class. There's no clinical validation. Skin tones and ages haven't been checked for balance.

## Privacy and safety of this repository

- `my_photos/`, `data/`, `models/` and `.venv/` are git-ignored. Personal photos and downloaded data are never committed.
- The notebook is saved with outputs from the public dataset only. If you run it on your own photos, clear its outputs before committing (VS Code: "Clear All Outputs"), or your photos are saved inside it.
- API keys are read from your environment or typed into the local app. They're never written to disk by this project.

## License

The code is under the MIT License (see [LICENSE](LICENSE)). The dataset and the pre-trained backbone keep their own terms.
