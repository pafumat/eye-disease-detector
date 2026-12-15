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

1. **Choose how to check.**
   - **Trained model only:** free and private. Nothing leaves your computer.
   - **Trained model + Claude Opus with my Claude subscription:** Claude Opus also reviews the photo, looking for things the model wasn't trained on (a blood patch, yellowish whites, eyelid crusting, a drooping lid). It runs through Claude Code on your Pro or Max plan. See *Connecting Claude* below.
   - **Trained model + Claude with an API account:** the same review, paid per photo on an Anthropic Console account.
2. **Add your eye photos.** Drag them in or click to browse. JPG, PNG and iPhone HEIC all work, and several at once is fine. Thumbnails appear so you can check you picked the right ones.
3. **Click "Check my eyes".** Each eye gets a result card: the verdict, a heat-map of where the model looked, how much the eye resembles each condition, photo-quality warnings and, in Claude mode, Claude's review with an urgency level.

**For good photos:** use daylight with no flash (flash glare can look like a cataract). Take either one eye filling most of the frame with the eyelids visible, or the whole face from about 30 cm (each eye is then found and checked separately). Make sure the eye is in focus.

## Connecting Claude

There are two ways to get Claude's review.

**With a Claude subscription (Pro or Max).** The app asks [Claude Code](https://claude.com/claude-code) on your computer to do the review with Claude Opus, so it counts toward your plan's usage limits with no extra charge. One-time setup: install Claude Code, run `claude` in a terminal, and sign in with your Claude account. Then pick the subscription option in the app and click **Check Claude Code**. Claude Code is only allowed to read the one photo, from a temporary folder that is deleted afterwards. Each review takes about 15 to 60 seconds.

**With an Anthropic Console account (pay as you go, a few cents per photo).** The Console is a separate account you can create at [platform.claude.com](https://platform.claude.com).

1. **Recommended: sign in in your browser.** Install the [Anthropic CLI](https://github.com/anthropics/anthropic-cli) (`brew install anthropics/tap/ant` on macOS), run `ant auth login`, then click **Check connection** in the app. There's no key to copy.
2. **Or paste an API key.** Create one on the [API keys page](https://platform.claude.com/settings/keys), paste it into the app and click **Check connection**. The key stays in the page's memory and is never saved. You can also `export ANTHROPIC_API_KEY=...` before starting the app.

**Check connection** makes a free test call; no photo is sent. **Privacy:** in both Claude modes, each photo where an eye is found is sent to Anthropic's API. Photos rejected as "not an eye" are never sent. Choose "Trained model only" to keep everything on your computer.

## How it works

| Step | What happens | Where |
|---|---|---|
| Rotation fix | Applies the phone's "rotate me" flag (EXIF) so the eye is upright | `eyecheck.load_photo` |
| Eye finding | If a face is confidently detected (Google MediaPipe), each eye is cropped and framed like the training photos; otherwise the photo is treated as an eye close-up | `eyecheck.find_eyes` |
| Quality checks | Warns about blurry, dark, over-exposed or tiny photos | `eyecheck.quality_warnings` |
| Eye check | A 6th class, `not_an_eye`, trained on everyday photos, close-ups of other face parts (all skin tones) and blank images; the photo is rejected when the model is at least 50% sure it isn't an eye | `eyecheck.classify` |
| Classifier | ConvNeXt-Tiny fine-tuned on the eye photos; averages each photo with its mirror image; below 60% confidence it says "inconclusive" | `eyecheck.classify` |
| Heat-map | Grad-CAM showing which regions drove the answer | `eyecheck.gradcam` |
| Claude review | Claude Opus 5.5 gets the photo and the classifier's output, and returns structured findings, an urgency level and a plain-language summary | `eyecheck.claude_review` |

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
