"""eyecheck: photo preparation, the trained classifier, and the optional Claude review.

Used by both the notebook and app.py so they behave identically.
"""
from __future__ import annotations

import atexit
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from pydantic import BaseModel
from torchvision import transforms as T

register_heif_opener()  # iPhone .HEIC photos
os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe start-up chatter

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "eye_classifier_v1.1.pt"  # versioned, so an update downloads the new file
LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"
DETECTOR_PATH = ROOT / "models" / "blaze_face_short_range.tflite"
# Where first-time users download the files from (the trained model is attached to the GitHub release).
MODEL_URL = "https://github.com/pafumat/eye-disease-detector/releases/download/v1.1/eye_classifier_v1.1.pt"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DETECTOR_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
UNSURE_BELOW = 0.60
NOT_EYE = "not_an_eye"   # 6th class: anything that isn't an eye
NOT_EYE_ABOVE = 0.50     # reject the photo when the model is at least this sure it isn't an eye
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

eval_tf = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])

# MediaPipe face-mesh landmark ids outlining each eye (from FaceLandmarksConnections).
EYE_LANDMARKS = {
    "a": [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466],
    "b": [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246],
}
EYE_MARGIN = 1.9  # crop side = 1.9 x eye width: keeps eyelids + brow area, like the training photos


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True)
    print(f"Downloading {dest.name} (first run only)...")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


# ---------------------------------------------------------------- photo preparation

def load_photo(src) -> Image.Image:
    """Open a file path or PIL image, apply the phone's rotation flag (EXIF), return RGB."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    return ImageOps.exif_transpose(img).convert("RGB")


def quality_warnings(img: Image.Image) -> list[str]:
    """Cheap checks for photos the model is likely to misjudge."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    warnings = []
    if min(img.size) < 200:
        warnings.append("very small image - use a higher-resolution photo")
    if gray.mean() < 60:
        warnings.append("photo is dark - use daylight or a bright room")
    if gray.mean() > 225:
        warnings.append("photo is over-exposed - avoid flash and direct light")
    small = cv2.resize(gray, (512, int(512 * gray.shape[0] / gray.shape[1])))
    if cv2.Laplacian(small, cv2.CV_32F).var() < 25:
        warnings.append("photo looks blurry - hold steady and tap to focus on the eye")
    return warnings


_face_tools = None
FACE_MIN_SCORE = 0.75  # measured on the dataset: false "faces" in eye close-ups scored <= 0.70, real faces >= 0.77


def _get_face_tools():
    """(face detector, face landmarker), created once."""
    global _face_tools
    if _face_tools is None:
        from mediapipe.tasks.python import BaseOptions, vision
        _download(DETECTOR_URL, DETECTOR_PATH)
        _download(LANDMARKER_URL, LANDMARKER_PATH)
        det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(DETECTOR_PATH)), min_detection_confidence=FACE_MIN_SCORE))
        lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)), num_faces=1))
        for tool in (det, lmk):
            atexit.register(tool.close)  # close before interpreter teardown (avoids a noisy error at exit)
        _face_tools = (det, lmk)
    return _face_tools


def _centre_square(img: Image.Image) -> Image.Image:
    W, H = img.size; s = min(W, H)
    return img.crop(((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2))


def find_eyes(img: Image.Image) -> list[tuple[str, Image.Image]]:
    """Return (label, square eye crop) for each eye.

    Face visible -> one crop per eye, centred on it, framed like the training photos.
    No face found (photo is already an eye close-up) -> the photo itself, centre-squared.
    """
    import mediapipe as mp

    detector, landmarker = _get_face_tools()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img)))
    W, H = img.size
    if not detector.detect(mp_img).detections:  # no confident face -> treat as an eye close-up
        return [("eye", _centre_square(img))]
    result = landmarker.detect(mp_img)
    if not result.face_landmarks:
        return [("eye", _centre_square(img))]

    lm = result.face_landmarks[0]
    eyes = []
    for ids in EYE_LANDMARKS.values():
        xs = np.array([lm[i].x * W for i in ids]); ys = np.array([lm[i].y * H for i in ids])
        eyes.append((xs.mean(), ys.mean(), xs.max() - xs.min()))
    (x1, y1, w1), (x2, y2, w2) = eyes
    gap = np.hypot(x2 - x1, y2 - y1)
    # The landmarker "finds" faces in single-eye close-ups too. Accept only real face geometry:
    # two eyes side by side, each well under half the photo wide, about 2-4 eye widths apart.
    real_face = max(w1, w2) < 0.4 * W and gap > 1.5 * max(w1, w2) and abs(y2 - y1) < 0.5 * gap
    if not real_face:
        return [("eye", _centre_square(img))]
    crops = []
    for cx, cy, w in eyes:
        half = w * EYE_MARGIN / 2
        box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
        crops.append((cx, img.crop(box)))  # PIL pads with black if the box leaves the image
    crops.sort(key=lambda c: c[0])
    # Named by position in the photo: front cameras mirror, so "left eye" would be ambiguous.
    return [("eye on the left of the photo", crops[0][1]), ("eye on the right of the photo", crops[1][1])]


# ---------------------------------------------------------------- classifier

_model = None


def load_model():
    """Load the trained classifier once (downloads it on first use)."""
    global _model
    if _model is None:
        _download(MODEL_URL, MODEL_PATH)
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        m = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(ckpt["classes"]))
        m.load_state_dict(ckpt["state_dict"])
        m.classes = ckpt["classes"]
        _model = m.to(DEVICE).eval()
    return _model


def gradcam(model, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
    """Heat-map (0..1) of the regions that pushed the model towards class_idx (default: its top class)."""
    feats = {}
    layer = model.stages[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: feats.__setitem__("g", go[0]))
    try:
        with torch.enable_grad():
            out = model(x)
            out[0, out.argmax() if class_idx is None else class_idx].backward()
    finally:
        h1.remove(); h2.remove()
    cam = (feats["g"].mean((2, 3), keepdim=True) * feats["a"]).sum(1).relu()[0]
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear")[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def unnormalize(x: torch.Tensor) -> np.ndarray:
    return (x.permute(1, 2, 0).cpu().numpy() * STD + MEAN).clip(0, 1)


@dataclass
class EyeResult:
    label: str                      # which eye / "eye"
    crop: Image.Image               # what the model saw (before resizing)
    probs: dict[str, float]         # eye class -> probability (the 5 eye classes, summing to 1)
    top: str
    confident: bool
    is_eye: bool                    # False when the model thinks this isn't an eye at all
    not_eye_prob: float
    heatmap: np.ndarray = field(repr=False)
    model_input: np.ndarray = field(repr=False)  # 224x224 RGB the heat-map lines up with

    @property
    def verdict(self) -> str:
        if not self.is_eye:
            return f"doesn't look like an eye ({self.not_eye_prob:.0%} sure) - upload a clear close-up of an eye"
        p = self.probs[self.top]
        return f"{self.top} ({p:.0%})" if self.confident else f"inconclusive (top guess {self.top} {p:.0%}) - retake the photo"


def classify(img: Image.Image) -> list[EyeResult]:
    """Prepare the photo, find the eye(s), classify each one. Averages the photo and its mirror image."""
    model = load_model()
    results = []
    for label, crop in find_eyes(img):
        x = eval_tf(crop)[None].to(DEVICE)
        with torch.no_grad():
            p = ((model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2)[0].cpu().numpy()
        eye_ix = [i for i, c in enumerate(model.classes) if c != NOT_EYE]
        p_not = float(p[model.classes.index(NOT_EYE)]) if NOT_EYE in model.classes else 0.0
        pe = p[eye_ix] / p[eye_ix].sum()            # condition probabilities among the eye classes
        top = int(pe.argmax())
        results.append(EyeResult(
            label=label, crop=crop, probs={model.classes[i]: float(v) for i, v in zip(eye_ix, pe)},
            top=model.classes[eye_ix[top]], confident=bool(pe[top] >= UNSURE_BELOW),
            is_eye=p_not < NOT_EYE_ABOVE, not_eye_prob=p_not,
            heatmap=gradcam(model, x, eye_ix[top]), model_input=unnormalize(x[0])))
    return results


# ---------------------------------------------------------------- Claude second opinion

CLAUDE_MODEL = "claude-opus-5-5"


class Finding(BaseModel):
    observation: str                 # what is visible, in plain words
    location: str                    # e.g. "white of the eye, outer corner", "upper eyelid"
    possible_conditions: list[str]   # conditions this could be consistent with
    confidence: Literal["low", "medium", "high"]


class ClaudeReview(BaseModel):
    is_eye_photo: bool
    photo_quality: Literal["good", "acceptable", "poor"]
    photo_quality_notes: str
    findings: list[Finding]
    classifier_comment: str          # agreement / disagreement with the trained model, and why
    urgency: Literal["nothing_notable", "routine_eye_exam", "see_eye_doctor_soon", "urgent_care_today"]
    urgency_reason: str
    summary: str                     # 2-4 plain-language sentences for a non-expert


SYSTEM_PROMPT = """You review close-up photos of human eyes for a screening tool. You are not diagnosing; you describe what is visible and how worrying it looks, so the person can decide whether to see an eye doctor.

The tool has a trained image classifier that only knows five classes: normal, cataract, conjunctivitis, pterygium, stye. Your job is to catch what it cannot. Look carefully at everything visible, for example:
- white of the eye: redness pattern (diffuse, around the iris, one patch), blood patch (subconjunctival haemorrhage), yellow tint (possible jaundice), growths, pinguecula, discharge
- cornea and iris: clouding, white or grey ring (arcus), spots, irregular pupil shape
- pupil: grey or white appearance, size difference between the two eyes if both are visible
- eyelids and lashes: swelling, bumps, crusting (blepharitis), drooping lid (ptosis), lid turned in or out, yellow plaques (xanthelasma), growths or sores
- alignment of the two eyes if both are visible

Rules:
- Report only what you can actually see. Normal variation (small visible blood vessels, slight redness, reflections from lights or flash) is not a finding; say so when relevant.
- If nothing notable is visible, return no findings and urgency "nothing_notable".
- Be honest about photo limits: blur, lighting, flash glare, angle, or a crop that hides part of the eye.
- Treat the classifier result as one input. Say whether you agree and why; disagree when the photo supports it.
- Use "urgent_care_today" only for signs such as a very red painful-looking eye with a cloudy cornea, a pupil of very different size, visible injury, or a chemical-looking burn.
- Write for a non-expert, in short plain sentences. Never present a finding as a diagnosis."""


def _to_jpeg_b64(img: Image.Image, max_side: int = 1568) -> str:
    img = img.copy(); img.thumbnail((max_side, max_side))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _client(api_key: str | None = None):
    import anthropic
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _friendly_error(e: Exception) -> str:
    import anthropic
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude: the API key or sign-in was rejected. Check the key, or run `ant auth login` again."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "Claude: this account isn't allowed to use the model (check credits and workspace)."
    if isinstance(e, anthropic.RateLimitError):
        return "Claude: rate limited - wait a minute and try again."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API error {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude: could not reach the API - check the internet connection."
    if isinstance(e, TypeError):  # raised by the SDK when no credential is configured at all
        return "Claude: not connected. Run `ant auth login`, set ANTHROPIC_API_KEY, or paste a key in the app."
    raise e


def claude_connection(api_key: str | None = None) -> tuple[bool, str]:
    """Check the credentials with a free call (lists models; no photo is sent). Returns (ok, message)."""
    try:
        _client(api_key).models.retrieve(CLAUDE_MODEL)
    except Exception as e:
        return False, _friendly_error(e)
    return True, "Connected with your API key." if api_key else "Connected with your Anthropic sign-in."


def claude_review(img: Image.Image, results: list[EyeResult], api_key: str | None = None) -> ClaudeReview:
    """Ask Claude for a second opinion on the photo. Sends the photo to Anthropic's API.

    Credentials: api_key if given, else whatever the SDK finds (ANTHROPIC_API_KEY or an `ant auth login` sign-in).
    Raises RuntimeError with a readable message on failure.
    """
    classifier_text = "\n".join(
        f"- {r.label}: {r.verdict}; all classes: " + ", ".join(f"{c} {p:.0%}" for c, p in r.probs.items())
        for r in results)
    try:
        client = _client(api_key)
        response = client.beta.messages.parse(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if Opus declines, the API retries on a suitable fallback model
            system=SYSTEM_PROMPT,
            output_format=ClaudeReview,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _to_jpeg_b64(img)}},
                {"type": "text", "text": f"Trained classifier output:\n{classifier_text}\n\nReview this eye photo."},
            ]}],
        )
    except Exception as e:
        raise RuntimeError(_friendly_error(e)) from e

    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to review this photo.")
    if response.parsed_output is None:
        raise RuntimeError(f"Claude returned no usable review (stop reason: {response.stop_reason}).")
    return response.parsed_output


def claude_code_available() -> tuple[bool, str]:
    """Is the Claude Code command installed? Signing in is checked by the first review."""
    exe = shutil.which("claude")
    if not exe:
        return False, "Claude Code isn't installed. Install it from https://claude.com/claude-code, run `claude` once to sign in with your Claude subscription, then try again."
    try:
        v = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return False, f"Claude Code is installed but didn't start: {e}"
    return True, f"Claude Code found ({v}). Reviews use your Claude subscription."


def claude_code_review(img: Image.Image, results: list[EyeResult], timeout: int = 600) -> ClaudeReview:
    """Same review as claude_review, but through the local Claude Code CLI, so it runs on the user's own
    Claude subscription (Pro/Max) instead of API billing. The photo still goes to Anthropic.
    Claude Code only gets the Read tool, confined to a temp folder holding the photo."""
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError(claude_code_available()[1])
    classifier_text = "\n".join(
        f"- {r.label}: {r.verdict}; all classes: " + ", ".join(f"{c} {p:.0%}" for c, p in r.probs.items())
        for r in results)
    with tempfile.TemporaryDirectory() as tmp:
        photo = Path(tmp) / "eye.jpg"
        im = img.convert("RGB"); im.thumbnail((1568, 1568)); im.save(photo, quality=92)
        prompt = (f"Read the image file {photo} with the Read tool, then review it.\n\n"
                  f"Trained classifier output:\n{classifier_text}\n\nReview this eye photo.")
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}  # force the subscription sign-in
        cmd = [exe, "-p", prompt, "--model", "opus", "--output-format", "json",
               "--json-schema", json.dumps(ClaudeReview.model_json_schema()),
               "--append-system-prompt", SYSTEM_PROMPT,
               "--tools", "Read", "--allowedTools", "Read", "--permission-mode", "dontAsk",
               "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence"]
        try:
            out = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Claude Code took too long to answer. Try again.")
    try:
        data = json.loads(out.stdout)
    except json.JSONDecodeError:
        err = (out.stderr or out.stdout).strip()[-400:]
        raise RuntimeError(f"Claude Code didn't return a review. {err or 'No output.'} "
                           "If you haven't yet, run `claude` in a terminal once and sign in with your subscription.")
    if data.get("is_error"):
        msg = str(data.get("result") or data.get("subtype") or "unknown error")
        if "login" in msg.lower() or "auth" in msg.lower():
            msg += " Run `claude` in a terminal and sign in with your Claude subscription."
        raise RuntimeError(f"Claude Code error: {msg}")
    structured = data.get("structured_output")
    if structured is None:
        raise RuntimeError("Claude Code returned no structured review. Update Claude Code (`claude update`) and try again.")
    return ClaudeReview.model_validate(structured)


def review_to_markdown(r: ClaudeReview) -> str:
    urgency = {"nothing_notable": "Nothing notable", "routine_eye_exam": "Mention at your next routine eye exam",
               "see_eye_doctor_soon": "See an eye doctor soon", "urgent_care_today": "Seek urgent care today"}[r.urgency]
    lines = [f"**{urgency}** - {r.urgency_reason}", "", r.summary, ""]
    if not r.is_eye_photo:
        lines.insert(0, "⚠️ Claude doesn't think this is an eye photo.\n")
    if r.findings:
        lines.append("**What Claude noticed**")
        for f in r.findings:
            cond = ", ".join(f.possible_conditions) or "no specific condition"
            lines.append(f"- {f.observation} ({f.location}) - could fit: {cond} [{f.confidence} confidence]")
        lines.append("")
    lines += [f"**About the trained model's result:** {r.classifier_comment}",
              f"**Photo quality:** {r.photo_quality} - {r.photo_quality_notes}"]
    return "\n".join(lines)


if __name__ == "__main__":  # self-check on synthetic input: python eyecheck.py
    blank = Image.new("RGB", (640, 480), (200, 160, 140))
    eyes = find_eyes(blank)
    assert len(eyes) == 1 and eyes[0][1].size == (480, 480), "no-face fallback should centre-square the photo"
    assert quality_warnings(blank), "flat image should be flagged as blurry"
    md = review_to_markdown(ClaudeReview(is_eye_photo=True, photo_quality="good", photo_quality_notes="sharp",
                                         findings=[], classifier_comment="agrees", urgency="nothing_notable",
                                         urgency_reason="looks healthy", summary="No visible problems."))
    assert "Nothing notable" in md
    print("self-check ok")
