"""Eye check: a local web page. Upload eye photos, get the trained model's result and, if you choose, an AI review
(Claude or ChatGPT, through your own plan or an API key).

Run:  python app.py
A browser tab opens by itself. The address is also printed in the terminal. The page is only reachable from this computer.
"""
import base64
import io
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import eyecheck as ec

WEB = Path(__file__).parent / "web"
LOCAL, CLAUDE_SUB, CHATGPT_SUB, API = "local", "claude_code", "codex", "api"
MODES = {LOCAL, CLAUDE_SUB, CHATGPT_SUB, API}
AI_NAME = {CLAUDE_SUB: "Claude", CHATGPT_SUB: "ChatGPT", API: "Claude"}
URGENCY_RANK = {"nothing_notable": 0, "routine_eye_exam": 1, "see_eye_doctor_soon": 2, "urgent_care_today": 3}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


def data_uri(img, side: int = 360) -> str:
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img.copy()
    img = img.convert("RGB"); img.thumbnail((side, side))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heat_overlay(r: ec.EyeResult) -> Image.Image:
    """One red over a darkened photo: stronger red where the model looked more."""
    photo = r.model_input * (255 if r.model_input.max() <= 1 else 1)
    a = (np.clip(r.heatmap, 0, 1) * 0.8)[..., None]
    out = photo * 0.55 * (1 - a) + np.array([214, 38, 30]) * a
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def verdict(r: ec.EyeResult, review: ec.ClaudeReview | None = None) -> tuple[str, str]:
    """(tone, top line) for one eye. The AI review can only make it more cautious, never less."""
    if not r.is_eye:
        return "neutral", "Not an eye"
    level = URGENCY_RANK[review.urgency] if review else 0
    if level == 3:
        return "urgent", "Needs urgent care"
    if r.confident and r.top != "normal":
        return "warn", f"Resembles {r.top}"
    if level == 2:
        return "warn", "Needs a closer look"
    if level == 1:
        return "info", "Mostly normal"
    if not r.confident:
        return "neutral", "Not sure"
    return "good", "Looks normal"


def next_step(r: ec.EyeResult, review: ec.ClaudeReview | None) -> tuple[str, str, str]:
    """(tone, what to do, why) for one eye. The most cautious of the model and the AI review wins."""
    if not r.is_eye:
        return "neutral", "Try another photo.", "Use a close-up of one eye, or a face photo taken from about 30 cm."
    level = URGENCY_RANK[review.urgency] if review else 0
    if level == 3:
        return ("urgent", "Get urgent care today.",
                f"{review.urgency_reason} Go to an eye emergency service or an emergency department today.")
    if level == 2 or (r.confident and r.top != "normal"):
        why = review.urgency_reason if level == 2 else f"The photo resembles {r.top}. A photo can't confirm it, but an eye doctor can."
        return "warn", "See an eye doctor in the next few days.", why
    if level == 1:
        return "info", "Mention it at your next eye exam.", review.urgency_reason
    if not r.confident:
        return "neutral", "Retake the photo.", "Use daylight without flash, with the eye in focus and the eyelids visible."
    return "good", "No action needed.", "See an eye doctor if you notice pain, redness or changes in your vision."


def review_json(rv: ec.ClaudeReview, who: str) -> dict:
    return {"who": who, "urgency": rv.urgency, "urgency_text": ec.URGENCY_TEXT[rv.urgency], "summary": rv.summary,
            "is_eye_photo": rv.is_eye_photo, "looks_normal": rv.looks_normal, "classifier_comment": rv.classifier_comment,
            "photo_quality": rv.photo_quality, "photo_quality_notes": rv.photo_quality_notes,
            "findings": [f.model_dump() for f in rv.findings]}


def check_photo(img: Image.Image, mode: str, key: str | None) -> dict:
    warnings, results = ec.quality_warnings(img), ec.classify(img)
    review, review_error, who = None, None, AI_NAME.get(mode)
    if mode != LOCAL and any(r.is_eye for r in results):
        try:
            review = (ec.claude_review(img, results, api_key=key) if mode == API
                      else ec.subscription_review(mode, img, results))
        except RuntimeError as e:
            review_error = str(e).replace("`", "")
    eyes = []
    for r in results:
        tone, title = verdict(r, review if r.is_eye else None)
        ntone, ntitle, nwhy = next_step(r, review if r.is_eye else None)
        model_title = verdict(r)[1]
        eyes.append({"label": r.label, "is_eye": r.is_eye, "confident": r.confident,
                     "verdict": {"tone": tone, "title": title, "model_only": model_title if model_title != title else None},
                     "next": {"tone": ntone, "title": ntitle, "detail": nwhy},
                     "probs": sorted(([c, round(p, 4)] for c, p in r.probs.items()), key=lambda kv: -kv[1]),
                     "not_eye_prob": round(r.not_eye_prob, 4),
                     "crop": data_uri(r.crop), "heat": data_uri(heat_overlay(r)) if r.is_eye else None})
    return {"warnings": warnings, "eyes": eyes, "ai": who, "review": review_json(review, who) if review else None,
            "review_error": review_error,
            "review_skipped": mode != LOCAL and not any(r.is_eye for r in results)}


def _open(upload: UploadFile) -> Image.Image:
    try:
        return ec.load_photo(io.BytesIO(upload.file.read()))  # load_photo handles HEIC and phone rotation
    except Exception:
        raise HTTPException(400, "This file couldn't be opened as a photo. Use JPG, PNG or HEIC.")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.post("/api/preview")
def preview(photo: UploadFile = File(...)):
    return {"thumb": data_uri(_open(photo), 240)}


@app.post("/api/check")
def check(photo: UploadFile = File(...), mode: str = Form(LOCAL), key: str = Form("")):
    if mode not in MODES:
        raise HTTPException(400, "Unknown way to check.")
    return check_photo(_open(photo), mode, key.strip() or None)


@app.post("/api/setup")
def setup(mode: str = Form(...), key: str = Form("")):
    if mode == API:
        ok, msg = ec.claude_connection(key.strip() or None)
    elif mode in (CLAUDE_SUB, CHATGPT_SUB):
        ok, msg = ec.helper_status(mode)
    else:
        ok, msg = True, "Nothing to set up."
    return {"ok": ok, "message": msg.replace("`", "")}


def free_port(start: int = 7860) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port between 7860 and 7909.")


def self_check() -> None:
    """python app.py --self-check : the next-step rules, including the urgent case no test photo triggers."""
    def eye(top="normal", confident=True, is_eye=True):
        return ec.EyeResult(label="eye", crop=Image.new("RGB", (8, 8)), probs={top: 0.9}, top=top, confident=confident,
                            is_eye=is_eye, not_eye_prob=0.1, heatmap=np.zeros((2, 2)), model_input=np.zeros((2, 2, 3)))
    def rv(urgency):
        return ec.ClaudeReview(is_eye_photo=True, photo_quality="good", photo_quality_notes="", findings=[], looks_normal=[],
                               classifier_comment="", urgency=urgency, urgency_reason="Reason.", summary="")
    assert next_step(eye(), None)[0] == "good"
    assert next_step(eye(), rv("urgent_care_today"))[0] == "urgent"           # AI urgency beats a normal model result
    assert next_step(eye("cataract"), rv("nothing_notable"))[0] == "warn"     # a model finding is never waved away
    assert next_step(eye(), rv("routine_eye_exam"))[0] == "info"
    assert next_step(eye(confident=False), None)[1] == "Retake the photo."
    assert next_step(eye(is_eye=False), None)[0] == "neutral"
    assert verdict(eye("stye")) == ("warn", "Resembles stye")
    assert verdict(eye(), rv("urgent_care_today")) == ("urgent", "Needs urgent care")  # top line never contradicts the next step
    assert verdict(eye(), rv("see_eye_doctor_soon"))[1] == "Needs a closer look"
    assert verdict(eye("stye"), rv("nothing_notable"))[1] == "Resembles stye"
    print("self-check ok")


if __name__ == "__main__" and "--self-check" in sys.argv:
    self_check()
elif __name__ == "__main__":
    print("Loading the eye model...", flush=True)
    ec.load_model()  # download (first run only) and load before the page opens
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    threading.Timer(1.2, webbrowser.open, [url]).start()
    print(f"\n  Eye check is running. Open this address if no browser tab appeared:\n\n      {url}\n\n"
          "  Keep this window open while you use it. Press Ctrl+C to stop.\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")  # local only, never 0.0.0.0
