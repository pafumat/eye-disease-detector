# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Anyone who wants a very easy, quick screening of their own eyes (or a family member's) from a phone photo. Not medical experts. Typical scene: someone notices redness, a bump, cloudiness or just wants reassurance, takes a photo with their phone, and opens the page on the computer that runs the app. They want a clear answer in under a minute and to know whether to see an eye doctor.

## Product Purpose
Eye check screens a photo of an eye with a trained image model (cataract, conjunctivitis, pterygium, stye, normal; non-eye photos are rejected) and, optionally, adds a short AI review that looks for things the model was not trained on (blood patch, yellow whites, eyelid crusting, drooping lid, and so on). Success: the person understands the result, how sure it is, and what to do next, without being alarmed or falsely reassured.

## Positioning
Runs locally on the person's own computer: the trained model never sends the photo anywhere. The optional AI review uses the person's own Claude or ChatGPT plan (through Claude Code or Codex) or an Anthropic API key. It is open source (MIT) and shows where the model looked (heat map) and how sure it is.

## Operating Context
Started with `python app.py`; the page opens at a local address (127.0.0.1). Photos come from a phone (JPG, PNG, iPhone HEIC), often several at once, either one eye filling the frame or a face from about 30 cm (each eye is found and checked separately). AI reviews take 15-60 seconds per photo.

## Capabilities and Constraints
- Four ways to check: trained model only (free, private); Claude subscription (Claude Code, Claude Opus); ChatGPT subscription (Codex; untested); Anthropic API key (pay per photo, or `ant auth login`).
- Each AI option has a one-time setup and a "Check setup" action.
- Results per eye: verdict (looks normal / resembles X / inconclusive / not an eye), confidence per class, heat map, photo-quality warnings, and the AI review (urgency level, short summary, up to 4 findings, parts that look fine, agreement with the model, photo quality).
- Measured accuracy: 96.3% on held-out eye photos (see README model card).
- Not a medical device and not a diagnosis; glaucoma and retina problems cannot be seen in a phone photo. This disclaimer must stay visible.
- Python backend (PyTorch model, `eyecheck.py`); page is served locally by the same process. No external fonts, trackers or CDNs (health photos, privacy).

## Brand Commitments
Name: "Eye check". No emojis. Clean, professional, sharp, confidence-inspiring, believable as a health product (user's words).

## Evidence on Hand
- Model card numbers in README.md (96.3% on eye photos, 100% of 257 non-eye images rejected).
- No testimonials, clinical validation, certifications, partners or user counts exist. Never invent them.

## Product Principles
1. Honest about certainty: show how sure the model is, and say "inconclusive" rather than guess.
2. Private by default: nothing leaves the computer unless the person picks an AI option, and the page says exactly where photos go.
3. Plain language for non-experts; every result ends in a clear next step.
4. Fast and easy: three steps, no account needed for the default path.

## Accessibility & Inclusion
Readable by older users and people with mild vision problems: large enough text, strong contrast, full keyboard use, results not conveyed by colour alone.
