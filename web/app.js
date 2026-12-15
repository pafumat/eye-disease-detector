"use strict";
// Eye check page: pick a method, add photos, check them one by one, read each result like an eye chart.

const $ = (sel, root = document) => root.querySelector(sel);
const state = { photos: [], results: [], selected: 0, busy: false, key: "" };

// Small element builder: children are nodes or strings (strings become text, never HTML).
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c);
  return el;
}
function icon(name, cls = "ic") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", cls); svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`); svg.append(use);
  return svg;
}
const pct = p => `${Math.round(p * 100)}%`;
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const mode = () => $('input[name="mode"]:checked').value;

// ---- Method and setup ----
function showSetup() {
  const box = $("#setup");
  box.replaceChildren($(`#setup-${mode()}`).content.cloneNode(true));
  const key = $("[data-key]", box);
  if (key) { key.value = state.key; key.addEventListener("input", () => { state.key = key.value; }); }
  const btn = $("[data-check]", box);
  if (btn) btn.addEventListener("click", () => checkSetup(btn, $("[data-status]", box)));
}
async function checkSetup(btn, status) {
  btn.disabled = true; status.className = "status"; status.textContent = "Checking...";
  try {
    const body = new FormData(); body.append("mode", mode()); body.append("key", state.key);
    const r = await (await fetch("/api/setup", { method: "POST", body })).json();
    status.className = `status ${r.ok ? "ok" : "bad"}`;
    status.replaceChildren(icon(r.ok ? "check" : "alert", "ic sm"), " ", r.message);
  } catch {
    status.className = "status bad"; status.textContent = "Couldn't reach the app. Is it still running?";
  } finally { btn.disabled = false; }
}
document.querySelectorAll('input[name="mode"]').forEach(r => r.addEventListener("change", showSetup));

// ---- Photos ----
const files = $("#files"), drop = $("#drop");
files.addEventListener("change", () => { addPhotos(files.files); files.value = ""; });
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, () => drop.classList.remove("over")));
drop.addEventListener("drop", ev => { ev.preventDefault(); addPhotos(ev.dataTransfer.files); });

function addPhotos(list) {
  for (const file of list) {
    const photo = { file, name: file.name, thumb: URL.createObjectURL(file) };
    state.photos.push(photo);
    // Browsers can't show HEIC; ask the app for a preview when the browser fails.
    const probe = new Image();
    probe.onerror = async () => {
      try {
        const body = new FormData(); body.append("photo", file);
        const r = await fetch("/api/preview", { method: "POST", body });
        if (r.ok) { photo.thumb = (await r.json()).thumb; renderThumbs(); }
      } catch { /* keep the empty tile */ }
    };
    probe.src = photo.thumb;
  }
  renderThumbs();
}
function renderThumbs() {
  $("#thumbs").replaceChildren(...state.photos.map((p, i) =>
    h("li", {}, h("img", { src: p.thumb, alt: p.name }),
      h("button", { type: "button", "aria-label": `Remove ${p.name}`, disabled: state.busy,
        onclick: () => { state.photos.splice(i, 1); renderThumbs(); } }, icon("close")))));
  const n = state.photos.length, run = $("#run");
  run.disabled = state.busy;  // with no photos, the button opens the file picker instead of doing nothing
  if (!state.busy) {
    run.textContent = n > 1 ? `Check ${n} photos` : "Check my eyes";
    $("#run-hint").textContent = n ? "" : "Add at least one photo to start.";
  }
}

// ---- Checking ----
$("#run").addEventListener("click", runChecks);
async function runChecks() {
  if (state.busy) return;
  if (!state.photos.length) { $("#run-hint").textContent = "Choose one or more eye photos first."; files.click(); return; }
  const m = mode(), ai = m !== "local";
  state.busy = true; state.results = state.photos.map(p => ({ photo: p, status: "waiting" })); state.selected = 0;
  renderThumbs(); renderTabs(); renderSelected();
  if (matchMedia("(max-width: 980px)").matches) $(".chart").scrollIntoView({ behavior: "smooth", block: "start" });
  const run = $("#run");
  for (let i = 0; i < state.results.length; i++) {
    const item = state.results[i];
    item.status = "checking";
    run.textContent = state.results.length > 1 ? `Checking photo ${i + 1} of ${state.results.length}...` : "Checking...";
    $("#run-hint").textContent = ai ? "An AI review can take up to a minute per photo." : "";
    renderTabs(); if (state.selected === i) renderSelected();
    try {
      const body = new FormData();
      body.append("photo", item.photo.file); body.append("mode", m); body.append("key", state.key);
      const r = await fetch("/api/check", { method: "POST", body });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "The check failed.");
      Object.assign(item, { status: "done", data });
    } catch (e) {
      Object.assign(item, { status: "error", error: e.message === "Failed to fetch" ? "Couldn't reach the app. Is it still running?" : e.message });
    }
    renderTabs(); if (state.selected === i) renderSelected(true);
  }
  state.busy = false; renderThumbs();
  $("#run-hint").textContent = "";
}

// ---- Rendering results ----
function worstTone(item) {
  if (item.status !== "done") return null;
  const order = ["urgent", "warn", "info", "neutral", "good"];
  return item.data.eyes.map(e => e.next.tone).sort((a, b) => order.indexOf(a) - order.indexOf(b))[0] || "neutral";
}
function renderTabs() {
  const tabs = $("#tabs");
  tabs.hidden = state.results.length < 2;
  tabs.replaceChildren(...state.results.map((it, i) => {
    const tone = worstTone(it);
    const status = it.status === "done" ? it.data.eyes.map(e => e.verdict.title).join(", ")
      : it.status === "error" ? "Couldn't check" : it.status === "checking" ? "Checking..." : "Waiting";
    return h("button", { class: "tab", role: "tab", type: "button", "aria-selected": String(i === state.selected),
      tabindex: i === state.selected ? "0" : "-1", onclick: () => { state.selected = i; renderTabs(); renderSelected(true); } },
      h("img", { src: it.photo.thumb, alt: "" }),
      h("span", { class: "tab-text" }, h("span", { class: "tab-name" }, it.photo.name),
        h("span", { class: "tab-status" }, tone ? h("i", { class: `tone-${tone}`, "aria-hidden": "true" }) : null, status)));
  }));
}
$("#tabs").addEventListener("keydown", ev => {
  const n = state.results.length;
  if (!["ArrowRight", "ArrowLeft"].includes(ev.key) || n < 2) return;
  state.selected = (state.selected + (ev.key === "ArrowRight" ? 1 : n - 1)) % n;
  renderTabs(); renderSelected(true); $("#tabs .tab[aria-selected=true]").focus();
});

function line(cls, content, label) {
  return h("div", { class: "line" }, h("div", { class: cls }, content), h("div", { class: "k" }, label));
}
function renderSelected(animate = false) {
  const out = $("#output"), it = state.results[state.selected];
  if (!it) return;
  if (it.status === "waiting" || it.status === "checking") {
    out.replaceChildren(h("div", { class: "eye-block" },
      line("l1", h("div", { class: "skel" }), "Verdict"), line("l2", h("div", { class: "skel" }), "Next step"),
      line("l3", h("div", { class: "skel" }), "How sure"),
      h("p", { class: "loading-note" }, it.status === "waiting" ? `Waiting to check ${it.photo.name}.` :
        mode() === "local" ? `Checking ${it.photo.name}.` : `Checking ${it.photo.name}. The AI review can take up to a minute.`)));
    return;
  }
  if (it.status === "error") {
    out.replaceChildren(h("div", { class: "eye-block" },
      line("l1", "Couldn't check", "Verdict"), line("l2", h("span", {}, it.error), "Next step")));
    return;
  }
  const d = it.data;
  const blocks = d.eyes.map(e => eyeBlock(e, d, d.eyes.length > 1));
  out.replaceChildren(...blocks);
  if (animate) { out.classList.remove("reveal"); void out.offsetWidth; out.classList.add("reveal"); }
}

function eyeBlock(e, d, several) {
  const lines = [];
  lines.push(line("l1", [h("span", { class: `mark tone-${e.verdict.tone}`, "aria-hidden": "true" }), e.verdict.title], "Verdict"));
  const urgent = e.next.tone === "urgent";
  lines.push(line("l2", [urgent ? icon("alert") : null, e.next.title, h("span", { class: "why" }, e.next.detail),
    e.is_eye ? h("span", { class: "nd" }, "This is a screening, not a diagnosis.") : null], "Next step"));
  if (e.is_eye) {
    lines.push(line("l3", [
      h("div", { class: "bars", role: "list" }, e.probs.flatMap(([c, p], i) => [
        h("span", { class: i === 0 ? "top" : "", role: "listitem" }, cap(c)),
        h("div", { class: `track ${i === 0 ? "top" : ""}`, "aria-hidden": "true" }, h("div", { class: "fill", style: `width:${(p * 100).toFixed(1)}%` })),
        h("em", { class: i === 0 ? "top" : "" }, pct(p))])),
      !e.confident ? h("p", { class: "sure-note" }, "The model isn't sure enough to name a result for this photo.") : null,
      e.verdict.model_only ? h("p", { class: "sure-note" }, `The trained model alone said "${e.verdict.model_only.toLowerCase()}". The ${d.ai} review found more, so the result above is more cautious.`) : null,
    ], "How sure"));
  } else {
    lines.push(line("l3", `The model is ${pct(e.not_eye_prob)} sure this isn't an eye, so nothing else was checked.`, "How sure"));
  }
  lines.push(line("l4", [
    h("div", { class: "pics" },
      h("figure", {}, h("img", { src: e.crop, alt: `${e.label} as the model saw it` }), h("figcaption", {}, "What the model saw")),
      e.heat ? h("figure", {}, h("img", { src: e.heat, alt: "Heat map of where the model looked" }), h("figcaption", {}, "Where it looked (stronger red is more)")) : null),
    d.warnings.length ? h("ul", { class: "warns" }, d.warnings.map(w => h("li", {}, `Photo: ${w}`))) : null,
  ], "Details"));
  if (e.is_eye && (d.review || d.review_error)) lines.push(line("l4 ai", aiReview(d), `${d.ai} review`));
  if (d.review_skipped) lines.push(line("l4", `${d.ai} review skipped: no eye was found, so the photo wasn't sent.`, "AI review"));
  return h("div", { class: `eye-block ${urgent ? "urgent" : ""}` },
    several ? h("div", { class: "eye-head" }, cap(e.label)) : null, ...lines);
}

const URG_TONE = { nothing_notable: "good", routine_eye_exam: "info", see_eye_doctor_soon: "warn", urgent_care_today: "urgent" };
function aiReview(d) {
  if (d.review_error) return h("p", { class: "ai-error" }, icon("alert"), d.review_error);
  const r = d.review;
  return [
    h("h3", {}, h("span", { class: "urg" }, h("i", { class: `tone-${URG_TONE[r.urgency]}`, "aria-hidden": "true" }), r.urgency_text)),
    !r.is_eye_photo ? h("p", {}, `${r.who} doesn't think this is an eye photo.`) : null,
    h("p", {}, r.summary),
    r.findings.length ? h("ul", {}, r.findings.map(f => h("li", {},
      h("strong", {}, f.observation), ` (${f.location}). Could be ${f.possible_conditions.join(", ") || "nothing specific"}. `,
      h("span", { class: "conf" }, `${cap(f.confidence)} confidence.`)))) : null,
    r.looks_normal.length ? h("p", { class: "fine" }, icon("check"), `Looks fine: ${r.looks_normal.map(x => x.toLowerCase()).join(", ")}.`) : null,
    h("p", { class: "meta" }, `On the trained model: ${r.classifier_comment} Photo: ${r.photo_quality}. ${r.photo_quality_notes}`),
  ];
}

showSetup();
renderThumbs();
