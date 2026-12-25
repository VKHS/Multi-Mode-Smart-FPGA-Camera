// The page around the camera: pictures in, answers out, the chip at work, sliders, and the lesson. All arithmetic of the networks is in camera.js.
import { Camera, Engine, Eyes, LIMIT, Network, adaptive, asFrame, learn, readNpz, writeNpz } from "./camera.js";

const $ = (id) => document.getElementById(id), MODES = ["eco", "fast", "balanced", "accurate"];
const COLOUR = { eco: "#dd78aa", fast: "#b83d80", balanced: "#8a1f5c", accurate: "#560a36" };
const TITLE = { mnist: "Digits", fashion: "Clothes", cifar10: "Ten kinds of things", tinyimagenet: "200 kinds of things", mine: "Your own things" };
const HARDER = {
  light: { name: "Light", from: 5, to: 100, start: 100, unit: " %" }, contrast: { name: "Contrast", from: 5, to: 100, start: 100, unit: " %" },
  blur: { name: "Blur", from: 0, to: 3, step: 0.05, start: 0, unit: " pixels" }, noise: { name: "Noise", from: 0, to: 96, start: 0, unit: " grey levels" },
};
const still = matchMedia("(prefers-reduced-motion: reduce)");
const make = (tag, set = {}, ...inside) => { const e = Object.assign(document.createElement(tag), set); e.append(...inside); return e; };
const press = (e, on) => e.setAttribute("aria-pressed", String(on));
const cameras = {}, state = { network: "mnist", source: "write", mode: "auto", harder: {}, dirty: true, example: 0, picture: null };
for (const k in HARDER) state.harder[k] = HARDER[k].start;
let engine, tables, smoke, coffee, checked = 0, wrong = 0, answers = null;

// ---------------------------------------------------------------------- networks
const bytes = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} did not arrive (${r.status}).`); return r.arrayBuffer(); };

async function camera(task) {
  if (!cameras[task]) {
    cameras[task] = new Camera(engine, new Network(await readNpz(await bytes(`${task}.npz`)), tables));
    checkSums(task, cameras[task]);
  }
  return cameras[task];
}

// The stored test pictures and the sums that the chip has to give for them: the smoke test of the board, here in the browser
function checkSums(task, cam) {
  const x = smoke[`${task === "tinyimagenet" ? "cifar10" : task}/pictures`], n = x.shape[0], size = x.length / n;
  for (const name of Object.values(cam.net.modes))
    for (let i = 0; i < n; i++) {
      const frame = asFrame(x.subarray(i * size, (i + 1) * size), x.shape[1], x.shape[3]), right = smoke[`${task}/${name}`], got = cam.sums(name, cam.picture(name, { frame, gain: 256 })).sums;
      got.forEach((s, c) => { checked++; wrong += s !== right[i * got.length + c]; });
    }
  $("check").textContent = wrong ? `This browser computes something else than the circuit: ${wrong} of ${checked} test sums differ. Please report it on GitHub, together with the name of the browser.`
    : `Checked just now: this browser gives the same ${checked.toLocaleString("en")} test sums as the simulated circuit, to the last bit.`;
}

async function choose(task) {
  $("trouble").hidden = true;
  try { await camera(task); } catch (e) { return complain(e); }
  if (task !== state.network) state.example = 0;
  state.network = task;
  for (const b of $("networks").querySelectorAll("button")) press(b, b.dataset.task === task);
  if (task === "mine") await source("webcam", true);
  else if (state.source !== "webcam") await source(task === "mnist" ? "write" : "pictures", true);
  buildModes(); buildLayers();
  state.dirty = true;
}

function complain(e) {
  $("trouble").textContent = e.message || String(e);
  $("trouble").hidden = false;
}

// ---------------------------------------------------------------------- sources: writing, pictures, webcam
const paper = $("frame"), pen = paper.getContext("2d", { willReadFrequently: true });
let line = null, touched = false;

function clean() {
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, 480, 480);
}

// A digit to begin with, written by the page itself: strokes in the units of the paper
function example() {
  clean();
  pen.lineWidth = 30; pen.lineCap = pen.lineJoin = "round"; pen.strokeStyle = "#101018";
  pen.stroke(new Path2D("M290 96 C250 170 190 236 146 292 C210 286 290 284 360 280 M296 190 C290 262 282 330 276 398"));
}

function at(e) { const r = paper.getBoundingClientRect(); return [((e.clientX - r.left) * 480) / r.width, ((e.clientY - r.top) * 480) / r.height]; }
paper.addEventListener("pointerdown", (e) => {
  if (state.source !== "write") return;
  if (!touched) { clean(); touched = true; $("hint").hidden = true; }
  paper.setPointerCapture(e.pointerId);
  line = at(e);
  stroke(line);
});
paper.addEventListener("pointermove", (e) => { if (line) for (const p of e.getCoalescedEvents?.() || [e]) stroke(at(p)); });
for (const end of ["pointerup", "pointercancel"]) paper.addEventListener(end, () => { line = null; });
function stroke(to) {
  Object.assign(pen, { lineWidth: 30, lineCap: "round", strokeStyle: "#101018" });
  pen.beginPath(); pen.moveTo(...line); pen.lineTo(to[0] + 0.01, to[1]); pen.stroke();
  line = to;
  state.dirty = true;
}

const video = make("video", { muted: true, playsInline: true });
let stream = null, facing = "environment";
async function webcam(on, side = facing) {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  if (on) {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser gives the page no webcam. Writing and pictures work without one.");
    try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: side } }); }
    catch (e) { throw new Error(e.name === "NotAllowedError" ? "The webcam is blocked for this page. The browser asks again after a click on the camera or lock symbol beside the address." : "No webcam was found. Writing and pictures work without one."); }
    facing = side;
    video.srcObject = stream;
    await video.play();
  }
  $("eye").textContent = stream ? "Turn off the webcam" : "Turn on the webcam";
}

// The middle square of whatever it is, on a canvas of 480 x 480
function square(context, thing, w, h) {
  const s = Math.min(w, h);
  context.imageSmoothingEnabled = s > 100;
  context.drawImage(thing, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 480, 480);
}

async function source(name, quiet = false) {
  $("trouble").hidden = true;
  if (name === "webcam" && !stream) try { await webcam(true); } catch (e) { complain(e); if (!quiet) return; name = "pictures"; }
  if (name !== "webcam" && state.source === "webcam") await webcam(false);
  state.source = name;
  for (const b of $("sources").children) press(b, b.dataset.source === name);
  const tools = $("tools");
  tools.replaceChildren();
  $("hint").hidden = name !== "write" || touched;
  paper.style.cursor = name === "write" ? "crosshair" : "default";
  if (name === "write") {
    if (touched) clean(); else example();
    tools.append(make("button", { type: "button", textContent: "Clean sheet", onclick: () => { clean(); touched = true; $("hint").hidden = true; state.dirty = true; } }));
  } else if (name === "pictures") {
    const set = state.network === "mnist" || state.network === "fashion" ? state.network : "cifar10", x = smoke[`${set}/pictures`], n = x.shape[0], size = x.length / n, list = [];
    for (let i = 0; i < n; i++) {
      const small = asFrame(x.subarray(i * size, (i + 1) * size), x.shape[1], x.shape[3]), c = make("canvas", { width: 32, height: 32, title: `test picture ${smoke[`${set}/numbers`][i]} of ${tables.tasks[set].title}` });
      c.getContext("2d").putImageData(new ImageData(small.data, 32, 32), 0, 0);
      list.push([c, () => { square(pen, c, 32, 32); return small; }]);
    }
    if (state.network === "tinyimagenet") {                                      // a photo of one of the 200 things comes first
      const c = make("canvas", { width: 80, height: 80, title: "a cup of coffee, photo by Rachel Michetti" });
      c.getContext("2d").drawImage(coffee, 0, 0, 80, 80);
      list.unshift([c, () => { square(pen, coffee, coffee.width, coffee.height); return pen.getImageData(0, 0, 480, 480); }]);
    }
    list.forEach(([c, load], i) => {
      const show = () => { for (const o of tools.querySelectorAll("canvas")) press(o, o === c); state.example = i; state.picture = load(); state.dirty = true; };
      c.tabIndex = 0; c.setAttribute("role", "button");
      c.onclick = show; c.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(); } };
      tools.append(c);
      if (i === Math.min(state.example, list.length - 1)) show();
    });
    const file = make("input", { type: "file", accept: "image/*", hidden: true, onchange: () => file.files[0] && open(file.files[0]) });
    tools.append(make("button", { type: "button", textContent: "Open a photo", onclick: () => file.click() }), file);
  } else if (/Android|iPhone|iPad/.test(navigator.userAgent)) {
    tools.append(make("button", { type: "button", textContent: "The other camera", onclick: () => webcam(true, facing === "user" ? "environment" : "user").catch(complain) }));
  }
  state.dirty = true;
}

// A photo, or a network file
async function open(file) {
  try {
    if (/\.npz$/i.test(file.name)) return await adopt(await readNpz(await file.arrayBuffer()));
    const image = await createImageBitmap(file, { imageOrientation: "from-image" });
    if (state.source !== "pictures") await source("pictures");
    for (const c of $("tools").querySelectorAll("canvas")) press(c, false);
    square(pen, image, image.width, image.height);
    state.picture = pen.getImageData(0, 0, 480, 480);
    state.dirty = true;
  } catch (e) { complain(e.name === "InvalidStateError" ? new Error("This file is no picture that the browser can open.") : e); }
}
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) open(f); });

// ---------------------------------------------------------------------- harder: experiments/disturbed.py, for one small picture [s, s, colours]
function disturb(x, s, colours) {
  const { light, contrast, blur, noise } = state.harder;
  let v = Float32Array.from(x, (p) => (p * light) / 100);
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  v = v.map((p) => mean + ((p - mean) * contrast) / 100);
  if (blur > 0) {
    const sigma = (blur * s) / 32, r = Math.max(1, Math.floor(3 * sigma + 0.5)), w = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-0.5 * ((i - r) / sigma) ** 2)), sum = w.reduce((a, b) => a + b, 0);
    for (const [step, other] of [[1, s], [s, 1]]) {
      const out = new Float32Array(v.length);
      for (let a = 0; a < s; a++) for (let b = 0; b < s; b++) for (let c = 0; c < colours; c++) {
        let t = 0;
        for (let i = -r; i <= r; i++) t += w[i + r] * v[(a * other + Math.min(s - 1, Math.max(0, b + i)) * step) * colours + c];
        out[(a * other + b * step) * colours + c] = t / sum;
      }
      v = out;
    }
  }
  if (noise > 0) for (let i = 0; i < v.length; i++) v[i] += noise * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  return Uint8Array.from(v, (p) => Math.min(255, Math.max(0, Math.round(p))));
}

function buildHarder() {
  const reset = make("button", { type: "button", textContent: "As it was", onclick: () => { for (const k in HARDER) { state.harder[k] = HARDER[k].start; $(`harder-${k}`).value = HARDER[k].start; $(`harder-${k}`).oninput(); } } });
  for (const [k, h] of Object.entries(HARDER)) {
    const out = make("output", { textContent: h.start + h.unit }), slide = make("input", { type: "range", id: `harder-${k}`, min: h.from, max: h.to, step: h.step || 1, value: h.start });
    slide.oninput = () => { state.harder[k] = Number(slide.value); out.textContent = slide.value + h.unit; state.dirty = true; };
    $("harder").append(make("label", {}, out, h.name, slide));
  }
  $("harder").append(make("div", {}, reset));
}

// ---------------------------------------------------------------------- the answers
function classify() {
  const cam = cameras[state.network], net = cam.net, small = {};
  let ready;
  if (state.source === "webcam") { if (video.readyState < 2) return; square(pen, video, video.videoWidth, video.videoHeight); }
  const frame = state.source === "pictures" && state.picture ? state.picture : pen.getImageData(0, 0, 480, 480);
  ready = cam.ready(frame);
  if (Object.keys(HARDER).some((k) => state.harder[k] !== HARDER[k].start)) {
    const s = net.sizes[0], x = disturb(engine.prepare(ready.frame, s, net.colours, ready.gain), s, net.colours);
    ready = { frame: asFrame(x, s, net.colours), gain: 256 };
  }
  const picked = state.mode === "auto" ? null : state.mode;
  for (const m of MODES) small[m] = cam.answer(m, cam.picture(net.modes[m], ready), m === picked);
  small.auto = adaptive(small);
  if (!picked) small.auto.maps = cam.sums(small.auto.profile, small.auto.picture, true).maps;
  answers = small;
  show();
}

const percent = (p) => `${p > 0.9995 ? 100 : p > 0.995 ? (100 * p).toFixed(1) : Math.round(100 * p)}\u00a0%`;
const time = (ms) => (ms < 0.9995 ? `${Math.round(1000 * ms)}\u00a0µs` : `${ms.toFixed(2)}\u00a0ms`);

function show() {
  const a = answers[state.mode], names = cameras[state.network].net.names, fast = answers.fast;
  $("answer").textContent = a.name;
  $("answer").classList.toggle("long", a.name.length > 9);
  $("sure").textContent = `${percent(a.confidence)} sure`;
  const order = Array.from(a.probabilities, (_, i) => i).sort((i, j) => a.probabilities[j] - a.probabilities[i]).slice(0, 5);
  $("top").replaceChildren(...order.flatMap((i) => [make("span", { textContent: names[i] }), make("i", { style: `width:${100 * a.probabilities[i]}%` }), make("b", { textContent: percent(a.probabilities[i]) })]));
  $("why").textContent = state.mode !== "auto" ? `The ${state.mode} network alone, ${time(a.ms)} in the chip.`
    : a.asked ? `The fast network was only ${Math.floor(100 * fast.confidence)}\u00a0% sure, below the limit of ${100 * LIMIT}\u00a0%. So the accurate one had a look too: ${time(a.ms)} together.` : `The fast network was sure enough, so nobody asked the accurate one: ${time(a.ms)} in the chip.`;
  drawModes(); drawLayers(a);
  chip.play(a);
}

// ---------------------------------------------------------------------- rows of the modes
let rows = {};
function buildModes() {
  const cam = cameras[state.network], whole = cam.clocks[cam.net.modes.fast].total + cam.clocks[cam.net.modes.accurate].total;
  const bar = (mode) => { const c = cam.clocks[cam.net.modes[mode]]; return c.rows.map((r) => make("i", { style: `width:${(100 * r.clocks) / whole}%;background:${COLOUR[mode]}`, title: `${r.name}: ${r.clocks.toLocaleString("en")} clocks` })); };
  rows = {};
  $("modes").replaceChildren(...["auto", ...MODES].map((mode) => {
    const row = rows[mode] = { bar: make("span", { className: "bar" }), note: make("small"), word: make("span", { className: "word" }), canvas: make("canvas"), sure: make("small") };
    row.name = make("span");
    const p = cam.net.profiles[cam.net.modes[mode]];
    row.button = make("button", { type: "button", className: "mode", onclick: () => { state.mode = mode; for (const m in rows) press(rows[m].button, m === mode); state.dirty = true; } },
      make("strong", { textContent: mode }), row.canvas, make("span", {}, row.bar, row.note), make("span", { className: "word" }, row.name, row.sure));
    row.bars = { alone: mode === "auto" ? bar("fast") : bar(mode), both: mode === "auto" ? [...bar("fast"), ...bar("accurate")] : null };
    row.size = p ? `${p.size} × ${p.size} pixels, ${p.layers.at(-1).outputs} channels at the end` : "";
    press(row.button, mode === state.mode);
    return row.button;
  }));
}

function drawModes() {
  for (const mode in rows) {
    const a = answers[mode], r = rows[mode], bars = a.asked ? r.bars.both : r.bars.alone, n = cameras[state.network].net.profiles[a.profile].size;
    if (r.shown !== bars) { r.bar.replaceChildren(...bars); r.shown = bars; }
    r.canvas.width = r.canvas.height = n;
    r.canvas.getContext("2d").putImageData(new ImageData(asFrame(a.picture, n, cameras[state.network].net.colours).data, n, n), 0, 0);
    r.note.textContent = `${time(a.ms)}. ` + (mode === "auto" ? (a.asked ? "fast, then accurate" : "fast alone") : r.size);
    r.name.textContent = a.name;
    r.sure.textContent = `${percent(a.confidence)} sure`;
  }
}

// ---------------------------------------------------------------------- maps
let maps = [];
function buildLayers() { maps = []; $("layers").replaceChildren(); }

function drawLayers(a) {
  const layers = cameras[state.network].net.profiles[a.profile].layers;
  if (maps.length !== layers.length || maps.profile !== a.profile) {
    maps = Object.assign(layers.map((l, i) => {
      const c = make("canvas", { width: 3 * l.out + 2, height: 4 * l.out + 3 }), size = `${l.out} × ${l.out}, ${l.outputs} channels`;
      c.setAttribute("role", "img"); c.setAttribute("aria-label", `Twelve maps of layer ${i + 1}`);
      return { canvas: c, figure: make("figure", {}, c, make("figcaption", {}, make("b", { textContent: `Layer ${i + 1}` }), size)), pick: null };
    }), { profile: a.profile });
    $("layers").replaceChildren(...maps.map((m) => m.figure));
  }
  let start = 0;
  layers.forEach((l, i) => {
    const n = l.out, x = a.maps.subarray(start, (start += n * n * l.outputs)), m = maps[i];
    if (!m.pick) {                                                               // the twelve channels with the most to see in the first picture; they stay
      const spread = Array.from({ length: l.outputs }, (_, c) => { let s = 0, q = 0; for (let j = c; j < x.length; j += l.outputs) { s += x[j]; q += x[j] * x[j]; } return [q / (n * n) - (s / (n * n)) ** 2, c]; });
      m.pick = spread.sort((p, q) => q[0] - p[0]).slice(0, 12).map((p) => p[1]).sort((p, q) => p - q);
    }
    const g = m.canvas.getContext("2d"), im = g.createImageData(m.canvas.width, m.canvas.height), w = m.canvas.width;
    im.data.fill(255);
    m.pick.forEach((c, k) => {
      const ox = (k % 3) * (n + 1), oy = Math.floor(k / 3) * (n + 1);
      for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) {
        const p = x[(v * n + u) * l.outputs + c] / 255, q = 4 * ((oy + v) * w + ox + u);                         // white, blue, nearly black
        im.data[q] = p < 0.5 ? 243 - 412 * p : 37 - 68 * (p - 0.5); im.data[q + 1] = p < 0.5 ? 246 - 242 * p : 125 - 210 * (p - 0.5); im.data[q + 2] = p < 0.5 ? 250 - 52 * p : 224 - 280 * (p - 0.5);
      }
    });
    g.putImageData(im, 0, 0);
  });
}

// ---------------------------------------------------------------------- the chip: every placed cell, lit by the schedule of the engine
const PARTS = [[255, 255, 255], [0, 199, 159], [200, 200, 200], [244, 114, 48], [79, 155, 240]], N = 5;      // DMA, control, memory, front end, back end
const chip = {
  layers: [], run: null,
  build({ cells, chip: columns }) {
    const at = new Map(), xs = [];
    for (let i = 0; i < columns.length; i += 4) if (columns[i + 1] !== 9) xs.push(columns[i]);
    [...new Set(xs)].sort((a, b) => a - b).forEach((x, i) => at.set(x, i));
    let high = 0;
    for (let i = 0; i < columns.length; i += 4) high = Math.max(high, columns[i + 3]);
    const w = this.w = at.size * N, h = this.h = (high + 2) * N, paint = () => { const c = make("canvas", { width: w, height: h }); return { c, g: c.getContext("2d") }; };
    const ground = paint();
    ground.g.fillStyle = "#000"; ground.g.fillRect(0, 0, w, h);
    for (let i = 0; i < columns.length; i += 4) {
      const [x, kind, y0, y1] = columns.subarray(i, i + 4);
      if (!at.has(x) || kind === 9) continue;
      ground.g.fillStyle = kind === 0 ? "#171717" : "#242424";
      ground.g.fillRect(at.get(x) * N, y0 * N, N, (y1 - y0 + 1) * N);
    }
    // The cells of each part fall into three groups that flicker one by one
    const images = PARTS.map(() => [0, 1, 2].map(() => { const p = paint(); return { ...p, im: p.g.createImageData(w, h) }; })), fill = new Map(), order = [];
    for (let i = 0; i < cells.length; i += 4) order.push(cells.subarray(i, i + 4));
    order.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[3] - b[3]);
    let k = 1;
    for (const [x, y, kind, part] of order) {
      if (!at.has(x)) continue;
      const [r, g, b] = PARTS[part], spot = (px, py) => { k = (k * 48271) % 2147483647; const d = images[part][k % 3].im.data, q = 4 * (py * w + px); if (q >= 0 && q < d.length) d.set([r, g, b, 255], q); };
      if (kind === 3 || kind === 4 || kind === 6) {
        const tall = Math.round((kind === 4 ? 4.5 : 2) * N), top = Math.round((y + 1 - (kind === 4 ? 5 : 2.5)) * N);
        for (let v = 0; v < tall; v++) for (let u = 0; u < N; u++) spot(at.get(x) * N + u, top + v);
      } else {
        const key = x * 1000 + y, n = fill.get(key) || 0;
        if (n < N * N) { spot(at.get(x) * N + (n % N), y * N + N - 1 - Math.floor(n / N)); fill.set(key, n + 1); }
      }
    }
    this.layers = images.map((part) => part.map(({ c, g, im }) => { g.putImageData(im, 0, 0); return c; }));
    // the processor takes the upper left corner, where there is no column of the logic
    const free = [...at].sort((a, b) => a[1] - b[1]).find(([x]) => { for (let i = 0; i < columns.length; i += 4) if (columns[i] === x && columns[i + 1] !== 9 && columns[i + 2] < 50) return true; return false; })[1];
    this.processor = free * N;
    this.ground = ground.c;
    const c = $("chip"), r = Math.min(2, devicePixelRatio || 1);
    c.width = Math.round(c.clientWidth * r) || 600; c.height = Math.round(c.clientHeight * r) || 730;
    this.draw([0, 0, 0, 0, 0]);
  },

  // busy: how much each part has to do, 0 to 1
  draw(busy) {
    const c = $("chip"), g = c.getContext("2d");
    if (!this.ground) return;
    g.globalAlpha = 1;
    g.imageSmoothingEnabled = true;
    g.drawImage(this.ground, 0, 0, c.width, c.height);
    this.layers.forEach((part, p) => part.forEach((image) => { g.globalAlpha = Math.min(1, 0.42 + busy[p] * (0.4 + 0.3 * Math.random())); g.drawImage(image, 0, 0, c.width, c.height); }));
    g.globalAlpha = 1;
    const w = (this.processor / this.w) * c.width, h = (103 / (this.h / N)) * c.height, m = c.width / 100;
    g.strokeStyle = "#a28cf5"; g.lineWidth = Math.max(1, m / 3); g.strokeRect(m, m, w - 2.4 * m, h - m);
    g.save(); g.translate(m + (w - 2.4 * m) / 2, h / 2); g.rotate(-Math.PI / 2);
    g.fillStyle = "#c9bcff"; g.font = `${4.6 * m}px B612, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("Processor", 0, 0);
    g.restore();
  },

  // The schedule of an answer, slowed down
  play(a) {
    const cam = cameras[state.network], modes = a.asked ? ["fast", "accurate"] : [a.mode], plan = [];
    for (const mode of modes) for (const r of cam.clocks[cam.net.modes[mode]].rows) {
      const p = cam.net.profiles[cam.net.modes[mode]], i = Number(/\d+/.exec(r.name)) - 1, l = p.layers[i];
      const front = l ? (l.out ** 2 * 9 * l.inputs) / r.clocks / 48 : 0, back = l ? (l.out ** 2 * l.inputs * l.outputs) / r.clocks / 256 : r.name === "classes" ? 0.8 : 0;
      plan.push({ mode, clocks: r.clocks, text: r.name === "picture" ? "takes the picture" : l ? `layer ${i + 1} of ${p.layers.length}` : "adds up the classes", busy: [r.name === "picture" ? 1 : 0, 0.8, 1, front, back] });
    }
    const total = plan.reduce((n, r) => n + r.clocks, 0), key = `${state.network} ${modes}`;
    if (this.run?.key === key && (state.source === "webcam" || performance.now() < this.run.end)) return;                  // let it finish
    const slower = cam.clocks[cam.net.modes.accurate].total > 40000 ? 2000 : 10000;
    this.run = { key, plan, total, slower, start: performance.now(), end: performance.now() + (total / 1e5) * slower };
  },

  tick(now) {
    const r = this.run, wires = document.querySelectorAll(".wire");
    if (!r || !this.ground) return;
    if (still.matches) { this.draw([0.6, 0.6, 0.8, 0.8, 0.8]); $("now").textContent = `${time(r.total / 1e5)} for this picture`; this.run = null; return; }
    if (now > r.end + 2600) { r.start = now; r.end = now + (r.total / 1e5) * r.slower; }                                  // once more after a pause
    let at = Math.max(0, ((now - r.start) / r.slower) * 1e5), i = 0;
    if (at >= r.total) {
      if (!r.idle) { this.draw([0, 0, 0, 0, 0]); $("now").textContent = `Ready after ${time(r.total / 1e5)}. Shown ${r.slower.toLocaleString("en")} times slower.`; wires[1].classList.add("busy"); setTimeout(() => wires[1].classList.remove("busy"), 300); }
      r.idle = true;
      return;
    }
    r.idle = false;
    const clock = at;
    while (at > r.plan[i].clocks) at -= r.plan[i++].clocks;
    if (now - (r.drawn || 0) < 80) return;                                                                          // twelve pictures per second flicker enough
    r.drawn = now;
    wires[0].classList.toggle("busy", r.plan[i].busy[0] > 0);
    $("now").textContent = `${r.plan[i].mode}: ${r.plan[i].text}, ${time(clock / 1e5)}`;
    this.draw(r.plan[i].busy);
  },
};

// ---------------------------------------------------------------------- the lesson
const desk = $("desk").getContext("2d", { willReadFrequently: true }), things = [];
let eyes = null, taught = null;

function addThing(name) {
  const t = { seen: [], strip: make("span", { className: "strip" }), count: make("span", { textContent: "no pictures yet" }) };
  t.input = make("input", { type: "text", value: name, maxLength: 24, oninput: ready });
  t.input.setAttribute("aria-label", "Name of the thing");
  const files = make("input", { type: "file", accept: "image/*", multiple: true, hidden: true, onchange: async () => {
    for (const f of files.files) try { const im = await createImageBitmap(f, { imageOrientation: "from-image" }); square(desk, im, im.width, im.height); await take(t); } catch { $("report").textContent = `${f.name} is no picture that the browser can open.`; }
    files.value = "";
  } });
  const hold = make("button", { type: "button", className: "hold", textContent: "Hold to take pictures" });
  const go = async (e) => {
    e.preventDefault();
    if (t.timer) return;
    if (!stream) try { await webcam(true); } catch (x) { $("report").textContent = x.message; return; }
    hold.classList.add("on");
    const shoot = async () => { if (!t.timer) return; square(desk, video, video.videoWidth, video.videoHeight); await take(t); if (t.timer) t.timer = setTimeout(shoot, 120); };
    t.timer = setTimeout(shoot, 0);
  }, stop = () => { clearTimeout(t.timer); t.timer = 0; hold.classList.remove("on"); };
  hold.addEventListener("pointerdown", go);
  for (const e of ["pointerup", "pointerleave", "pointercancel", "blur"]) hold.addEventListener(e, stop);
  hold.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") go(e); });
  hold.addEventListener("keyup", stop);
  hold.addEventListener("contextmenu", (e) => e.preventDefault());
  t.row = make("div", { className: "thing" }, t.input, t.strip, make("span", { className: "acts" }, hold, make("button", { type: "button", textContent: "Add photos", onclick: () => files.click() }), files,
    make("button", { type: "button", className: "plain", textContent: "Start again", onclick: () => { t.seen = []; t.strip.replaceChildren(t.count); ready(); } }),
    make("button", { type: "button", className: "plain", textContent: "Remove", onclick: () => { if (things.length > 2) { things.splice(things.indexOf(t), 1); t.row.remove(); ready(); } } })));
  t.strip.append(t.count);
  things.push(t);
  $("things").append(t.row);
  ready();
}

// One picture from the desk: what the layers see in it is all that has to be kept
async function take(t) {
  if (!eyes) { const base = (await camera("tinyimagenet")).net; eyes = eyes || new Eyes(engine, base); }
  t.seen.push(eyes.look(desk.getImageData(0, 0, 480, 480)));
  const c = make("canvas", { width: 88, height: 88 });
  c.getContext("2d").drawImage($("desk"), 0, 0, 88, 88);
  t.strip.prepend(c);
  while (t.strip.children.length > 8) t.strip.children[t.strip.children.length - 2].remove();
  ready();
}

function ready() {
  for (const t of things) t.count.textContent = t.seen.length ? `${t.seen.length} picture${t.seen.length > 1 ? "s" : ""}` : "no pictures yet";
  $("learn").disabled = things.filter((t) => t.seen.length >= 5).length < 2 || things.some((t) => t.seen.length > 0 && t.seen.length < 5);
}

async function adopt(arrays) {
  const cam = new Camera(engine, new Network(arrays, tables));
  if (cam.net.task in tables.tasks) { cam.close(); throw new Error("This is one of the networks of the page. Your own ones come from the lesson below or from train/mine.py."); }
  if (cameras.mine) cameras.mine.close();
  cameras.mine = cam;
  if (!$("networks").querySelector('[data-task="mine"]')) addNetwork("mine");
  await choose("mine");
}

$("learn").onclick = async () => {
  const used = things.filter((t) => t.seen.length), names = used.map((t, i) => t.input.value.trim() || `thing ${i + 1}`), y = used.flatMap((t, i) => t.seen.map(() => i));
  $("learn").disabled = true;
  try {
    const start = performance.now();
    taught = await learn(engine, eyes.base, used.flatMap((t) => t.seen), y, names, (p) => { $("report").textContent = `Learning, ${Math.round(100 * p)} %`; });
    const seconds = (performance.now() - start) / 1000, right = taught.exam.accurate;
    if (cameras.mine) cameras.mine.close();
    cameras.mine = new Camera(engine, new Network(taught.arrays, tables));
    if (!$("networks").querySelector('[data-task="mine"]')) addNetwork("mine");
    $("save").hidden = false;
    $("report").textContent = `Learned from ${y.length} pictures in ${seconds.toFixed(1)} seconds. In an exam with pictures that were not in the lesson, ${percent(right)} of the answers were right.` +
      (right < 0.8 ? " Some of the things look alike to it. More pictures from more sides help." : "") + " Hold something in front of the webcam, or look at all modes above under “Your own things”.";
  } catch (e) { $("report").textContent = e.message; }
  ready();
};
$("save").onclick = async () => {
  const a = make("a", { href: URL.createObjectURL(new Blob([await writeNpz(taught.arrays)], { type: "application/zip" })), download: "mine.npz" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
$("another").onclick = () => addThing("");
$("eye").onclick = () => webcam(!stream).catch((e) => { $("report").textContent = e.message; });

function drawDesk() {
  if (stream && video.readyState >= 2 && !things.some((t) => t.timer)) square(desk, video, video.videoWidth, video.videoHeight);
  if (cameras.mine && stream) { const a = adaptive({ fast: cameras.mine.ask("fast", desk.getImageData(0, 0, 480, 480)), accurate: cameras.mine.ask("accurate", desk.getImageData(0, 0, 480, 480)) }); $("said").textContent = `${a.name}, ${percent(a.confidence)} sure`; }
}

// ---------------------------------------------------------------------- start
function addNetwork(task) {
  const b = make("button", { type: "button", textContent: TITLE[task], onclick: () => choose(task) });
  b.dataset.task = task;
  press(b, false);
  $("networks").append(b);
}

const visible = (e) => { const r = e.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };
let last = 0;
function loop(now) {
  if (!document.hidden) {
    try {
      const top = visible(document.querySelector("main > section").parentElement.previousElementSibling) || visible($("modes")) || visible($("layers"));
      if (state.dirty || (state.source === "webcam" && top && now - last > 60)) { state.dirty = false; last = now; classify(); }
      if (visible($("chip"))) chip.tick(now);
      if (stream && visible($("teach"))) drawDesk();
    } catch (e) { complain(e); }
  }
  requestAnimationFrame(loop);
}

async function start() {
  for (const w of document.querySelectorAll(".wire")) w.innerHTML = Array.from({ length: 8 }, (_, i) => `<path d="M0 ${4 + 8 * i}H${12 + 2 * i}L${36 + 2 * i} ${18 + 4 * i}H60"/>`).join("");
  for (const [k, text] of [["write", "Write"], ["pictures", "Pictures"], ["webcam", "Webcam"]]) { const b = make("button", { type: "button", textContent: text, onclick: () => source(k) }); b.dataset.source = k; $("sources").append(b); }
  buildHarder();
  addThing("cup"); addThing("nothing");
  example();
  const [wasm, table, pictures, cells, cup] = await Promise.all([bytes("engine.wasm"), fetch("networks.json").then((r) => r.json()), bytes("smoke.npz").then(readNpz), bytes("chip.npz").then(readNpz), bytes("coffee.jpg")]);
  engine = await Engine.start(wasm); tables = table; smoke = pictures; coffee = await createImageBitmap(new Blob([cup]));
  for (const t of ["mnist", "fashion", "cifar10", "tinyimagenet"]) addNetwork(t);
  if (tables.own) { cameras.mine = new Camera(engine, new Network(await readNpz(await bytes("mine.npz")), tables)); addNetwork("mine"); }       // a fork with classes of its own
  chip.build(cells);
  $("chip").light = (busy) => { chip.run = null; chip.draw(busy); };                                   // for figures/scripts/page.mjs
  await choose("mnist");
  document.fonts?.ready.then(() => { state.dirty = true; });
  requestAnimationFrame(loop);
  document.documentElement.dataset.ready = wrong ? "wrong" : "yes";
}
addEventListener("resize", () => { const c = $("chip"), r = Math.min(2, devicePixelRatio || 1); c.width = Math.round(c.clientWidth * r); c.height = Math.round(c.clientHeight * r); chip.draw([0, 0, 0, 0, 0]); });
start().catch((e) => complain(new Error(`The page did not start: ${e.message} It needs a browser from 2023 or later, with WebAssembly SIMD.`)));
