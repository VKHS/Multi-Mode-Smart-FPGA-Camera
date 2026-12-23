// The smart camera in JavaScript: the same network files, the same integers and the same clocks as in the chip. The page (page.js) and the tests (test.mjs) use it.
//
//   const engine = await Engine.start(bytes of engine.wasm)
//   const net = new Network(await readNpz(bytes of weights/cifar10.npz), tables)
//   const camera = new Camera(engine, net)
//   const answer = camera.ask("fast", frame)              // frame: {data, width, height}, four bytes per pixel, as ImageData has it
//
// engine.wasm is the C++ of ps/, compiled for browsers. What stands here is what Python does on the board: network files, modes, frames, answers.

// ---------------------------------------------------------------------- .npz files: a zip archive of .npy files
const KINDS = { "|i1": Int8Array, "|u1": Uint8Array, "<i4": Int32Array, "<i2": Int16Array, "<u2": Uint16Array };

async function through(bytes, stream) {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}

export async function readNpz(bytes) {
  bytes = new Uint8Array(bytes);
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.length), text = new TextDecoder("latin1"), out = {};
  let end = bytes.length - 22;
  while (end >= 0 && v.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error("This is no .npz file.");
  for (let i = 0, at = v.getUint32(end + 16, true); i < v.getUint16(end + 10, true); i++) {
    const method = v.getUint16(at + 10, true), size = v.getUint32(at + 20, true), n = v.getUint16(at + 28, true), local = v.getUint32(at + 42, true);
    const name = text.decode(bytes.subarray(at + 46, at + 46 + n));
    const start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
    let file = bytes.slice(start, start + size);
    if (method === 8) file = await through(file, new DecompressionStream("deflate-raw"));
    const long = file[6] === 1 ? 2 : 4, f = new DataView(file.buffer), h = 8 + long + (long === 2 ? f.getUint16(8, true) : f.getUint32(8, true));
    const head = text.decode(file.subarray(8 + long, h)), kind = /'descr': '([^']+)'/.exec(head), shape = /'shape': \(([^)]*)\)/.exec(head);
    if (!kind || !KINDS[kind[1]] || /'fortran_order': True/.test(head)) throw new Error(`${name} has a format that this page does not read.`);
    const a = new KINDS[kind[1]](file.slice(h).buffer);
    a.shape = shape[1].split(",").filter((s) => s.trim()).map(Number);
    out[name.replace(/\.npy$/, "")] = a;
    at += 46 + n + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  return out;
}

const CRC = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
const crc32 = (b) => { let c = -1; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return ~c >>> 0; };

export async function writeNpz(arrays) {
  const text = new TextEncoder(), parts = [], list = [];
  let at = 0;
  const put = (b) => { parts.push(b); at += b.length; };
  for (const [name, a] of Object.entries(arrays)) {
    const kind = Object.keys(KINDS).find((k) => a instanceof KINDS[k]), shape = a.shape || [a.length];
    let head = `{'descr': '${kind}', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
    head += " ".repeat((64 - ((10 + head.length + 1) % 64)) % 64) + "\n";
    const file = new Uint8Array(10 + head.length + a.byteLength);
    file.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, head.length & 255, head.length >> 8]);
    file.set(text.encode(head), 10);
    file.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), 10 + head.length);
    const small = await through(file, new CompressionStream("deflate-raw")), label = text.encode(name + ".npy");
    const about = new DataView(new ArrayBuffer(26));                            // the same 26 bytes stand in front of the file and in the list at the end
    [[0, 20], [4, 8], [8, 0x21]].forEach(([o, x]) => about.setUint16(o, x, true));  // version 2.0, deflate, 1 January 1980
    [[10, crc32(file)], [14, small.length], [18, file.length]].forEach(([o, x]) => about.setUint32(o, x, true));
    about.setUint16(22, label.length, true);
    const entry = new DataView(new ArrayBuffer(46));
    entry.setUint32(0, 0x02014b50, true);
    entry.setUint16(4, 20, true);
    new Uint8Array(entry.buffer).set(new Uint8Array(about.buffer), 6);
    entry.setUint32(42, at, true);
    list.push(new Uint8Array(entry.buffer), label);
    put(Uint8Array.of(0x50, 0x4b, 3, 4)); put(new Uint8Array(about.buffer)); put(label); put(small);
  }
  const start = at, n = list.length / 2;
  list.forEach(put);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, n, true); end.setUint16(10, n, true);
  end.setUint32(12, at - start, true); end.setUint32(16, start, true);
  put(new Uint8Array(end.buffer));
  const out = new Uint8Array(at);
  parts.reduce((o, p) => (out.set(p, o), o + p.length), 0);
  return out;
}

// ---------------------------------------------------------------------- the network: camnet/nets.py and camnet/integers.py
export const LIMIT = 0.8;                                                        // confidence below which the camera asks the accurate network
const narrow = (c, width) => Math.max(8, Math.floor(Math.floor(c * width + 4) / 8) * 8);

// tables: networks.json, written by web/build.py from camnet/nets.py. A network with classes of its own brings its row of the table along, in `about`.
export class Network {
  constructor(arrays, tables) {
    const meta = JSON.parse(new TextDecoder().decode(arrays.meta)), about = meta.about || tables.tasks[meta.task];
    if (!about || !tables.nets[about.net]) throw new Error(`This page does not know the network "${meta.task}".`);
    Object.assign(this, { arrays, meta, task: meta.task, net: tables.nets[about.net], colours: about.colours, sizes: about.sizes, names: about.names, modes: about.modes || { only: meta.profiles[0] } });
    this.about = { net: about.net, colours: about.colours, sizes: about.sizes, modes: this.modes, names: about.names };
    this.profiles = Object.fromEntries(meta.profiles.map((n) => [n, this.profile(n)]));
  }

  profile(name) {
    const [, w, r] = /^w(\d+)_r(\d+)$/.exec(name), out = [];
    let n = Number(r), c = this.colours === 3 ? 24 : 8;
    for (const [channels, stride] of this.net) {
      const l = { inputs: c, outputs: narrow(channels, w / 100), stride, size: n, out: Math.ceil(n / stride) };
      out.push(l);
      n = l.out; c = l.outputs;
    }
    return { name, size: Number(r), layers: out, channels: c };
  }

  // The bytes that ps/engine.cpp reads, as camnet/export_ps.py writes them. fc, bias: another classifier in the place of the stored one.
  model(fc = this.arrays.fc, bias = null) {
    const parts = [], full = this.meta.bits.map((_, i) => [this.arrays[`dw${i}`], this.arrays[`pw${i}`]]), classes = fc.shape[0];
    const u = (...v) => parts.push(new Uint8Array(Uint32Array.from(v).buffer)), raw = (a) => parts.push(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    const long = (a) => raw(Int32Array.from(a)), names = Object.keys(this.profiles);
    parts.push(new TextEncoder().encode("CAMN"));
    u(1, full.length, names.length, this.colours, classes);
    full.forEach(([d, p], i) => u(d.shape[0], p.shape[0], this.net[i][1]));
    full.forEach(([d, p]) => { raw(d); raw(p); });
    raw(fc);
    parts.push(new Uint8Array(-parts.reduce((n, p) => n + p.length, 0) & 3));
    for (const name of names) {
      const own = (k) => this.arrays[`${name}.${k}`], p = this.profiles[name], label = new Uint8Array(16);
      label.set(new TextEncoder().encode(name));
      parts.push(label);
      u(p.size);
      let i = 0, o = 0;
      for (const l of p.layers) {
        u(l.inputs, l.outputs);
        for (const k of ["dwb", "dwm", "dws"]) long(own(k).subarray(i, i + l.inputs));
        for (const k of ["pwb", "pwm", "pws"]) long(own(k).subarray(o, o + l.outputs));
        i += l.inputs; o += l.outputs;
      }
      long(bias ? bias[name] : own("fcb"));
    }
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    parts.reduce((at, p) => (out.set(p, at), at + p.length), 0);
    return out;
  }
}

// ---------------------------------------------------------------------- clocks: camnet/clocks.py for the design in rtl/
const DC = 8, PI = 8, PO = 16, RING = 64, FRONT = 22, BACK = 24, COMMAND = 8, CLASSES = 97;

function layerClocks({ inputs, outputs, stride, size, out }, pool = false) {
  const gi = Math.ceil(inputs / PI), go = pool ? 1 : Math.ceil(outputs / PO), wo = Math.ceil(out / 2), wi = Math.ceil(size / 2);
  const steps = pool ? wo : stride === 1 ? wi + 1 : stride * wo, front = pool ? gi : Math.ceil(inputs / DC) * 3, back = go * Math.max(gi, 2), room = Math.max(1, Math.floor(RING / gi));
  const ends = [];
  let now = 0, at = -1;
  for (let y = 0; y < out; y++)
    for (let s = 0; s < steps; s++) {
      const make = pool || (stride === 1 ? s !== 0 : s % stride === stride - 1);
      if (make && ends.length >= room) now = Math.max(now, ends[ends.length - room] + 1);
      now += front;
      if (make) {
        const ready = now - 1 + (pool ? 5 : FRONT) + 2;
        at = (ready <= at ? at : Math.max(at + 1, ready)) + back;
        ends.push(at);
      }
    }
  return COMMAND + at + (pool ? CLASSES - (gi === 1) : BACK - (outputs % PO !== 0) - (gi === 1));
}

// {total, rows: [{name, clocks, macs}]} of one picture, at 100 million clocks per second
export function frameClocks(profile, classes) {
  const rows = [{ name: "picture", clocks: profile.size ** 2 / 2 + 1, macs: 0 }], last = profile.layers.at(-1);
  profile.layers.forEach((l, i) => rows.push({ name: `layer ${i + 1}`, clocks: layerClocks(l), macs: l.out ** 2 * l.inputs * (9 + l.outputs) }));
  for (let k = 0; k < Math.ceil(classes / PO); k++)
    rows.push({ name: "classes", clocks: layerClocks({ inputs: last.outputs, outputs: 16, stride: 1, size: last.out, out: last.out }, true), macs: last.out ** 2 * last.outputs * 16 });
  return { total: rows.reduce((n, r) => n + r.clocks, 1), rows };
}

// ---------------------------------------------------------------------- engine.wasm
export class Engine {
  static async start(bytes) {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    instance.exports._initialize();
    return new Engine(instance.exports);
  }

  constructor(e) {
    this.e = e;
    this.rooms = {};
  }

  // A piece of the engine's memory that is kept under a name, as an address
  room(name, bytes) {
    const r = this.rooms[name];
    if (r && r.bytes >= bytes) return r.at;
    if (r) this.e.leave(r.at);
    this.rooms[name] = { at: this.e.room(bytes), bytes };
    return this.rooms[name].at;
  }

  bytes(at, n) { return new Uint8Array(this.e.memory.buffer, at, n); }

  put(name, data) {
    const at = this.room(name, data.length);
    this.bytes(at, data.length).set(data);
    return at;
  }

  open(model) { return this.e.open(this.put("model", model), model.length); }

  close(handle) { this.e.close(handle); }

  // The middle square of a frame as an area average [size, size, colours]. gain: brightness in 1/256
  prepare(frame, size, colours, gain = 256) {
    const at = this.put("frame", frame.data), to = this.room("small", size * size * 3);
    this.e.prepare(at, frame.height, frame.width, 3, size, colours, to, gain);
    return this.bytes(to, size * size * colours).slice();
  }

  // A digit on paper or a garment on a plain ground, cut out and turned to bright on black, as the datasets have it
  cutOut(frame, digit) {
    const at = this.put("frame", frame.data), to = this.room("cut", 510 * 510);
    const side = this.e.cut_out(at, frame.height, frame.width, digit ? 1 : 0, to);
    return asFrame(this.bytes(to, side * side), side, 1);
  }

  run(handle, index, picture, classes, bytesOfMaps = 0) {
    const at = this.put("picture", picture), to = this.room("sums", 4 * classes), maps = bytesOfMaps ? this.room("maps", bytesOfMaps) : 0;
    const best = this.e.run(handle, index, at, to, maps);
    return { best, sums: new Int32Array(this.e.memory.buffer, to, classes).slice(), maps: maps ? this.bytes(maps, bytesOfMaps).slice() : null };
  }
}

// Bytes [side, side, 1 or 3] -> a frame with four bytes per pixel
export function asFrame(bytes, side, colours) {
  const data = new Uint8ClampedArray(4 * side * side);
  for (let i = 0; i < side * side; i++) {
    for (let c = 0; c < 3; c++) data[4 * i + c] = bytes[i * colours + (colours === 3 ? c : 0)];
    data[4 * i + 3] = 255;
  }
  return { data, width: side, height: side };
}

// A dark frame becomes a bright one: its lightest parts rise to 220 (pynq/camera.py: brighten). Returns the gain in 1/256.
export function gainFor(frame) {
  const { data, width: w, height: h } = frame, step = Math.max(1, Math.floor(Math.min(h, w) / 48)), count = new Uint32Array(256);
  let n = 0;
  for (let y = 0; y < h; y += step)
    for (let x = 0; x < w; x += step, n++) { const i = 4 * (y * w + x); count[Math.max(data[i], data[i + 1], data[i + 2])]++; }
  const nth = (k) => { let v = 0; for (let c = count[0]; c <= k; c += count[++v]); return v; }, place = 0.98 * (n - 1), low = Math.floor(place);
  const top = nth(low) + (place - low) * (nth(Math.min(n - 1, low + 1)) - nth(low));
  return top >= 160 ? 256 : Math.floor(256 * Math.min(20, 220 / Math.max(1, top)));
}

// ---------------------------------------------------------------------- the camera
const softmax = (z) => { const top = Math.max(...z), e = z.map((v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b); return e.map((v) => v / sum); };

export class Camera {
  constructor(engine, net) {
    Object.assign(this, { engine, net, names: Object.keys(net.profiles), classes: net.arrays.fc.shape[0] });
    this.handle = engine.open(net.model());
    this.clocks = Object.fromEntries(this.names.map((n) => [n, frameClocks(net.profiles[n], this.classes)]));
  }

  close() { this.engine.close(this.handle); }

  // What the networks know from their datasets: digits and clothes cut out, photos in daylight (pynq/camera.py: like_the_dataset). Small pictures come from
  // a dataset and stay as they are.
  ready(frame) {
    if (Math.min(frame.width, frame.height) <= 64) return { frame, gain: 256 };
    if (this.net.task === "mnist" || this.net.task === "fashion") return { frame: this.engine.cutOut(frame, this.net.task === "mnist"), gain: 256 };
    return { frame, gain: gainFor(frame) };
  }

  picture(name, { frame, gain }) { return this.engine.prepare(frame, this.net.profiles[name].size, this.net.colours, gain); }

  // One picture of the right size -> the sums of the classes, exactly those of the chip. maps: the maps of all layers as well
  sums(name, picture, maps = false) {
    const p = this.net.profiles[name], n = maps ? p.layers.reduce((s, l) => s + l.out ** 2 * l.outputs, 0) : 0;
    return this.engine.run(this.handle, this.names.indexOf(name), picture, this.classes, n);
  }

  // mode -> {name, confidence, probabilities, ms on the chip, ...}
  answer(mode, picture, maps = false) {
    const name = this.net.modes[mode], r = this.sums(name, picture, maps), logit = this.net.meta.logit[name], p = softmax(Array.from(r.sums, (s) => s * logit));
    return { mode, profile: name, picture, index: r.best, name: this.net.names[r.best], confidence: p[r.best], probabilities: p, sums: r.sums, maps: r.maps, clocks: this.clocks[name].total, ms: this.clocks[name].total / 1e5 };
  }

  ask(mode, frame, maps = false) { return this.answer(mode, this.picture(this.net.modes[mode], this.ready(frame)), maps); }
}

// The adaptive mode: the fast answer counts if it is sure, otherwise the accurate one. answers: {fast, accurate}
export function adaptive(answers, limit = LIMIT) {
  const { fast, accurate } = answers;
  if (fast.confidence >= limit) return { ...fast, asked: false };
  return { ...accurate, asked: true, clocks: fast.clocks + accurate.clocks, ms: fast.ms + accurate.ms };
}

// ---------------------------------------------------------------------- your own classes: camnet/teach.py
const DECAY = 0.01, PARTS = 5;

// The layers of a network with a classifier that hands the sums of all channels on, one per "class"
export class Eyes {
  constructor(engine, base) {
    const n = base.arrays.fc.shape[1], one = Object.assign(new Int8Array(n * n), { shape: [n, n] });
    for (let i = 0; i < n; i++) one[i * n + i] = 1;
    Object.assign(this, { engine, base, n, names: Object.keys(base.profiles) });
    this.handle = engine.open(base.model(one, Object.fromEntries(this.names.map((p) => [p, new Int32Array(n)]))));
  }

  close() { this.engine.close(this.handle); }

  // What the last layer sees in a frame, in every mode: {mode: sums}
  look(frame) {
    const gain = gainFor(frame), out = {};
    for (const [mode, name] of Object.entries(this.base.modes)) {
      const p = this.base.profiles[name];
      out[mode] = this.engine.run(this.handle, this.names.indexOf(name), this.engine.prepare(frame, p.size, this.base.colours, gain), this.n).sums.subarray(0, p.channels);
    }
    return out;
  }
}

// Which fifth of the exam does a picture belong to? Neighbours stay together: pictures taken one right after the other are nearly the same.
function parts(y, classes) {
  const count = new Array(classes).fill(0), at = new Array(classes).fill(0);
  for (const c of y) count[c]++;
  return y.map((c) => Math.floor((at[c]++ * PARTS) / count[c]));
}

// The layers of `base` with a classifier for `names`. seen: what Eyes.look has said about every picture; y: the class of every picture. An exam comes first:
// five times a classifier learns from four fifths of the pictures and says what it takes the last fifth for. It tells how many answers to expect to be right
// and how sure the network may be of them. Returns {arrays for writeNpz, exam: {mode: share}, wrong: indices of the pictures that the accurate mode got wrong}
export async function learn(engine, base, seen, y, names, progress = () => {}) {
  const modes = Object.keys(base.modes), profiles = Object.values(base.modes), channels = profiles.map((p) => base.profiles[p].channels);
  const classes = names.length, n = y.length, most = base.arrays.fc.shape[1], value = profiles.map((p) => base.meta.logit[p]);
  const real = modes.map((m, k) => { const a = new Float32Array(n * channels[k]); seen.forEach((s, i) => a.set(Float32Array.from(s[m], (v) => v * value[k]), i * channels[k])); return a; });
  const last = real[real.length - 1], unit = Math.sqrt(last.reduce((s, v) => s + v * v, 0) / last.length), all = new Float32Array(real.reduce((s, a) => s + a.length, 0));
  real.reduce((at, a) => { for (let i = 0; i < a.length; i++) all[at + i] = a[i] /= unit; return at + a.length; }, 0);

  const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength), e = engine.e;
  function fit(use) {                                                             // use(picture): does it belong to the lesson?
    const count = new Array(classes).fill(0);
    y.forEach((c, i) => use(i) && count[c]++);
    const args = [["seen", all], ["channels", Int32Array.from(channels)], ["y", Int32Array.from(y, (c, i) => (use(i) ? c : -1))], ["weight", Float32Array.from(y, (c) => 1 / classes / Math.max(1, count[c]) / modes.length)]];
    args.forEach(([name, a]) => engine.room(name, a.byteLength));                 // rooms first: growing memory moves nothing, but views of it die
    const w = engine.room("w", 4 * classes * most), b = engine.room("b", 4 * classes * modes.length), [s, c, l, g] = args.map(([name, a]) => engine.put(name, bytes(a)));
    e.fit(s, c, modes.length, l, g, n, classes, most, DECAY, 300, 0.05, w, b);
    return { w: new Float32Array(e.memory.buffer, w, classes * most).slice(), b: new Float32Array(e.memory.buffer, b, classes * modes.length).slice() };
  }
  const score = ({ w, b }, k, i) => Array.from({ length: classes }, (_, c) => {
    let s = b[k * classes + c];
    for (let j = 0, a = i * channels[k], v = c * most; j < channels[k]; j++) s += real[k][a + j] * w[v + j];
    return s;
  });

  const part = parts(Array.from(y), classes), z = modes.map(() => new Array(n));
  for (let f = 0; f < PARTS; f++) {
    progress(f / (PARTS + 1));
    await new Promise((r) => setTimeout(r));                                      // the page may draw
    const c = fit((i) => part[i] !== f);
    for (let i = 0; i < n; i++) if (part[i] === f) modes.forEach((_, k) => { z[k][i] = score(c, k, i); });
  }
  progress(PARTS / (PARTS + 1));
  await new Promise((r) => setTimeout(r));
  const best = (v) => v.indexOf(Math.max(...v)), exam = Object.fromEntries(modes.map((m, k) => [m, z[k].filter((v, i) => best(v) === y[i]).length / n]));
  const wrong = Array.from(y, (_, i) => i).filter((i) => best(z[modes.length - 1][i]) !== y[i]);
  let surer = 1, least = Infinity;
  for (let j = 0; j <= 80; j++) {
    const f = Math.exp(-1 + j / 20), loss = z.reduce((s, q) => s - q.reduce((t, v, i) => t + Math.log(softmax(v.map((x) => x * f))[y[i]] + 1e-12), 0), 0);
    if (loss < least) [least, surer] = [loss, f];
  }

  const { w, b } = fit(() => true), one = w.reduce((t, v) => Math.max(t, Math.abs(v)), 0) / 127, logit = {}, task = "mine";
  const rint = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; }, arrays = {};
  profiles.forEach((p, k) => { logit[p] = (surer * one * value[k]) / unit; });
  const about = { net: base.about.net, colours: base.colours, sizes: base.sizes, modes: base.modes, names, base: base.task };
  arrays.meta = new TextEncoder().encode(JSON.stringify({ task, bits: base.meta.bits, profiles, logit, accuracy: { exam }, top: 255, about }));
  for (const [key, a] of Object.entries(base.arrays)) if (/^(dw|pw)\d/.test(key) || profiles.some((p) => key.startsWith(`${p}.`))) arrays[key] = a;
  arrays.fc = Object.assign(Int8Array.from(w, (v) => rint(v / one)), { shape: [classes, most] });
  profiles.forEach((p, k) => { arrays[`${p}.fcb`] = Int32Array.from({ length: classes }, (_, c) => rint((surer * b[k * classes + c]) / logit[p])); });
  progress(1);
  return { arrays, exam, wrong };
}
