// The JavaScript camera against the numbers of Python: called by sim/test_web.py.   node web/test.mjs web/engine.wasm build/web
import { readFileSync, writeFileSync } from "node:fs";
import { Camera, Engine, Eyes, Network, frameClocks, gainFor, learn, readNpz, writeNpz } from "./camera.js";

const [wasm, folder] = process.argv.slice(2), engine = await Engine.start(readFileSync(wasm));
const reference = await readNpz(readFileSync(`${folder}/reference.npz`)), about = JSON.parse(readFileSync(`${folder}/reference.json`));
let compared = 0, wrong = 0;
function same(what, got, right) {
  let bad = got.length !== right.length ? Math.max(got.length, right.length) : 0;
  if (!bad) for (let i = 0; i < got.length; i++) bad += got[i] !== right[i];
  compared += right.length;
  wrong += bad;
  if (bad) console.log(`WRONG  ${what}: ${bad} of ${right.length}`);
}

// every profile of every network: sums and maps
let pictures = 0, spent = 0;
for (const file of about.networks) {
  const net = new Network(await readNpz(readFileSync(`weights/${file}.npz`)), about.tables), names = Object.keys(net.profiles), classes = net.arrays.fc.shape[0];
  const handle = engine.open(net.model());
  names.forEach((name, index) => {
    const x = reference[`${file}.${name}.x`], sums = reference[`${file}.${name}.sums`], maps = reference[`${file}.${name}.maps`], n = x.length / x.shape[0];
    for (let i = 0; i < x.shape[0]; i++, pictures++) {
      const t = performance.now(), r = engine.run(handle, index, x.subarray(i * n, (i + 1) * n), classes, i === x.shape[0] - 1 ? maps.length : 0);
      spent += performance.now() - t;
      same(`${file} ${name}, picture ${i}`, r.sums, sums.subarray(i * classes, (i + 1) * classes));
      if (r.maps) same(`${file} ${name}, maps`, r.maps, maps);
    }
    const c = frameClocks(net.profiles[name], classes), right = about.clocks[file][name];
    same(`${file} ${name}, clocks`, [c.total, ...c.rows.map((r) => r.clocks)], [right.total, ...right.rows]);
  });
  engine.close(handle);
}

// from a frame to the picture of a network
for (const { name, gain } of about.frames) {
  const a = reference[name], frame = { data: a, width: a.shape[1], height: a.shape[0] };
  same(`${name}, gain`, [gainFor(frame)], [gain]);
  for (const key of Object.keys(reference).filter((k) => k.startsWith(`${name}.`))) {
    const [, what, colours, g] = key.split("."), right = reference[key];
    if (what === "digit" || what === "garment") {
      const cut = engine.cutOut(frame, what === "digit");
      same(key, cut.data.filter((_, i) => i % 4 === 0), right);
    } else same(key, engine.prepare(frame, Number(what), Number(colours), Number(g)), right);
  }
}

// a file goes out and comes in again
const stored = await readNpz(readFileSync("weights/mnist.npz")), again = await readNpz(await writeNpz(stored));
for (const [k, a] of Object.entries(stored)) same(`.npz, ${k}`, [...again[k], ...again[k].shape], [...a, ...a.shape]);

// a lesson: the same pictures as in Python, a network file for Python, and the sums that it has to give there
const base = new Network(await readNpz(readFileSync("weights/tinyimagenet.npz")), about.tables), eyes = new Eyes(engine, base), modes = Object.keys(base.modes);
const lesson = reference["lesson.frames"], [n, h, w] = lesson.shape, shot = (i) => ({ data: lesson.subarray(i * h * w * 4, (i + 1) * h * w * 4), width: w, height: h });
const seen = Array.from({ length: n }, (_, i) => eyes.look(shot(i)));
for (const m of modes) same(`lesson, ${m}: what the layers see`, seen.flatMap((s) => Array.from(s[m])), reference[`lesson.${m}`]);
const start = performance.now(), taught = await learn(engine, base, seen, Array.from(reference["lesson.y"]), about.lesson.names), seconds = (performance.now() - start) / 1000;
const file = await writeNpz(taught.arrays), mine = new Camera(engine, new Network(await readNpz(file), about.tables));
writeFileSync(`${folder}/mine.npz`, file);
const answers = Object.fromEntries(modes.map((m) => [m, Array.from({ length: n }, (_, i) => { const a = mine.ask(m, shot(i)); return { sums: Array.from(a.sums), confidence: a.confidence }; })]));
writeFileSync(`${folder}/mine.json`, JSON.stringify({ exam: taught.exam, answers, seconds }));

console.log(`a lesson of ${n} pictures: ${seconds.toFixed(1)} s, ${(100 * taught.exam.accurate).toFixed(0)} % right in the exam`);
console.log(`${pictures} pictures, ${(spent / pictures).toFixed(1)} ms each; ${compared.toLocaleString("en")} numbers compared, ${wrong} wrong`);
process.exit(wrong ? 1 : 0);
