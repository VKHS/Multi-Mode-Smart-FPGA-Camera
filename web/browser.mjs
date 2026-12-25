// The page in a real browser: opens it, writes a digit, looks through all networks, makes it harder, gives a lesson with a film as webcam, and saves pictures.
//
//   python web/build.py && node web/browser.mjs                 # needs Node.js 22 and Google Chrome or Chromium (CHROME=/path/to/it)
//
// It talks to the browser through the protocol of its developer tools, so there is nothing to install.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

const site = resolve(process.argv[2] || "build/site"), out = resolve(process.argv[3] || "build/web"), film = process.env.FILM;
const KIND = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png" };
mkdirSync(out, { recursive: true });

export async function browse(work, { width = 1280, height = 900, scale = 1 } = {}) {
  const server = createServer((q, r) => {
    const name = new URL(q.url, "http://x").pathname.replace(/\/$/, "/index.html");
    try { const b = readFileSync(join(site, name)); r.writeHead(200, { "content-type": KIND[extname(name)] || "application/octet-stream" }); r.end(b); } catch { r.writeHead(404); r.end(); }
  }).listen(0, "127.0.0.1");
  await new Promise((r) => server.once("listening", r));
  const chrome = spawn(process.env.CHROME || "google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--remote-debugging-port=0", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
    ...(film ? [`--use-file-for-fake-video-capture=${film}`] : []), `--user-data-dir=${mkdtempSync(join(tmpdir(), "page-"))}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  try {
    const address = await new Promise((ok, no) => {
      let s = "";
      chrome.on("error", no);
      chrome.on("exit", () => no(new Error("the browser has ended: " + s.slice(-400))));
      chrome.stderr.on("data", (d) => { s += d; const m = /ws:\/\/([^/]+)/.exec(s); if (m) ok(m[1]); });
    });
    const tab = (await (await fetch(`http://${address}/json/list`)).json()).find((t) => t.type === "page"), socket = new WebSocket(tab.webSocketDebuggerUrl), waiting = {}, trouble = [];
    let reel = null;
    await new Promise((r) => { socket.onopen = r; });
    socket.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.id) waiting[d.id]?.(d);
      else if (d.method === "Page.screencastFrame") {
        socket.send(JSON.stringify({ id: 1e9, method: "Page.screencastFrameAck", params: { sessionId: d.params.sessionId } }));
        if (reel) { writeFileSync(join(reel.folder, `${reel.name}_${String(reel.times.length).padStart(4, "0")}.png`), Buffer.from(d.params.data, "base64")); reel.times.push(d.params.metadata.timestamp); }
      } else if (d.method === "Runtime.exceptionThrown") trouble.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
      else if (d.method === "Log.entryAdded" && d.params.entry.level === "error") trouble.push(`${d.params.entry.text} ${d.params.entry.url || ""}`);
    };
    let id = 0;
    const send = (method, params = {}) => new Promise((r) => { waiting[++id] = r; socket.send(JSON.stringify({ id, method, params })); });
    const page = {
      trouble, send,
      sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
      async run(code) {                                                          // in the page; the value has to be plain
        const r = (await send("Runtime.evaluate", { expression: `(async () => { ${code} })()`, awaitPromise: true, returnByValue: true })).result;
        if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
        return r.result.value;
      },
      async until(code, seconds = 30) {
        for (let i = 0; i < seconds * 10; i++) { if (await page.run(`return Boolean(${code})`)) return true; await page.sleep(100); }
        throw new Error(`waited ${seconds} s for: ${code}`);
      },
      text: (i) => page.run(`return document.getElementById(${JSON.stringify(i)}).textContent`),
      async mouse(type, x, y, buttons = 0) { await send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" ? "none" : "left", buttons, clickCount: 1 }); },
      async write(strokes) {                                                     // strokes in the units of the paper, 480 x 480
        const r = await page.run("const r = document.getElementById('frame').getBoundingClientRect(); return [r.left, r.top, r.width / 480]");
        for (const s of strokes) {
          const p = s.map(([x, y]) => [r[0] + x * r[2], r[1] + y * r[2]]);
          await page.mouse("mousePressed", ...p[0], 1);
          for (let i = 1; i < p.length; i++) await page.mouse("mouseMoved", ...p[i], 1);
          await page.mouse("mouseReleased", ...p.at(-1));
        }
      },
      // From now on every picture that the browser paints goes to folder/name_000.png ... with its time in name.json; null stops it
      async film(folder, name, clip) {
        if (folder) {
          reel = { folder, name, clip, times: [], start: null };
          await send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
        } else {
          await send("Page.stopScreencast");
          writeFileSync(join(reel.folder, `${reel.name}.json`), JSON.stringify({ clip: reel.clip, times: reel.times }));
          reel = null;
        }
      },
      async picture(name, clip) {
        const data = (await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: Boolean(clip), ...(clip ? { clip: { scale: 1, ...clip } } : {}) })).result.data;
        writeFileSync(join(out, name), Buffer.from(data, "base64"));
      },
    };
    await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: width < 600 });
    await send("Page.navigate", { url: `http://127.0.0.1:${server.address().port}/` });
    await page.until("document.documentElement?.dataset.ready || document.getElementById('trouble')?.hidden === false");
    return await work(page);
  } finally { chrome.kill(); server.close(); }
}

async function test(page) {
  const say = (ok, what) => { console.log(`${ok ? "ok    " : "WRONG "} ${what}`); if (!ok) process.exitCode = 1; };
  say(await page.run("return document.documentElement.dataset.ready") === "yes", await page.text("check") || await page.text("trouble"));
  say(await page.text("answer") === "4", `the digit that is there at the beginning: ${await page.text("answer")}, ${await page.text("sure")}`);
  await page.write([[[130, 90], [350, 90], [215, 400]]]);
  await page.sleep(300);
  say(await page.text("answer") === "7", `written with the mouse: ${await page.text("answer")}, ${await page.text("sure")}`);
  await page.picture("page.png");
  for (const [task, right] of [["fashion", null], ["cifar10", null], ["tinyimagenet", "espresso"]]) {
    await page.run(`document.querySelector('[data-task="${task}"]').click()`);
    await page.until(`document.querySelector('[data-task="${task}"]').getAttribute("aria-pressed") === "true"`);
    await page.sleep(300);
    const answer = await page.text("answer");
    say(answer && (!right || answer === right), `${task}: ${answer}, ${await page.text("sure")}`);
  }
  await page.run(`document.querySelector('[data-task="cifar10"]').click()`);
  await page.sleep(300);
  let why = "";                                                                 // the noise is drawn by lot: at this strength 60 of 60 draws made the fast network unsure
  for (let i = 0; i < 20 && !why.includes("accurate one had a look"); i++) {
    await page.run(`const s = document.getElementById("harder-noise"); s.value = 20; s.oninput()`);
    await page.sleep(300);
    why = await page.text("why");
  }
  say(why.includes("accurate one had a look"), `with noise: ${why}`);
  await page.picture("page_noise.png");
  // a lesson: two things, both from the webcam, so this is about the way through the page and not about the answers
  await page.run(`document.getElementById("teach").scrollIntoView(); document.getElementById("eye").click()`);
  for (let k = 0; k < 2; k++) {
    const [x, y] = await page.run(`const r = document.querySelectorAll(".hold")[${k}].getBoundingClientRect(); return [r.left + 20, r.top + 10]`);
    await page.mouse("mousePressed", x, y, 1);
    await page.until(`document.querySelectorAll(".thing .strip span")[${k}].textContent.match(/^(8|9|[1-9][0-9])/)`);
    await page.mouse("mouseReleased", x, y);
    await page.sleep(1200);
  }
  await page.run(`document.getElementById("learn").click()`);
  await page.until(`!document.getElementById("save").hidden`);
  await page.until(`document.getElementById("said").textContent.includes("sure")`);
  say(true, `a lesson: ${(await page.text("report")).split(". ")[0]}. The webcam shows ${await page.text("said")}`);
  await page.picture("page_lesson.png");
  say(await page.text("trouble") === "" && !page.trouble.length, `no errors in the page${page.trouble.length ? ": " + page.trouble.join("; ") : ""}`);
}

if (process.argv[1] === import.meta.filename) {
  await browse(test);
  await browse(async (page) => { await page.picture("page_telephone.png"); console.log(`ok     on a telephone, ${await page.run("return document.documentElement.scrollWidth <= innerWidth")  ? "nothing sticks out" : "SOMETHING STICKS OUT"}`); }, { width: 390, height: 844 });
}
