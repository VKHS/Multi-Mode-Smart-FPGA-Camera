// Films the page in a real browser, and takes the picture for links to it: called by figures/scripts/page.py.
import { browse } from "../../web/browser.mjs";

const out = process.argv[3], arc = (cx, cy, rx, ry, a, b, n = 22) => Array.from({ length: n + 1 }, (_, i) => { const t = ((a + ((b - a) * i) / n) * Math.PI) / 180; return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]; });
const THREE = [[...arc(230, 150, 85, 65, -150, 90), ...arc(225, 300, 105, 85, -90, 150)]];

const what = process.argv[4];

if (what === "film") await browse(async (page) => {
  const clip = await page.run(`document.getElementById("networks").scrollIntoView(); scrollBy(0, -22);
    const a = document.getElementById("networks").getBoundingClientRect(), b = document.getElementById("now").getBoundingClientRect(); return { top: a.top - 18, width: innerWidth, height: b.bottom - a.top + 26 }`);
  await page.film(out, "film", clip);
  const click = async (s) => { await page.until(`document.querySelector(${JSON.stringify(s)})`); await page.run(`document.querySelector(${JSON.stringify(s)}).click()`); };
  await click("#tools button"); await page.sleep(350);
  await page.write(THREE); await page.sleep(1300);
  await click('[data-source="pictures"]'); await click("#tools canvas:nth-of-type(9)"); await page.sleep(2900);                 // one that the small network doubts
  await click('[data-task="cifar10"]'); await page.until(`document.querySelector('[data-task="cifar10"]').getAttribute("aria-pressed") === "true"`); await click("#tools canvas:nth-of-type(7)"); await page.sleep(1400);
  await click("#tools canvas:nth-of-type(9)"); await page.sleep(2300);
  await click('[data-task="tinyimagenet"]'); await page.until(`document.getElementById("answer").textContent === "espresso"`); await page.sleep(2000);
  await page.film(null);
}, { width: 1080, height: 760 });

if (what === "preview") await browse(async (page) => {
  await page.run(`const c = document.getElementById("chip"), b = document.createElement("div");
    b.innerHTML = '<div style="position:fixed;inset:0;background:var(--board);color:#fff;z-index:9;padding:58px 0 0 64px"><div style="font:700 27px B612">Multi-Mode Smart FPGA Camera</div><div style="font:700 66px/1.08 B612;margin:58px 0 30px;width:740px;letter-spacing:-.01em">One circuit, many neural networks</div><div style="font:26px/1.5 B612;width:620px">Fast or accurate, decided anew for every picture. Teach it your own things in the browser.</div><div style="font:23px B612;position:absolute;left:64px;bottom:54px">PYNQ-Z2, Verilog, HLS and Python, built without Vivado</div><svg viewBox="0 0 60 64" preserveAspectRatio="none" class="wire" style="position:absolute;left:690px;top:300px;width:96px;height:150px;margin:0"></svg><div id="there" style="position:absolute;right:64px;top:58px;width:420px"></div></div>';
    document.body.append(b.firstChild); document.querySelectorAll(".wire")[2].innerHTML = document.querySelector(".wire").innerHTML; document.getElementById("there").append(c); c.style.cssText = "width:430px;height:524px;aspect-ratio:auto"; c.width = 860; c.height = 1048;`);
  await page.sleep(400);
  await page.run(`document.getElementById("chip").light([1.4, 1.2, 1.2, 1.4, 1.4])`);
  await page.picture("preview.png", { x: 0, y: 0, width: 1280, height: 640 });
}, { width: 1280, height: 640 });

// A lesson with a film as webcam (page.py makes it): a jar, a ball of foil, the empty table, each for some seconds. The scenes are told apart by their contrast.
if (what === "lesson") await browse(async (page) => {
  const scene = `(() => { const p = document.getElementById("desk").getContext("2d").getImageData(0, 0, 480, 480).data; let s = 0, q = 0, n = 0; for (let i = 0; i < p.length; i += 64, n++) { s += p[i + 1]; q += p[i + 1] ** 2; } const d = Math.sqrt(q / n - (s / n) ** 2); return d < 8 ? 2 : d > 53 ? 1 : 0; })()`;
  await page.run(`document.getElementById("teach").scrollIntoView(); scrollBy(0, -24); document.getElementById("another").click();
    document.querySelectorAll('.thing input[type="text"]').forEach((e, i) => { e.value = ["jar", "foil", "nothing"][i]; }); document.getElementById("eye").click()`);
  await page.sleep(1500);
  for (const k of [0, 1, 2]) {
    await page.until(`${scene} !== ${k}`, 60);
    await page.until(`${scene} === ${k}`, 60);
    await page.sleep(500);
    const [x, y] = await page.run(`const r = document.querySelectorAll(".hold")[${k}].getBoundingClientRect(); return [r.left + 20, r.top + 10]`);
    await page.mouse("mousePressed", x, y, 1);
    await page.sleep(3200);
    await page.mouse("mouseReleased", x, y);
  }
  await page.run(`document.getElementById("learn").click()`);
  await page.until(`!document.getElementById("save").hidden`);
  await page.until(`${scene} === 1`, 60);
  await page.sleep(900);
  await page.run("document.activeElement.blur()");
  await page.mouse("mouseMoved", 5, 5);
  const clip = await page.run(`const a = document.getElementById("teach").getBoundingClientRect(); return { x: 0, y: a.top + scrollY - 24, width: innerWidth, height: a.height + 34 }`);
  await page.picture("lesson.png", clip);
  console.log(await page.text("report"), "|", await page.text("said"));
}, { width: 1160, height: 760, scale: 1.5 });
