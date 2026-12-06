// Pictures of pages of a built site, to look at them as a reader does: each
// page at the width of a phone (390 px) and of a laptop (1280 px), in the
// light and the dark theme, with what can be measured printed beside them:
// whether the header holds on one row and the pipeline in it fits, and which
// paragraphs end on a line of one or two characters. Needs Chrome, as
// tools/render.mjs does.
//
//     node build.mjs dist-look && node tools/shots.mjs dist-look ../.cache/shots zh/04-inference/ 04-inference/
//
// The pictures are named after the page, the width and the theme, as
// zh-04-inference-390-dark.png; a page is given by its address below the
// site's root.

import { once } from "node:events";
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, resolve } from "node:path";

import { browser } from "./browser.mjs";

const [dist, out, ...paths] = process.argv.slice(2);
if (!dist || !out || !paths.length) throw new Error("usage: node tools/shots.mjs <built site> <folder for the pictures> <page>...");
const root = resolve(dist);
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml" };
const server = createServer((request, response) => {
  let path = join(root, decodeURIComponent(new URL(request.url, "http://x").pathname));
  if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
  if (!existsSync(path)) return response.writeHead(404).end();
  response.writeHead(200, { "content-type": types[extname(path)] || "application/octet-stream" });
  createReadStream(path).pipe(response);
}).listen(0, "127.0.0.1");
await once(server, "listening");
const base = `http://127.0.0.1:${server.address().port}/`;

// Run in the page: the measurements.
function measure() {
  const top = document.querySelector(".top");
  const thread = document.querySelector(".thread");
  const short = [];
  for (const block of document.querySelectorAll(".prose p, .prose li, .hero p, .map-note, .lab-note, .sample, .foot p")) {
    const range = document.createRange();
    range.selectNodeContents(block);
    const lines = [...range.getClientRects()].filter((r) => r.width > 0);
    if (lines.length < 2) continue;
    // The last line is every box whose middle lies inside the lowest box: a code span is taller
    // than the text beside it, so its bottom alone does not mark a line of its own.
    const low = lines.reduce((a, r) => (r.bottom > a.bottom ? r : a));
    const middle = (r) => (r.top + r.bottom) / 2;
    if (!lines.some((r) => middle(r) < low.top)) continue;
    const last = lines.filter((r) => middle(r) > low.top && middle(r) < low.bottom);
    const width = Math.max(...last.map((r) => r.right)) - Math.min(...last.map((r) => r.left));
    if (width < 2.2 * parseFloat(getComputedStyle(block).fontSize)) short.push(block.textContent.trim().slice(-20));
  }
  return {
    header: top.scrollWidth > top.clientWidth ? "too wide" : "fits",
    pipeline: thread.scrollWidth > thread.clientWidth ? `scrolls (${thread.dataset.fit})` : `fits (${thread.dataset.fit})`,
    buttons: [...document.querySelectorAll(".tools > *")].filter((e) => e.getBoundingClientRect().width > 0).map((e) => e.textContent.trim() || e.getAttribute("aria-label")).join(", "),
    "short last lines": short,
  };
}

const chrome = await browser();
try {
  for (const width of [390, 1280]) {
    for (const theme of ["light", "dark"]) {
      const tab = await chrome.page({ width, height: 900, scale: 2 });
      for (const path of paths) {
        const url = base + path.replace(/^\//, "");
        await tab.open(url);
        await tab.run(`new Promise((done) => (document.readyState === "complete" ? done() : addEventListener("load", done)))`);
        await tab.run(`localStorage.setItem("theme", "${theme}")`);
        await tab.open(url);
        await tab.run(`new Promise((done) => (document.readyState === "complete" ? done() : addEventListener("load", done))).then(() => document.fonts.ready).then(() => new Promise((done) => setTimeout(done, 500)))`);
        const name = `${path.replace(/^\/|\/$/g, "").replace(/[/.]/g, "-") || "index"}-${width}-${theme}`;
        writeFileSync(join(out, `${name}.png`), await tab.picture());
        console.log(name, JSON.stringify(await tab.run(`(${measure})()`)), tab.errors().length ? `errors: ${tab.errors().join("; ")}` : "");
      }
    }
  }
} finally {
  chrome.close();
  server.close();
}
