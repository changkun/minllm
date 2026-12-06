// What the interactive figures share: making elements, reading the logged
// runs, and a few formats. Colors come from the page's stylesheet by class,
// f-* to fill and s-* to stroke, so a figure follows the light or dark theme.

const SVG = "http://www.w3.org/2000/svg";
export const REPO = "https://github.com/changkun/minllm";

export function svg(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  parent?.append(node);
  return node;
}

export function html(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "text") node.textContent = value;
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

// The root of the site, wherever it is served: this file is at
// <root>/assets/<hash>/labs/kit.js (src/assets.mjs). tools/render.mjs serves
// it at /src/labs/kit.js, from where the same three steps stop at /.
const ROOT = new URL("../../../", import.meta.url);

// The site's address as a reader would type it, for the last card of a film:
// "changkun.de/minllm" or "minllm.latere.site", wherever the page is served.
// A film rendered to a video is drawn from a server on the rendering machine
// (tools/render.mjs), and names the site's own domain.
export const ADDRESS = /^(localhost|127\.0\.0\.1|\[::1\])?$/.test(ROOT.hostname) ? "minllm.latere.site" : (ROOT.host + ROOT.pathname).replace(/\/$/, "");

// A file of the site by its path from that root: /runs/…, /models/…,
// /tokenizer.json. The figures and the films name what they read this way.
export async function get(path) {
  const response = await fetch(new URL(path.replace(/^\//, ""), ROOT));
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return response;
}

export const json = async (path) => (await get(path)).json();
export const jsonl = async (path) => (await (await get(path)).text()).trim().split("\n").map((line) => JSON.parse(line));

// A slider with its label and its current value shown.
export function slider(label, { min, max, step = 1, value, format = String }, onchange) {
  const output = html("output", { text: format(value) });
  const input = html("input", { type: "range", min, max, step, value });
  input.addEventListener("input", () => {
    output.textContent = format(Number(input.value));
    onchange(Number(input.value));
  });
  return html("label", {}, label, input, output);
}

// A row of buttons of which one is pressed.
export function choice(label, options, value, onchange) {
  const buttons = options.map(([name, v]) => {
    const button = html("button", { type: "button", text: name, "aria-pressed": String(v === value) });
    button.addEventListener("click", () => {
      for (const b of buttons) b.setAttribute("aria-pressed", String(b === button));
      onchange(v);
    });
    return button;
  });
  return html("label", {}, label, ...buttons);
}

export const percent = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;

// The words of a figure in the language of its page. A figure keeps its
// words in a table at the top of its module, { en: {...}, zh: {...} } with
// the same keys (as src/words.js does for the site), and asks for its table
// when it is mounted: a Chinese page says lang="zh-CN", and anything else,
// a worker or a film among them, gets English. Text that the figure shows as
// data (a prompt, a token, what the model wrote) is not in the table and
// stays as it is.
export const lang = () => (String(globalThis.document?.documentElement?.lang || "").startsWith("zh") ? "zh" : "en");
export const words = (table) => table[lang()];
