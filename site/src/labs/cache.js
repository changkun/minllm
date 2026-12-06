// What generating a text costs in attention work, token by token, with and
// without the cache: one cell is one query reading one key.

import { html, svg, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
// A function given b, c, the elements of numbers, returns the line around them.
export const WORDS = {
  en: {
    label: "Attention work per generated token",
    next: "Next token",
    play: "Play",
    stop: "Stop",
    reset: "Reset",
    note: "One block and one head are drawn. The model has 8 blocks, and every one of them does this for every new token.",
    without: "Without a cache",
    with: "With a cache",
    cached: "Orange: computed for this token. Blue: kept from before.",
    again: "Orange: computed again for this token, every row.",
    sofar: (b) => ["Tokens so far ", b],
    now: (b, c) => ["Scores computed for this token: ", b, " without, ", c, " with"],
    all: (b, c) => ["In all: ", b, " without, ", c, " with"],
  },
  zh: {
    label: "每生成一个 token 的注意力计算量",
    next: "下一个 token",
    play: "播放",
    stop: "停止",
    reset: "重置",
    note: "图中只画了一个块的一个头。模型有 8 个块，每个块对每个新 token 都要做这些计算。",
    without: "不用缓存",
    with: "使用缓存",
    cached: "橙色：为这个 token 计算的。蓝色：之前留下来的。",
    again: "橙色：为这个 token 重新计算的，每一行都要算。",
    sofar: (b) => ["已有的 token ", b],
    now: (b, c) => ["为这个 token 计算的分数：不用缓存 ", b, "，使用缓存 ", c],
    all: (b, c) => ["累计：不用缓存 ", b, "，使用缓存 ", c],
  },
};

const T = 12;
const CELL = 18;

export default function mount(el) {
  const t = words(WORDS);
  let at = 5;
  let timer = null;
  const figure = svg("svg", { viewBox: "0 0 720 286", role: "img", "aria-label": t.label });
  const readout = html("ul", { class: "readout" });
  const step = html("button", { type: "button", text: t.next });
  const play = html("button", { type: "button", class: "primary", text: t.play });
  const reset = html("button", { type: "button", text: t.reset });
  el.append(html("div", { class: "controls" }, step, play, reset), figure, readout, html("p", { class: "lab-note", text: t.note }));

  function triangle(left, title, cached) {
    svg("text", { x: left, y: 16, class: "f-ink", "font-weight": 600 }, figure).textContent = title;
    for (let r = 0; r < T; r++) {
      for (let c = 0; c <= r; c++) {
        const done = r < at; // rows of tokens that exist
        const now = cached ? r === at - 1 : done; // computed for the newest token
        svg("rect", { x: left + c * CELL, y: 30 + r * CELL, width: CELL - 2, height: CELL - 2, rx: 3, class: now ? "f-s2" : done ? "f-s1" : "f-tint", "fill-opacity": now ? 1 : done ? 0.3 : 1 }, figure);
      }
    }
    svg("text", { x: left, y: 30 + T * CELL + 18, class: "f-muted" }, figure).textContent = cached ? t.cached : t.again;
  }

  function draw() {
    figure.replaceChildren();
    triangle(40, t.without, false);
    triangle(400, t.with, true);
    const sum = (f) => Array.from({ length: at }, (_, i) => f(i + 1)).reduce((s, v) => s + v, 0);
    readout.replaceChildren(
      html("li", {}, ...t.sofar(html("b", { text: String(at) }))),
      html("li", {}, ...t.now(html("b", { text: String((at * (at + 1)) / 2) }), html("b", { text: String(at) }))),
      html("li", {}, ...t.all(html("b", { text: String(sum((n) => (n * (n + 1)) / 2)) }), html("b", { text: String(sum((n) => n)) }))),
    );
    step.disabled = at >= T;
  }
  const stop = () => (clearInterval(timer), (timer = null), (play.textContent = t.play));
  step.addEventListener("click", () => (at < T && at++, draw()));
  reset.addEventListener("click", () => (stop(), (at = 1), draw()));
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (at >= T) at = 1;
    play.textContent = t.stop;
    draw();
    timer = setInterval(() => (at >= T ? stop() : (at++, draw())), 450);
  });
  draw();
}
