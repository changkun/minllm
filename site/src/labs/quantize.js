// Round one real row of weights of the 0.5B model, with the rule of
// minllm/quantize.py, at any bit width and group size.

import { choice, html, json, slider, svg, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
// A function given b, c, the elements of numbers, returns the line around them.
export const WORDS = {
  en: {
    label: "A row of weights and the values it is rounded to",
    group: "Group shown",
    groupOf: (count) => `Group shown, of ${count}`,
    bits: "Bits per weight",
    scale: "One scale per",
    row: "row",
    weights: (n) => `${n} weights`,
    note: (n, matrix, row) => `The row is the one of the figure above: ${n} weights of ${matrix}, row ${row}, from runs/quant/row.json. The loss in the last line is read from the sweep in runs/quant/sweep-qwen.json.`,
    whole: "The row, and where its weights lie",
    groupValues: (k, size, levels) => `Group ${k}: ${size} weights and their ${levels} values`,
    rowValues: (levels) => `The row's ${levels} values`,
    key: "Blue: a weight. Orange: a value a code can name. Each weight moves to the nearest one, by at most half a step.",
    step: "Step in this group",
    error: "Error of the row, against the size of its weights",
    stored: "Stored per weight",
    storedBits: (n) => `${n} bits`,
    file: "The 0.5B model's file",
    loss: (b, c) => ["Its held-out loss, from ", b, " to ", c],
    unmeasured: "not measured",
  },
  zh: {
    label: "一行权重，以及它们被舍入到的值",
    group: "显示的分组",
    groupOf: (count) => `显示的分组（共 ${count} 组）`,
    bits: "每个权重的位数",
    scale: "缩放因子",
    row: "每行一个",
    weights: (n) => `每 ${n} 个权重一个`,
    note: (n, matrix, row) => `这一行就是上图中的那一行：${matrix} 的第 ${row} 行，共 ${n} 个权重，来自 runs/quant/row.json。最后一项读数中的损失，读自 runs/quant/sweep-qwen.json 中的扫描。`,
    whole: "这一行，以及它的权重落在哪里",
    groupValues: (k, size, levels) => `第 ${k} 组：${size} 个权重和它们的 ${levels} 个取值`,
    rowValues: (levels) => `这一行的 ${levels} 个取值`,
    key: "蓝色：一个权重。橙色：一个码值能表示的值。每个权重移到离它最近的那个值，移动不超过半步。",
    step: "这一组的步长",
    error: "这一行的误差（相对于权重本身的大小）",
    stored: "每个权重的存储",
    storedBits: (n) => `${n} 位`,
    file: "0.5B 模型的文件",
    loss: (b, c) => ["它的留出损失：从 ", b, " 到 ", c],
    unmeasured: "未测量",
  },
};

const W = 720;
const LEFT = 16;
const WIDTH = W - 2 * LEFT;

// codes = round((w - low) / scale): the same arithmetic as quantize.quantize
function round(weights, bits, size) {
  const levels = 2 ** bits - 1;
  const out = new Float64Array(weights.length);
  const groups = [];
  for (let start = 0; start < weights.length; start += size) {
    const group = weights.slice(start, start + size);
    const low = Math.min(...group);
    const scale = (Math.max(...group) - low) / levels || 1;
    group.forEach((w, i) => (out[start + i] = Math.round((w - low) / scale) * scale + low));
    groups.push({ start, low, scale });
  }
  return { out, groups };
}

export default async function mount(el) {
  const t = words(WORDS);
  const data = await json("/runs/quant/row.json");
  const sweep = await json("/runs/quant/sweep-qwen.json");
  const weights = data.weights;
  const lo = Math.min(...weights);
  const hi = Math.max(...weights);
  const x = (v) => LEFT + (WIDTH * (v - lo)) / (hi - lo);
  const state = { bits: 4, size: 64, group: 0 };

  const figure = svg("svg", { viewBox: `0 0 ${W} 250`, role: "img", "aria-label": t.label });
  const readout = html("ul", { class: "readout" });
  const groupSlider = slider(t.group, { min: 1, max: weights.length / 64, value: 1 }, (v) => ((state.group = v - 1), draw()));
  const controls = html(
    "div",
    { class: "controls" },
    slider(t.bits, { min: 2, max: 8, value: state.bits }, (v) => ((state.bits = v), draw())),
    choice(t.scale, [[t.row, weights.length], [t.weights(64), 64], [t.weights(16), 16]], state.size, (v) => ((state.size = v), draw())),
    groupSlider,
  );
  el.append(controls, figure, readout, html("p", { class: "lab-note", text: t.note(weights.length, data.matrix, data.row) }));

  function draw() {
    const { bits, size } = state;
    const count = weights.length / size;
    const index = Math.min(state.group, count - 1);
    groupSlider.style.display = count > 1 ? "" : "none";
    groupSlider.querySelector("input").max = count;
    groupSlider.firstChild.textContent = t.groupOf(count);
    const { out, groups } = round(weights, bits, size);
    const g = groups[index];
    figure.replaceChildren();

    // the whole row as a histogram, with the chosen group's part of it marked
    svg("text", { x: LEFT, y: 14, class: "f-ink", "font-weight": 600 }, figure).textContent = t.whole;
    const bins = 148;
    const counts = new Array(bins).fill(0);
    const mine = new Array(bins).fill(0);
    weights.forEach((w, i) => {
      const b = Math.min(bins - 1, Math.floor(((w - lo) / (hi - lo)) * bins));
      counts[b]++;
      if (i >= g.start && i < g.start + size) mine[b]++;
    });
    const peak = Math.max(...counts);
    counts.forEach((c, b) => {
      if (!c) return;
      svg("rect", { x: LEFT + (b * WIDTH) / bins, y: 84 - (56 * c) / peak, width: WIDTH / bins - 1, height: (56 * c) / peak, class: "f-s1", "fill-opacity": 0.3 }, figure);
      if (mine[b]) svg("rect", { x: LEFT + (b * WIDTH) / bins, y: 84 - (56 * mine[b]) / peak, width: WIDTH / bins - 1, height: (56 * mine[b]) / peak, class: "f-s1" }, figure);
    });
    svg("line", { x1: LEFT, y1: 84.5, x2: LEFT + WIDTH, y2: 84.5, class: "s-axis" }, figure);

    // the group: every weight as a tick, the values the codes can name as lines, and where each weight lands
    svg("text", { x: LEFT, y: 122, class: "f-ink", "font-weight": 600 }, figure).textContent = count > 1 ? t.groupValues(index + 1, size, 2 ** bits) : t.rowValues(2 ** bits);
    const top = 136;
    const shown = 2 ** bits <= 64;
    for (let k = 0; k < 2 ** bits && shown; k++) {
      const v = g.low + k * g.scale;
      svg("line", { x1: x(v), y1: top, x2: x(v), y2: top + 84, class: "s-s2", "stroke-width": 1.5 }, figure);
    }
    if (!shown) svg("rect", { x: x(g.low), y: top, width: x(g.low + (2 ** bits - 1) * g.scale) - x(g.low), height: 84, class: "f-s2", "fill-opacity": 0.25 }, figure);
    for (let i = g.start; i < g.start + size; i++) {
      // from the weight, above, to the value it is rounded to, below
      svg("line", { x1: x(weights[i]), y1: top + 6, x2: x(weights[i]), y2: top + 30, class: "s-s1", "stroke-width": 1.5 }, figure);
      svg("line", { x1: x(weights[i]), y1: top + 30, x2: x(out[i]), y2: top + 62, class: "s-muted", "stroke-width": 0.75 }, figure);
    }
    svg("line", { x1: LEFT, y1: top + 84.5, x2: LEFT + WIDTH, y2: top + 84.5, class: "s-axis" }, figure);
    svg("text", { x: LEFT, y: top + 102, class: "f-muted" }, figure).textContent = t.key;

    const rms = (values) => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / values.length);
    const error = rms(weights.map((w, i) => out[i] - w)) / rms(weights);
    const stored = bits + 32 / size;
    const measured = sweep.settings.find((r) => r.bits === bits && (r.group || weights.length) === size);
    readout.replaceChildren(
      html("li", {}, `${t.step} `, html("b", { text: g.scale.toFixed(4) })),
      html("li", {}, `${t.error} `, html("b", { text: `${(100 * error).toFixed(1)}%` })),
      html("li", {}, `${t.stored} `, html("b", { text: t.storedBits(stored.toFixed(2)) })),
      html("li", {}, `${t.file} `, html("b", { text: `${Math.round((sweep.parameters * stored) / 8e6)} MB` })),
      html("li", {}, ...t.loss(html("b", { text: sweep.loss.toFixed(3) }), html("b", { text: measured ? measured.loss.toFixed(3) : t.unmeasured }))),
    );
  }
  draw();
}
