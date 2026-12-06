// How sure is a score, and is one model better than another? Resample the
// real per-problem scores of the GSM8K evaluations and watch the answer form.

import { choice, html, json, slider, svg, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words),
// with the name of each model by the file of its scores. A function given b,
// the element of a number, returns the line around it.
export const WORDS = {
  en: {
    models: {
      "gsm8k-qwen": "0.5B as published",
      "gsm8k-sft-gsm8k-lora": "fine-tuned, LoRA",
      "gsm8k-sft-gsm8k": "fine-tuned, every weight",
      "gsm8k-grpo-gsm8k": "after GRPO",
      "gsm8k-self-gsm8k": "after self-training",
      "gsm8k-qwen-q8": "published, at 8 bits",
      "gsm8k-qwen-q4": "published, at 4 bits",
    },
    label: "Resampled differences between two models",
    model: "Model",
    against: "compared with",
    problems: "Problems used",
    none: "no difference",
    points: (sign, n) => `${sign}${n} points`,
    difference: "Difference",
    between: (b) => ["95% of the resamples lie between ", b],
    range: (low, high) => `${low} and ${high}`,
    real: "A real difference. ",
    noise: "Within noise. ",
    realWhy: (n, better) => `The interval does not reach zero: on ${n} problems the second model is ${better ? "better" : "worse"}.`,
    noiseWhy: (n) => `The interval includes zero: ${n} problems cannot tell these two apart.`,
    note: "Every bar is a count of resamples: the same problems drawn again with replacement, 2,000 times, and the difference between the two models on each draw. The scores are the per-problem results in runs/eval/.",
  },
  zh: {
    models: {
      "gsm8k-qwen": "公开的 0.5B 模型",
      "gsm8k-sft-gsm8k-lora": "LoRA 微调",
      "gsm8k-sft-gsm8k": "全量微调",
      "gsm8k-grpo-gsm8k": "GRPO 之后",
      "gsm8k-self-gsm8k": "自训练之后",
      "gsm8k-qwen-q8": "8 位的公开模型",
      "gsm8k-qwen-q4": "4 位的公开模型",
    },
    label: "两个模型之差的重抽样分布",
    model: "模型",
    against: "对比",
    problems: "所用题数",
    none: "没有差异",
    points: (sign, n) => `${sign}${n} 个百分点`,
    difference: "差异",
    between: (b) => ["95% 的重抽样落在 ", b, " 之间"],
    range: (low, high) => `${low} 到 ${high}`,
    real: "真实差异。",
    noise: "在噪声之内。",
    realWhy: (n, better) => `区间不包含零：在 ${n} 道题上，第二个模型${better ? "更好" : "更差"}。`,
    noiseWhy: (n) => `区间包含零：${n} 道题分不出这两个模型的高下。`,
    note: "每根柱子是重抽样的次数：把同一批题有放回地重新抽取 2,000 次，每次算出两个模型之差。得分是 runs/eval/ 中逐题的结果。",
  },
};

// The files of the scores, in the order of the menus.
const MODELS = ["gsm8k-qwen", "gsm8k-sft-gsm8k-lora", "gsm8k-sft-gsm8k", "gsm8k-grpo-gsm8k", "gsm8k-self-gsm8k", "gsm8k-qwen-q8", "gsm8k-qwen-q4"];

// a small random number generator with a seed, so that a page shows the same thing twice
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export default async function mount(el) {
  const t = words(WORDS);
  const scores = Object.fromEntries(await Promise.all(MODELS.map(async (file) => [file, (await json(`/runs/eval/${file}.json`)).scores])));
  const total = scores[MODELS[0]].length;
  const state = { a: MODELS[0], b: MODELS[1], n: total, timer: null };
  const figure = svg("svg", { viewBox: "0 0 720 190", role: "img", "aria-label": t.label });
  const readout = html("ul", { class: "readout" });
  const verdict = html("p", { class: "sample" });
  const select = (label, value, set) => {
    const node = html("select", {}, ...MODELS.map((file) => html("option", { value: file, text: t.models[file] })));
    node.value = value;
    node.addEventListener("change", () => (set(node.value), run()));
    return html("label", {}, label, node);
  };
  el.append(
    html("div", { class: "controls" }, select(t.model, state.a, (v) => (state.a = v)), select(t.against, state.b, (v) => (state.b = v)), slider(t.problems, { min: 50, max: total, step: 1, value: total, format: (v) => v.toLocaleString("en") }, (v) => ((state.n = v), run()))),
    figure,
    readout,
    verdict,
    html("p", { class: "lab-note", text: t.note }),
  );

  function run() {
    clearInterval(state.timer);
    const a = scores[state.a].slice(0, state.n);
    const b = scores[state.b].slice(0, state.n);
    const n = state.n;
    const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
    const [ma, mb] = [mean(a), mean(b)];
    const rng = random(1);
    const diffs = [];
    const limit = Math.max(0.12, Math.abs(mb - ma) * 1.8);
    const bins = 60;
    const draw = () => {
      figure.replaceChildren();
      const counts = new Array(bins).fill(0);
      for (const d of diffs) counts[Math.min(bins - 1, Math.max(0, Math.floor(((d + limit) / (2 * limit)) * bins)))]++;
      const peak = Math.max(1, ...counts);
      const x = (v) => 20 + (680 * (v + limit)) / (2 * limit);
      counts.forEach((c, i) => c && svg("rect", { x: 20 + (i * 680) / bins, y: 150 - (130 * c) / peak, width: 680 / bins - 1, height: (130 * c) / peak, class: "f-s1", "fill-opacity": 0.75 }, figure));
      svg("line", { x1: 20, y1: 150.5, x2: 700, y2: 150.5, class: "s-axis" }, figure);
      svg("line", { x1: x(0), y1: 14, x2: x(0), y2: 156, class: "s-ink", "stroke-width": 1.5 }, figure);
      svg("text", { x: x(0), y: 172, "text-anchor": "middle", class: "f-ink" }, figure).textContent = t.none;
      for (const end of [-limit, limit]) svg("text", { x: x(end), y: 172, "text-anchor": end < 0 ? "start" : "end", class: "f-muted" }, figure).textContent = t.points(end > 0 ? "+" : "−", (100 * Math.abs(end)).toFixed(0));
      if (diffs.length >= 200) {
        const sorted = [...diffs].sort((p, q) => p - q);
        const [low, high] = [sorted[Math.floor(0.025 * sorted.length)], sorted[Math.floor(0.975 * sorted.length)]];
        svg("line", { x1: x(low), y1: 160, x2: x(high), y2: 160, class: "s-s2", "stroke-width": 4, "stroke-linecap": "round" }, figure);
        const real = low > 0 || high < 0;
        const err = (xs, m) => 1.96 * Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / (n - 1) / n);
        readout.replaceChildren(
          html("li", {}, `${t.models[state.a]} `, html("b", { text: `${(100 * ma).toFixed(1)}% ± ${(100 * err(a, ma)).toFixed(1)}` })),
          html("li", {}, `${t.models[state.b]} `, html("b", { text: `${(100 * mb).toFixed(1)}% ± ${(100 * err(b, mb)).toFixed(1)}` })),
          html("li", {}, `${t.difference} `, html("b", { text: t.points(mb >= ma ? "+" : "−", (100 * Math.abs(mb - ma)).toFixed(1)) })),
          html("li", {}, ...t.between(html("b", { text: t.range((100 * low).toFixed(1), (100 * high).toFixed(1)) }))),
        );
        verdict.replaceChildren(html("b", { text: real ? t.real : t.noise }), real ? t.realWhy(n.toLocaleString("en"), mb > ma) : t.noiseWhy(n.toLocaleString("en")));
      }
    };
    state.timer = setInterval(() => {
      for (let r = 0; r < 100; r++) {
        let sum = 0;
        for (let i = 0; i < n; i++) {
          const j = Math.floor(rng() * n);
          sum += b[j] - a[j];
        }
        diffs.push(sum / n);
      }
      draw();
      if (diffs.length >= 2000) clearInterval(state.timer);
    }, 30);
  }
  run();
}
