// The reference run of stage 3, to be read off: the loss at any step, and
// what the model wrote when asked to continue "Once upon a time" then.

import { chart } from "./chart.js";
import { html, json, jsonl, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
// A function given b, the element of a number, returns the line around it.
// What the model wrote, and the prompt, are data and stay in English.
export const WORDS = {
  en: {
    train: "training loss, mean of 50 steps",
    validation: "validation loss, every 500 steps",
    axis: "training step",
    step: "Step",
    seen: "Tokens seen",
    trainLoss: "Training loss",
    rate: "Learning rate",
    validationAt: (step) => `Validation loss at step ${step}`,
    among: (b) => ["As uncertain as a choice among ", b],
    choices: (n) => `${n} tokens`,
    asked: (step, prompt) => `Asked at step ${step} to continue “${prompt}”: `,
    note: "Move over the chart. The curve is runs/base/log.jsonl, and the texts are what the training run printed at each evaluation, in runs/base/samples.json.",
  },
  zh: {
    train: "训练损失，每 50 步的均值",
    validation: "验证损失，每 500 步一次",
    axis: "训练步",
    step: "训练步",
    seen: "读过的 token",
    trainLoss: "训练损失",
    rate: "学习率",
    validationAt: (step) => `第 ${step} 步的验证损失`,
    among: (b) => ["不确定的程度相当于从 ", b, " 中任选一个"],
    choices: (n) => `${n} 个 token`,
    asked: (step, prompt) => `第 ${step} 步时让它续写“${prompt}”：`,
    note: "在图上移动指针。曲线来自 runs/base/log.jsonl，文本是训练过程在每次评估时打印出来的，保存在 runs/base/samples.json 中。",
  },
};

export default async function mount(el) {
  const w = words(WORDS);
  const log = await jsonl("/runs/base/log.jsonl");
  const { prompt, samples } = await json("/runs/base/samples.json");
  const train = log.filter((r) => "train_loss" in r);
  const evals = log.filter((r) => "val_loss" in r);
  const steps = evals.at(-1).step;
  const tokens = 64 * 256; // per step: the batch of the reference run
  const readout = html("ul", { class: "readout" });
  const sample = html("p", { class: "sample" });
  const view = chart(el, {
    series: [
      { name: w.train, color: "s1", points: train.map((r) => [r.step, r.train_loss]) },
      { name: w.validation, color: "s2", points: evals.map((r) => [r.step, r.val_loss]), dots: true },
    ],
    x: { domain: [0, steps], ticks: [0, 1000, 2000, 3000, 4000, 5000, 6000], format: (t) => t.toLocaleString("en"), title: w.axis },
    y: { domain: [1.3, 9], ticks: [1.5, 2, 3, 4, 6, 8], log: true },
    onhover(step) {
      const r = train.reduce((best, x) => (Math.abs(x.step - step) < Math.abs(best.step - step) ? x : best));
      const e = evals.filter((r) => r.step <= Math.max(step, 0)).at(-1);
      readout.replaceChildren(
        html("li", {}, `${w.step} `, html("b", { text: r.step.toLocaleString("en") })),
        html("li", {}, `${w.seen} `, html("b", { text: `${((r.step * tokens) / 1e6).toFixed(0)}M` })),
        html("li", {}, `${w.trainLoss} `, html("b", { text: r.train_loss.toFixed(3) })),
        html("li", {}, `${w.rate} `, html("b", { text: r.lr.toExponential(1) })),
        html("li", {}, `${w.validationAt(e.step.toLocaleString("en"))} `, html("b", { text: e.val_loss.toFixed(3) })),
        html("li", {}, ...w.among(html("b", { text: w.choices(Math.exp(e.val_loss).toFixed(1)) }))),
      );
      const s = samples.filter((x) => x.step <= e.step).at(-1);
      sample.replaceChildren(html("b", { text: w.asked(s.step.toLocaleString("en"), prompt) }), s.text);
    },
  });
  el.append(readout, sample, html("p", { class: "lab-note", text: w.note }));
  view.show(2000);
}
