// GRPO's advantage on one group of replies: mark replies right or wrong and
// see what each gets, by the arithmetic of rl.group_advantages.

import { choice, html, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
export const WORDS = {
  en: {
    hint: "Eight replies to one prompt. Click a reply to change the verifier's verdict.",
    others: "The other prompts of the batch are",
    easy: "easy: 90% right",
    mixed: "mixed: 50%",
    hard: "hard: 10%",
    group: "against its own group (GRPO)",
    batch: "against the batch's mean",
    reply: (n, right) => `reply ${n}: ${right ? "right" : "wrong"}`,
    same: (up) => `All eight replies earned the same, so every advantage is zero and this group teaches nothing. Against the batch's mean they would all be pushed ${up ? "up" : "down"}, right or wrong alike, only because the prompt is ${up ? "easier" : "harder"} than the others.`,
    mixedNote: (k, batch) => `${k} of 8 are right. Within the group, the right replies are pushed up and the wrong ones down, whatever the other prompts are like. Against the batch's mean, ${batch}.`,
    looksEasy: "this prompt looks easy, so even its wrong replies lose little",
    looksHard: "this prompt looks hard, so its right replies gain a lot and its wrong ones lose more than they should",
    agree: "the two agree, because this prompt is about as hard as the rest",
  },
  zh: {
    hint: "同一个提示词的八个回答。点击一个回答，改变验证器的判定。",
    others: "这一批里其他提示词的难度",
    easy: "容易：90% 答对",
    mixed: "中等：50%",
    hard: "困难：10%",
    group: "与本组相比（GRPO）",
    batch: "与整批的均值相比",
    reply: (n, right) => `回答 ${n}：${right ? "对" : "错"}`,
    same: (up) => `八个回答的得分相同，所以每个优势都是零，这一组什么也教不了。若与整批的均值相比，它们会被一起${up ? "推高" : "压低"}，对错不分，只因为这个提示词比其他的${up ? "容易" : "难"}。`,
    mixedNote: (k, batch) => `8 个回答中有 ${k} 个答对。在组内，答对的回答被推高，答错的被压低，与其他提示词无关。与整批的均值相比，${batch}。`,
    looksEasy: "这个提示词显得容易，所以连答错的回答也损失不多",
    looksHard: "这个提示词显得难，所以答对的回答得益很多，答错的回答损失得比应有的更多",
    agree: "两种做法一致，因为这个提示词和其余的难度差不多",
  },
};

export default function mount(el) {
  const t = words(WORDS);
  const state = { right: [true, false, false, true, false, false, false, true], others: 0.5 };
  const rows = html("div", { class: "bars" });
  const note = html("p", { class: "sample" });
  el.append(
    html("div", { class: "controls" }, html("span", { class: "lab-note", text: t.hint })),
    html("div", { class: "controls" }, choice(t.others, [[t.easy, 0.9], [t.mixed, 0.5], [t.hard, 0.1]], 0.5, (v) => ((state.others = v), draw()))),
    rows,
    note,
  );
  function draw() {
    const r = state.right.map(Number);
    const n = r.length;
    const mean = r.reduce((s, v) => s + v, 0) / n;
    const std = Math.sqrt(r.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1));
    const group = r.map((v) => (v - mean) / (std + 1e-6));
    // a baseline over the whole batch: this group and seven others of the chosen difficulty
    const batch = (mean + 7 * state.others) / 8;
    const cell = (v, limit) => {
      const fill = html("span", { class: `swing ${v >= 0 ? "up" : "down"}` });
      fill.style.width = `${(50 * Math.min(1, Math.abs(v) / limit)).toFixed(1)}%`;
      return html("span", { class: "swing-track" }, fill, html("span", { class: "swing-value", text: `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}` }));
    };
    rows.replaceChildren(
      html("div", { class: "adv-row adv-head" }, html("span", {}), html("span", { text: t.group }), html("span", { text: t.batch })),
      ...r.map((v, i) => {
        const verdict = html("button", { type: "button", "aria-pressed": String(Boolean(v)), text: t.reply(i + 1, v) });
        verdict.addEventListener("click", () => ((state.right[i] = !state.right[i]), draw()));
        return html("div", { class: "adv-row" }, verdict, cell(group[i], 2.5), cell(v - batch, 1));
      }),
    );
    const k = r.filter(Boolean).length;
    note.textContent = std === 0 ? t.same(mean > batch) : t.mixedNote(k, mean > batch + 0.05 ? t.looksEasy : mean < batch - 0.05 ? t.looksHard : t.agree);
  }
  draw();
}
