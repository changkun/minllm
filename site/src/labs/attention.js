// Two attention heads of the trained model on one sentence: pick a token and
// see how much it reads from each token before it.

import { choice, html, json, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
export const WORDS = {
  en: {
    head: "Head",
    which: (layer, head) => `layer ${layer}, head ${head}`,
    hint: "Point at a token, or click one to keep it.",
    reads: (token, parts) => `“${token}” reads ${parts.join(", ")}. Tokens after it are out of its sight.`,
    part: (percent, from) => `${percent}% from “${from}”`,
    note: "The weights are those of the trained 14M model, saved by scripts/dump_attention.py in runs/base/attention.json. Layers and heads count from zero.",
  },
  zh: {
    head: "注意力头",
    which: (layer, head) => `层 ${layer}，头 ${head}`, // numbers from zero, as the note below says: not ordinals
    hint: "指向一个 token，或点击它把它固定下来。",
    reads: (token, parts) => `“${token}”读取的信息里，${parts.join("，")}。在它之后的 token 不在它的视野里。`,
    part: (percent, from) => `${percent}% 来自“${from}”`,
    note: "权重来自训练好的 14M 模型，由 scripts/dump_attention.py 保存在 runs/base/attention.json 中。层与头都从 0 开始编号。",
  },
};

export default async function mount(el) {
  const t = words(WORDS);
  const data = await json("/runs/base/attention.json");
  const state = { head: 0, token: data.tokens.indexOf(" She") };
  const sentence = html("div", { class: "attn" });
  const note = html("p", { class: "lab-note" });
  el.append(
    html("div", { class: "controls" }, choice(t.head, data.heads.map((h, i) => [t.which(h.layer, h.head), i]), 0, (v) => ((state.head = v), draw())), html("span", { class: "lab-note", text: t.hint })),
    sentence,
    note,
    html("p", { class: "lab-note", text: t.note }),
  );

  function draw(preview = state.token) {
    const weights = data.heads[state.head].weights[preview];
    sentence.replaceChildren(
      ...data.tokens.map((token, i) => {
        const w = i <= preview ? weights[i] : 0;
        const chip = html("span", { class: `attn-token${i === preview ? " reading" : ""}${i > preview ? " later" : ""}`, text: token === "<|endoftext|>" ? "<eot>" : token });
        chip.style.setProperty("--w", w.toFixed(3));
        chip.addEventListener("pointerenter", () => draw(i));
        chip.addEventListener("click", () => ((state.token = i), draw()));
        return chip;
      }),
    );
    const ranked = weights.map((w, i) => [w, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    note.textContent = t.reads(data.tokens[preview].trim(), ranked.map(([w, i]) => t.part((100 * w).toFixed(0), data.tokens[i].trim() || data.tokens[i])));
  }
  sentence.addEventListener("pointerleave", () => draw());
  draw();
}
