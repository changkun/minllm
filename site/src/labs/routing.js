// What each expert of the trained mixture gets: its share of the work and the
// tokens it receives most reliably, block by block.

import { html, json, slider, words } from "./kit.js";

// The words of this figure in each language of the site (kit.js, words).
// A function given b, the element of a number, returns the line around it.
export const WORDS = {
  en: {
    block: "Block",
    note: (tokens) => `From ${tokens} tokens of held-out stories, in runs/moe/routing.json. A token is listed for the expert that most often gets it first, with how often that is.`,
    first: (percent, count) => `first for ${percent}% of its ${count} occurrences`,
    expert: (n) => `expert ${n}`,
    byToken: (b) => ["Its first expert follows from the token alone ", b, " of the time"],
    byPrevious: (b, chance) => ["and is the expert of the token before ", b, ` (chance: ${chance}%)`],
  },
  zh: {
    block: "块",
    note: (tokens) => `来自留出故事中的 ${tokens} 个 token，数据在 runs/moe/routing.json 中。每个 token 列在最常把它排在第一选择的那个专家一行，并注明这种情况所占的比例。`,
    first: (percent, count) => `出现 ${count} 次，其中 ${percent}% 以这个专家为第一选择`,
    expert: (n) => `专家 ${n}`,
    byToken: (b) => ["有 ", b, " 的情况下，第一选择的专家只由 token 本身决定"],
    byPrevious: (b, chance) => ["有 ", b, ` 的情况下，它与前一个 token 的第一选择专家相同（随机水平：${chance}%）`],
  },
};

export default async function mount(el) {
  const t = words(WORDS);
  const data = await json("/runs/moe/routing.json");
  const table = html("div", { class: "bars" });
  const readout = html("ul", { class: "readout" });
  el.append(html("div", { class: "controls" }, slider(t.block, { min: 1, max: data.blocks.length, value: data.blocks.length }, draw)), table, readout, html("p", { class: "lab-note", text: t.note(data.tokens.toLocaleString("en")) }));
  function draw(block) {
    const b = data.blocks[block - 1];
    const peak = Math.max(...b.share);
    table.replaceChildren(
      ...b.share.map((share, e) => {
        const fill = html("span", { class: "bar-fill" });
        fill.style.width = `${((100 * share) / peak).toFixed(1)}%`;
        const tokens = b.favorites[e].slice(0, 9).map((f) => html("span", { class: "piece", title: t.first((100 * f.rate).toFixed(0), f.count), text: f.token.replaceAll("\n", "↵") }));
        return html("div", { class: "route-row" }, html("span", { class: "bar-label", text: t.expert(e + 1) }), html("span", { class: "bar-track" }, fill), html("span", { class: "bar-value", text: `${(100 * share).toFixed(0)}%` }), html("span", { class: "route-tokens" }, ...tokens));
      }),
    );
    readout.replaceChildren(
      html("li", {}, ...t.byToken(html("b", { text: `${(100 * b.by_token).toFixed(0)}%` }))),
      html("li", {}, ...t.byPrevious(html("b", { text: `${(100 * b.by_previous).toFixed(0)}%` }), (100 * b.by_previous_baseline).toFixed(0))),
    );
  }
  draw(data.blocks.length);
}
