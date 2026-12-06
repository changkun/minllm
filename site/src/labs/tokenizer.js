// Type text and see the tokens that the trained tokenizer of stage 1 makes
// of it, then watch one chunk being merged step by step.

import { Tokenizer } from "./bpe.js";
import { html, json, words } from "./kit.js";

// The words of this figure, in each language of the site (kit.js, words).
// The text in the box is data: the tokenizer was trained on English stories.
export const WORDS = {
  en: {
    input: "Text to tokenize",
    note: "Each colored piece is one token. Click one to watch its chunk being merged, pair by pair, in the order in which the merges were learned.",
    step: "Step",
    play: "Play",
    stop: "Stop",
    reset: "Reset",
    token: (id) => `token ${id}`,
    single: "Nothing to merge: this chunk is a single byte, or no pair of its bytes was learned.",
    done: (merges, tokens, bytes) => `Done after ${merges} ${merges === 1 ? "merge" : "merges"}: ${tokens} ${tokens === 1 ? "token" : "tokens"}, from ${bytes} bytes.`,
    merge: (k, n, a, b, made, rank) => `Step ${k} of ${n}: “${a}” and “${b}” become token ${made}, the ${ordinal(rank)} merge that training learned.`,
    characters: "Characters",
    bytes: "Bytes",
    tokens: "Tokens",
    perToken: "Bytes per token",
    vocabulary: "Vocabulary",
    size: (n) => `${n} tokens`,
  },
  zh: {
    input: "要分词的文本",
    note: "每个着色的片段是一个 token。点击其中一个，看它所在的文本块怎样按合并规则学到的先后，一对一对地合并起来。",
    step: "单步",
    play: "播放",
    stop: "停止",
    reset: "重置",
    token: (id) => `token ${id}`,
    single: "没有可合并的：这个文本块只有一个字节，或者它的字节对都没有学到合并规则。",
    done: (merges, tokens, bytes) => `合并 ${merges} 次后完成：${bytes} 个字节变成 ${tokens} 个 token。`,
    merge: (k, n, a, b, made, rank) => `第 ${k} 步，共 ${n} 步：“${a}”与“${b}”合并成 token ${made}，这是训练学到的第 ${rank.toLocaleString("en")} 条合并规则。`,
    characters: "字符数",
    bytes: "字节数",
    tokens: "token 数",
    perToken: "每个 token 的字节数",
    vocabulary: "词表",
    size: (n) => `${n} 个 token`,
  },
};

const show = (text) => text.replaceAll("\n", "↵\n");

export default async function mount(el) {
  const t = words(WORDS);
  const tok = new Tokenizer(await json("/tokenizer.json"));
  const input = html("textarea", { rows: 3, spellcheck: "false", "aria-label": t.input });
  input.value = "Once upon a time, there was a little kitten who loved the garden. Its name was Xylophone!";
  const tokens = html("div", { class: "tokens", "aria-live": "polite" });
  const readout = html("ul", { class: "readout" });
  const pieces = html("div", { class: "pieces" });
  const caption = html("p", { class: "lab-note" });
  const step = html("button", { type: "button", text: t.step });
  const play = html("button", { type: "button", class: "primary", text: t.play });
  const reset = html("button", { type: "button", text: t.reset });
  el.append(
    input,
    tokens,
    readout,
    html("p", { class: "lab-note", text: t.note }),
    html("div", { class: "controls" }, step, play, reset),
    pieces,
    caption,
  );

  let states = [];
  let at = 0;
  let timer = null;

  function drawSteps() {
    const ids = states[at];
    const next = states[at + 1];
    // the pair that the next step merges: the first place where the next state differs
    let pair = -1;
    if (next) pair = ids.findIndex((id, i) => next[i] !== id);
    pieces.replaceChildren(...ids.map((id, i) => html("span", { class: `piece${next && (i === pair || i === pair + 1 || isSamePair(ids, i, pair)) ? " next" : ""}`, title: t.token(id), text: show(tok.text(id)) })));
    if (!next) caption.textContent = at === 0 ? t.single : t.done(at, ids.length, states[0].length);
    else {
      const made = next.find((id, i) => ids[i] !== id);
      caption.textContent = t.merge(at + 1, states.length - 1, tok.text(ids[pair]), tok.text(ids[pair + 1]), made, made - 255);
    }
    step.disabled = !next;
  }

  // every occurrence of the pair merges in the same step
  function isSamePair(ids, i, pair) {
    if (pair < 0) return false;
    const [a, b] = [ids[pair], ids[pair + 1]];
    return (ids[i] === a && ids[i + 1] === b) || (ids[i - 1] === a && ids[i] === b);
  }

  function watch(chunk) {
    clearInterval(timer);
    timer = null;
    play.textContent = t.play;
    states = tok.steps(chunk);
    at = 0;
    drawSteps();
  }

  function draw() {
    const text = input.value;
    const chunks = text.match(tok.pattern) || [];
    tokens.replaceChildren();
    let count = 0;
    for (const chunk of chunks) {
      for (const id of tok.steps(chunk).at(-1)) {
        const span = html("span", { class: `tok tok-${count++ % 2}`, title: t.token(id), text: show(tok.text(id)) });
        span.addEventListener("click", () => watch(chunk));
        tokens.append(span);
      }
    }
    const bytes = new TextEncoder().encode(text).length;
    readout.replaceChildren(
      html("li", {}, `${t.characters} `, html("b", { text: String([...text].length) })),
      html("li", {}, `${t.bytes} `, html("b", { text: String(bytes) })),
      html("li", {}, `${t.tokens} `, html("b", { text: String(count) })),
      html("li", {}, `${t.perToken} `, html("b", { text: count ? (bytes / count).toFixed(2) : "0" })),
      html("li", {}, `${t.vocabulary} `, html("b", { text: t.size(tok.size.toLocaleString("en")) })),
    );
    // start with the chunk that takes the most merges
    watch(chunks.reduce((best, c) => (tok.steps(c).length > tok.steps(best).length ? c : best), chunks[0] || ""));
  }

  step.addEventListener("click", () => {
    if (at < states.length - 1) at++;
    drawSteps();
  });
  reset.addEventListener("click", () => watch(tok.decode(states[0])));
  play.addEventListener("click", () => {
    if (timer) return watch(tok.decode(states[0]));
    if (at >= states.length - 1) at = 0;
    drawSteps();
    play.textContent = t.stop;
    timer = setInterval(() => {
      if (at >= states.length - 1) {
        clearInterval(timer);
        timer = null;
        play.textContent = t.play;
        return;
      }
      at++;
      drawSteps();
    }, 700);
  });
  input.addEventListener("input", draw);
  draw();
}

function ordinal(n) {
  const tail = n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th";
  return `${n.toLocaleString("en")}${tail}`;
}
