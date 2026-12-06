// What the build does for a Chinese page beyond its words: the id of a
// heading, and the spaces Chinese does not have.

// The anchor GitHub gives a heading (github-slugger): lower case, every
// character that is not a letter, a mark, a digit, a connector, a space or a
// hyphen removed, and spaces made hyphens. A Chinese heading keeps its Han
// characters. tools/zh_parity.py computes the same, so that the link a
// translator writes to a heading leads to it on GitHub and on the site.
export const githubSlug = (text) => text.toLowerCase().replace(/[^\p{L}\p{M}\p{N}\p{Pc} -]/gu, "").replace(/ /g, "-");

// Spacing in a Chinese page, as the other books of the series have it
// (bookkit's pipeline/cjk.ts). Chinese puts no space between two Han
// characters or beside full-width punctuation, and the style rules of the
// translation keep one between Han and Latin letters or digits. A space that
// the Markdown needs, as before ** that opens bold text starting with a
// full-width bracket ("结论 **（本书的推断）**"), is taken out here: a single
// space whose nearest visible neighbors are both Chinese, or one of which is
// full-width punctuation. Code, preformatted text and figures are left alone.
//
// Curly quotation marks are full-width punctuation in Chinese text and plain
// quotation marks in English text. English text stands on a Chinese page
// too: the title of a cited work, the original of a quotation. A pair of
// marks is an English one when the text just inside both marks is narrow and
// no Chinese character stands just outside either mark; its spaces stay
// (of “Report Cards” on). A quoted Latin word inside a Chinese sentence is
// set as Chinese punctuation, without spaces. An apostrophe after a letter
// (the models’ outputs) is an English mark too.
const WIDE = /[⺀-鿿　-〿＀-￯“”‘’]/;
const PUNCT = /[　-〿＀-￯“”‘’]/;
const QUOTE = /[“”‘’]/;
const SKIP = /^<(pre|code|svg|script|style|textarea)\b/i;

export function tighten(html) {
  const parts = html.split(/(<[^>]+>)/);
  const editable = [];
  let skipping = null;
  let depth = 0;
  for (const part of parts) {
    if (part.startsWith("<")) {
      editable.push(false);
      if (skipping) {
        if (new RegExp(`^<${skipping}\\b`, "i").test(part)) depth++;
        else if (new RegExp(`^</${skipping}\\s*>`, "i").test(part) && --depth === 0) skipping = null;
      } else if (SKIP.test(part) && !/\/>$/.test(part)) {
        skipping = SKIP.exec(part)[1];
        depth = 1;
      }
      continue;
    }
    editable.push(!skipping);
  }
  // The visible neighbors of a place: tags are skipped, and text that is left alone counts as Latin.
  const visible = parts.map((p, i) => (p.startsWith("<") ? "" : editable[i] ? p : p ? "x" : ""));
  const before = (i, k) => {
    if (k > 0) return parts[i][k - 1];
    for (let j = i - 1; j >= 0; j--) if (visible[j]) return visible[j].slice(-1);
    return "";
  };
  const after = (i, k) => {
    if (k < parts[i].length - 1) return parts[i][k + 1];
    for (let j = i + 1; j < parts.length; j++) if (visible[j]) return visible[j][0];
    return "";
  };
  // The visible text as one string, to look from a quotation mark to its partner.
  const start = [];
  let flat = "";
  for (let i = 0; i < parts.length; i++) {
    start.push(flat.length);
    flat += visible[i];
  }
  const narrow = (c) => !!c && c !== " " && !WIDE.test(c);
  const han = (c) => !!c && WIDE.test(c) && !PUNCT.test(c);
  const past = (q, step) => (flat[q + step] === " " ? flat[q + 2 * step] : flat[q + step]);
  // Is the mark at `m`, with the space before it (an opening mark) or after it (a closing mark), an English one?
  const englishMark = (m, opening) => {
    const c = flat[m];
    if (opening) {
      if (c !== "“" && c !== "‘") return false;
      const close = c === "“" ? "”" : "’";
      for (let q = m + 1; q < Math.min(flat.length, m + 600); q++) {
        if (flat[q] === close) return narrow(flat[m + 1]) && narrow(flat[q - 1]) && !han(flat[m - 2]) && !han(past(q, 1)) && (narrow(flat[m - 2]) || narrow(past(q, 1)));
      }
      return false;
    }
    if (c !== "”" && c !== "’") return false;
    const open = c === "”" ? "“" : "‘";
    for (let q = m - 1; q >= Math.max(0, m - 600); q--) {
      if (flat[q] === open) return narrow(flat[q + 1]) && narrow(flat[m - 1]) && !han(past(q, -1)) && !han(flat[m + 2]) && (narrow(past(q, -1)) || narrow(flat[m + 2]));
      if (flat[q] === c) break; // an earlier closing mark: this one has no partner
    }
    return c === "’" && narrow(flat[m - 1]) && narrow(flat[m + 2]); // an apostrophe
  };
  for (let i = 0; i < parts.length; i++) {
    if (!editable[i] || !parts[i].includes(" ")) continue;
    const s = parts[i];
    let out = "";
    for (let k = 0; k < s.length; k++) {
      if (s[k] === " " && s[k - 1] !== " " && s[k + 1] !== " ") {
        const a = before(i, k);
        const z = after(i, k);
        // An English quotation mark is narrow text, not full-width punctuation.
        const at = start[i] + k;
        const narrowA = QUOTE.test(a) && flat[at - 1] === a && englishMark(at - 1, false);
        const narrowZ = QUOTE.test(z) && flat[at + 1] === z && englishMark(at + 1, true);
        if ((WIDE.test(a) && !narrowA && WIDE.test(z) && !narrowZ) || (PUNCT.test(a) && !narrowA) || (PUNCT.test(z) && !narrowZ)) continue;
      }
      out += s[k];
    }
    parts[i] = out;
    visible[i] = out;
  }
  return parts.join("");
}

// A short table cell stays on one line. Chinese may break between any two
// characters, so a column of short cells beside a column of long ones is
// squeezed until it shows one character per line, or leaves one character
// alone on a second line. A cell that holds Chinese and is at most `max`
// characters wide (a Chinese character or full-width mark counts 1, anything
// else a half) gets white-space: nowrap; longer cells, cells without Chinese
// and cells with a line break inside wrap as before. bookkit's pipeline/cjk.ts
// has the same rule under the key tables.keep.
export function keepShortCells(html, max = 8) {
  return html.replace(/<(td|th)(\s[^>]*)?>([\s\S]*?)<\/\1>/g, (whole, tag, attrs = "", inner) => {
    if (/<(?:br|p|ul|ol|div|pre|table|img|svg)\b/i.test(inner) || /white-space/.test(attrs)) return whole;
    const text = inner.replace(/<[^>]+>/g, "").replace(/&[a-z#0-9]+;/gi, "x").trim();
    if (!WIDE.test(text)) return whole;
    let width = 0;
    for (const c of text) width += WIDE.test(c) ? 1 : 0.5;
    if (width > max) return whole;
    const styled = /\sstyle="[^"]*"/.test(attrs)
      ? attrs.replace(/(\sstyle=")([^"]*?);?"/, (_, open, css) => `${open}${css};white-space:nowrap"`)
      : `${attrs} style="white-space:nowrap"`;
    return `<${tag}${styled}>${inner}</${tag}>`;
  });
}

// A paragraph or a list item does not end on a line of one or two characters.
// Its last characters are bound in a span that does not wrap, so the last line
// holds at least three; `text-wrap: pretty` does not do this for Chinese text.
// Only a plain ending is bound: one that has a tag or an entity among its last
// characters stays as it is, and so does one with no Chinese in it (a quoted
// English passage). A space at the front of the ending stays outside the span.
export function keepLastLine(html, n = 4) {
  const tail = new RegExp(`([^<>&]{${n}})(</(?:p|li)>)`, "gu");
  return html.replace(tail, (whole, last, close, at, all) => {
    if (/&[a-z#0-9]*$/i.test(all.slice(Math.max(0, at - 10), at))) return whole; // the ending starts inside an entity
    const lead = last.match(/^\s*/)[0];
    const body = last.slice(lead.length);
    if ([...body].length < 3 || /\s$/.test(body) || !WIDE.test(body)) return whole;
    return `${lead}<span style="white-space:nowrap">${body}</span>${close}`;
  });
}
