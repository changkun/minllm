// The two editions of the site. The tables of words have the same keys in
// both languages; a Chinese page says nothing in the site's own English; the
// button to the other language leads to a page that is there, and back; and
// with no Chinese text in the repository there is no Chinese edition.
//
// The Chinese pages are built from stand-in notes, written here from the
// English ones, in a copy of the repository made of links: the build reads
// docs/zh/ and README.zh.md from the directory above its own.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { labs } from "../src/labs.mjs";
import { CODE, LANGS, WORDS } from "../src/words.js";
import { githubSlug, keepLastLine, keepShortCells, tighten } from "../src/zh.mjs";

const site = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(site, "..");

// ------------------------------------------------------------ the words

// Two tables agree when they have the same keys, and each value the same
// kind: a string, a function of as many arguments, or a list as long. null
// in a table other than the English one marks what that edition leaves out.
function agree(en, other, path) {
  if (other === null && path !== "") return assert.equal(typeof en, "string", `${path} is null where the English is not words`);
  assert.equal(Array.isArray(other), Array.isArray(en), `${path}: a list in one table only`);
  assert.equal(typeof other, typeof en, `${path}: ${typeof en} in English, ${typeof other} here`);
  if (typeof en === "function") assert.equal(other.length, en.length, `${path}: the function takes ${en.length} arguments in English`);
  else if (Array.isArray(en)) assert.equal(other.length, en.length, `${path}: ${en.length} items in English`);
  else if (en && typeof en === "object") {
    assert.deepEqual(Object.keys(other).sort(), Object.keys(en).sort(), `${path}: the keys differ`);
    for (const key of Object.keys(en)) agree(en[key], other[key], `${path}.${key}`);
  }
}

test("the site's tables of words have the same keys in every language", () => {
  assert.deepEqual(Object.keys(WORDS).sort(), [...LANGS].sort());
  assert.deepEqual(Object.keys(CODE).sort(), [...LANGS].sort());
  for (const lang of LANGS) agree(WORDS.en, WORDS[lang], "");
});

// A figure that only calls another one shows that one's words.
const borrowed = { temperature: "sampling" };
const figures = () => Promise.all(labs.map(async (lab) => ({ lab, file: `labs/${borrowed[lab.name] || lab.name}.js`, table: (await import(`../src/labs/${borrowed[lab.name] || lab.name}.js`)).WORDS })));

test("every interactive figure has its words in every language", async () => {
  for (const { lab, file, table } of await figures()) {
    for (const lang of LANGS) assert.equal(typeof lab.title[lang], "string", `labs.mjs: ${lab.name} has no title in ${lang}`);
    assert.ok(table, `${file} has no table of words`);
    assert.deepEqual(Object.keys(table).sort(), [...LANGS].sort(), file);
    for (const lang of LANGS) agree(table.en, table[lang], file);
  }
});

// Every piece of a table's words: each string, and what each function
// writes around its arguments (§, or a list of one § where it takes a list),
// with markup taken out.
function written(fn) {
  const args = Array(fn.length).fill("§");
  try {
    return String(fn(...args));
  } catch {
    return String(fn(...args.map((a) => [a])));
  }
}
function pieces(value, out = new Set()) {
  const add = (text) => text.split(/<[^>]*>|§/).forEach((piece) => piece.trim() && out.add(piece.trim()));
  if (typeof value === "string") add(value);
  else if (typeof value === "function") add(written(value));
  else if (value && typeof value === "object") for (const v of Object.values(value)) pieces(v, out);
  return out;
}

// What the Chinese edition writes in Latin letters by choice: the names the
// glossary keeps (GLOSSARY.zh.md, section 22), and the button back to English.
const KEPT = ["EN", "GitHub", "RLHF", "DPO", "RLVR", "token", "top-k", "top-p", "MB"];
const unkept = (piece) => KEPT.reduce((rest, name) => rest.replaceAll(name, " "), piece);

test("the Chinese tables are written in Chinese", async () => {
  const check = (table, where) => {
    for (const piece of pieces(table)) {
      if (/\p{Script=Han}/u.test(piece)) continue; // Chinese, with whatever names and numbers it carries
      assert.doesNotMatch(unkept(piece), /[A-Za-z]/, `${where}: "${piece}" is not Chinese`);
    }
  };
  check(WORDS.zh, "src/words.js");
  check(labs.map((lab) => lab.title.zh), "src/labs.mjs");
  for (const { file, table } of await figures()) check(table.zh, file);
});

test("the stylesheet's label of an interactive figure is the English one", () => {
  const css = readFileSync(join(site, "src", "style.css"), "utf8");
  assert.ok(css.includes(`.lab-title::before { content: "${WORDS.en.lab.try}";`));
});

// ------------------------------------------------- spaces and anchors

test("a Chinese page loses the spaces Chinese does not have, and keeps those of English text", () => {
  // Between Han characters and beside full-width punctuation: no space.
  assert.equal(tighten("<p><strong>结论。</strong> 2020 年，见 “好” EUBO。</p>"), "<p><strong>结论。</strong>2020 年，见“好”EUBO。</p>");
  // An English title or quotation keeps the spaces around its quotation marks and after its apostrophes.
  assert.equal(tighten("<p>见 <em>An Evaluation of “Report Cards” on Models</em>。</p>"), "<p>见 <em>An Evaluation of “Report Cards” on Models</em>。</p>");
  assert.equal(tighten("<p>（one of the models’ top ideas）</p>"), "<p>（one of the models’ top ideas）</p>");
  // A quoted Latin word in a Chinese sentence is set as Chinese, on both sides alike.
  assert.equal(tighten("<p>使用 Claude “Opus” 模型，输出 “yes” 2 次</p>"), "<p>使用 Claude“Opus”模型，输出“yes”2 次</p>");
  // Code is left alone.
  assert.equal(tighten("<p>词元 <code>\" the\"</code> 。</p><pre>中 文</pre>"), "<p>词元 <code>\" the\"</code>。</p><pre>中 文</pre>");
});

test("a short Chinese table cell stays on one line", () => {
  assert.equal(keepShortCells("<td>相同</td>"), '<td style="white-space:nowrap">相同</td>');
  assert.equal(keepShortCells('<td style="text-align:right">第 7 块第 0 头</td>'), '<td style="text-align:right;white-space:nowrap">第 7 块第 0 头</td>');
  // Longer than eight characters, without Chinese, or with a line break inside: as before.
  for (const cell of ["<td>在最后一个位置承载最多的头</td>", "<td>0.95</td>", "<td>A vs B</td>", "<td>相同<br>不同</td>"]) assert.equal(keepShortCells(cell), cell);
});

test("a Chinese heading gets the anchor GitHub gives it", () => {
  assert.equal(githubSlug("2a. 专家混合（MoE）"), "2a-专家混合moe");
  assert.equal(githubSlug("Run it: 运行"), "run-it-运行");
});

// ------------------------------------------------- a build with Chinese

// A note in stand-in Chinese with the English note's structure: its title,
// the list of its code with the Chinese labels and the targets one directory
// further up, every heading in its place, code, tables and figures as they
// are, and every paragraph one sentence. `extra` is added as a paragraph.
const label = Object.fromEntries(Object.keys(WORDS.en.files).map((k) => [WORDS.en.files[k], WORDS.zh.files[k]]));
function standIn(source, title, extra = "") {
  let code = false;
  let k = 0;
  const blocks = source.trim().split(/\n\n/).map((block, i) => {
    if (code || block.includes("```")) {
      if ((block.match(/```/g) || []).length % 2) code = !code;
      return block.replace(/\]\(\.\.\//g, "](../../");
    }
    if (i === 0) return `# ${title}`;
    const heading = block.match(/^(#+) /);
    if (heading) return `${heading[1]} 第 ${++k} 节`;
    if (i === 1) return block.replace(/\n/g, " ").split(/\s·\s/).map((part) => part.replace(/^([^:]+):\s*/, (_, l) => `${label[l]}：`).replace(/\]\(\.\.\//g, "](../../")).join(" · ");
    if (block.startsWith("![")) return block.replace(/^!\[[^\]]*\]/, "![一张图]");
    if (block.startsWith("|") || block.startsWith("    ")) return block.replace(/\]\(\.\.\//g, "](../../");
    return "一段中文。";
  });
  if (extra) blocks.splice(2, 0, extra);
  return blocks.join("\n\n") + "\n";
}

// The README in stand-in Chinese: the book's name and subtitle, and its
// sections with the same structure.
function readmeStandIn(source) {
  let code = false;
  return source.trim().split(/\n\n/).map((block, i) => {
    if (code || block.includes("```")) {
      if ((block.match(/```/g) || []).length % 2) code = !code;
      return block;
    }
    if (i === 0) return `# ${WORDS.zh.title.join(WORDS.zh.space)}`;
    if (i === 1) return WORDS.zh.subtitle;
    if (/^#+ /.test(block)) return `${block.match(/^#+/)[0]} 一节`;
    if (block.startsWith("![")) return block.replace(/^!\[[^\]]*\]\(docs\//, "![一张图](docs/");
    if (block.startsWith("|")) return block.replace(/\]\(docs\/(\d)/g, "](docs/zh/$1");
    return "一段中文。";
  }).join("\n\n") + "\n";
}

// A copy of the repository made of links, with the stand-in Chinese or none.
function tree(chinese) {
  const dir = mkdtempSync(join(tmpdir(), "minllm-site-"));
  for (const name of ["README.md", "minllm", "scripts", "tests", "runs"]) symlinkSync(join(repo, name), join(dir, name));
  mkdirSync(join(dir, "docs"));
  for (const name of readdirSync(join(repo, "docs"))) if (name !== "zh") symlinkSync(join(repo, "docs", name), join(dir, "docs", name));
  mkdirSync(join(dir, "site"));
  cpSync(join(site, "build.mjs"), join(dir, "site", "build.mjs"));
  for (const name of ["src", "node_modules", "package.json"]) symlinkSync(realpathSync(join(site, name)), join(dir, "site", name));
  mkdirSync(join(dir, "site", "public")); // copied into the build by its contents, so a directory of links
  for (const name of readdirSync(join(site, "public"))) symlinkSync(join(site, "public", name), join(dir, "site", "public", name));
  if (chinese) {
    mkdirSync(join(dir, "docs", "zh"));
    const note = (slug) => readFileSync(join(repo, "docs", `${slug}.md`), "utf8");
    writeFileSync(join(dir, "docs", "zh", "01-tokenizer.md"), standIn(note("01-tokenizer"), "1. 分词器", "接下来是[推理](04-inference.md)，前面是[模型](02-model.md)。"));
    writeFileSync(join(dir, "docs", "zh", "04-inference.md"), standIn(note("04-inference"), "4. 推理"));
    writeFileSync(join(dir, "README.zh.md"), readmeStandIn(readFileSync(join(repo, "README.md"), "utf8")));
  }
  const env = { ...process.env };
  delete env.SITE_BASE;
  delete env.STRICT_ZH;
  const log = execFileSync(process.execPath, ["build.mjs", "dist"], { cwd: join(dir, "site"), env, encoding: "utf8" });
  return { dir, dist: join(dir, "site", "dist"), log };
}

// Every page of a build, by its path below the root.
function pages(dist) {
  const out = [];
  const walk = (d) => {
    for (const entry of readdirSync(d, { withFileTypes: true })) {
      if (entry.isDirectory() && !entry.isSymbolicLink() && entry.name !== "assets") walk(join(d, entry.name));
      else if (entry.name.endsWith(".html")) out.push(relative(dist, join(d, entry.name)));
    }
  };
  walk(dist);
  return out.sort();
}

const built = tree(true);
const bare = tree(false);
test.after(() => {
  rmSync(built.dir, { recursive: true, force: true });
  rmSync(bare.dir, { recursive: true, force: true });
});

test("a Chinese page is built for every Chinese note, and no other", () => {
  const zh = pages(built.dist).filter((p) => p.startsWith("zh/"));
  assert.deepEqual(zh, ["zh/01-tokenizer/index.html", "zh/04-inference/index.html", "zh/404.html", "zh/index.html", "zh/interactive/index.html"]);
  for (const page of zh) assert.match(readFileSync(join(built.dist, page), "utf8"), /^<!doctype html>\n<html lang="zh-CN"/);
  assert.match(built.log, /^Chinese edition: 2 of 28 notes and the landing page; not yet in Chinese, shown in English: 02-model, /m);
});

// The English title of each note, which a Chinese page shows in a link to a
// note not yet translated: the note's words, and not the site's.
const titles = Object.fromEntries(
  readdirSync(join(repo, "docs"))
    .filter((name) => /^\d\d[a-z]?-.+\.md$/.test(name))
    .map((name) => [name.slice(0, -3), readFileSync(join(repo, "docs", name), "utf8").match(/^# (.+)$/m)[1].replace(/^\w+\. /, "")]),
);

// What a page shows a reader, with code, figures, tables, scripts and the
// titles of English notes taken out: the words of the page and of its labels.
function shown(html) {
  const text = html
    .replace(/<(pre|code|svg|table|script|style)\b.*?<\/\1>/gs, " ")
    .replace(/<a [^>]*href="\/(\d\d[a-z]?-[a-z-]+)\/"[^>]*>(.*?)<\/a>/gs, (link, slug, inner) => (inner.replace(/<[^>]+>/g, "").trim().endsWith(titles[slug]) ? " " : link))
    .replace(/<[^>]*?\b(?:aria-label|title|alt|data-try|content)="([^"]*)"[^>]*>/g, " $1 ")
    .replace(/<[^>]+>/g, " ");
  return text.replace(/&[a-z]+;/g, " ");
}

// The site's English that a page can carry as it is built: its table, the
// figures' titles, the stylesheet's label, and the film's placeholder.
const english = [...pieces(WORDS.en), ...labs.map((lab) => lab.title.en), "Try it", "This chapter has a film"].filter((piece) => /[A-Za-z]{2}/.test(unkept(piece)));

test("a Chinese page has no English word of the site's own", () => {
  for (const page of pages(built.dist).filter((p) => p.startsWith("zh/"))) {
    const html = readFileSync(join(built.dist, page), "utf8");
    const words = shown(html);
    for (const piece of english) {
      const said = new RegExp(`(^|[^A-Za-z])${piece.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}($|[^A-Za-z])`); // a whole word: "Script" is not in "JavaScript"
      assert.ok(!said.test(words), `${page} says "${piece}"`);
    }
    assert.ok(!html.includes('class="film"'), `${page} has a film`);
    assert.ok(!/href="[^"]*\/films\/"/.test(html), `${page} links the films`);
  }
});

const button = (html) => html.match(/<a class="tool lang" href="([^"]+)" hreflang="([^"]+)"/);
const file = (dist, address) => join(dist, address.replace(/^\//, ""), address.endsWith("/") ? "index.html" : "");

test("the button to the other language leads to a page that is there, and back", () => {
  let count = 0;
  for (const page of pages(built.dist)) {
    const html = readFileSync(join(built.dist, page), "utf8");
    const found = button(html);
    const alternate = html.match(/<link rel="alternate" hreflang="([^"]+)" href="([^"]+)">/);
    if (!found) {
      assert.equal(alternate, null, `${page} names another language without a button`);
      continue;
    }
    count++;
    const [, target, lang] = found;
    assert.deepEqual([alternate[1], alternate[2]], [lang, target], `${page}: the button and the hreflang link differ`);
    assert.ok(existsSync(file(built.dist, target)), `${page}: the button leads to ${target}, which is not there`);
    const back = button(readFileSync(file(built.dist, target), "utf8"));
    assert.ok(back && file(built.dist, back[1]) === join(built.dist, page), `${page}: ${target} does not lead back`);
    assert.equal(html.match(/<html lang="([^"]+)"/)[1], lang === CODE.zh ? CODE.en : CODE.zh);
  }
  // Both landing pages, both pages of the interactive figures, and the two notes in both languages.
  assert.equal(count, 8);
  assert.equal(button(readFileSync(join(built.dist, "02-model", "index.html"), "utf8")), null);
  assert.equal(button(readFileSync(join(built.dist, "code", "index.html"), "utf8")), null);
});

test("a link in a Chinese note goes to the Chinese page where there is one", () => {
  const html = readFileSync(join(built.dist, "zh", "01-tokenizer", "index.html"), "utf8");
  assert.match(html, /<a href="\/zh\/04-inference\/">推理<\/a>/);
  assert.match(html, /<a href="\/02-model\/">模型<\/a>/);
});

test("with no Chinese text in the repository there is no Chinese edition", () => {
  assert.ok(!existsSync(join(bare.dist, "zh")));
  assert.ok(!bare.log.includes("Chinese"));
  for (const page of pages(bare.dist)) {
    const html = readFileSync(join(bare.dist, page), "utf8");
    assert.ok(!html.includes('class="tool lang"') && !html.includes("hreflang"), `${page} names a Chinese page`);
  }
});

test("a Chinese paragraph does not end on a line of one or two characters", () => {
  const bound = (text) => `<span style="white-space:nowrap">${text}</span>`;
  assert.equal(keepLastLine("<p>练习 7 改从公开模型出发。</p>"), `<p>练习 7 改从公开模${bound("型出发。")}</p>`);
  assert.equal(keepLastLine("<li>llama.cpp 用的 GGUF 文件。</li>"), `<li>llama.cpp 用的 GGUF ${bound("文件。")}</li>`);
  // An ending with a tag or an entity in it, an English one, and a table cell stay as they are.
  for (const html of ["<p>见 <code>rl.py</code>。</p>", "<p>写作 a &lt; b。</p>", "<p>protected them. […]</p>", "<td>四个字的格</td>", "<li><p>嵌套的段落在这里。</p>\n</li>".replace("<p>嵌套的段落在这里。</p>", "<p>短。</p>")])
    assert.equal(keepLastLine(html), html);
  // A second pass changes nothing more.
  const once = keepLastLine("<p>这是一个普通的段落。</p>");
  assert.equal(keepLastLine(once), once);
});
