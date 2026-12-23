// Build the website into site/dist: the notes of docs/ as pages, the code
// they explain, the logged runs that the interactive figures read, and a
// landing page.
//
//     cd site && npm ci && npm run build      # then serve site/dist
//
// The site can also be served below a path of a domain: SITE_BASE=/minllm/
// starts every address with /minllm/ (src/base.mjs). A directory given on
// the command line, as in `node build.mjs dist-changkun`, takes the place of
// dist, so that the builds for two addresses never overwrite each other.
//
// The notes are rendered as they are. Nothing about the site is written into
// them: links are rewritten here, the figures are put into the pages so that
// they follow the site's theme, and the interactive figures are placed by
// src/labs.mjs.
//
// The Chinese edition. A note with a translation in docs/zh/<same name>.md
// gets a page at <base>zh/<slug>/, README.zh.md the landing page <base>zh/,
// and the Chinese edition has its own page of interactive figures and a 404
// page; the English addresses stay as they are, and each page that exists in
// both languages has a button in the header to the other one. A Chinese
// note shows the figures of docs/zh/figures/ (the English one where a
// Chinese one is missing) and no film: the films carry English text. The
// code pages are one set, in English. While the notes are being translated
// the build makes what exists and prints one line naming what does not.
// With STRICT_ZH=1 a missing note or README.zh.md is an error, as is a list
// under a note's title whose labels are not the site's Chinese ones;
// STRICT_ZH=figures also makes a missing Chinese figure one. With neither
// docs/zh/<note>.md nor README.zh.md there is no Chinese edition, and the
// pages are those of the English site alone.

import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import MarkdownIt from "markdown-it";
import { createHighlighter } from "shiki";

import { SHELF, assets } from "./src/assets.mjs";
import { BASE } from "./src/base.mjs";
import { codeIndex, codePage, sources } from "./src/code.mjs";
import { about, filmed, films } from "./src/films.mjs";
import { labs } from "./src/labs.mjs";
import { landing } from "./src/landing.mjs";
import { page } from "./src/layout.mjs";
import { REPO, pages } from "./src/structure.mjs";
import { WORDS, bookName } from "./src/words.js";
import { githubSlug, keepLastLine, keepShortCells, tighten } from "./src/zh.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const out = process.argv[2] || "dist";
if (!/^dist[\w.-]*$/.test(out)) throw new Error(`${out}: the build empties its directory first, so it takes only one of site/ named dist…`);
const dist = join(here, out);
const STRICT = ["1", "figures"].includes(process.env.STRICT_ZH);
const STRICT_FIGURES = process.env.STRICT_ZH === "figures";

const themes = { light: "github-light", dark: "github-dark" };
const highlighter = await createHighlighter({ themes: Object.values(themes), langs: ["python", "sh", "json", "yaml"] });
const md = new MarkdownIt({
  html: false,
  highlight(code, lang) {
    if (!["python", "sh", "json", "yaml"].includes(lang)) return ""; // plain blocks: program output
    return highlighter.codeToHtml(code, { lang, themes, defaultColor: false });
  },
});

const slugify = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const files = sources(root); // the Python files that get a page of their own

// What of the Chinese edition exists: the notes by slug, and the landing text.
const translated = new Set(pages.filter((p) => existsSync(join(root, "docs", "zh", `${p.slug}.md`))).map((p) => p.slug));
const zhLanding = existsSync(join(root, "README.zh.md"));
const zhLog = existsSync(join(root, "docs", "zh", "changelog.md")); // without it the Chinese edition has no changelog page
const chinese = translated.size > 0 || zhLanding || STRICT;
const missingFigures = new Set(); // Chinese figures that are not there yet, shown in English

// A link of a note, as the site needs it: another note becomes its page, a
// Python file its code page, and anything else opens on GitHub. A Chinese
// note (base docs/zh) links a Chinese note by its file name, and the
// Chinese landing text writes docs/zh/<note>.md: that is the Chinese page,
// or the English one while the note is not translated.
function href(target, base) {
  if (/^(https?:|#|mailto:)/.test(target)) return target;
  const path = join("/", base, target).slice(1); // relative to the repository's root
  const note = path.match(/^docs\/([0-9a-z-]+)\.md(#.*)?$/);
  if (note) return `${BASE}${note[1]}/${note[2] || ""}`;
  const zh = path.match(/^docs\/zh\/([0-9a-z-]+)\.md(#.*)?$/);
  if (zh?.[1] === "changelog" && zhLog) return `${BASE}zh/changelog/${zh[2] || ""}`;
  if (zh && pages.some((p) => p.slug === zh[1])) return translated.has(zh[1]) ? `${BASE}zh/${zh[1]}/${zh[2] || ""}` : `${BASE}${zh[1]}/`;
  if (files.includes(path)) return `${BASE}code/${path}/`;
  return `${REPO}/${/\.[a-z]+$/.test(path) ? "blob" : "tree"}/main/${path.replace(/\/$/, "")}`;
}

// A figure of docs/figures as part of the page. The file carries its own
// light and dark colors for GitHub; here its classes take the site's. A
// Chinese note shows the Chinese figure of the same name, in docs/zh/figures.
function figure(name, alt, lang) {
  let path = join(root, "docs", "figures", name);
  if (lang === "zh") {
    const zh = join(root, "docs", "zh", "figures", name);
    if (existsSync(zh)) path = zh;
    else missingFigures.add(name);
  }
  const { figure: w } = WORDS[lang];
  const source = readFileSync(path, "utf8");
  const width = source.match(/ width="(\d+)"/)[1];
  const svg = source
    .replace(/<style>.*?<\/style>/s, "")
    .replace(/ width="\d+" height="\d+"/, "")
    .replace("<svg ", `<svg class="fig" aria-label="${alt.replace(/"/g, "&quot;")}" `);
  return `<figure class="figure" data-figure="${name}" style="max-width:${width}px">${svg.trim()}<button class="zoom" type="button" aria-label="${w.open}">${w.enlarge}</button></figure>`;
}

// Render markdown that lives in the directory `base` of the repository, in
// the language of its edition. A heading of a Chinese page gets the id that
// GitHub gives it, so that a link to it works in both places; `title` is the
// page's first heading, which counts for GitHub's numbering of repeats.
export function render(source, base, lang = "en", title = null) {
  const env = { base, headings: [] };
  const tokens = md.parse(source, env);
  const seen = new Map(title ? [[githubSlug(title), 1]] : []);
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (lang === "zh" && t.type === "heading_open") {
      const text = tokens[i + 1].children.filter((c) => c.type === "text" || c.type === "code_inline").map((c) => c.content).join("");
      const slug = githubSlug(text);
      const count = seen.get(slug) || 0;
      seen.set(slug, count + 1);
      if (t.tag === "h2") {
        const id = count ? `${slug}-${count}` : slug;
        t.attrSet("id", id);
        env.headings.push({ id, text: tokens[i + 1].content });
      }
    } else if (t.type === "heading_open" && t.tag === "h2") {
      const text = tokens[i + 1].content;
      const id = slugify(text);
      t.attrSet("id", id);
      env.headings.push({ id, text });
    }
    if (t.type === "inline") {
      for (const child of t.children) {
        if (child.type === "link_open") child.attrSet("href", href(child.attrGet("href"), base));
      }
    }
    if (t.type === "table_open") t.attrSet("class", "table");
  }
  let html = md.renderer.render(tokens, md.options, env);
  // A figure is a paragraph that holds one image, and a table gets a frame that scrolls on a narrow screen.
  html = html.replace(/<p><img src="figures\/([^"]+)" alt="([^"]*)"[^>]*><\/p>/g, (_, name, alt) => figure(name, alt, lang));
  html = html.replace(/<table class="table">/g, '<div class="table-frame"><table class="table">').replace(/<\/table>/g, "</table></div>");
  if (lang === "zh") html = keepLastLine(keepShortCells(tighten(html)));
  return { html, headings: env.headings };
}

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist, { recursive: true });

// The element of an interactive figure. Its label, "Try it", is the
// stylesheet's own on an English page; a Chinese page gives its own in data-try.
const section = (lab, lang = "en") => {
  const { lab: w } = WORDS[lang];
  return `<section class="lab" id="try-${lab.name}" data-lab="${lab.name}"><h3 class="lab-title"${lang === "en" ? "" : ` data-try="${w.try}"`}><span>${lab.title[lang]}</span><button class="lab-large" type="button">${w.enlarge}</button></h3><div class="lab-body"><noscript>${w.noscript}</noscript></div></section>`;
};

// A note: its title, the list of its code under the title (the first
// paragraph), and the rest.
function read(path, p, base, lang) {
  const source = readFileSync(path, "utf8");
  const heading = source.match(/^# (.+)$/m)[1];
  const body = source.replace(/^# .+\n/, "");
  const [head, ...rest] = body.trim().split(/\n\n/);
  return { ...p, title: heading.replace(/^\w+\. /, ""), head, files: render(head, base, lang).html, ...render(rest.join("\n\n"), base, lang, heading) };
}

const notes = {};
const explains = {}; // code file -> the notes that link to it
for (const p of pages) {
  const path = join(root, "docs", `${p.slug}.md`);
  notes[p.slug] = read(path, p, "docs", "en");
  for (const [, target] of readFileSync(path, "utf8").matchAll(/\]\(\.\.\/([^)#]+\.py)\)/g)) (explains[target] ||= new Set()).add(p.slug);
}

// The two editions, as src/layout.mjs draws a page of one.
const en = { lang: "en", w: WORDS.en, book: bookName("en"), notes, root: BASE, home: BASE, page: (slug) => `${BASE}${slug}/` };
const zhNotes = {};
for (const slug of translated) zhNotes[slug] = read(join(root, "docs", "zh", `${slug}.md`), pages.find((p) => p.slug === slug), "docs/zh", "zh");
const zh = {
  lang: "zh",
  w: WORDS.zh,
  book: bookName("zh"),
  notes: { ...notes, ...zhNotes }, // a note not yet translated is the English one
  root: `${BASE}zh/`,
  home: zhLanding ? `${BASE}zh/` : BASE,
  page: (slug) => (translated.has(slug) ? `${BASE}zh/${slug}/` : `${BASE}${slug}/`),
};
// The address of the same page in the other edition, where there is one.
const across = {
  note: (slug, lang) => (translated.has(slug) ? (lang === "en" ? `${BASE}zh/${slug}/` : `${BASE}${slug}/`) : undefined),
  landing: (lang) => (zhLanding ? (lang === "en" ? `${BASE}zh/` : BASE) : undefined),
  interactive: (lang) => (chinese ? (lang === "en" ? `${BASE}zh/interactive/` : `${BASE}interactive/`) : undefined),
};

// The changelog of an edition: docs/changelog.md, a page of its own outside the
// pipeline. Its entries are `## ` headings that open with a date, the latest
// first; the landing page shows the first date.
function changelog(lang) {
  const base = lang === "en" ? "docs" : `docs/${lang}`;
  const source = readFileSync(join(root, base, "changelog.md"), "utf8");
  const heading = source.match(/^# (.+)$/m)[1];
  const date = source.match(/^## (\d{4} 年 \d{1,2} 月 \d{1,2} 日|[A-Z][a-z]+ \d{1,2}, \d{4})/m)?.[1];
  if (!date || source.search(/^## /m) !== source.indexOf(`## ${date}`)) throw new Error(`${base}/changelog.md: the first entry must open with its date`);
  return { slug: null, title: heading, files: "", date, ...render(source.replace(/^# .+\n/, ""), base, lang, heading) };
}
en.log = changelog("en");
if (zhLog) zh.log = changelog("zh");

const titles = Object.fromEntries(Object.values(notes).map((note) => [note.slug, note.title]));
// The element that a chapter's film is played in.
function screen(slug) {
  const { n, title, next } = about(slug, titles);
  return `<section class="film" data-film="${slug}" data-n="${n}" data-title="${title}" data-next="${next}"><noscript>This chapter has a film, which needs JavaScript.</noscript></section>`;
}

// The interactive figures of a note put in their places. A place before a
// heading is named by the English heading's id; in a Chinese note it is the
// heading at the same place, since the two have the same headings in order.
function placeLabs(note, ed) {
  let html = note.html;
  for (const lab of labs.filter((l) => l.note === note.slug)) {
    let before = lab.before;
    if (before && ed.lang !== "en") {
      const k = notes[note.slug].headings.findIndex((h) => h.id === lab.before);
      before = note.headings[k]?.id;
    }
    const place = lab.after ? new RegExp(`(<figure class="figure" data-figure="${lab.after}"[^>]*>.*?</figure>)`, "s") : new RegExp(`(<h2 id="${before}">)`);
    if (!place.test(html)) throw new Error(`${ed.lang === "en" ? "" : `${ed.lang}/`}${note.slug}: no place for the lab ${lab.name}`);
    html = html.replace(place, lab.after ? `$1\n${section(lab, ed.lang)}` : `${section(lab, ed.lang)}\n$1`);
  }
  return html;
}

for (const note of Object.values(notes)) {
  let html = placeLabs(note, en);
  if (filmed(note.slug)) html = `${screen(note.slug)}\n${html}`; // the film of a chapter is the first thing in its note
  mkdirSync(join(dist, note.slug), { recursive: true });
  writeFileSync(join(dist, note.slug, "index.html"), page({ ...note, html }, en, across.note(note.slug, "en")));
}

const readme = readFileSync(join(root, "README.md"), "utf8");
writeFileSync(join(dist, "index.html"), landing({ readme, english: readme, ed: en, render, labs, section, other: across.landing("en") }));

// Every interactive figure on one page, each with the note it belongs to.
function gallery(ed) {
  const { w } = ed;
  const list = labs.map((lab) => `<p class="kicker"><a href="${ed.page(lab.note)}">${ed.notes[lab.note].n} ${ed.notes[lab.note].title}</a></p>\n${section(lab, ed.lang)}`).join("\n");
  return page({ slug: null, title: w.interactive.title, files: "", html: `<p>${w.interactive.intro}</p>\n${list}`, headings: [] }, ed, across.interactive(ed.lang));
}
mkdirSync(join(dist, "interactive"), { recursive: true });
writeFileSync(join(dist, "interactive", "index.html"), gallery(en));

// Every film on one page, in the order of the pipeline.
const reel = films().map((slug) => `<h2 id="${slug}"><span class="num">${notes[slug].n}</span> <a href="${BASE}${slug}/">${notes[slug].title}</a></h2>\n${screen(slug)}`).join("\n");
mkdirSync(join(dist, "films"), { recursive: true });
writeFileSync(join(dist, "films", "index.html"), page({ slug: null, title: "Films", files: "", html: `<p>Every chapter as a film of about a minute, in the order of the pipeline. A film is drawn by the page from the runs logged in the repository, so it can be stopped and moved to any second. The note below each title has the whole chapter. The same films are video files, attached to the <a href="${REPO}/releases">releases on GitHub</a>.</p>\n${reel}`, headings: films().map((slug) => ({ id: slug, text: `${notes[slug].n} ${notes[slug].title}` })) }, en));

mkdirSync(join(dist, "changelog"), { recursive: true });
writeFileSync(join(dist, "changelog", "index.html"), page(en.log, en, zhLog ? `${BASE}zh/changelog/` : undefined));

// The code: one page per Python file, and a list of them all.
const explained = (path) => [...(explains[path] || [])].map((slug) => notes[slug]);
for (const path of files) {
  const source = readFileSync(join(root, path), "utf8");
  const code = highlighter.codeToHtml(source.replace(/\n$/, ""), { lang: "python", themes, defaultColor: false, transformers: [{ line(node, line) { node.properties.id = `L${line}`; } }] });
  mkdirSync(join(dist, "code", path), { recursive: true });
  writeFileSync(join(dist, "code", path, "index.html"), codePage({ path, source, code, notes: explained(path) }, en));
}
writeFileSync(join(dist, "code", "index.html"), codeIndex(files.map((path) => ({ path, source: readFileSync(join(root, path), "utf8"), notes: explained(path) })), en));

const notFound = (ed) => page({ slug: null, title: ed.w.notFound.title, files: "", html: `<p>${ed.w.notFound.body(ed.home)}</p>`, headings: [] }, ed);
writeFileSync(join(dist, "404.html"), notFound(en));

// The Chinese edition, under zh/.
let report = "";
if (chinese) {
  const problems = []; // what keeps the edition from being whole
  for (const note of Object.values(zhNotes)) {
    problems.push(...panel(note));
    mkdirSync(join(dist, "zh", note.slug), { recursive: true });
    writeFileSync(join(dist, "zh", note.slug, "index.html"), page({ ...note, html: placeLabs(note, zh) }, zh, across.note(note.slug, "zh")));
  }
  if (zhLanding) writeFileSync(join(dist, "zh", "index.html"), landing({ readme: readFileSync(join(root, "README.zh.md"), "utf8"), english: readme, ed: zh, render, labs, section, other: across.landing("zh") }));
  mkdirSync(join(dist, "zh", "interactive"), { recursive: true });
  writeFileSync(join(dist, "zh", "interactive", "index.html"), gallery(zh));
  writeFileSync(join(dist, "zh", "404.html"), notFound(zh));
  if (zhLog) {
    mkdirSync(join(dist, "zh", "changelog"), { recursive: true });
    writeFileSync(join(dist, "zh", "changelog", "index.html"), page(zh.log, zh, `${BASE}changelog/`));
  }

  const untranslated = pages.filter((p) => !translated.has(p.slug)).map((p) => p.slug);
  const missing = [...untranslated.map((slug) => `docs/zh/${slug}.md`), ...(zhLanding ? [] : ["README.zh.md"]), ...(zhLog ? [] : ["docs/zh/changelog.md"]), ...(STRICT_FIGURES ? [...missingFigures].sort().map((name) => `docs/zh/figures/${name}`) : [])];
  if (STRICT && (missing.length || problems.length)) throw new Error(`STRICT_ZH: the Chinese edition is not whole.\n${[...missing.map((m) => `missing ${m}`), ...problems].join("\n")}`);
  report = `Chinese edition: ${translated.size} of ${pages.length} notes${zhLanding ? " and the landing page" : ""}`;
  if (untranslated.length || !zhLanding) report += `; not yet in Chinese, shown in English: ${[...untranslated, ...(zhLanding ? [] : ["README.zh.md"])].join(", ")}`;
  if (missingFigures.size) report += `; English figures in place of Chinese ones: ${[...missingFigures].sort().join(", ")}`;
  if (problems.length) report += `; ${problems.join("; ")}`;
}

// The list of a Chinese note's code under its title says what the English
// one says, in the site's words for its labels (src/words.js, files): one
// label for one label, in the same order.
function panel(note) {
  const labels = (head, colon) => head.split(/\s·\s/).map((part) => part.trim().split(colon)[0].trim());
  const key = Object.fromEntries(Object.entries(WORDS.en.files).map(([k, v]) => [v, k]));
  const want = labels(notes[note.slug].head, ":").map((label) => WORDS.zh.files[key[label]] ?? `(no word for "${label}")`);
  const got = labels(note.head, "：");
  return want.join("/") === got.join("/") ? [] : [`zh/${note.slug}: the list under the title has the labels ${got.join("、")} where the site's words are ${want.join("、")}`];
}

cpSync(join(root, "docs", "figures"), join(dist, "figures"), { recursive: true });
cpSync(join(root, "runs"), join(dist, "runs"), { recursive: true }); // what the interactive figures read
cpSync(join(here, "public"), dist, { recursive: true }); // files served as they are: the tokenizer of stage 1
for (const path of assets) {
  mkdirSync(dirname(join(dist, SHELF, path)), { recursive: true });
  cpSync(join(here, "src", path), join(dist, SHELF, path));
}

console.log(`built ${Object.keys(notes).length} notes, ${films().length} films, ${files.length} code pages and ${labs.length} interactive figures into ${dist}, ${readdirSync(join(dist, "figures")).length} figures`);
if (report) console.log(report);
