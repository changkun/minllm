// The landing page: what the repository is, the pipeline as a map, and the
// README's own tables of what gets built and what came out. The Chinese
// landing page is drawn the same way from README.zh.md.

import { BASE } from "./base.mjs";
import { byline, LATERE, shell } from "./layout.mjs";
import { REPO, phases, stages } from "./structure.mjs";

// The sections of the README by their headings, in order.
function sections(readme) {
  const parts = {};
  const order = [];
  let name = "intro";
  for (const line of readme.split("\n")) {
    const heading = line.match(/^## (.+)$/);
    if (heading) order.push((name = heading[1]));
    else parts[name] = (parts[name] || "") + line + "\n";
  }
  return { parts, order };
}

// The parts of the README shown below the map: the id of each on the page and
// the heading it has in README.md. README.zh.md has the same sections in the
// same order under its own headings, so a part is found there by its place.
const PARTS = [
  ["stages", "Stages"],
  ["results", "What came out"],
  ["quick-start", "Quick start"],
  ["two-models", "Two models"],
  ["related-work", "Related work"],
];

// The map: two rows of stages by phase, each a link, with the side topics below.
function map(ed) {
  const short = ed.w.short;
  const box = (s) => {
    const leaves = (s.leaves || []).map((l) => `<a class="map-leaf" href="${ed.page(l.slug)}"><span class="num">${l.n}</span> ${short[l.slug]}</a>`).join("");
    return `<li><a class="map-stage" href="${ed.page(s.slug)}"><span class="num">${s.n}</span><span class="map-name">${short[s.slug]}</span></a>${leaves}</li>`;
  };
  const labels = phases.map((p, i) => `<p class="map-label" style="grid-column:${p.from + 1}/${p.to + 1}">${ed.w.phases[i]}</p>`).join("");
  return `<div class="map-labels">${labels}</div><ol class="map-row">${stages.map(box).join("")}</ol>`;
}

// readme: README.md or README.zh.md; english: README.md, whose headings name
// the parts. render: a function of the build, (markdown, directory, lang) to
// { html }. section: the element of an interactive figure, as the notes have
// it. other: the address of the landing page of the other edition, if any.
export function landing({ readme, english, ed, render, labs, section, other }) {
  const { w } = ed;
  const file = ed.lang === "en" ? "README.md" : "README.zh.md";
  const { parts: s } = sections(readme);
  const { order } = sections(english);
  const { order: mine } = sections(readme);
  if (mine.length !== order.length) throw new Error(`${file}: ${mine.length} sections where README.md has ${order.length}`);
  const part = (heading) => s[mine[order.indexOf(heading)]];
  // The README opens with the book's name as its heading and the subtitle as
  // the line below it; the two paragraphs after them are the introduction.
  const name = s.intro.match(/^# (.+)$/m)[1];
  const [subtitle, ...intro] = s.intro.split("\n\n").filter((p) => p.trim() && !p.startsWith("#") && !p.startsWith("!["));
  if (name !== ed.book || subtitle.trim() !== w.subtitle) throw new Error(`${file}: the first heading is the book's name and the line below it the subtitle, as src/words.js has them: "${ed.book}" and "${w.subtitle}"`);
  const prose = PARTS.map(([id, heading], i) => `<h2 id="${id}">${w.landing.parts[i]}</h2>\n${render(part(heading).replace(/^### /gm, "### "), "", ed.lang).html}`).join("\n");
  const body = `<main class="landing">
<section class="hero">
<h1>${name}</h1>
<p class="subtitle">${subtitle.trim()}</p>
<p class="byline">${byline(ed)}</p>
${render(intro.slice(0, 2).join("\n\n"), "", ed.lang).html}
<p class="hero-actions"><a class="button primary" href="${ed.page(stages[0].slug)}">${w.landing.start}</a>${w.landing.films ? ` <a class="button" href="${BASE}films/">${w.landing.films}</a>` : ""} <a class="button" href="#try-generate">${w.landing.run}</a> <a class="button" href="${BASE}code/">${w.landing.code}</a> <a class="button" href="${REPO}">${w.landing.repo}</a></p>
${ed.log ? `<p class="updated"><a href="${ed.root}changelog/"><span>${ed.log.title}</span> ${w.landing.updated(ed.log.date)}</a></p>\n` : ""}</section>
<section class="map" aria-label="${w.header.pipeline}">
${map(ed)}
<p class="map-note">${w.landing.mapNote}</p>
</section>
<section class="landing-lab">
<p class="map-note">${w.landing.labNote}</p>
${section(labs.find((lab) => lab.name === "generate"), ed.lang)}
</section>
<section class="tries" aria-label="${w.landing.tries}">
<p class="tries-title">${w.landing.triesTitle}</p>
${labs.map((lab) => `<a class="button" href="${ed.page(lab.note)}#try-${lab.name}"><span class="num">${ed.notes[lab.note].n}</span> ${lab.title[ed.lang]}</a>`).join("\n")}
<a class="button" href="${ed.root}interactive/">${w.landing.all}</a>
</section>
<section class="prose landing-prose">
${prose}
</section>
</main>`;
  return shell({ title: w.landing.title(name, subtitle.trim()), description: w.landing.description, current: null, body, ed, other });
}
