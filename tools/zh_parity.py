#!/usr/bin/env python3
"""Hold a page of the Chinese edition of minllm to the structure of its English original.

    python3 tools/zh_parity.py 02a-moe.md                docs/02a-moe.md against docs/zh/02a-moe.md
    python3 tools/zh_parity.py README                    README.md against README.zh.md
    python3 tools/zh_parity.py --all                     every page that has a translation
    python3 tools/zh_parity.py 02a-moe.md --zh FILE      read the Chinese page from FILE (a draft, say),
                                                         but resolve its links as if it were docs/zh/02a-moe.md
    python3 tools/zh_parity.py --strict-figures ...      a Chinese figure that does not exist yet is an
                                                         error, not a note

A note may be named as 02a-moe.md, 02a-moe, docs/02a-moe.md or docs/zh/02a-moe.md.

Errors (exit status 1):
  - headings: a different number, level or order, or a different leading number ("2a." in
    "# 2a. Mixture of experts");
  - blocks: the sequence of paragraphs, list items, tables, code blocks, images and headings differs
    (the Chinese page has one paragraph for each English one; a list has as many items);
  - code: a fenced or indented code block that differs in anything but a comment. A comment is the
    text after "#" (after "//" in js/ts/go/c), or, in a line with no such mark, the text after a
    run of three or more spaces, which may change only into text that contains Chinese; in a
    block without a language of the landing text (its listing of folders) two spaces are such
    a run, and a line that begins with three or more spaces continues the note of the line above;
  - inline code: a `span` missing or added in a block. One addition is expected: a piece of text the
    model reads or writes, which the English writes in straight quotes in prose (" Tom"), is a code
    span with the same quotes in Chinese (`" Tom"`), because the site's Chinese spacing drops a space
    next to “ or ”;
  - images: one missing or added, or a target that does not lead to the Chinese figure. The Chinese
    edition has its own figures under docs/zh/figures/ with the same file names: a note keeps the
    English target (figures/moe-routing.svg), which from docs/zh/ leads there, and README.zh.md
    writes docs/zh/figures/pipeline.svg where README.md writes docs/figures/pipeline.svg;
  - links: a target that does not lead to the same place. From docs/zh/ a file of the repository
    needs one more "../" (../../scripts/train_moe.py); a link to another note keeps its name
    (04-inference.md) and so leads to the Chinese note; from README.zh.md a note is
    docs/zh/<note>.md and every other file keeps its target. A link to a heading must name the
    anchor that the Chinese heading at the same place produces on GitHub, which is also its id on
    the site. A relative target that exists in neither form is an error;
  - tables: a different number of tables, rows or cells in a row, or a cell holding only data
    (numbers, signs, an identifier such as Qwen2.5-0.5B or 4a, a code span, or nothing) that changed;
  - the list under a note's title (its first paragraph): labels other than the site's Chinese ones
    for the English labels, in the same order (each label as the Chinese table of site/src/words.js
    has it under files, with a full-width colon; the site's build stops on the same fault with
    STRICT_ZH=1);
  - the title of README.zh.md and the line under it: other than the Chinese title and subtitle in
    site/src/words.js (the site's build stops on this too);
  - names: the title of a note (after "N. ") differs from the text of the link to it in the tables
    of README.zh.md.
Notes (status unchanged; read each one):
  - numbers that stand on one side only, block by block ("14 million" and 1400 with the Chinese
    unit of ten thousand are the same number; "ten" against "10" is reported, since words are not
    read as numbers);
  - an image whose alt text has no Chinese; a different count of bold spans in a block;
  - a Chinese figure that does not exist yet (docs/zh/figures/x.svg): an error with --strict-figures;
  - an anchor whose target note is not translated yet.

Standard library only. Adapted from the parity check of the sister book (minterp).
"""
import os
import re
import sys
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
HAN = re.compile('[一-鿿㐀-䶿]')


# ---------------------------------------------------------------- parsing

class Block:
    def __init__(self, kind, line, lines, info=None):
        self.kind = kind          # heading, para, li, table, code, image, quote
        self.line = line          # 1-based line of the first source line
        self.lines = lines        # source lines (for code: the code lines only)
        self.info = info          # code: 'fence <info>' or 'indent'; heading: level

    @property
    def text(self):
        return '\n'.join(self.lines)


FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
HEADING = re.compile(r'^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$')
LIST_ITEM = re.compile(r'^\s*([-*+]|\d+[.)])\s+')
TABLE_LINE = re.compile(r'^ {0,3}\|')
QUOTE_LINE = re.compile(r'^ {0,3}>')
IMAGE_ONLY = re.compile(r'^\s*!\[[^\]]*\]\([^)]*\)\s*$')


def parse(text):
    lines = text.split('\n')
    blocks = []
    i, n = 0, len(lines)
    prev_blank = True
    in_list = False

    def starts_block(ln):
        # As in CommonMark, an ordered item interrupts a paragraph only when it is numbered 1, so a
        # hard-wrapped English line that begins "17. Of the 15 rows" stays in its paragraph.
        m = LIST_ITEM.match(ln)
        item = m and (not m.group(1)[0].isdigit() or m.group(1)[:-1] == '1')
        return (FENCE.match(ln) or HEADING.match(ln) or item
                or TABLE_LINE.match(ln) or QUOTE_LINE.match(ln))

    while i < n:
        ln = lines[i]
        if not ln.strip():
            prev_blank = True
            i += 1
            continue
        m = FENCE.match(ln)
        if m:
            fence, info = m.group(1), m.group(2).strip()
            body, j = [], i + 1
            while j < n:
                c = re.match(r'^ {0,3}(`{3,}|~{3,})\s*$', lines[j])
                if c and c.group(1)[0] == fence[0] and len(c.group(1)) >= len(fence):
                    break
                body.append(lines[j])
                j += 1
            blocks.append(Block('code', i + 1, body, 'fence ' + info))
            i = j + 1
            prev_blank, in_list = False, False
            continue
        indented = ln.startswith('    ') or ln.startswith('\t')
        if indented and prev_blank and not in_list:
            body, j = [], i
            while j < n and (lines[j].startswith('    ') or lines[j].startswith('\t') or not lines[j].strip()):
                body.append(lines[j][4:] if lines[j].startswith('    ') else lines[j][1:] if lines[j].startswith('\t') else '')
                j += 1
            while body and not body[-1].strip():
                body.pop()
            blocks.append(Block('code', i + 1, body, 'indent'))
            i = j
            prev_blank = False
            continue
        m = HEADING.match(ln)
        if m:
            blocks.append(Block('heading', i + 1, [m.group(2)], len(m.group(1))))
            i += 1
            prev_blank, in_list = False, False
            continue
        if TABLE_LINE.match(ln):
            body, j = [], i
            while j < n and TABLE_LINE.match(lines[j]):
                body.append(lines[j])
                j += 1
            blocks.append(Block('table', i + 1, body))
            i = j
            prev_blank, in_list = False, False
            continue
        if QUOTE_LINE.match(ln):
            body, j = [], i
            while j < n and lines[j].strip() and (QUOTE_LINE.match(lines[j]) or not starts_block(lines[j])):
                body.append(lines[j])
                j += 1
            blocks.append(Block('quote', i + 1, body))
            i = j
            prev_blank, in_list = False, False
            continue
        m = LIST_ITEM.match(ln)
        if m and (not indented or in_list):
            body, j = [ln[m.end():]], i + 1
            while j < n:
                nxt = lines[j]
                if not nxt.strip():
                    # A blank line inside an item continues it only if an indented line follows.
                    k = j + 1
                    if k < n and nxt.strip() == '' and (lines[k].startswith('  ') and not LIST_ITEM.match(lines[k])):
                        body.append('')
                        j += 1
                        continue
                    break
                nm = LIST_ITEM.match(nxt)
                if nm and nm.group(1)[0].isdigit() and nm.group(1)[:-1] != '1':
                    # A wrapped line that begins with a number and a stop ("2024) a small layer")
                    # continues the paragraph: an ordered item not numbered 1 starts only as the
                    # next item of an ordered list, at or left of this item's own marker.
                    sibling = m.group(1)[0].isdigit() and len(nxt) - len(nxt.lstrip()) < m.end()
                    if not sibling:
                        nm = None
                if nm or FENCE.match(nxt) or HEADING.match(nxt) or TABLE_LINE.match(nxt):
                    break
                body.append(nxt.strip())
                j += 1
            blocks.append(Block('li', i + 1, body))
            i = j
            prev_blank, in_list = False, True
            continue
        # A paragraph: up to a blank line or the start of another block.
        body, j = [ln], i + 1
        while j < n and lines[j].strip() and not starts_block(lines[j]):
            body.append(lines[j])
            j += 1
        kind = 'image' if len(body) == 1 and IMAGE_ONLY.match(body[0]) else 'para'
        blocks.append(Block(kind, i + 1, body))
        i = j
        prev_blank = False
        if not indented and not ln.startswith(' '):
            in_list = False
    return blocks


# ---------------------------------------------------------------- inline items

CODE_SPAN = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)', re.S)
TARGET = r'((?:[^()\s]|\([^()\s]*\))*)(?:\s+"[^"\n]*")?'
IMAGE = re.compile(r'!\[([^\]]*)\]\(' + TARGET + r'\)')
LINK = re.compile(r'(?<!!)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(' + TARGET + r'\)')
AUTOLINK = re.compile(r'<((?:https?|mailto):[^>\s]+)>')
BARE_URL = re.compile(r'https?://[^\s)）\]>，。；]+')
HTML_TAG = re.compile(r'<[A-Za-z/!?][^<>]*>')
BOLD = re.compile(r'\*\*(?=\S)(.+?)(?<=\S)\*\*', re.S)


def blank(s, a, b):
    return s[:a] + ' ' * (b - a) + s[b:]


def inline_items(text):
    """Code spans, images, links, bold count and numbers of a piece of prose."""
    spans = []
    masked = text
    for m in CODE_SPAN.finditer(text):
        # A span wrapped over two lines reads as one with a space (CommonMark), as it is on one line.
        c = re.sub(r'[ \t]*\n[ \t]*', ' ', m.group(2))
        spans.append(c.strip() if c.strip() else c)
        masked = blank(masked, m.start(), m.end())
    images, links = [], []
    for m in IMAGE.finditer(masked):
        images.append((text[m.start(1):m.end(1)], m.group(2)))
        masked = blank(masked, m.start(), m.end()) if not m.group(1) else blank(masked, m.start(2) - 1, m.end())
        masked = blank(masked, m.start(), m.start(1))
    for m in LINK.finditer(masked):
        links.append((text[m.start(1):m.end(1)], m.group(2)))
        masked = blank(masked, m.end(1), m.end())
        masked = blank(masked, m.start(), m.start(1))
    for m in AUTOLINK.finditer(masked):
        links.append((m.group(1), m.group(1)))
        masked = blank(masked, m.start(), m.end())
    for m in BARE_URL.finditer(masked):
        masked = blank(masked, m.start(), m.end())
    for m in HTML_TAG.finditer(masked):
        masked = blank(masked, m.start(), m.end())
    bold = len(BOLD.findall(masked))
    return spans, images, links, bold, numbers(masked), masked


NUM = re.compile(r'[+\-−]?\d[\d,]*(?:\.\d+)?%?')
SCALE_EN = re.compile(r'\s*(thousand|million|billion|trillion)\b')
SCALE_ZH = re.compile(r'\s*(万|亿)')
FACTOR = {'thousand': 3, 'million': 6, 'billion': 9, 'trillion': 12, '万': 4, '亿': 8}


def numbers(s):
    """Numbers written with digits, as strings; a number with a scale word becomes its value."""
    out = []
    for m in NUM.finditer(s):
        tok, a, b = m.group(0), m.start(), m.end()
        if tok[0] in '+-−':
            before = s[a - 1] if a else ' '
            if before.isalnum() and not before.isdigit():
                continue                      # GPT-2, base-seed1: part of a name
            if before.isdigit():
                tok, a = tok[1:], a + 1        # 2018-2024: a range, not a sign
        before = s[a - 1] if a else ' '
        if re.match(r'[A-Za-z_.]', before) or (before in '-−' and a >= 2 and re.match(r'[A-Za-z]', s[a - 2])):
            continue
        after = s[b] if b < len(s) else ' '
        if re.match(r'[A-Za-z_]', after):
            continue                          # 0.5B, 14M, 4o: labels
        tok = tok.rstrip(',')
        if tok.endswith('.'):
            tok = tok[:-1]
        if not tok.strip('+-−'):
            continue
        sc = None
        if not tok.endswith('%'):
            m2 = SCALE_EN.match(s, b) or SCALE_ZH.match(s, b)
            if m2:
                sc = FACTOR[m2.group(1)]
        if sc is not None:
            try:
                sign = tok[0] if tok[0] in '+-−' else ''
                v = Decimal(tok.lstrip('+-−').replace(',', '')) * (Decimal(10) ** sc)
                v = v.quantize(Decimal(1)) if v == v.to_integral_value() else v.normalize()
                tok = f'{sign}{v:f}'
            except InvalidOperation:
                pass
        else:
            tok = tok.replace(',', '')
        out.append(tok)
    return out


# ---------------------------------------------------------------- headings and anchors

def github_slug(text):
    """The anchor GitHub gives a heading (github-slugger): lower case, punctuation removed, spaces to '-'.
    The site gives a Chinese heading the same id (githubSlug in site/src/zh.mjs)."""
    t = CODE_SPAN.sub(lambda m: m.group(2), text)
    t = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', t)
    t = re.sub(r'<[^>]+>', '', t).lower()
    keep = []
    for ch in t:
        cat = unicodedata.category(ch)
        if ch in ' -_' or cat[0] in 'LMN' or cat == 'Pc':
            keep.append(ch)
    return ''.join(keep).replace(' ', '-')


def anchors(blocks, slug=github_slug):
    """Anchor of every heading in order, with GitHub's -1, -2 for repeats."""
    seen, out = Counter(), []
    for b in blocks:
        if b.kind != 'heading':
            continue
        s = slug(b.lines[0])
        k = f'{s}-{seen[s]}' if seen[s] else s
        seen[s] += 1
        out.append(k)
    return out


# ---------------------------------------------------------------- pages

class Page:
    def __init__(self, rel, path=None):
        self.rel = rel                                   # repository-relative logical path
        self.path = path or os.path.join(ROOT, rel)      # where the text is read from
        with open(self.path, encoding='utf8') as f:
            self.text = f.read()
        self.blocks = parse(self.text)
        self.headings = [b for b in self.blocks if b.kind == 'heading']


_page_cache = {}


def page_at(rel):
    if rel not in _page_cache:
        p = os.path.join(ROOT, rel)
        _page_cache[rel] = Page(rel) if os.path.exists(p) else None
    return _page_cache[rel]


def notes():
    d = os.path.join(ROOT, 'docs')
    return sorted(f for f in os.listdir(d) if re.match(r'\d\d[a-z]?-.*\.md$', f))


def is_note(rel):
    return rel.startswith('docs/') and rel.count('/') == 1 and os.path.basename(rel) in notes()


def zh_of(rel):
    if is_note(rel):
        return 'docs/zh/' + os.path.basename(rel)
    if rel == 'README.md':
        return 'README.zh.md'
    return rel


# ---------------------------------------------------------------- comparison

class Report:
    def __init__(self, en, zh):
        self.en, self.zh = en, zh
        self.errors, self.notes = [], []

    def error(self, zl, el, msg):
        self.errors.append((zl or 0, el or 0, msg))

    def note(self, zl, el, msg):
        self.notes.append((zl or 0, el or 0, msg))

    def print(self):
        def fmt(kind, zl, el, msg):
            where = f'{self.zh.rel}:{zl}' if zl else self.zh.rel
            ref = f' (en {el})' if el else ''
            return f'{where}{ref}: {kind} {msg}'
        for zl, el, msg in sorted(self.errors):
            print(fmt('ERROR', zl, el, msg))
        for zl, el, msg in sorted(self.notes):
            print(fmt('note', zl, el, msg))


def split_comment(line, lang):
    """(code, comment) of a code line; comment is None when the line has no marked comment."""
    mark = '//' if lang in ('js', 'ts', 'javascript', 'typescript', 'go', 'c', 'cpp', 'c++', 'java', 'rust', 'swift') else '#'
    quote = None
    for k, ch in enumerate(line):
        if quote:
            if ch == quote and line[k - 1] != '\\':
                quote = None
            continue
        if ch in '"\'':
            quote = ch
            continue
        if line.startswith(mark, k) and (k == 0 or line[k - 1] in ' \t'):
            return line[:k], line[k:]
    return line, None


GAP = re.compile(r'(?<=\S)[ \t]{2,}(?=\S)')
LEAD = re.compile(r'^[ \t]{3,}(?=\S)')


def code_line_ok(en, zh, lang, cont=False):
    """cont: the line above carries a note, so a line that begins with a gap continues it."""
    if en == zh:
        return True
    ec, ecom = split_comment(en, lang)
    zc, zcom = split_comment(zh, lang)
    if ecom is not None and zcom is not None and ec == zc:
        return True
    # A note written after a wide gap, with no comment mark: may change only into Chinese text.
    # In a block without a language (a listing of folders) two spaces are a gap as well, and a
    # line that begins with three or more spaces continues the note of the line above it.
    # Without a note above it such a line is code or output and may not change.
    gaps = list(re.finditer(r'(?<=\S)[ \t]{3,}(?=\S)', en)) if lang else list(GAP.finditer(en))
    if cont and not lang and LEAD.match(en):
        gaps.append(LEAD.match(en))
    for m in gaps:
        head = en[:m.end()]
        if zh.startswith(head) and HAN.search(zh[m.end():]):
            return True
    return False


def compare_code(rep, eb, zb):
    if eb.info != zb.info:
        rep.error(zb.line, eb.line, f'code block kind differs: {eb.info!r} against {zb.info!r}')
    lang = eb.info.split(' ', 1)[1].split()[0].lower() if eb.info.startswith('fence ') and eb.info[6:].strip() else ''
    if len(eb.lines) != len(zb.lines):
        rep.error(zb.line, eb.line, f'code block has {len(zb.lines)} lines, the original {len(eb.lines)}')
    off_z = zb.line + (1 if zb.info.startswith('fence') else 0)
    off_e = eb.line + (1 if eb.info.startswith('fence') else 0)
    # Only the landing text has a listing of folders. In a note a block without a language is
    # the output of a program, whose columns are also set apart by two spaces: it stays as it is.
    listing = not lang and rep.zh.rel == 'README.zh.md'
    note = False
    for k, (el, zl) in enumerate(zip(eb.lines, zb.lines)):
        # 'text' stands for a block without a language that is no listing: the rule of a block
        # with a language applies to it (a gap of three spaces, the comment mark "#").
        if not (code_line_ok(el, zl, '', note) if listing else code_line_ok(el, zl, lang or 'text', False)):
            rep.error(off_z + k, off_e + k, f'code line differs outside a comment:\n      en: {el}\n      zh: {zl}')
        note = listing and bool(GAP.search(el) or (note and LEAD.match(el)))


def table_rows(block):
    rows = []
    for ln in block.lines:
        s = CODE_SPAN.sub(lambda m: m.group(0).replace('|', '\0'), ln.strip())
        s = s.replace('\\|', '\0')
        if s.startswith('|'):
            s = s[1:]
        if s.endswith('|'):
            s = s[:-1]
        rows.append([c.replace('\0', '|').strip() for c in s.split('|')])
    return rows


# A cell that holds only data: numbers and signs, a code span, nothing, or identifiers that contain a
# digit and no space (seed0, L5.H3, Qwen2.5-0.5B-Instruct, 6.5), alone or separated by commas.
IDENT = r'[A-Za-z_.\-+]*\d[\w.\-+]*'
DATA_CELL = re.compile(r'[\s\d.,%+\-−–±×/:()]*|`[^`]*`|' + IDENT + r'(?:\s*[/,]\s*' + IDENT + r')*')


def compare_table(rep, eb, zb):
    er, zr = table_rows(eb), table_rows(zb)
    if len(er) != len(zr):
        rep.error(zb.line, eb.line, f'table has {len(zr)} rows, the original {len(er)}')
    for k, (ec, zc) in enumerate(zip(er, zr)):
        if len(ec) != len(zc):
            rep.error(zb.line + k, eb.line + k, f'table row has {len(zc)} cells, the original {len(ec)}')
            continue
        for e, z in zip(ec, zc):
            if DATA_CELL.fullmatch(e) and e != z:
                rep.error(zb.line + k, eb.line + k, f'data cell changed: {e!r} became {z!r}')


def split_target(t):
    if '#' in t:
        p, f = t.split('#', 1)
        return p, f
    return t, None


def has_scheme(t):
    return bool(re.match(r'[A-Za-z][A-Za-z0-9+.-]*:', t)) or t.startswith('/')


def resolve(base_rel, path):
    trailing = path.endswith('/')
    r = os.path.normpath(os.path.join(os.path.dirname(base_rel), path)).replace(os.sep, '/')
    return r + ('/' if trailing and not r.endswith('/') else '')


def heading_index(page, frag):
    for k, a in enumerate(anchors(page.blocks)):
        if a == frag:
            return k
    return None


def expected_link(rep, en_target, zh_target, zl, el, what='link'):
    """Check that zh_target leads where en_target leads, as the Chinese page should."""
    en, zh = rep.en, rep.zh
    if has_scheme(en_target):
        if zh_target != en_target:
            rep.error(zl, el, f'{what} target changed: {en_target} became {zh_target}')
        return
    ep, ef = split_target(en_target)
    zp, zf = split_target(zh_target)
    if has_scheme(zh_target):
        rep.error(zl, el, f'{what} target {en_target} became {zh_target}')
        return
    # The page the link leads to, in each edition.
    if ep == '':
        en_dest, want = en.rel, zh.rel
        en_page, zh_page = en, zh
    else:
        en_dest = resolve(en.rel, ep)
        want = zh_of(en_dest.rstrip('/')) + ('/' if en_dest.endswith('/') else '')
        en_page = page_at(en_dest) if en_dest.endswith('.md') else None
        zh_page = page_at(want) if want.endswith('.md') else None
    got = zh.rel if zp == '' else resolve(zh.rel, zp)
    if got != want:
        hint = os.path.relpath(os.path.join(ROOT, want.rstrip('/')), os.path.join(ROOT, os.path.dirname(zh.rel))).replace(os.sep, '/')
        hint += '/' if want.endswith('/') else ''
        rep.error(zl, el, f'{what} target {zh_target!r} leads to {got}; the original leads to {en_dest}, '
                          f'so the Chinese page should write {hint!r}')
        return
    if zp != '' and not os.path.exists(os.path.join(ROOT, got.rstrip('/'))):
        if is_note('docs/' + os.path.basename(got)) and got.startswith('docs/zh/'):
            rep.note(zl, el, f'{what} target {zh_target} is a note not translated yet (the site shows the English one)')
        else:
            rep.error(zl, el, f'{what} target {zh_target} does not exist ({got})')
    # The anchor.
    if ef is None:
        if zf is not None:
            rep.error(zl, el, f'{what} target {zh_target} has an anchor the original lacks')
        return
    if en_page is None:
        if zf != ef:
            rep.error(zl, el, f'{what} anchor #{ef} became #{zf}')
        return
    k = heading_index(en_page, ef)
    if k is None:
        rep.note(zl, el, f'the original anchor #{ef} names no heading of {en_page.rel}')
        return
    if zh_page is None:
        rep.note(zl, el, f'anchor #{zf} cannot be checked: {want} is not translated yet '
                         f'(it must become the anchor of heading {k + 1} of that note)')
        return
    zanchors = anchors(zh_page.blocks)
    if k >= len(zanchors):
        rep.error(zl, el, f'{want} has no heading {k + 1} for the anchor #{zf}')
        return
    if zf != zanchors[k]:
        rep.error(zl, el, f'anchor #{zf} should be #{zanchors[k]}, the anchor of the heading '
                          f'"{zh_page.headings[k].lines[0]}" that stands where "{en_page.headings[k].lines[0]}" stands')


STRICT_FIGURES = False   # set by --strict-figures


def expected_image(rep, en_target, zh_target, zl, el):
    """An image leads to the Chinese figure of the same name, in docs/zh/figures/: a note keeps the
    English target string, and README.zh.md puts zh/ after docs/. It must name an existing file."""
    want = en_target
    if rep.zh.rel == 'README.zh.md' and en_target.startswith('docs/figures/'):
        want = 'docs/zh/' + en_target[len('docs/'):]
    if zh_target != want:
        rep.error(zl, el, f'image target {zh_target!r} should be {want!r}, which leads to the Chinese figure '
                          f'of the same name (the original has {en_target!r})')
        return
    if has_scheme(zh_target):
        return
    zp, _ = split_target(zh_target)
    got = resolve(rep.zh.rel, zp)
    if not os.path.exists(os.path.join(ROOT, got)):
        msg = f'figure {got} does not exist yet'
        if STRICT_FIGURES:
            rep.error(zl, el, msg)
        else:
            rep.note(zl, el, msg + ' (an error with --strict-figures)')


def compare_inline(rep, eb, zb):
    es, ei, el_, ebold, en_nums, en_prose = inline_items(eb.text)
    zs, zi, zl_, zbold, zh_nums, _ = inline_items(zb.text)
    zl, el = zb.line, eb.line
    # Code spans: the same multiset. A piece of text the model reads or writes, which the English
    # writes in straight quotes in prose (" Tom"), is written as a code span with the same quotes in
    # Chinese (`" Tom"`): the site's Chinese spacing would drop the space after a full-width quote.
    ce, cz = Counter(es), Counter(zs)
    en_flat = re.sub(r'[ \t]*\n[ \t]*', ' ', en_prose)
    for s in list(cz):
        if re.fullmatch(r'"[^"`]*"', s) and s not in ce:
            k = min(cz[s], en_flat.count(s))
            if k:
                cz[s] -= k
                en_flat = en_flat.replace(s, ' ' * len(s), k)
    cz += Counter()
    en_nums = numbers(en_flat)
    for s in (ce - cz):
        rep.error(zl, el, f'code span `{s}` missing ({(ce - cz)[s]}x)')
    for s in (cz - ce):
        rep.error(zl, el, f'code span `{s}` added ({(cz - ce)[s]}x)')
    # Images, in order.
    if len(ei) != len(zi):
        rep.error(zl, el, f'{len(zi)} images, the original {len(ei)}')
    for (ealt, et), (zalt, zt) in zip(ei, zi):
        expected_image(rep, et, zt, zl, el)
        if not HAN.search(zalt):
            rep.note(zl, el, f'image alt text has no Chinese: {zalt!r}')
    # Links: the same targets, in any order within the block.
    if len(el_) != len(zl_):
        rep.error(zl, el, f'{len(zl_)} links, the original {len(el_)}')
    pending = list(zl_)
    for etext, et in el_:
        match = None
        for k, (ztext, zt) in enumerate(pending):
            if link_equivalent(rep, et, zt):
                match = k
                break
        if match is None:
            # Report against the link at the same place, or as missing.
            idx = el_.index((etext, et))
            if idx < len(zl_):
                expected_link(rep, et, zl_[idx][1], zl, el)
            else:
                rep.error(zl, el, f'link to {et} missing')
        else:
            expected_link(rep, et, pending[match][1], zl, el)
            pending.pop(match)
    # Bold spans.
    if ebold != zbold:
        rep.note(zl, el, f'{zbold} bold spans, the original {ebold}')
    # Numbers.
    ne, nz = Counter(en_nums), Counter(zh_nums)
    only_en = sorted((ne - nz).elements())
    only_zh = sorted((nz - ne).elements())
    if only_en:
        rep.note(zl, el, 'numbers only in the original: ' + ', '.join(only_en))
    if only_zh:
        rep.note(zl, el, 'numbers only in the Chinese: ' + ', '.join(only_zh))


def link_equivalent(rep, et, zt):
    probe = Report(rep.en, rep.zh)
    expected_link(probe, et, zt, 0, 0)
    return not probe.errors


def comment_text(block):
    """Comments of a code block, where numbers may stand."""
    lang = block.info.split(' ', 1)[1].split()[0].lower() if block.info.startswith('fence ') and block.info[6:].strip() else ''
    out = []
    for ln in block.lines:
        _, com = split_comment(ln, lang)
        if com:
            out.append(com)
    return ' '.join(out)


def compare(en, zh):
    rep = Report(en, zh)
    # Headings.
    eh, zh_h = en.headings, zh.headings
    if len(eh) != len(zh_h):
        rep.error(None, None, f'{len(zh_h)} headings, the original {len(eh)}')
    for e, z in zip(eh, zh_h):
        if e.info != z.info:
            rep.error(z.line, e.line, f'heading level {z.info}, the original {e.info}: "{z.lines[0]}" / "{e.lines[0]}"')
        en_num = re.match(r'(\d+[a-z]?(?:\.\d+)*)\.?\s', e.lines[0])
        zh_num = re.match(r'(\d+[a-z]?(?:\.\d+)*)\.?\s', z.lines[0])
        if (en_num and en_num.group(0).strip()) != (zh_num and zh_num.group(0).strip()):
            rep.error(z.line, e.line, f'heading number differs: "{z.lines[0]}" / "{e.lines[0]}"')
    # Blocks.
    ek = [b.kind for b in en.blocks]
    zk = [b.kind for b in zh.blocks]
    aligned = ek == zk
    if not aligned:
        k = next((k for k, (a, b) in enumerate(zip(ek, zk)) if a != b), min(len(ek), len(zk)))
        eb = en.blocks[k] if k < len(en.blocks) else None
        zb = zh.blocks[k] if k < len(zh.blocks) else None
        rep.error(zb.line if zb else None, eb.line if eb else None,
                  f'block structure differs ({len(zk)} blocks, the original {len(ek)}); first difference at block {k + 1}: '
                  f'{zb.kind if zb else "end of page"} where the original has {eb.kind if eb else "the end of the page"}'
                  + (f' («{eb.lines[0][:50]}»)' if eb and eb.lines else ''))
    # Code blocks, in order.
    ec = [b for b in en.blocks if b.kind == 'code']
    zc = [b for b in zh.blocks if b.kind == 'code']
    if len(ec) != len(zc):
        rep.error(None, None, f'{len(zc)} code blocks, the original {len(ec)}')
    for e, z in zip(ec, zc):
        compare_code(rep, e, z)
    # Tables, in order.
    et = [b for b in en.blocks if b.kind == 'table']
    zt = [b for b in zh.blocks if b.kind == 'table']
    if len(et) != len(zt):
        rep.error(None, None, f'{len(zt)} tables, the original {len(et)}')
    for e, z in zip(et, zt):
        compare_table(rep, e, z)
    # Inline items, block by block when the blocks line up, else over the whole page.
    prose = ('heading', 'para', 'li', 'table', 'image', 'quote')
    if aligned:
        for e, z in zip(en.blocks, zh.blocks):
            if e.kind in prose:
                compare_inline(rep, e, z)
            elif e.kind == 'code':
                ne, nz = Counter(numbers(comment_text(e))), Counter(numbers(comment_text(z)))
                if ne != nz:
                    only_en = sorted((ne - nz).elements())
                    only_zh = sorted((nz - ne).elements())
                    msg = []
                    if only_en:
                        msg.append('only in the original: ' + ', '.join(only_en))
                    if only_zh:
                        msg.append('only in the Chinese: ' + ', '.join(only_zh))
                    rep.note(z.line, e.line, 'numbers in code comments ' + '; '.join(msg))
    else:
        whole_e = Block('para', 1, [b.text for b in en.blocks if b.kind in prose])
        whole_z = Block('para', 1, [b.text for b in zh.blocks if b.kind in prose])
        compare_inline(rep, whole_e, whole_z)
    check_step_names(rep)
    if rep.zh.rel.startswith('docs/zh/'):
        check_panel(rep)
    else:
        check_title(rep)
    return rep


# The site's words (site/src/words.js), read from the module so that they are written in one place.
def site_words(key):
    """The value of `key` in the English table and in the Chinese one, as source text."""
    with open(os.path.join(ROOT, 'site', 'src', 'words.js'), encoding='utf8') as f:
        src = f.read()
    zh_at = src.index('\n  zh: {')
    pattern = re.compile(r'^\s+' + key + r': (.+?),?$', re.M)
    return pattern.search(src[:zh_at]).group(1), pattern.search(src, zh_at).group(1)


def check_panel(rep):
    """The list under a note's title: each English label in the site's Chinese words, in order."""
    en_files, zh_files = (dict(re.findall(r'(\w+): "([^"]*)"', v)) for v in site_words('files'))
    label = {en_files[k]: zh_files[k] for k in en_files}
    eb = next((b for b in rep.en.blocks if b.kind != 'heading'), None)
    zb = next((b for b in rep.zh.blocks if b.kind != 'heading'), None)
    if eb is None or zb is None:
        return
    flat = lambda b: re.sub(r'\s*\n\s*', ' ', b.text)
    want = [label.get(part.split(':')[0].strip(), f'(no Chinese label for {part.split(":")[0].strip()!r})')
            for part in re.split(r'\s·\s', flat(eb))]
    got = [part.split('：')[0].strip() for part in re.split(r'\s·\s', flat(zb))]
    if want != got:
        rep.error(zb.line, eb.line, f'the list under the title has the labels {"、".join(got)}; the site\'s words '
                                    f'are {"、".join(want)}, each followed by a full-width colon and the parts '
                                    f'separated by " · "')


def check_title(rep):
    """README.zh.md opens with the book's Chinese title and the subtitle under it, as words.js has them."""
    title_src, subtitle_src = site_words('title')[1], site_words('subtitle')[1]
    space = site_words('space')[1].strip('"')
    title = space.join(re.findall(r'"([^"]*)"', title_src))
    subtitle = subtitle_src.strip('"')
    heads = [b for b in rep.zh.blocks if b.kind != 'image'][:2]
    if len(heads) < 2 or heads[0].kind != 'heading' or heads[0].lines[0] != title or heads[1].text.strip() != subtitle:
        rep.error(heads[0].line if heads else None, None,
                  f'README.zh.md opens with "# {title}" and the line "{subtitle}" (site/src/words.js)')


def check_step_names(rep):
    """A note's name is one string: its title after "N. " and the text of the link to it in the tables
    of README.zh.md (a link in prose, to "stage 7" say, may say something else)."""
    readme = page_at('README.zh.md') if rep.zh.rel != 'README.zh.md' else rep.zh
    if readme is None:
        return
    names = {}
    for b in readme.blocks:
        if b.kind != 'table':
            continue
        for text, target in inline_items(b.text)[2]:
            p, _ = split_target(target)
            if p.startswith('docs/zh/') and p.endswith('.md'):
                names[p] = (text, b.line)
    if rep.zh.rel.startswith('docs/zh/'):
        targets = [rep.zh.rel]
    else:
        targets = sorted(names)
    for t in targets:
        if t not in names:
            continue
        note = rep.zh if t == rep.zh.rel else page_at(t)
        if note is None or not note.headings:
            continue
        title = note.headings[0].lines[0]
        name = re.sub(r'^\d+[a-z]?\.\s*', '', title)
        text, line = names[t]
        if text != name:
            rep.error(note.headings[0].line if note is rep.zh else line, None,
                      f'name differs: the title of {t} says "{name}", README.zh.md links it as "{text}"')


# ---------------------------------------------------------------- main

def pair_for(arg):
    a = arg.strip()
    if a.upper().startswith('README'):
        return 'README.md', 'README.zh.md'
    base = os.path.basename(a)
    if not base.endswith('.md'):
        base += '.md'
    return 'docs/' + base, 'docs/zh/' + base


def main(argv):
    global STRICT_FIGURES
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    pairs, override = [], None
    it = iter(argv)
    for a in it:
        if a == '--all':
            pairs += [('docs/' + f, 'docs/zh/' + f) for f in notes() if os.path.exists(os.path.join(ROOT, 'docs/zh', f))]
            if os.path.exists(os.path.join(ROOT, 'README.zh.md')):
                pairs.append(('README.md', 'README.zh.md'))
        elif a == '--zh':
            override = next(it)
        elif a == '--strict-figures':
            STRICT_FIGURES = True
        else:
            pairs.append(pair_for(a))
    if override and len(pairs) != 1:
        print('--zh takes exactly one page', file=sys.stderr)
        return 2
    n_err = n_note = 0
    for en_rel, zh_rel in pairs:
        zh_path = os.path.abspath(override) if override else os.path.join(ROOT, zh_rel)
        if not os.path.exists(zh_path):
            print(f'{zh_rel}: ERROR no such page')
            n_err += 1
            continue
        en = Page(en_rel)
        zh = Page(zh_rel, zh_path)
        if override:
            _page_cache[zh_rel] = zh
        rep = compare(en, zh)
        rep.print()
        n_err += len(rep.errors)
        n_note += len(rep.notes)
        print(f'{zh_rel} against {en_rel}: {len(rep.errors)} errors, {len(rep.notes)} notes', file=sys.stderr)
    return 1 if n_err else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
