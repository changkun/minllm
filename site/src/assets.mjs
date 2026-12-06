// The address of the site's own files: the stylesheet, the page's script
// and the words it writes, the interactive figures and the films. The host serves everything under /assets/ as
// files that never change, to be kept for a year, so the address carries a
// hash of their contents and changes whenever one of them does.

import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { BASE } from "./base.mjs";

const src = dirname(fileURLToPath(import.meta.url));

// What is served, by its path below the address.
const files = (dir) => readdirSync(join(src, dir)).sort().map((name) => `${dir}/${name}`);
export const assets = ["style.css", "site.js", "words.js", ...files("labs"), ...files("films")];

const hash = createHash("sha256");
for (const path of assets) hash.update(path).update(readFileSync(join(src, path)));
// Where the files are below the site's root, and their address. labs/kit.js
// counts on this depth to find the root from its own address.
export const SHELF = `assets/${hash.digest("hex").slice(0, 10)}`;
export const ASSETS = `${BASE}${SHELF}`;
