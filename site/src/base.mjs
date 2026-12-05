// Where the site is served. At minllm.latere.site it is the root of its
// domain; at changkun.de/minllm/ it is a path below another one. SITE_BASE
// names that path, "/" when it is not given, and every address the build
// writes into a page starts with it. The scripts find the same place from
// their own address (labs/kit.js), so nothing of it is written for them.

const path = (process.env.SITE_BASE || "/").replace(/^\/+|\/+$/g, "");
export const BASE = path ? `/${path}/` : "/";
