// B4.4 (L3) — defence in depth for the report view. The server sends `Content-Security-Policy: default-src 'none'` with the report, but the app
// opens it as a blob: URL of ITS OWN origin and a blob does not carry response headers. So, before the page is shown, the client
//  1. parses it with the BROWSER's own HTML parser in an inert context (DOMParser "text/html": nothing runs there) and walks the tree against an
//     allow-list of elements and attributes taken from what the real reports emit (reporting/htmlkit.py, svg.py); anything else is refused: unknown
//     element, unknown attribute (so every on* handler, style=, src=, srcdoc, action, formaction, background, ping, xlink:href...), http-equiv,
//     an href that is not an in-page "#fragment" (judged AFTER the parser decoded entities), CSS with url( / @import / expression( / a backslash /
//     any at-rule but @page and @media, a document that is not <!doctype html>, a tree that is not html > head, body;
//  2. puts the same policy at the very start of <head> as a <meta http-equiv="Content-Security-Policy"> and parses the SHOWN copy again to prove the
//     meta really is the first element of <head> (a "<head>" inside a comment or an attribute would fool a text search) and that the copy passes the
//     same walk;
//  3. fails CLOSED: with no DOMParser (or a parser that throws) nothing is shown. Saving the server's bytes still works.
// What the shown copy is: the server's body plus ONE added meta line. The file that is SAVED is the server's bytes untouched, so its SHA-256
// (X-Report-Sha256, over the deterministic body) can still be checked. Not covered: the shown document keeps the app's origin (a meta policy cannot
// carry `sandbox`), so it relies on the browser honouring the meta policy; and this module's parser-level behaviour is only exercised against a real
// browser parser by hand (the unit tests have no DOM: they feed the tree walk hand-built trees and a small strict test parser).

export const REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";

const META = `<meta http-equiv="Content-Security-Policy" content="${REPORT_CSP}">`;

// ---- the tree walk (pure, over a minimal node interface) -----------------------------------------------------------------------

export interface DomLike {
  nodeType: number;
  nodeName?: string;
  tagName?: string;
  attributes?: ArrayLike<{ name: string; value: string }> | null;
  childNodes?: ArrayLike<DomLike> | null;
  textContent?: string | null;
}

const ELEMENT = 1, TEXT = 3, COMMENT = 8;
const MAX_DEPTH = 64;

const HTML_ELEMENTS = new Set([
  "html", "head", "body", "meta", "title", "style", "main", "header", "nav", "section", "footer", "figure", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6",
  "p", "div", "span", "ul", "ol", "li", "table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "code", "pre", "b", "strong", "em", "i", "br", "a",
]);
const SVG_ELEMENTS = new Set(["svg", "desc", "line", "path", "text"]);   // `title` is both: see context rules

const GLOBAL_ATTRS = new Set(["class", "id"]);
const ELEMENT_ATTRS: Record<string, string[]> = {
  html: ["lang"], meta: ["charset", "name", "content"], a: ["href"], th: ["colspan", "rowspan", "scope"], td: ["colspan", "rowspan"],
  svg: ["viewbox", "role", "aria-labelledby"], text: ["x", "y", "text-anchor"], line: ["x1", "y1", "x2", "y2"], path: ["d"],
};

const NUM = /^-?\d+(\.\d+)?(e-?\d+)?$/i;
const VALUE: Record<string, RegExp> = {
  class: /^[\w\s-]*$/, id: /^[\w:.-]+$/, lang: /^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$/, viewbox: /^[-\d.\s]+$/, role: /^img$/, "aria-labelledby": /^[\w:.\s-]+$/,
  x: NUM, y: NUM, x1: NUM, y1: NUM, x2: NUM, y2: NUM, d: /^[MLHVZCSQTAmlhvzcsqta0-9eE.,\s-]*$/, "text-anchor": /^(start|middle|end)$/,
  colspan: /^\d{1,3}$/, rowspan: /^\d{1,3}$/, scope: /^(row|col|rowgroup|colgroup)$/,
};

type Check = { ok: true } | { ok: false; problem: string };
const refuse = (problem: string): Check => ({ ok: false, problem });

/** CSS of the report: no url(, @import, expression(, backslash (escapes), at-rule other than @page / @media, binding / behaviour hooks. */
export function cssProblem(css: string): string | null {
  const text = css.replace(/\/\*[\s\S]*?\*\//g, "");   // comments (the real reports have none; an unterminated one is caught below)
  if (text.includes("/*")) return "comentário CSS aberto";
  if (css.includes("\\")) return "escape em CSS";
  const low = text.toLowerCase().replace(/\s+/g, "");
  for (const bad of ["url(", "image-set(", "image(", "src(", "expression(", "-moz-binding", "behavior:", "javascript:", "@import", "<", "&#"]) if (low.includes(bad)) return `CSS com ${bad}`;
  for (const m of text.matchAll(/@([a-z-]+)/gi)) if (!["page", "media"].includes(m[1].toLowerCase())) return `regra @${m[1]}`;
  return null;
}

function attrs(n: DomLike): Array<{ name: string; value: string }> {
  return Array.from(n.attributes ?? [], (a) => ({ name: a.name.toLowerCase(), value: a.value }));
}

function checkElement(n: DomLike, name: string, ancestors: string[]): Check {
  const parent = ancestors[ancestors.length - 1] ?? "";
  const inSvg = ancestors.includes("svg");
  // names: html names outside svg, svg names inside (an svg `a`/`title`/`style` keep their html name and the rules below)
  const known = inSvg ? SVG_ELEMENTS.has(name) || name === "title" || name === "a" : HTML_ELEMENTS.has(name) || name === "svg";
  if (!known) return refuse(`elemento <${name}>`);
  if (name === "html" && ancestors.length) return refuse("<html> fora da raiz");
  if ((name === "head" || name === "body") && parent !== "html") return refuse(`<${name}> fora do <html>`);
  if (name === "meta" && parent !== "head") return refuse("<meta> fora do <head>");
  if (name === "style" && parent !== "head") return refuse("<style> fora do <head>");
  if (name === "title" && parent !== "head" && !inSvg) return refuse("<title> fora do <head>");
  if (name === "svg" && ancestors.includes("head")) return refuse("<svg> no <head>");
  const allowed = new Set([...GLOBAL_ATTRS, ...(ELEMENT_ATTRS[name] ?? [])]);
  const list = attrs(n);
  for (const a of list) {
    if (a.name.startsWith("on")) return refuse(`atributo de evento ${a.name}`);
    if (a.name === "http-equiv") return refuse("meta http-equiv");
    if (!allowed.has(a.name)) return refuse(`atributo ${a.name} em <${name}>`);
    const re = VALUE[a.name];
    if (re && !re.test(a.value)) return refuse(`valor de ${a.name} em <${name}>`);
  }
  if (name === "a") {
    const href = list.find((a) => a.name === "href");
    if (!href || !href.value.trim().startsWith("#")) return refuse("link que não é âncora da própria página");
  }
  if (name === "meta") {
    const get = (k: string) => list.find((a) => a.name === k)?.value;
    const charset = get("charset");
    const ok = list.length === 1 && charset !== undefined ? charset.toLowerCase() === "utf-8"
      : list.length === 2 && ["viewport", "robots"].includes(get("name") ?? "") && get("content") !== undefined;
    if (!ok) return refuse("meta inesperado");
  }
  if (name === "style") {
    const kids = Array.from(n.childNodes ?? []);
    if (kids.some((k) => k.nodeType !== TEXT)) return refuse("conteúdo não textual em <style>");
    const p = cssProblem(n.textContent ?? "");
    if (p) return refuse(p);
  }
  return { ok: true };
}

/** Walks the tree: every element and attribute must be in the allow-list. `skip` = one node that is exempt (the policy meta added by us). */
export function checkTree(root: DomLike, opts: { skip?: DomLike } = {}): Check {
  const walk = (n: DomLike, ancestors: string[]): Check => {
    if (n.nodeType === TEXT || n.nodeType === COMMENT) return { ok: true };
    if (n.nodeType !== ELEMENT) return refuse(`nó do tipo ${n.nodeType}`);
    if (n === opts.skip) return { ok: true };
    if (ancestors.length > MAX_DEPTH) return refuse("documento muito aninhado");
    const name = (n.tagName ?? n.nodeName ?? "").toLowerCase();
    const c = checkElement(n, name, ancestors);
    if (!c.ok) return c;
    for (const k of Array.from(n.childNodes ?? [])) {
      const r = walk(k, [...ancestors, name]);
      if (!r.ok) return r;
    }
    return { ok: true };
  };
  if (root.nodeType !== ELEMENT || (root.tagName ?? root.nodeName ?? "").toLowerCase() !== "html") return refuse("raiz que não é <html>");
  const kids = Array.from(root.childNodes ?? []).filter((k) => k.nodeType === ELEMENT).map((k) => (k.tagName ?? k.nodeName ?? "").toLowerCase());
  if (kids.length !== 2 || kids[0] !== "head" || kids[1] !== "body") return refuse("documento sem a forma html > head, body");
  return walk(root, []);
}

// ---- parsing ---------------------------------------------------------------------------------------------------------------------

export type Parse = (html: string) => DomLike;

/** The browser's own parser, inert (nothing executes in a DOMParser document). Throws when there is none: the caller fails closed. */
export const browserParse: Parse = (html) => {
  if (typeof DOMParser === "undefined") throw new Error("sem leitor de HTML");
  const doc = new DOMParser().parseFromString(html, "text/html");
  const root = doc?.documentElement as unknown as DomLike | null;
  if (!root) throw new Error("documento vazio");
  return root;
};

const firstElement = (n: DomLike): DomLike | null => Array.from(n.childNodes ?? []).find((k) => k.nodeType === ELEMENT) ?? null;
const nameOf = (n: DomLike): string => (n.tagName ?? n.nodeName ?? "").toLowerCase();

export type Hardened = { ok: true; html: string } | { ok: false; problem: string };

/** The report as it is shown: refused unless the browser's parser sees only allowed elements and attributes; then with the policy meta as the first
 * element of <head>, verified on a second parse. Fails closed when there is no parser. */
export function hardenReport(html: string, parse: Parse = browserParse): Hardened {
  if (!/^\uFEFF?\s*<!doctype html>/i.test(html)) return { ok: false, problem: "sem <!doctype html>" };
  const head = /<head(\s[^>]*)?>/i.exec(html);
  if (!head) return { ok: false, problem: "sem <head>" };
  let first: DomLike;
  try { first = parse(html); } catch { return { ok: false, problem: "navegador sem leitor de HTML" }; }
  const c1 = checkTree(first);
  if (!c1.ok) return { ok: false, problem: c1.problem };
  const at = head.index + head[0].length;
  const shown = `${html.slice(0, at)}${META}${html.slice(at)}`;
  let second: DomLike;
  try { second = parse(shown); } catch { return { ok: false, problem: "navegador sem leitor de HTML" }; }
  const headEl = Array.from(second.childNodes ?? []).find((k) => k.nodeType === ELEMENT && nameOf(k) === "head");
  const meta = headEl ? firstElement(headEl) : null;
  const a = meta ? attrs(meta) : [];
  const isPolicy = !!meta && nameOf(meta) === "meta" && a.length === 2
    && a.some((x) => x.name === "http-equiv" && x.value.toLowerCase() === "content-security-policy") && a.some((x) => x.name === "content" && x.value === REPORT_CSP);
  if (!isPolicy) return { ok: false, problem: "a política não ficou como primeiro elemento do <head>" };
  const c2 = checkTree(second, { skip: meta! });
  if (!c2.ok) return { ok: false, problem: c2.problem };
  return { ok: true, html: shown };
}
