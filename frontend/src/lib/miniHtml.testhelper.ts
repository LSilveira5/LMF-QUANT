// TEST HELPER ONLY (not part of the app): a small tolerant HTML tokenizer / tree builder so node-only tests (no DOM) can feed `reportSafety` real report
// markup and hostile snippets. It is NOT the browser's parser: it reads tags, attributes (quoted, unquoted, "/"-separated), the common character
// references, comments and raw-text elements, and builds the tree the way a well-formed document would parse. It does no error recovery (no implied
// elements, no foster parenting), so what it proves is "this allow-list accepts the real reports and refuses these trees", never "the browser agrees".
import type { DomLike } from "./reportSafety";

type Attr = { name: string; value: string };
export interface TNode extends DomLike { nodeType: number; tagName?: string; attributes?: Attr[]; childNodes: TNode[]; textContent: string | null }

const VOID = new Set(["meta", "br", "hr", "img", "input", "link", "embed", "base", "source", "track", "wbr", "area", "col", "param"]);
const RAW = new Set(["script", "style", "textarea", "title"]);
const NAMED: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", colon: ":", tab: "\t", newline: "\n", lpar: "(", rpar: ")", sol: "/" };

/** Character references: named (a few), decimal, hex; a trailing ";" is optional for the numeric ones as in browsers. */
export function decode(s: string): string {
  return s.replace(/&(#x([0-9a-f]+)|#(\d+)|([a-z]+));?/gi, (m, _all, hex, dec, name) => {
    if (hex) return String.fromCodePoint(parseInt(hex, 16));
    if (dec) return String.fromCodePoint(parseInt(dec, 10));
    return NAMED[String(name).toLowerCase()] ?? m;
  });
}

const el = (tagName: string, attributes: Attr[]): TNode => ({ nodeType: 1, tagName, nodeName: tagName.toUpperCase(), attributes, childNodes: [], textContent: null });
const text = (t: string): TNode => ({ nodeType: 3, childNodes: [], textContent: t });

/** Builds the tree; returns the first <html> element (throws when there is none). */
export function miniParse(src: string): TNode {
  const stack: TNode[] = [{ nodeType: 9, childNodes: [], textContent: null }];
  let i = 0;
  const top = () => stack[stack.length - 1];
  const addText = (t: string) => { if (t) top().childNodes.push(text(decode(t))); };
  while (i < src.length) {
    const lt = src.indexOf("<", i);
    if (lt < 0) { addText(src.slice(i)); break; }
    addText(src.slice(i, lt));
    if (src.startsWith("<!--", lt)) {
      const end = src.indexOf("-->", lt + 4);
      const stop = end < 0 ? src.length : end + 3;
      top().childNodes.push({ nodeType: 8, childNodes: [], textContent: src.slice(lt + 4, end < 0 ? src.length : end) });
      i = stop; continue;
    }
    if (/^<![a-z]/i.test(src.slice(lt, lt + 3))) { const e = src.indexOf(">", lt); i = e < 0 ? src.length : e + 1; continue; }   // doctype
    const close = /^<\/([a-zA-Z][^\s/>]*)[^>]*>/.exec(src.slice(lt));
    if (close) {
      const name = close[1].toLowerCase();
      for (let k = stack.length - 1; k > 0; k--) if (stack[k].tagName === name) { stack.length = k; break; }
      i = lt + close[0].length; continue;
    }
    const open = /^<([a-zA-Z][^\s/>]*)/.exec(src.slice(lt));
    if (!open) { addText("<"); i = lt + 1; continue; }
    const name = open[1].toLowerCase();
    let j = lt + open[0].length;
    const attributes: Attr[] = [];
    let selfClose = false;
    for (;;) {
      while (j < src.length && /[\s/]/.test(src[j])) { if (src[j] === "/" && src[j + 1] === ">") selfClose = true; j++; }
      if (j >= src.length || src[j] === ">") { j++; break; }
      const nm = /^[^\s/>=]+/.exec(src.slice(j))![0];
      j += nm.length;
      while (/\s/.test(src[j] ?? "")) j++;
      let value = "";
      if (src[j] === "=") {
        j++;
        while (/\s/.test(src[j] ?? "")) j++;
        const q = src[j];
        if (q === '"' || q === "'") { const e = src.indexOf(q, j + 1); value = src.slice(j + 1, e < 0 ? src.length : e); j = (e < 0 ? src.length : e) + 1; }
        else { const m = /^[^\s>]*/.exec(src.slice(j))![0]; value = m; j += m.length; }
      }
      attributes.push({ name: nm.toLowerCase(), value: decode(value) });
    }
    const node = el(name, attributes);
    top().childNodes.push(node);
    i = j;
    if (VOID.has(name) || selfClose) continue;
    if (RAW.has(name)) {
      const re = new RegExp(`</${name}[\\s>]`, "i");
      const m = re.exec(src.slice(i));
      const body = m ? src.slice(i, i + m.index) : src.slice(i);
      if (body) node.childNodes.push(text(name === "textarea" || name === "title" ? decode(body) : body));
      const e = m ? src.indexOf(">", i + m.index) : src.length;
      i = e < 0 ? src.length : e + 1;
      continue;
    }
    stack.push(node);
  }
  const find = (n: TNode): TNode | null => { for (const k of n.childNodes) { if (k.tagName === "html") return k; const r = find(k); if (r) return r; } return null; };
  const root = find(stack[0]);
  if (!root) throw new Error("sem <html>");
  const withText = (n: TNode): void => { n.textContent = n.nodeType === 1 ? n.childNodes.map((k) => (k.nodeType === 3 ? k.textContent ?? "" : k.nodeType === 1 ? (withText(k), k.textContent ?? "") : "")).join("") : n.textContent; };
  withText(root);
  return root;
}

/** A DOMParser stand-in over `miniParse` for the code path that asks for `DOMParser` (documentElement = the html element). */
export class FakeDOMParser {
  parseFromString(html: string): { documentElement: TNode } { return { documentElement: miniParse(html) }; }
}

// ---- hand-built trees (what a browser parser would produce for a given hostile input) ------------------------------------------------
export const node = (tagName: string, attributes: Record<string, string> = {}, children: Array<TNode | string> = []): TNode => {
  const n = el(tagName, Object.entries(attributes).map(([name, value]) => ({ name, value })));
  n.childNodes = children.map((c) => (typeof c === "string" ? text(c) : c));
  n.textContent = n.childNodes.map((c) => c.textContent ?? "").join("");
  return n;
};
export const comment = (t: string): TNode => ({ nodeType: 8, childNodes: [], textContent: t });
