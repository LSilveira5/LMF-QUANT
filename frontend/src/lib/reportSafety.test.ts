// B4.4 (L3): the report check judges the TREE the browser's parser builds, not raw markup. There is no DOM in these tests, so:
//  * the tree walk (`checkTree`) is fed hand-built trees: each hostile input is written as the tree a browser parser produces for it;
//  * `hardenReport` gets the tolerant test parser (miniHtml.testhelper.ts) through its `parse` argument, plus a stand-in for the `DOMParser` global;
//  * the real reports are walked through the same allow-list.
// What this does NOT prove: that a real browser's parser builds those trees from those inputs. That is checked by hand in a browser.
import { afterEach, describe, expect, it, vi } from "vitest";
import { REPORT_CSP, browserParse, checkTree, cssProblem, hardenReport } from "./reportSafety";
import { FakeDOMParser, comment, miniParse, node, type TNode } from "./miniHtml.testhelper";

const raw = import.meta.glob("./__fixtures__/report/{report_backtest.html,report_study_sensitivity.html}", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const unplaceholder = (h: string) => h.replace(/<(id-\d+|timestamp|duration_ms|created_at|updated_at|sha256|digest)>/g, "&lt;$1&gt;");
const REAL = Object.values(raw).map(unplaceholder);

afterEach(() => vi.unstubAllGlobals());

const META = `<meta http-equiv="Content-Security-Policy" content="${REPORT_CSP}">`;
/** A minimal valid tree: html > head(meta charset, title, style), body(...). */
const doc = (...body: Array<TNode | string>): TNode =>
  node("html", { lang: "pt-BR" }, [
    node("head", {}, [node("meta", { charset: "utf-8" }), node("title", {}, ["t"]), node("style", {}, ["body{margin:0}@media print{p{color:#000}}"])]),
    node("body", {}, body),
  ]);
const problem = (n: TNode, opts?: { skip?: TNode }) => { const r = checkTree(n, opts); return r.ok ? null : r.problem; };

describe("the allow-list accepts what the reports are made of", () => {
  it("a valid tree passes, and so do both real reports (parsed by the tolerant test parser)", () => {
    expect(problem(doc(node("main", {}, [node("h1", {}, ["x"]), node("p", { class: "note" }, ["a ", node("span", { class: "st-ok" }, ["b"])])])))).toBeNull();
    expect(REAL.length).toBe(2);
    for (const r of REAL) expect(checkTree(miniParse(r)), r.slice(0, 40)).toEqual({ ok: true });
  });
  it("in-page links and the report's svg charts pass", () => {
    const svg = node("svg", { class: "chart", viewBox: "0 0 600 200", role: "img", "aria-labelledby": "t-1 d-1" }, [
      node("title", { id: "t-1" }, ["g"]), node("desc", { id: "d-1" }, ["d"]), node("line", { class: "grid", x1: "1", y1: "2.5", x2: "3", y2: "4" }),
      node("text", { x: "5", y: "6.5", "text-anchor": "end" }, ["1"]), node("path", { class: "s0", d: "M0.0 1.0L2 3 Z" }),
    ]);
    expect(problem(doc(node("nav", { class: "toc" }, [node("a", { href: "#dados" }, ["dados"])]), node("figure", {}, [svg, node("figcaption", {}, ["c"])])))).toBeNull();
  });
});

describe("every bypass of the raw-markup check, as the tree a browser parser builds, is refused", () => {
  const cases: Array<[string, TNode, RegExp]> = [
    ["<svg/onload=...>", doc(node("svg", { onload: "fetch('/api')" })), /evento onload/],
    ["<details/open/ontoggle=...>", doc(node("details", { open: "", ontoggle: "x()" })), /elemento <details>/],
    ["a handler after a quoted '>' (the parser keeps both attributes)", doc(node("p", { id: "a", onclick: "x()" })), /evento onclick/],
    ["title=\">\" onclick=... (title is not an allowed attribute either)", doc(node("p", { title: ">", onclick: "x()" })), /atributo title em <p>/],
    ["entity-encoded javascript: (the parser already decoded it)", doc(node("a", { href: "javascript:alert(1)" }, ["x"])), /não é âncora/],
    ["numeric-entity 'j' + tab/newline inside the scheme", doc(node("a", { href: "j\ta\nvascript:x" }, ["x"])), /não é âncora/],
    ["<meta name=\">\" http-equiv=refresh ...> (in the body)", doc(node("meta", { name: ">", "http-equiv": "refresh", content: "0;url=//evil" })), /http-equiv|<meta> fora/],
    ["<meta http-equiv=refresh> even in the head", node("html", {}, [node("head", {}, [node("meta", { "http-equiv": "refresh", content: "0;url=//evil" })]), node("body")]), /http-equiv/],
    ["svg xlink:href", doc(node("svg", {}, [node("a", { "xlink:href": "javascript:x" })])), /atributo xlink:href/],
    ["svg <animate values=...>", doc(node("svg", {}, [node("animate", { attributeName: "href", values: "javascript:x" })])), /elemento <animate>/],
    ["svg <use href=data:...>", doc(node("svg", {}, [node("use", { href: "data:text/html,x" })])), /elemento <use>/],
    ["svg <feImage>", doc(node("svg", {}, [node("feImage", { href: "//evil" })])), /elemento <feimage>/],
    ["svg <script>", doc(node("svg", {}, [node("script", {}, ["x()"])])), /elemento <script>/],
    ["svg <foreignObject>", doc(node("svg", {}, [node("foreignObject", {}, [node("iframe", {})])])), /elemento <foreignobject>/],
    ["math href", doc(node("math", { href: "javascript:x" })), /elemento <math>/],
    ["<a target=_blank href=#x>", doc(node("a", { href: "#x", target: "_blank" })), /atributo target/],
    ["<button formaction=...>", doc(node("button", { formaction: "//evil" })), /elemento <button>/],
    ["<p style=\"background:url(//evil)\">", doc(node("p", { style: "background:url(//evil)" })), /atributo style/],
    ["srcdoc / src / action / background / ping on allowed elements", doc(node("p", { srcdoc: "x" })), /atributo srcdoc/],
    ["<a ping=...>", doc(node("a", { href: "#x", ping: "//evil" })), /atributo ping/],
    ["<td background=...>", doc(node("table", {}, [node("tbody", {}, [node("tr", {}, [node("td", { background: "//evil" })])])])), /atributo background/],
    ["<form action=...>", doc(node("form", { action: "//evil" })), /elemento <form>/],
    ["<img>/<video>/<audio>/<source>", doc(node("img", { src: "x", onerror: "x()" })), /elemento <img>/],
    ["<iframe srcdoc>", doc(node("iframe", { srcdoc: "<script>1</script>" })), /elemento <iframe>/],
    ["<link rel=stylesheet>", doc(node("link", { rel: "stylesheet", href: "//evil" })), /elemento <link>/],
    ["<base href>", doc(node("base", { href: "//evil/" })), /elemento <base>/],
    ["<object>/<embed>", doc(node("embed", { src: "x" })), /elemento <embed>/],
    ["<template> / <noscript> (inert containers)", doc(node("template", {}, [node("script", {}, ["x()"])])), /elemento <template>/],
    ["a meta that is not charset / viewport / robots", node("html", {}, [node("head", {}, [node("meta", { name: "refresh", content: "0;url=//evil" })]), node("body")]), /meta inesperado/],
    ["the policy meta is not accepted from the server's markup either", node("html", {}, [node("head", {}, [node("meta", { "http-equiv": "Content-Security-Policy", content: "x" })]), node("body")]), /http-equiv/],
  ];
  for (const [name, tree, re] of cases) it(name, () => expect(problem(tree), name).toMatch(re));
  it("an href must START with # (a # later in the value does not make it an in-page link)", () => {
    for (const h of ["javascript:alert(1)//#a", "https://evil.example/#a", "//evil.example/#a", "data:text/html,#a", "  javascript:x#", "", "x#a"]) {
      expect(problem(doc(node("a", { href: h }, ["x"]))), h).toMatch(/não é âncora/);
    }
    expect(problem(doc(node("a", {}, ["x"])))).toMatch(/não é âncora/);   // no href at all
    expect(problem(doc(node("a", { href: " #ok" }, ["x"])))).toBeNull();
  });
  it("attribute names are judged lower-cased, and the on* family as a whole", () => {
    for (const a of ["ONCLICK", "onerror", "onfocusin", "onanimationstart", "onpointerrawupdate", "OnToggle"]) expect(problem(doc(node("p", { [a]: "x()" }))), a).toMatch(/evento/);
  });
  it("values of allowed attributes are checked too (an svg path cannot carry anything but path data)", () => {
    expect(problem(doc(node("svg", { viewBox: "0 0 1 1; x" })))).toMatch(/valor de viewbox/);
    expect(problem(doc(node("svg", {}, [node("path", { d: "M0 0 javascript:x" })])))).toMatch(/valor de d/);
    expect(problem(doc(node("svg", {}, [node("text", { x: "1);alert(1", y: "1" })])))).toMatch(/valor de x/);
    expect(problem(doc(node("p", { class: "a\" onclick=\"x" })))).toMatch(/valor de class/);
    expect(problem(doc(node("p", { id: "a b" })))).toMatch(/valor de id/);
  });
});

describe("context rules and anomalies", () => {
  it("style only in head; title in head or svg; svg names only inside svg; head / body only under html", () => {
    expect(problem(doc(node("style", {}, ["p{}"])))).toMatch(/<style> fora do <head>/);
    expect(problem(doc(node("title", {}, ["x"])))).toMatch(/<title> fora do <head>/);
    expect(problem(doc(node("path", { d: "M0 0" })))).toMatch(/elemento <path>/);
    expect(problem(doc(node("svg", {}, [node("style", {}, ["p{}"])])))).toMatch(/elemento <style>/);
    expect(problem(doc(node("body")))).toMatch(/<body> fora do <html>/);
    expect(problem(doc(node("html")))).toMatch(/<html> fora da raiz/);
    expect(problem(node("html", {}, [node("head", {}, [node("svg")]), node("body")]))).toMatch(/<svg> no <head>/);
  });
  it("the document must be html > head, body", () => {
    expect(problem(node("div"))).toMatch(/raiz/);
    expect(problem(node("html", {}, [node("body")]))).toMatch(/forma html > head, body/);
    expect(problem(node("html", {}, [node("head"), node("body"), node("p")]))).toMatch(/forma html > head, body/);
    expect(problem(node("html", {}, [node("body"), node("head")]))).toMatch(/forma html > head, body/);
  });
  it("only text and comments are allowed as non-elements; <style> holds text only; depth is bounded", () => {
    expect(problem(doc(comment("<script>x()</script>")))).toBeNull();   // an inert comment
    expect(problem(doc({ nodeType: 7, childNodes: [], textContent: "?php" } as TNode))).toMatch(/nó do tipo 7/);
    expect(problem(doc({ nodeType: 4, childNodes: [], textContent: "x" } as TNode))).toMatch(/nó do tipo 4/);
    const bad = node("html", {}, [node("head", {}, [node("style", {}, [node("b", {}, ["x"])])]), node("body")]);
    expect(problem(bad)).toMatch(/conteúdo não textual em <style>/);
    let deep: TNode = node("span", {}, ["x"]);
    for (let i = 0; i < 80; i++) deep = node("div", {}, [deep]);
    expect(problem(doc(deep))).toMatch(/muito aninhado/);
  });
});

describe("CSS: nothing that loads, binds or escapes", () => {
  const bad: Array<[string, string]> = [
    ["url(", "p{background:url(//evil)}"], ["URL( upper", "p{background:URL(//evil)}"], ["url inside a comment-split token is not url but a comment is dropped first", "p{background:ur/**/l(//evil)}"],
    ["@import", "@import 'https://evil/x.css';"], ["@import upper", "@IMPORT url(x);"], ["expression(", "p{width:expression(alert(1))}"], ["backslash escape", "p{background:\\75rl(//evil)}"],
    ["image-set(", "p{background:image-set('//evil' 1x)}"], ["-moz-binding", "p{-moz-binding:url(x)}"], ["behavior", "p{behavior:url(x.htc)}"], ["@font-face", "@font-face{font-family:x;src:local(x)}"],
    ["@namespace", "@namespace url(x);"], ["an unterminated comment", "p{} /* x"], ["markup in css", "p{}</style><script>x()</script>"],
  ];
  for (const [name, css] of bad) it(`refuses ${name}`, () => expect(cssProblem(css), css).not.toBeNull());
  it("accepts the report's own CSS (@page, @media print) and the real <style> of both reports", () => {
    expect(cssProblem("@page{size:A4;margin:14mm}@media print{a{color:#000}}")).toBeNull();
    for (const r of REAL) {
      const css = /<style>([\s\S]*?)<\/style>/.exec(r)![1];
      expect(cssProblem(css)).toBeNull();
    }
  });
  it("a tree whose <style> has such CSS is refused", () => {
    expect(problem(node("html", {}, [node("head", {}, [node("style", {}, ["p{background:url(//evil)}"])]), node("body")]))).toMatch(/CSS com url\(/);
  });
});

describe("hardenReport end to end (tolerant test parser through the DOMParser path)", () => {
  const page = (head: string, body: string) => `<!DOCTYPE html>\n<html lang="pt-BR">\n<head>\n${head}\n</head>\n<body>${body}</body></html>`;
  const HEAD = '<meta charset="utf-8"><title>x</title><style>body{margin:0}</style>';
  const use = () => vi.stubGlobal("DOMParser", FakeDOMParser);
  it("both real reports: the shown copy is the original plus ONE meta, the first element of <head>", () => {
    use();
    for (const r of REAL) {
      const h = hardenReport(r);
      expect(h.ok).toBe(true);
      if (!h.ok) continue;
      expect(h.html.replace(META, "")).toBe(r);
      const head = miniParse(h.html).childNodes.find((k) => k.tagName === "head")!;
      expect(head.childNodes.find((k) => k.nodeType === 1)!.attributes).toEqual([{ name: "http-equiv", value: "Content-Security-Policy" }, { name: "content", value: REPORT_CSP }]);
    }
  });
  it("the auditor's raw-markup bypasses, as raw text, are refused through the parser", () => {
    use();
    const bodies = [
      "<svg/onload=alert(1)></svg>", "<details/open/ontoggle=alert(1)>x</details>", '<p title=">" onclick="alert(1)">x</p>',
      '<a href="&#106;avascript&colon;alert(1)">x</a>', '<a href="&#x6A;avascript:alert(1)">x</a>', '<svg><a xlink:href="javascript:alert(1)">x</a></svg>',
      '<svg><animate attributeName=href values="javascript:alert(1)"/></svg>', '<math><a href="&#106;avascript:alert(1)">x</a></math>', '<svg><use href="data:text/html,x"/></svg>',
      '<a target=_blank href="#x">x</a>', '<button formaction="//evil">x</button>', '<svg><feImage href="//evil"/></svg>',
      '<meta name=">" http-equiv="refresh" content="0;url=//evil">', '<p style="background:url(//evil)">x</p>',
    ];
    for (const b of bodies) expect(hardenReport(page(HEAD, b)).ok, b).toBe(false);
    expect(hardenReport(page(HEAD, '<p>ok</p><a href="#a">a</a>')).ok).toBe(true);
    // CSS in the head
    expect(hardenReport(page('<meta charset="utf-8"><title>x</title><style>@import url(//evil)</style>', "x")).ok).toBe(false);
    expect(hardenReport(page('<meta charset="utf-8"><title>x</title><style>p{background:url(//evil)}</style>', "x")).ok).toBe(false);
    expect(hardenReport(page('<meta charset="utf-8"><title>x</title><style>p{width:expression(alert(1))}</style>', "x")).ok).toBe(false);
  });
  it("a document that is not <!doctype html> or has no <head> is refused", () => {
    use();
    expect(hardenReport("<html><head></head><body>x</body></html>")).toEqual({ ok: false, problem: "sem <!doctype html>" });
    expect(hardenReport("<p>x</p><!DOCTYPE html>").ok).toBe(false);
    expect(hardenReport("<!DOCTYPE html><html><body>x</body></html>")).toEqual({ ok: false, problem: "sem <head>" });
  });
  it("the '<head>' inside a comment (or an attribute) does not get the policy: the second parse proves where the meta really is", () => {
    use();
    const trick = `<!DOCTYPE html><!-- <head> --><html><head><meta charset="utf-8"><title>x</title></head><body>x</body></html>`;
    const h = hardenReport(trick);
    expect(h).toEqual({ ok: false, problem: "a política não ficou como primeiro elemento do <head>" });
    const inBody = `<!DOCTYPE html><html><body><!-- <head> -->x</body></html>`;
    expect(hardenReport(inBody).ok).toBe(false);
  });
  it("FAILS CLOSED: no DOMParser, or one that throws or returns nothing, shows nothing", () => {
    expect(typeof DOMParser).toBe("undefined");   // plain node: the real situation of "no parser"
    const r = REAL[0];
    expect(hardenReport(r)).toEqual({ ok: false, problem: "navegador sem leitor de HTML" });
    vi.stubGlobal("DOMParser", class { parseFromString(): never { throw new Error("boom"); } });
    expect(hardenReport(r).ok).toBe(false);
    vi.stubGlobal("DOMParser", class { parseFromString() { return { documentElement: null }; } });
    expect(hardenReport(r).ok).toBe(false);
    expect(() => browserParse("<!DOCTYPE html>")).toThrow();
    expect(hardenReport(r, () => { throw new Error("x"); })).toEqual({ ok: false, problem: "navegador sem leitor de HTML" });
  });
  it("a parser that sees a different tree the second time (a mutated document) is refused", () => {
    let n = 0;
    const flaky = (html: string) => { n++; return n === 1 ? miniParse(html) : miniParse(html.replace("<body>", "<body><img src=x>")); };
    expect(hardenReport(page(HEAD, "x"), flaky)).toEqual({ ok: false, problem: "elemento <img>" });
  });
});
