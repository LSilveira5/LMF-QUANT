"""Building blocks of the self-contained HTML reports (B4.4 U2): escaping, deterministic number / date formatting, tables, the
document skeleton and the print-to-PDF CSS.

Rules this module enforces for every report:

* EVERY dynamic string goes through ``esc`` (``html.escape(quote=True)``). Markup is only ever built from literals in this package
  and wrapped in ``Safe``; a ``Safe`` is never made from user data. ``table`` / ``kv`` escape every cell that is not ``Safe``.
* Deterministic: numbers are formatted with ``format()`` and a fixed precision (pt-BR separators applied by string swap, never by
  locale); nothing here reads a clock, a random source or an environment variable.
* Self-contained: one inline ``<style>``, no ``<script>``, no ``<link>``, no ``<img>``, no ``src=``, no ``url(``, no ``@import``;
  the only ``href`` values are ``#anchors`` of the page itself.
* The document ends its DETERMINISTIC body with ``MARKER``; the optional generation stamp is appended AFTER it (``finish``), and the
  body hash (``body_sha256``) covers everything up to and including the marker line.
"""

from __future__ import annotations

import hashlib
import html
import math
from collections.abc import Iterable, Sequence
from typing import Any

NR = "não gravado"
MARKER = "<!-- fim-do-corpo-deterministico -->\n"
LANG = "pt-BR"


class Safe(str):
    """Markup built by this package from literals and escaped parts; ``esc`` leaves it as is."""


def esc(x: Any) -> str:
    """The HTML-escaped text of ``x`` (None -> empty); a ``Safe`` is returned unchanged."""
    if isinstance(x, Safe):
        return str(x)
    return html.escape("" if x is None else str(x), quote=True)


def finite(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _swap(s: str) -> str:
    """'1,234.50' -> '1.234,50' (pt-BR separators, by string swap: independent of any locale)."""
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def num(v: Any, nd: int = 2) -> str:
    return _swap(f"{v:,.{nd}f}") if finite(v) else NR


def pct(v: Any, nd: int = 2) -> str:
    return _swap(f"{v * 100:,.{nd}f}") + "%" if finite(v) else NR


def integer(v: Any) -> str:
    return _swap(f"{v:,.0f}") if finite(v) else NR


def months(v: Any) -> str:
    return num(v, 1) + " meses" if finite(v) else NR


def fmt(v: Any, unit: str | None, ccy: str | None = None) -> str:
    """One metric value by unit: ``pct`` (fraction -> percent), ``ratio``, ``int``, ``money`` (+ currency code), ``prob``,
    ``months``; None / non-finite -> ``não gravado``."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return NR
    if unit == "pct" or unit == "fraction":
        return pct(v)
    if unit == "int":
        return integer(v)
    if unit == "money":
        return num(v, 2) + (f" {ccy}" if ccy else "")
    if unit in ("prob", "probability"):
        return num(v, 3)
    if unit == "months":
        return months(v)
    if unit == "ratio":
        return num(v, 2)
    if isinstance(v, bool):
        return "sim" if v else "não"
    if finite(v):
        return num(v, 4)
    return str(v)


def day(s: Any) -> str:
    """The date part of an ISO string ('2020-03-31T00:00:00+00:00' -> '2020-03-31'); other values unchanged; None -> NR."""
    if s is None:
        return NR
    t = str(s)
    return t[:10] if len(t) >= 10 and t[4:5] == "-" and t[7:8] == "-" else t


def code(x: Any) -> Safe:
    return Safe(f"<code>{esc(x)}</code>")


def tag(name: str, inner: Any = "", **attrs: str) -> Safe:
    """``<name attrs>inner</name>``; ``inner`` is escaped unless Safe; attribute values are escaped, names are literals."""
    a = "".join(f' {k.rstrip("_")}="{esc(v)}"' for k, v in attrs.items())
    return Safe(f"<{name}{a}>{esc(inner)}</{name}>")


def join(parts: Iterable[Any]) -> Safe:
    return Safe("".join(esc(p) for p in parts))


def table(headers: Sequence[Any], rows: Sequence[Sequence[Any]], cls: str = "", caption: str | None = None,
          num_cols: Sequence[int] = ()) -> Safe:
    """A table; ``num_cols``: indices of the right-aligned numeric columns. Cells are escaped unless ``Safe``."""
    def open_(name: str, i: int) -> str:
        return f'<{name} class="n">' if i in num_cols else f"<{name}>"

    th = "".join(f"{open_('th', i)}{esc(h)}</th>" for i, h in enumerate(headers))
    body = ["<tr>" + "".join(f"{open_('td', i)}{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows]
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    klass = f' class="{esc(cls)}"' if cls else ""
    return Safe(f"<table{klass}>{cap}<thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>")


def kv(rows: Sequence[tuple[Any, Any]]) -> Safe:
    """A two-column definition table (label, value)."""
    return Safe('<table class="kv"><tbody>' + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in rows)
                + "</tbody></table>")


def para(text: Any, cls: str = "") -> Safe:
    klass = f' class="{esc(cls)}"' if cls else ""
    return Safe(f"<p{klass}>{esc(text)}</p>")


def items(texts: Iterable[Any]) -> Safe:
    return Safe("<ul>" + "".join(f"<li>{esc(t)}</li>" for t in texts) + "</ul>")


def section(sid: str, title: str, *parts: Any) -> Safe:
    return Safe(f'<section id="{esc(sid)}"><h2>{esc(title)}</h2>{"".join(esc(p) for p in parts)}</section>')


def json_compact(v: Any, limit: int = 400) -> str:
    """A nested value as compact, key-sorted JSON text (cut at ``limit`` characters with an ellipsis)."""
    import json

    s = json.dumps(v, sort_keys=True, separators=(", ", ": "), default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def value_text(v: Any) -> str:
    """A configuration / result value as text: scalars as they are, lists and dicts as compact JSON, None -> NR."""
    if v is None:
        return NR
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return num(v, 6).rstrip("0").rstrip(",") if finite(v) else NR
    if isinstance(v, str):
        return v
    return json_compact(v)


STYLE = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;color:#1c1c1c;background:#fff;margin:0}
main{max-width:980px;margin:0 auto;padding:24px 20px 48px}
header.top{border-bottom:2px solid #1f4e79;margin-bottom:16px;padding-bottom:8px}
header.top h1{margin:0 0 4px;font-size:24px}
header.top .sub{color:#555;margin:0}
nav.toc{margin:12px 0 20px;font-size:13px}
nav.toc a{color:#1f4e79;margin-right:12px}
h2{font-size:18px;margin:28px 0 8px;border-bottom:1px solid #ccc;padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}
p{margin:6px 0}
code{font:12px ui-monospace,Menlo,Consolas,monospace;background:#f2f2f2;padding:0 3px;border-radius:2px;word-break:break-all}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:13px}
th,td{border:1px solid #d0d0d0;padding:4px 7px;text-align:left;vertical-align:top}
thead th{background:#f0f3f6}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
table.kv th{width:30%;background:#f7f7f7;font-weight:600}
caption{caption-side:top;text-align:left;font-weight:600;padding:2px 0 4px}
.note{color:#555;font-size:12.5px}
.warn{border-left:4px solid #b36b00;background:#fff7ea;padding:6px 10px;margin:8px 0}
.st-ok{color:#1b5e20;font-weight:600}.st-attention{color:#8a4b00;font-weight:600}.st-not_available{color:#666}.st-info{color:#1f4e79}
figure{margin:10px 0 16px;break-inside:avoid}
figcaption{font-size:12.5px;color:#555}
svg.chart{width:100%;height:auto;max-width:760px;display:block}
svg.chart text{font:10.5px system-ui,Arial,sans-serif;fill:#444}
svg.chart .grid{stroke:#e2e2e2;stroke-width:1}
svg.chart .axis{stroke:#888;stroke-width:1}
svg.chart path{fill:none;stroke-width:1.6;stroke-linejoin:round}
svg.chart .s0{stroke:#1f4e79}svg.chart .s1{stroke:#7a7a7a}svg.chart .s2{stroke:#8c5a2b}
.sw{display:inline-block;width:18px;height:3px;margin:0 5px 3px 10px;vertical-align:middle}
.sw.s0{background:#1f4e79}.sw.s1{background:#7a7a7a}.sw.s2{background:#8c5a2b}
.screen-only{background:#eef3f8;border:1px solid #c9d6e3;padding:6px 10px;font-size:12.5px;margin:10px 0}
footer.stamp{margin-top:28px;border-top:1px solid #ccc;padding-top:8px;color:#555;font-size:12.5px}
@page{size:A4;margin:14mm}
@media print{
 body{font-size:11px}main{max-width:none;padding:0}
 .screen-only,nav.toc{display:none}
 table,figure,section>p{break-inside:avoid}
 tr{break-inside:avoid}
 h2{break-after:avoid}
 a{color:inherit;text-decoration:none}
}
""".strip()


def document(title: str, subtitle: str, sections: Sequence[Any], toc: Sequence[tuple[str, str]]) -> str:
    """The deterministic body: head, header, table of contents, sections, up to and including ``MARKER`` (no closing tags yet)."""
    nav = "".join(f'<a href="#{esc(i)}">{esc(t)}</a>' for i, t in toc)
    hint = ("Para gerar PDF: use Imprimir no navegador e escolha Salvar como PDF (a folha de estilo de impressão já está "
            "neste arquivo; nenhuma biblioteca de PDF é usada).")
    return (f'<!DOCTYPE html>\n<html lang="{LANG}">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<meta name="robots" content="noindex">\n'
            f"<title>{esc(title)}</title>\n<style>\n{STYLE}\n</style>\n</head>\n<body>\n<main>\n"
            f'<header class="top"><h1>{esc(title)}</h1><p class="sub">{esc(subtitle)}</p></header>\n'
            f'<p class="screen-only">{esc(hint)}</p>\n<nav class="toc">{nav}</nav>\n'
            + "\n".join(esc(s) for s in sections) + "\n</main>\n" + MARKER)


def body_sha256(body: str) -> str:
    """sha256 of the deterministic body (UTF-8), everything up to and including the marker line."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def finish(body: str, stamp: str | None) -> str:
    """The served document: the body, the optional generation stamp (outside the hashed body), the closing tags."""
    footer = f'<footer class="stamp" id="gerado-em">Gerado em {esc(stamp)} (UTC).</footer>\n' if stamp else ""
    return body + footer + "</body>\n</html>\n"
