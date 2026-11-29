"""Shared by the report tests (B4.4 U2): the injection payload and the audit of a produced HTML document - every tag and attribute
against a whitelist, no event handler, only ``#anchors`` in ``href``, no resource-loading construct, one deterministic-body marker."""

from __future__ import annotations

from html.parser import HTMLParser

from lmf_quant.reporting import htmlkit as h

P = "<script>alert(1)</script>\"'><img src=x onerror=alert(2)>&amp;{{7*7}}"
ALLOWED_TAGS = {"html", "head", "meta", "title", "style", "body", "main", "header", "h1", "h2", "h3", "p", "nav", "a", "section",
                "table", "caption", "thead", "tbody", "tr", "th", "td", "code", "ul", "li", "figure", "figcaption", "span",
                "footer", "svg", "desc", "line", "text", "path"}
ALLOWED_ATTRS = {"lang", "charset", "name", "content", "class", "id", "href", "viewbox", "role", "aria-labelledby", "x", "y", "x1",
                 "y1", "x2", "y2", "text-anchor", "d"}


class Audit(HTMLParser):
    """Every tag and attribute of a document: nothing outside the whitelist, no event handler, only #anchors in href."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags, self.attrs, self.hrefs, self.text = set(), set(), [], []

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        for k, v in attrs:
            self.attrs.add(k)
            if k == "href":
                self.hrefs.append(v)

    def handle_data(self, data):
        self.text.append(data)


# What the frontend refuses before it shows a report (it also injects its own meta CSP): kept here so the two sides cannot drift.
FRONTEND_FORBIDDEN_TAGS = {"script", "iframe", "frame", "frameset", "object", "embed", "applet", "form", "input", "button", "textarea",
                           "select", "link", "img", "picture", "video", "audio", "source", "base", "foreignobject", "use", "image"}
FRONTEND_FORBIDDEN_ATTRS = {"src", "srcset", "srcdoc", "action", "formaction", "data", "http-equiv", "background", "poster", "ping"}


class _Refusals(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in FRONTEND_FORBIDDEN_TAGS:
            self.found.append(f"<{tag}>")
        if tag == "meta" and any(k == "http-equiv" for k, _ in attrs):
            self.found.append("<meta http-equiv>")
        for k, v in attrs:
            if k.startswith("on") or k in FRONTEND_FORBIDDEN_ATTRS:
                self.found.append(f"{tag}[{k}]")
            if k == "href" and not str(v).startswith("#"):
                self.found.append(f"{tag}[href={v!r}]")


def frontend_refusals(doc: str) -> list[str]:
    """Constructs the frontend refuses in a report document (script, frames, forms, links to other documents, images, event
    handlers, ``http-equiv`` meta, resource-loading attributes); an empty list = it opens."""
    p = _Refusals()
    p.feed(doc)
    p.close()
    return p.found


def audit(doc: str) -> Audit:
    a = Audit()
    a.feed(doc)
    a.close()
    return a


def assert_safe(doc: str) -> None:
    doc = doc if doc.endswith("</html>" + chr(10)) else h.finish(doc, None)     # the renderers return the body; the served form closes it
    a = audit(doc)
    assert a.tags <= ALLOWED_TAGS | {"title"}, a.tags - ALLOWED_TAGS
    assert a.attrs <= ALLOWED_ATTRS, a.attrs - ALLOWED_ATTRS
    assert not [k for k in a.attrs if k.startswith("on")]
    assert all(v.startswith("#") for v in a.hrefs)
    assert frontend_refusals(doc) == []
    low = doc.lower()
    for bad in ("<script", "<link", "<img", "<iframe", "<object", "<embed", "<form", "@import", "url("):        # attributes: the whitelist above (src, on*, http-equiv...)
        assert bad not in low, bad
    assert "</html>" in doc and doc.count(h.MARKER) == 1
