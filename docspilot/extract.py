"""HTML documentation page -> clean markdown-like text that keeps headings (with anchors) and code."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "form",
    "button",
    "nav",
    "header",
    "footer",
    "aside",
    "[role=navigation]",
    "[aria-hidden=true]",
    "a.headerlink",
    ".headerlink",
    ".md-sidebar",
    ".md-header",
    ".md-footer",
    ".md-source-file",
    ".md-content__button",
    ".linenos",
    ".linenodiv",
    ".sr-only",
    ".visually-hidden",
]
CONTENT_FALLBACKS = ["article", "main", "[role=main]", ".md-content", ".content", "#content", "body"]
HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
INLINE_TAGS = {
    "a", "abbr", "b", "bdi", "cite", "code", "data", "del", "dfn", "em", "i", "ins", "kbd", "mark",
    "q", "s", "samp", "small", "span", "strong", "sub", "sup", "time", "tt", "u", "var", "wbr",
}  # fmt: skip
BLOCKISH = ["pre", "div", "p", "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6"]
SKIP_TAGS = {"br", "hr", "img", "input", "label", "picture", "video", "audio", "source"}
_WS = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"(?<=\S) +([.,;:!?)\]])")


@dataclass
class ExtractedPage:
    url: str
    title: str
    markdown: str
    links: list[str]


def _text(el: Tag) -> str:
    return _WS.sub(" ", el.get_text(" ", strip=True)).strip()


def _heading_title(el: Tag) -> str:
    return _text(el).rstrip("¶#").strip()


def _render_children(el: Tag, out: list[str]) -> None:
    """Append text blocks for ``el``'s children; runs of inline content become one paragraph."""
    buf: list[str] = []

    def flush() -> None:
        text = _SPACE_BEFORE_PUNCT.sub(r"\1", _WS.sub(" ", " ".join(buf))).strip()
        buf.clear()
        if text:
            out.append(text)

    for child in el.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            buf.append(str(child))
        elif isinstance(child, Tag):
            if child.name in INLINE_TAGS and child.find(BLOCKISH) is None:
                buf.append(child.get_text(" "))
            else:
                flush()
                _render_block(child, out)
    flush()


def _render_block(el: Tag, out: list[str]) -> None:
    name = el.name
    if name in SKIP_TAGS:
        return
    if name in HEADINGS:
        title = _heading_title(el)
        if title:
            anchor = el.get("id")
            if not anchor:
                inner = el.find(id=True)
                anchor = inner.get("id") if inner else None
            out.append(f"{'#' * HEADINGS[name]} {title}" + (f" {{#{anchor}}}" if anchor else ""))
    elif name == "pre":
        code = el.get_text().strip("\n")
        if code.strip():
            out.append(f"```\n{code}\n```")
    elif name in ("ul", "ol"):
        for i, li in enumerate(el.find_all("li", recursive=False), start=1):
            parts: list[str] = []
            _render_children(li, parts)
            if parts:
                bullet = f"{i}." if name == "ol" else "-"
                out.append(f"{bullet} " + "\n  ".join(parts))
    elif name == "table":
        rows = []
        for tr in el.find_all("tr"):
            cells = [_text(c) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            out.append("\n".join(rows))
    else:
        _render_children(el, out)


def extract_html(
    html: str,
    url: str,
    content_selector: str | None = None,
    remove_selectors: list[str] | None = None,
) -> ExtractedPage:
    """Extract the main content of a documentation page.

    ``remove_selectors`` are extra CSS selectors (per source) for boilerplate such as banners that
    repeat on every page and would otherwise pollute retrieval.
    """
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.find_all("a", href=True):
        href = urldefrag(urljoin(url, a["href"]))[0]
        if href.startswith(("http://", "https://")):
            links.append(href)

    page_title = _text(soup.title) if soup.title else ""
    root = soup.select_one(content_selector) if content_selector else None
    if root is None:
        root = next((r for r in (soup.select_one(s) for s in CONTENT_FALLBACKS) if r is not None), soup)

    for sel in [*REMOVE_SELECTORS, *(remove_selectors or [])]:
        for node in root.select(sel):
            node.decompose()
    # Tabbed code examples (e.g. one tab per Python version) repeat the same code: keep the first tab.
    for tabbed in root.select(".tabbed-content, .tab-content"):
        for extra in tabbed.find_all(class_=["tabbed-block", "tab-pane"], recursive=False)[1:]:
            extra.decompose()
    # Inline code -> backticks so identifiers survive as one token.
    for code in root.find_all("code"):
        if code.find_parent("pre") is None:
            inner = code.get_text().strip()
            if inner:
                code.replace_with(f"`{inner}`")
            else:
                code.decompose()

    blocks: list[str] = []
    _render_children(root, blocks)
    markdown = re.sub(r"\n{3,}", "\n\n", "\n\n".join(blocks)).strip()

    h1 = root.find("h1")
    title = (_heading_title(h1) if h1 else "") or page_title.split(" - ")[0].strip() or url
    return ExtractedPage(url=url, title=title, markdown=markdown, links=links)


def extract_markdown(text: str, url: str) -> ExtractedPage:
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), url.rsplit("/", 1)[-1])
    return ExtractedPage(url=url, title=title, markdown=text.strip(), links=[])
