"""Web pages as text."""

import codecs
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx

from ferrite import __version__
from ferrite.errors import FerriteError

_MAX_PAGE = 5 * 1024 * 1024
_TIMEOUT = 30.0
_KEPT = 8
"""How many pages are kept, so that reading on does not fetch them again."""
_HEADERS = {
    "user-agent": f"ferrite/{__version__} (+https://github.com/lyc-aon/ferrite)",
    # Some sites have their pages as Markdown too.
    "accept": "text/markdown, text/html;q=0.9, text/*;q=0.8, */*;q=0.5",
}

_pages: dict[str, str] = {}


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True)


async def page(url: str, *, again: bool = False) -> str:
    """The text of a page. If it is read `again`, to go on with it, it is the
    same as before."""
    if again and url in _pages:
        return _pages[url]
    data, response = await _fetch(url)
    kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if kind in ("text/html", "application/xhtml+xml", ""):
        text = to_markdown(_decode(data, response, html=True), str(response.url))
    elif kind.startswith("text/") or re.search(r"\b(json|xml|yaml|javascript)$", kind):
        text = _decode(data, response)
    else:
        raise FerriteError(f"{url} is {kind}; download it with curl, then read the file")
    _pages.pop(url, None)
    _pages[url] = text
    while len(_pages) > _KEPT:
        del _pages[next(iter(_pages))]
    return text


async def _fetch(url: str) -> tuple[bytes, httpx.Response]:
    try:
        async with client() as http, http.stream("GET", url) as response:
            if not response.is_success:
                status = f"{response.status_code} {response.reason_phrase}"
                raise FerriteError(f"{url}: {status}")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > _MAX_PAGE:
                    raise FerriteError(f"{url} is larger than {_MAX_PAGE // 1024 // 1024} MiB")
            return bytes(data), response
    except httpx.InvalidURL as error:
        raise FerriteError(f"bad address {url}: {error}") from error
    except httpx.HTTPError as error:
        raise FerriteError(f"cannot load {url}: {error or type(error).__name__}") from error


def _decode(data: bytes, response: httpx.Response, *, html: bool = False) -> str:
    name = response.charset_encoding
    if name is None and html:
        found = re.search(rb"<meta[^>]{0,200}charset=[\"']?([\w-]+)", data[:4096], re.IGNORECASE)
        name = found[1].decode() if found else None
    try:
        codecs.lookup(name or "utf-8")
    except LookupError:
        name = None
    return data.decode(name or "utf-8", errors="replace")


def to_markdown(html: str, url: str = "") -> str:
    """What a page says, without what is around it. Links are made whole."""
    reader = _Reader(url)
    reader.feed(html)
    reader.close()
    return reader.text()


_SKIPPED = {
    *("script", "style", "noscript", "template", "svg", "iframe", "object", "canvas"),
    *("nav", "footer", "form", "button", "select", "dialog"),
}
_BLOCKS = {
    *("address", "article", "aside", "blockquote", "body", "dd", "details", "div", "dl", "dt"),
    *("fieldset", "figcaption", "figure", "header", "hr", "main", "ol", "p", "section", "summary"),
    *("table", "tbody", "thead", "ul"),
}
_ENOUGH = 200
"""How long the main part of a page has to be to stand for all of it."""


class _Reader(HTMLParser):
    def __init__(self, url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._url = url
        self._title = ""
        self._in_title = False
        self._out: list[str] = []
        self._skipping: list[str] = []
        """The skipped element we are in, once for each of its kind."""
        self._pre = 0
        self._link: tuple[str, int] | None = None
        """Where the open link goes, and where its text starts."""
        self._main = slice(0, 0)
        """The main part, as far as it is known."""
        self._main_tag = ""
        """What ends it, if that can be told."""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipping:
            if tag == self._skipping[0]:
                self._skipping.append(tag)
            return
        if tag in _SKIPPED:
            self._skipping.append(tag)
        elif tag == "title":
            self._in_title = not self._title
        elif re.fullmatch(r"h[1-6]", tag):
            self._out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self._out.append("\n- ")
        elif tag in ("br", "tr"):
            self._out.append("\n")
        elif tag in ("td", "th"):
            self._out.append(" | ")
        elif tag == "pre":
            self._pre += 1
            self._out.append("\n\n```\n")
        elif tag == "code" and not self._pre:
            self._out.append("`")
        elif tag == "a":
            self._link = (dict(attrs).get("href") or "", len(self._out))
        elif tag in _BLOCKS:
            self._out.append("\n\n")
            marked = dict(attrs).get("role") == "main"
            if self._main.start == 0 and (marked or tag in ("main", "article")):
                self._main = slice(len(self._out), None)
                self._main_tag = tag if tag in ("main", "article") else ""

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag == self._skipping[0]:
                self._skipping.pop()
            return
        if tag == "title":
            self._in_title = False
        elif tag == "pre" and self._pre:
            self._pre -= 1
            self._out.append("\n```\n\n")
        elif tag == "code" and not self._pre:
            self._out.append("`")
        elif tag == "a" and self._link:
            self._end_link(*self._link)
            self._link = None
        elif tag in _BLOCKS or re.fullmatch(r"h[1-6]", tag):
            self._out.append("\n\n")
            if tag == self._main_tag and self._main.stop is None:
                self._main = slice(self._main.start, len(self._out))

    def _end_link(self, href: str, start: int) -> None:
        text = " ".join("".join(self._out[start:]).split())
        if not text or href.startswith(("#", "javascript:")) or not href:
            return
        # Headings and lists within stay outside of the brackets.
        self._out[start:] = [f"[{text.lstrip('#- ')}]({urljoin(self._url, href)})"]

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        if self._in_title:
            self._title += data
        elif self._pre:
            self._out.append(data)
        else:
            self._out.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        body = _tidy(self._out[self._main])
        if len(body) < _ENOUGH:
            body = _tidy(self._out)
        head = f"{' '.join(self._title.split())}\n{self._url}".strip()
        return f"{head}\n\n{body or '[the page has no text; it may need a browser]'}\n"


def _tidy(parts: list[str]) -> str:
    """Takes out what space the page leaves, but not from code."""
    pieces = re.split(r"(\n```\n.*?\n```\n)", "".join(parts), flags=re.DOTALL)
    for index in range(0, len(pieces), 2):
        text = re.sub(r" *\n *", "\n", re.sub(r" {2,}", " ", pieces[index]))
        # A paragraph in a list item starts on its line.
        text = re.sub(r"\n- \n+", "\n- ", re.sub(r"\n-\n+", "\n- ", text))
        pieces[index] = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"\n{3,}(?=```)", "\n\n", "".join(pieces)).strip()
