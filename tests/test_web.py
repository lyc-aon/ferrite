"""Pages from the web, served by the test itself."""

import json
from collections.abc import Callable

import httpx
import pytest
from test_edits import use

from ferrite import web
from ferrite.models import Json

PAGE = """<!doctype html><html><head><title>Tea &amp;
 cake</title><style>p { color: red }</style></head><body>
<nav><ul><li><a href="/">Home</a></li></ul></nav>
<main><h1>How to <em>brew</em></h1>
<p>Use   <b>fresh</b>
water, see <a href="../water">the notes</a> &mdash; or <a href="#top">top</a>.<br>Then wait.</p>
<ul><li>Green: 80&deg;<li><p>Black: 95&deg;</p></li></ul>
<pre><code>def brew():

    return  "tea"
</code></pre>
<p>Call <code>brew()</code>.</p>
<table><tr><th>Tea</th><th>Time</th></tr><tr><td>Green</td><td>2</td></tr></table>
<script>if (a < b) { document.write("<p>no</p>") }</script>
<p>%s</p></main><footer>Imprint</footer></body></html>"""

type Answer = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Callable[[Answer], None]:
    def serve(answer: Answer) -> None:
        def client() -> httpx.AsyncClient:
            return httpx.AsyncClient(transport=httpx.MockTransport(answer), follow_redirects=True)

        monkeypatch.setattr(web, "client", client)

    return serve


def test_a_page_becomes_plain_text():
    text = web.to_markdown(PAGE % ("More. " * 50), "https://tea.example/brew/now")
    assert text.startswith("Tea & cake\nhttps://tea.example/brew/now\n\n# How to brew\n\n")
    assert "Use fresh water, see [the notes](https://tea.example/water) — or top.\nThen" in text
    assert "\n- Green: 80°\n- Black: 95°\n" in text
    assert '\n```\ndef brew():\n\n    return  "tea"\n' in text
    assert "Call `brew()`." in text
    assert "| Tea | Time\n| Green | 2" in text
    for left_out in ("Home", "Imprint", "color", "document", "no</p>"):
        assert left_out not in text


def test_the_main_part_may_be_marked_otherwise():
    html = f"<p>Menu</p><div role=main><div>One</div><article>{'Two ' * 60}</article>Three</div>"
    text = web.to_markdown(html)
    assert "Menu" not in text
    assert "One" in text and "Three" in text


def test_odd_pages():
    # A main part that says next to nothing does not stand for the page.
    odd = "<body><main>Hi</main><div>The rest</div>"
    assert "The rest" in web.to_markdown(odd)
    assert "Hi" in web.to_markdown(odd)
    assert "no text" in web.to_markdown("<div id=root></div><script>go()</script>")
    # Never closed, closed twice, and not HTML.
    for html in ("<p>a<b>c", "</pre></a></nav><p>ac", "ac", "<a href='x'><p>ac"):
        assert "a" in web.to_markdown(html)


async def test_read_goes_on_in_the_same_page(site: Callable[[Answer], None]):
    fetched = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal fetched
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "/new"})
        fetched += 1
        lines = "".join(f"<p>line {number} of {fetched}</p>" for number in range(40))
        return httpx.Response(200, html=lines)

    site(answer)
    first = await use("read", path="https://a.example/old", limit=5)
    assert not first.failed
    assert first.text.startswith("1: https://a.example/new\n2: \n3: line 0 of 1\n")
    assert "go on with offset 6" in first.text
    rest = await use("read", path="https://a.example/old", offset=6, limit=2)
    assert "line 2 of 1" in rest.text
    assert fetched == 1
    # From the start again, it may have changed.
    assert "of 2" in (await use("read", path="https://a.example/old")).text


async def test_what_is_not_a_page(site: Callable[[Answer], None], monkeypatch: pytest.MonkeyPatch):
    answers = {
        "/data": httpx.Response(200, json={"a": 1}),
        "/latin": httpx.Response(
            200, content="<meta charset=latin-1>caf\xe9".encode("latin-1"), headers=HTML
        ),
        "/bogus": httpx.Response(
            200, content="café".encode(), headers={"content-type": "text/plain; charset=x-no"}
        ),
        "/picture": httpx.Response(200, headers={"content-type": "image/png"}),
        "/gone": httpx.Response(404),
        "/huge": httpx.Response(200, text="x" * 200),
    }

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/down":
            raise httpx.ConnectError("refused")
        return answers[request.url.path]

    site(answer)

    async def read(path: str) -> str:
        return (await use("read", path=f"https://a.example{path}")).text

    assert '"a":1' in (await read("/data")).replace(" ", "")
    assert "café" in await read("/latin")
    assert "café" in await read("/bogus")
    assert "image/png; download it with curl" in await read("/picture")
    assert "404 Not Found" in await read("/gone")
    assert "cannot load https://a.example/down: refused" in await read("/down")
    monkeypatch.setattr(web, "_MAX_PAGE", 100)
    assert "larger than" in await read("/huge")
    assert (await use("read", path="https://a:b")).failed


HTML = {"content-type": "text/html"}


FOUND = """Title: Tea & time
URL: https://tea.example/
Highlights:
All about tea.

---

Title: Cups
URL: https://cup.example/"""


async def test_search_gives_what_it_found(
    site: Callable[[Answer], None], monkeypatch: pytest.MonkeyPatch
):
    reply: Json = {}
    key = ""
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        body = json.dumps({"jsonrpc": "2.0", "id": 1, **reply})
        # As an event, then as it is.
        return httpx.Response(200, text=f"event: message\ndata: {body}\n\n" if key else body)

    site(answer)
    for key in ("secret", ""):
        monkeypatch.setenv("EXA_API_KEY", key)
        reply = {"result": {"content": [{"type": "text", "text": FOUND}]}}
        found = await use("search", query="tea & cake")
        assert (found.failed, found.summary, found.text) == (False, "2 results", FOUND)
        assert asked[-1].headers.get("x-api-key", "") == key
        assert json.loads(asked[-1].content)["params"]["arguments"]["query"] == "tea & cake"

    reply = {"result": {"content": []}}
    assert (await use("search", query="xyzzy")).text == "[nothing found]"
    limited = {"_meta": {"ai.exa/rateLimited": True}, "isError": True}
    failures: list[tuple[Json, str]] = [
        ({"result": {**limited, "content": [{"type": "text", "text": "Sign up!"}]}}, "EXA_API_KEY"),
        ({"result": {"isError": True, "content": [{"type": "text", "text": "Bad"}]}}, "Exa: Bad"),
        ({"error": {"message": "No such tool"}}, "No such tool"),
        ({"result": None}, "unexpected"),
    ]
    monkeypatch.setattr(web, "_PAUSE", 0)
    before = len(asked)
    for failure, says in failures:
        reply = failure
        failed = await use("search", query="tea")
        assert failed.failed
        assert says in failed.text
        assert "Sign up" not in failed.text
    # Only the limit is worth another try, and only one.
    assert len(asked) - before == len(failures) + 1
    assert (await use("search", query=" ")).failed
