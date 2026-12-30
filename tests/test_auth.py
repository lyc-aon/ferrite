"""Signing in, against a stand-in for OpenAI and the browser in front of it."""

import asyncio
import json
import time
from base64 import urlsafe_b64encode
from collections.abc import AsyncIterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest

from ferrite import store
from ferrite.auth import CHATGPT, EARLY, Auth, SignedIn
from ferrite.auth import Saved as SavedSignIn
from ferrite.errors import FerriteError
from ferrite.models import Json

APPROVED = "code=c"
# Codex itself may be waiting for a sign-in on the real port.
SERVICE = replace(CHATGPT, localhost_port=0)


def encode(data: bytes) -> str:
    return urlsafe_b64encode(data).rstrip(b"=").decode()


def token(claims: Json) -> str:
    return ".".join(encode(json.dumps(part).encode()) for part in ({"alg": "RS256"}, claims, {}))


class OpenAi:
    def __init__(self) -> None:
        self.asked: dict[str, str] = {}
        """What the browser was last sent to sign in with."""
        self.claims: Json = {}
        """Overrides fields of the identity."""
        self.refusal: str | None = None
        """Answers refreshes with this error."""
        self.refreshes: list[str] = []
        self.short = False
        """Refreshes only say what is new."""
        self._visits: set[asyncio.Task[None]] = set()

    async def answer(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "auth.openai.com"
        if request.url.path == "/oauth/revoke":
            assert json.loads(request.content)["client_id"] == CHATGPT.client_id
            return httpx.Response(200, json={})
        assert request.url.path == "/oauth/token"
        form = dict(parse_qsl(request.content.decode()))
        assert form["client_id"] == CHATGPT.client_id
        answer: Json = {
            "access_token": "access",
            "refresh_token": "refresh-1",
            "expires_in": 3600,
        }
        if form["grant_type"] == "refresh_token":
            await asyncio.sleep(0.05)
            if self.refusal:
                return httpx.Response(400, json={"error": {"code": self.refusal, "message": "no"}})
            self.refreshes.append(form["refresh_token"])
            if self.short:
                exp = int(time.time()) + 900
                return httpx.Response(200, json={"access_token": token({"exp": exp})})
            return httpx.Response(
                200, json=answer | {"access_token": "renewed", "refresh_token": "refresh-2"}
            )
        challenge = encode(sha256(form["code_verifier"].encode()).digest())
        assert self.asked["code_challenge"] == challenge
        assert self.asked["redirect_uri"] == form["redirect_uri"]
        claims = {
            "sub": "user",
            "email": "me@example.com",
            "https://api.openai.com/auth": {"chatgpt_account_id": "workspace"},
        }
        return httpx.Response(200, json=answer | {"id_token": token(claims | self.claims)})

    async def sign_in(self, auth: Auth, answer: str, *, other: bool = False) -> SignedIn:
        """Signs in, with `answer` as the query the browser returns with."""

        async def visit(url: str) -> None:
            async with httpx.AsyncClient(timeout=5) as browser:
                launch = await browser.get(url)
                assert launch.status_code == 302
                assert "no-store" in launch.headers["cache-control"]
                self.asked = dict(parse_qsl(urlsplit(launch.headers["location"]).query))
                origin = self.asked["redirect_uri"].removesuffix(CHATGPT.callback)
                # Neither of these may count as the answer.
                for stray in ("/favicon.ico", f"{CHATGPT.callback}?state=forged&code=c"):
                    assert (await browser.get(origin + stray)).status_code == 404
                state = self.asked["state"]
                page = await browser.get(f"{origin}{CHATGPT.callback}?state={state}&{answer}")
                assert "ferrite" in page.text

        def open_page(url: str) -> None:
            assert url.startswith("http://127.0.0.1:") and "?" not in url
            task = asyncio.create_task(visit(url))
            self._visits.add(task)

        try:
            return await auth.sign_in(open_page, other=other)
        finally:
            await asyncio.gather(*self._visits)
            self._visits.clear()


@pytest.fixture
def openai() -> OpenAi:
    return OpenAi()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "new" / "chatgpt.json"


@pytest.fixture
async def auth(openai: OpenAi, path: Path) -> AsyncIterator[Auth]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(openai.answer)) as http:
        yield Auth(http, SERVICE, path)


def expire(path: Path) -> None:
    saved = store.read(path, SavedSignIn)
    _, tokens = saved.signed_in()
    tokens.expires_at = int(time.time()) + EARLY
    store.write(path, saved)


async def test_signs_in_refreshes_once_and_signs_out(openai: OpenAi, auth: Auth, path: Path):
    assert (await openai.sign_in(auth, APPROVED)).first
    assert auth.email() == "me@example.com"
    assert await auth.token() == "access"
    assert auth.organization() == "workspace"
    assert openai.asked["client_id"] == CHATGPT.client_id
    assert openai.asked["originator"] == "ferrite"
    assert openai.asked["redirect_uri"].startswith("http://localhost:")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700

    # Two requests at once must not both spend the refresh token, and one that
    # is stopped midway must not lose the new one.
    expire(path)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await auth.token()
    assert await asyncio.gather(auth.token(), auth.token()) == ["renewed", "renewed"]
    assert openai.refreshes == ["refresh-1"]

    assert await auth.sign_out()
    assert auth.email() is None
    with pytest.raises(FerriteError, match="/login"):
        await auth.token()

    assert not (await openai.sign_in(auth, APPROVED)).first


async def test_a_refresh_can_leave_out_what_stays(openai: OpenAi, auth: Auth, path: Path):
    await openai.sign_in(auth, APPROVED)
    openai.short = True
    for _ in range(2):
        expire(path)
        await auth.token()
        _, tokens = store.read(path, SavedSignIn).signed_in()
        assert 800 < tokens.expires_at - time.time() <= 900
    assert openai.refreshes == ["refresh-1", "refresh-1"]


async def test_only_the_two_ports_of_codex_will_do(path: Path):
    def close(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.close()

    async with (
        await asyncio.start_server(close, "127.0.0.1", 0) as one,
        await asyncio.start_server(close, "127.0.0.1", 0) as two,
        httpx.AsyncClient() as http,
    ):
        ports = [server.sockets[0].getsockname()[1] for server in (one, two)]
        service = replace(CHATGPT, localhost_port=ports[0], fallback_port=ports[1])
        with pytest.raises(FerriteError, match="are in use"):
            await Auth(http, service, path).sign_in(lambda _: pytest.fail("no way back"))


async def test_only_a_refused_refresh_ends_the_session(openai: OpenAi, auth: Auth, path: Path):
    await openai.sign_in(auth, APPROVED)
    expire(path)
    openai.refusal = "temporarily_unavailable"
    with pytest.raises(FerriteError):
        await auth.token()
    assert auth.email() is not None
    openai.refusal = "refresh_token_reused"
    with pytest.raises(FerriteError, match="/login"):
        await auth.token()
    assert auth.email() is None


@pytest.mark.parametrize(
    ("answer", "claims", "error"),
    [
        ("error=access_denied", {}, "declined"),
        ("other=1", {}, "no sign-in code"),
        (APPROVED, {"sub": ""}, "no ChatGPT plan"),
        (APPROVED, {"https://api.openai.com/auth": {}}, "no ChatGPT plan"),
    ],
)
async def test_rejects_bad_answers(
    openai: OpenAi, auth: Auth, answer: str, claims: Json, error: str
):
    openai.claims = claims
    with pytest.raises(FerriteError, match=error):
        await openai.sign_in(auth, answer)
    assert auth.email() is None


async def test_a_second_account_does_not_slip_in_as_the_first(openai: OpenAi, auth: Auth):
    await openai.sign_in(auth, APPROVED)
    # The same person can have several workspaces, each with its own plan.
    openai.claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "other"}}
    with pytest.raises(FerriteError, match="/login new"):
        await openai.sign_in(auth, APPROVED)
    assert (await openai.sign_in(auth, APPROVED, other=True)).first
