"""Signing in, against a stand-in for OpenAI and the browser in front of it."""

import asyncio
import json
import time
from base64 import urlsafe_b64encode
from collections.abc import AsyncIterator
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.padding import PKCS1v15
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key
from cryptography.hazmat.primitives.hashes import SHA256

from ferrite import store
from ferrite.auth import (
    CALLBACK_PATH,
    CHATGPT,
    EARLY,
    OPENAI,
    REGISTRATION_ID,
    RESOURCE,
    SCOPES,
    Auth,
    SignedIn,
)
from ferrite.auth import Saved as SavedSignIn
from ferrite.errors import FerriteError
from ferrite.models import Json

ISSUER = OPENAI
APPROVED = "code=c&client_id=oaiapp_1"


def encode(data: bytes) -> str:
    return urlsafe_b64encode(data).rstrip(b"=").decode()


class OpenAi:
    def __init__(self) -> None:
        self.key = generate_private_key(65537, 2048)
        self.asked: dict[str, str] = {}
        """What the browser was last sent to sign in with."""
        self.claims: Json = {}
        """Overrides fields of the identity."""
        self.refusal: str | None = None
        """Answers refreshes with this error."""
        self.refreshes: list[str] = []
        self.scope = SCOPES
        self._visits: set[asyncio.Task[None]] = set()

    async def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/jwks.json":
            public = self.key.public_key().public_numbers()
            n, e = (encode(part.to_bytes(256)) for part in (public.n, public.e))
            return httpx.Response(200, json={"keys": [{"kid": "k", "n": n, "e": e}]})
        form = dict(parse_qsl(request.content.decode()))
        if request.url.path.endswith("/revoke"):
            return httpx.Response(200, json={})
        assert form["client_id"] == "oaiapp_1"
        assert form["resource"] == RESOURCE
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
            return httpx.Response(
                200, json=answer | {"access_token": "renewed", "refresh_token": "refresh-2"}
            )
        challenge = encode(sha256(form["code_verifier"].encode()).digest())
        assert self.asked["code_challenge"] == challenge
        assert self.asked["redirect_uri"] == form["redirect_uri"]
        claims = {
            "iss": ISSUER,
            "aud": ["oaiapp_1"],
            "exp": int(time.time()) + 60,
            "nonce": self.asked["nonce"],
            "sub": "user",
            "email": "me@example.com",
        }
        return httpx.Response(
            200,
            json=answer | {"id_token": self.sign(claims | self.claims), "scope": self.scope},
        )

    def sign(self, claims: Json) -> str:
        header = {"alg": "RS256", "kid": "k"}
        signed = ".".join(encode(json.dumps(part).encode()) for part in (header, claims))
        return f"{signed}.{encode(self.key.sign(signed.encode(), PKCS1v15(), SHA256()))}"

    async def sign_in(self, auth: Auth, answer: str, *, other: bool = False) -> SignedIn:
        """Signs in, with `answer` as the query the browser returns with."""

        async def visit(url: str) -> None:
            async with httpx.AsyncClient(timeout=5) as browser:
                launch = await browser.get(url)
                assert launch.status_code == 302
                assert "no-store" in launch.headers["cache-control"]
                self.asked = dict(parse_qsl(urlsplit(launch.headers["location"]).query))
                origin = self.asked["redirect_uri"].removesuffix(CALLBACK_PATH)
                # Neither of these may count as the answer.
                for stray in ("/favicon.ico", f"{CALLBACK_PATH}?state=forged&code=c"):
                    assert (await browser.get(origin + stray)).status_code == 404
                state = self.asked["state"]
                page = await browser.get(f"{origin}{CALLBACK_PATH}?state={state}&{answer}")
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
        yield Auth(http, CHATGPT, path)


def expire(path: Path) -> None:
    saved = store.read(path, SavedSignIn)
    _, tokens = saved.signed_in()
    tokens.expires_at = int(time.time()) + EARLY
    store.write(path, saved)


async def test_signs_in_refreshes_once_and_signs_out(openai: OpenAi, auth: Auth, path: Path):
    assert (await openai.sign_in(auth, APPROVED)).first
    assert auth.email() == "me@example.com"
    assert await auth.token() == "access"
    assert openai.asked["client_id"] == REGISTRATION_ID
    host = openai.asked["ext_agent_host_id"]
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

    # Signing in again reuses the registration.
    assert not (await openai.sign_in(auth, "code=c")).first
    assert openai.asked["client_id"] == "oaiapp_1"
    assert openai.asked["ext_agent_host_id"] == host
    assert "id_token_hint" not in openai.asked


async def test_reauthorization_skips_the_account_prompt(openai: OpenAi, auth: Auth, path: Path):
    await openai.sign_in(auth, APPROVED)
    account = store.read(path, SavedSignIn).account
    assert account and account.id_token
    await openai.sign_in(auth, "code=c")
    assert openai.asked["id_token_hint"] == account.id_token
    assert openai.asked["login_hint"] == account.email
    assert openai.asked["client_id"] == account.client_id
    assert "agent_name_hint" not in openai.asked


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
        ("code=c", {}, "registering"),
        (APPROVED, {"nonce": "old"}, "not for this sign-in"),
        (APPROVED, {"aud": "other"}, "not for this sign-in"),
        (APPROVED, {"iss": "other"}, "not for this sign-in"),
        (APPROVED, {"exp": 1}, "not for this sign-in"),
    ],
)
async def test_rejects_bad_answers(
    openai: OpenAi, auth: Auth, answer: str, claims: Json, error: str
):
    openai.claims = claims
    with pytest.raises(FerriteError, match=error):
        await openai.sign_in(auth, answer)
    assert auth.email() is None


async def test_needs_the_plan(openai: OpenAi, auth: Auth):
    openai.scope = "openid email"
    with pytest.raises(FerriteError, match="not allowed"):
        await openai.sign_in(auth, APPROVED)


async def test_rejects_forged_identities(openai: OpenAi, auth: Auth):
    claims = {"iss": ISSUER, "aud": "a", "exp": time.time() // 1 + 60, "nonce": "n", "sub": "s"}
    good = openai.sign(claims)
    assert (await auth.verify(good, "a", "n")).sub == "s"
    forged = openai.sign(claims | {"sub": "someone else"})
    mixed = forged.rpartition(".")[0] + "." + good.rpartition(".")[2]
    with pytest.raises(FerriteError, match="signature"):
        await auth.verify(mixed, "a", "n")
    with pytest.raises(FerriteError, match="malformed"):
        await auth.verify("nonsense", "a", "n")


async def test_a_second_account_does_not_slip_in_as_the_first(openai: OpenAi, auth: Auth):
    await openai.sign_in(auth, APPROVED)
    openai.claims = {"sub": "other"}
    with pytest.raises(FerriteError, match="/login new"):
        await openai.sign_in(auth, APPROVED)
    assert (await openai.sign_in(auth, APPROVED, other=True)).first
