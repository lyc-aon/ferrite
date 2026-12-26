"""Sign in with ChatGPT: registers ferrite with the user's account in the browser
and keeps the tokens fresh.

https://developers.openai.com/siwc/token-sharing-open-source/sign-in
"""

import asyncio
import json
import secrets
import time
import uuid
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.padding import PKCS1v15
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers
from cryptography.hazmat.primitives.hashes import SHA256
from pydantic import BaseModel, ValidationError

from ferrite import store
from ferrite.errors import FerriteError, SessionEndedError

REGISTRATION_ID = "dynamic_agent_client"
"""What a client that has no ID of its own registers with."""
RESOURCE = "https://api.openai.com/v1"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
CALLBACK_PATH = "/auth/callback"
EARLY = 120
"""Renew tokens this many seconds before they expire."""
_PATIENCE = 600
"""How long the user may take to sign in, in seconds."""

_SESSION_ENDED = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


class Tokens(BaseModel):
    access: str
    refresh: str
    expires_at: int
    """Unix seconds."""


class Account(BaseModel):
    """An account ferrite is registered with. Outlives its tokens, so signing in
    again needs no new registration."""

    client_id: str
    subject: str
    email: str
    tokens: Tokens | None = None


class Saved(BaseModel):
    host_id: str | None = None
    """Names this computer to OpenAI. Kept for good, also when signed out."""
    account: Account | None = None

    def signed_in(self) -> tuple[Account, Tokens]:
        if self.account is None or self.account.tokens is None:
            raise FerriteError("not signed in to ChatGPT; use /login")
        return self.account, self.account.tokens

    def fresh_token(self) -> str | None:
        """The access token, unless it is about to expire."""
        _, tokens = self.signed_in()
        return tokens.access if tokens.expires_at > time.time() + EARLY else None


class _TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    expires_in: int
    id_token: str | None = None
    scope: str = ""

    def tokens(self) -> Tokens:
        return Tokens(
            access=self.access_token,
            refresh=self.refresh_token,
            expires_at=int(time.time()) + self.expires_in,
        )


class _Claims(BaseModel):
    iss: str
    aud: str | list[str]
    exp: int
    sub: str
    nonce: str | None = None
    email: str | None = None


class _Key(BaseModel):
    kid: str
    n: str = ""
    e: str = ""


class _Keys(BaseModel):
    keys: list[_Key]


@dataclass(frozen=True)
class SignedIn:
    email: str
    first: bool
    """This is ferrite's first sign-in with the account."""


class Auth:
    def __init__(self, http: httpx.AsyncClient, issuer: str, path: Path) -> None:
        self._http = http
        self._issuer = issuer
        self._path = path
        self._refreshing: asyncio.Task[str] | None = None

    def email(self) -> str | None:
        """The signed-in account."""
        account = self._read().account
        return account.email if account and account.tokens else None

    async def sign_in(self, open_page: Callable[[str], object], *, other: bool = False) -> SignedIn:
        """Signs in through the browser, which `open_page` is given the address
        for. `other` registers another account instead of the saved one."""
        saved = self._read()
        if saved.host_id is None:
            # Must be on disk before OpenAI first hears of it.
            saved.host_id = f"urn:uuid:{uuid.uuid4()}"
            store.write(self._path, saved)
        known = None if other else saved.account

        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        async with _Callbacks.listen(state) as callbacks:
            query = {
                "response_type": "code",
                "redirect_uri": callbacks.address,
                "scope": SCOPES,
                "resource": RESOURCE,
                "state": state,
                "nonce": nonce,
                "code_challenge_method": "S256",
                "code_challenge": _encode(sha256(verifier.encode()).digest()),
                "ext_agent_host_id": saved.host_id,
            }
            if known:
                query |= {"client_id": known.client_id, "login_hint": known.email}
            else:
                query |= {"client_id": REGISTRATION_ID, "agent_name_hint": "ferrite"}
            open_page(f"{self._issuer}/api/accounts/authorize?{urlencode(query)}")

            # The browser shows the outcome too.
            async with callbacks.answer() as answer:
                client_id = _registered(answer, known)
                response = await self._ask_for_tokens(
                    grant_type="authorization_code",
                    client_id=client_id,
                    code=answer["code"],
                    code_verifier=verifier,
                    redirect_uri=callbacks.address,
                    resource=RESOURCE,
                )
                if response.id_token is None:
                    raise FerriteError("OpenAI sent no identity")
                claims = await self.verify(response.id_token, client_id, nonce)
                if known and claims.sub != known.subject:
                    raise FerriteError("that is a different account; use /login new to switch")
                if PLAN_SCOPE not in response.scope.split(" "):
                    raise FerriteError("ferrite was not allowed to use your ChatGPT plan")

        account = Account(
            client_id=client_id,
            subject=claims.sub,
            email=claims.email or "ChatGPT",
            tokens=response.tokens(),
        )
        async with self._locked():
            store.write(self._path, Saved(host_id=saved.host_id, account=account))
        return SignedIn(account.email, first=known is None)

    async def token(self) -> str:
        """A valid access token, renewed first if it is about to expire."""
        if token := self._read().fresh_token():
            return token
        # Stopping a reply cancels this. The refresh must still finish: it uses
        # up the old refresh token, so its answer has to be saved.
        if self._refreshing is None or self._refreshing.done():
            self._refreshing = asyncio.create_task(self._refresh())
        return await asyncio.shield(self._refreshing)

    async def _refresh(self) -> str:
        # A refresh token works once, so only one process may use it. Another
        # may have done so while this one waited.
        async with self._locked():
            saved = self._read()
            if token := saved.fresh_token():
                return token
            account, tokens = saved.signed_in()
            try:
                response = await self._ask_for_tokens(
                    grant_type="refresh_token",
                    client_id=account.client_id,
                    refresh_token=tokens.refresh,
                    resource=RESOURCE,
                )
            except SessionEndedError:
                account.tokens = None
                store.write(self._path, saved)
                raise
            account.tokens = response.tokens()
            store.write(self._path, saved)
            return account.tokens.access

    async def sign_out(self) -> bool:
        """Forgets the tokens. Returns whether OpenAI confirmed ending the session."""
        async with self._locked():
            saved = self._read()
            account, tokens = saved.signed_in()
            form = {
                "token": tokens.refresh,
                "token_type_hint": "refresh_token",
                "client_id": account.client_id,
            }
            try:
                url = f"{self._issuer}/api/accounts/oauth/revoke"
                response = await self._http.post(url, data=form, timeout=10)
                confirmed = response.is_success
            except httpx.TransportError:
                confirmed = False
            account.tokens = None
            store.write(self._path, saved)
            return confirmed

    def _read(self) -> Saved:
        return store.read(self._path, Saved)

    @asynccontextmanager
    async def _locked(self) -> AsyncGenerator[None]:
        """Waits in a thread for other processes to be done with the file."""
        lock = store.locked(self._path)
        await asyncio.to_thread(lock.__enter__)
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    async def _ask_for_tokens(self, **form: str) -> _TokenResponse:
        try:
            url = f"{self._issuer}/api/accounts/oauth/token"
            response = await self._http.post(url, data=form, timeout=30)
        except httpx.TransportError as error:
            raise FerriteError("cannot reach OpenAI") from error
        if response.is_success:
            try:
                return _TokenResponse.model_validate_json(response.content)
            except ValidationError:
                # The body holds tokens, so it must not end up in an error.
                raise FerriteError("unexpected answer from OpenAI") from None
        code, detail = "", ""
        try:
            body = response.json()
        except ValueError:
            body = None
        match body:
            case {"error": str(code), "error_description": str(detail)}:
                pass
            case {"error": {**error}}:
                code, detail = error.get("code") or "", error.get("message") or ""
            case {"error": str(code)}:
                pass
            case _:
                pass
        if code in _SESSION_ENDED:
            raise SessionEndedError
        status = f"{response.status_code} {response.reason_phrase}"
        raise FerriteError(f"OpenAI refused: {status} {code} {detail}".rstrip())

    async def verify(self, token: str, client_id: str, nonce: str) -> _Claims:
        """Checks that OpenAI issued `token` to `client_id` for this attempt."""
        try:
            signed, signature = token.rsplit(".", 1)
            header, claims = (json.loads(_decode(part)) for part in signed.split("."))
            claims = _Claims.model_validate(claims)
            algorithm, key_id = header["alg"], header["kid"]
        except (ValueError, LookupError, TypeError):
            raise FerriteError("malformed identity") from None
        if algorithm != "RS256":
            raise FerriteError("unexpected identity signature")
        await self._check_signature(signed, signature, key_id)
        audience = [claims.aud] if isinstance(claims.aud, str) else claims.aud
        if (
            claims.iss != self._issuer
            or client_id not in audience
            or claims.exp <= time.time()
            or claims.nonce != nonce
        ):
            raise FerriteError("the identity is not for this sign-in")
        return claims

    async def _check_signature(self, signed: str, signature: str, key_id: str) -> None:
        try:
            response = await self._http.get(f"{self._issuer}/.well-known/jwks.json", timeout=30)
            keys = _Keys.model_validate_json(response.content).keys
        except (httpx.TransportError, ValidationError) as error:
            raise FerriteError("could not get OpenAI's keys") from error
        key = next((key for key in keys if key.kid == key_id), None)
        if key is None:
            raise FerriteError("identity signed with an unknown key")
        try:
            public = RSAPublicNumbers(_number(key.e), _number(key.n)).public_key()
            public.verify(_decode(signature), signed.encode(), PKCS1v15(), SHA256())
        except (InvalidSignature, ValueError):
            raise FerriteError("the identity's signature is wrong") from None


def _registered(answer: dict[str, str], known: Account | None) -> str:
    """The client ID to go on with."""
    client_id = answer.get("client_id")
    if known:
        if client_id not in (None, known.client_id):
            raise FerriteError("OpenAI answered for a different registration")
        return known.client_id
    if client_id in (None, REGISTRATION_ID):
        raise FerriteError("OpenAI did not finish registering ferrite")
    return client_id


class _Callbacks:
    """Serves the redirect address until the browser arrives with an answer to
    this attempt. Browsers also open idle connections and ask for icons."""

    def __init__(self, state: str) -> None:
        self.address = ""
        self._state = state
        self._arrived: asyncio.Future[tuple[dict[str, str], asyncio.StreamWriter]]
        self._arrived = asyncio.get_running_loop().create_future()

    @classmethod
    @asynccontextmanager
    async def listen(cls, state: str) -> AsyncGenerator["_Callbacks"]:
        callbacks = cls(state)
        server = await asyncio.start_server(callbacks._serve, "127.0.0.1", 0)
        try:
            port = server.sockets[0].getsockname()[1]
            callbacks.address = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
            yield callbacks
        finally:
            server.close()

    @asynccontextmanager
    async def answer(self) -> AsyncGenerator[dict[str, str]]:
        """What the browser came back with. At the end it is told whether that
        worked out."""
        try:
            async with asyncio.timeout(_PATIENCE):
                answer, browser = await self._arrived
        except TimeoutError:
            raise FerriteError("nobody finished signing in within ten minutes") from None
        worked = False
        try:
            if error := answer.get("error"):
                declined = error == "access_denied"
                raise FerriteError(
                    "sign-in was declined" if declined else f"OpenAI could not sign you in: {error}"
                )
            if "code" not in answer:
                raise FerriteError("OpenAI sent no sign-in code")
            yield answer
            worked = True
        finally:
            await _show(browser, worked=worked)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(2):
                request = await reader.readuntil(b"\r\n\r\n")
            method, target, _ = request.decode(errors="replace").split(" ", 2)
            url = urlsplit(target)
        except (OSError, EOFError, asyncio.LimitOverrunError, TimeoutError, ValueError):
            writer.close()
            return
        answer = {name: values[0] for name, values in parse_qs(url.query).items()}
        ours = method == "GET" and url.path == CALLBACK_PATH and answer.get("state") == self._state
        if ours and not self._arrived.done():
            self._arrived.set_result((answer, writer))
            return
        writer.write(b"HTTP/1.1 404 Not Found\r\nconnection: close\r\ncontent-length: 0\r\n\r\n")
        writer.close()


async def _show(browser: asyncio.StreamWriter, *, worked: bool) -> None:
    text = (
        "You're signed in to ferrite. You can close this tab."
        if worked
        else "Sign-in did not work. Ferrite shows why."
    )
    page = (
        "<!doctype html><meta charset=utf-8><title>ferrite</title>"
        f'<body style="font:16px system-ui;margin:20vh auto;text-align:center">{text}'
    ).encode()
    head = (
        "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\n"
        f"content-length: {len(page)}\r\ncache-control: no-store\r\nconnection: close\r\n\r\n"
    )
    try:
        browser.write(head.encode() + page)
        await browser.drain()
        browser.close()
    except OSError:
        # A closed tab is no problem.
        pass


def _encode(data: bytes) -> str:
    return urlsafe_b64encode(data).rstrip(b"=").decode()


def _decode(text: str) -> bytes:
    return urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _number(text: str) -> int:
    return int.from_bytes(_decode(text))
