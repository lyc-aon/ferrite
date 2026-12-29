"""Browser OAuth, with one local account store per provider."""

import asyncio
import errno
import json
import secrets
import time
import uuid
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from ferrite import store
from ferrite.errors import FerriteError, SessionEndedError
from ferrite.models import Provider

if TYPE_CHECKING:
    from ferrite.backends.http import LazyClient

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


@dataclass(frozen=True)
class Service:
    provider: Provider
    name: str
    authorize: str
    token: str
    scopes: str
    callback: str
    client_id: str
    revoke: str | None = None
    localhost_port: int | None = None


OPENAI = "https://auth.openai.com"
CHATGPT = Service(
    Provider.CHATGPT,
    "ChatGPT",
    f"{OPENAI}/api/accounts/authorize",
    f"{OPENAI}/api/accounts/oauth/token",
    SCOPES,
    CALLBACK_PATH,
    REGISTRATION_ID,
    revoke=f"{OPENAI}/api/accounts/oauth/revoke",
)
ANTHROPIC = Service(
    Provider.ANTHROPIC,
    "Anthropic",
    "https://claude.ai/oauth/authorize",
    "https://api.anthropic.com/v1/oauth/token",
    "user:profile user:inference",
    "/callback",
    "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
    localhost_port=54545,
)
OAUTH_BETA = "oauth-2025-04-20"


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
    """A registration outlives its session. Slots stay stable across switches."""

    client_id: str
    subject: str
    email: str
    tokens: Tokens | None = None
    slot: int = 1
    organization: str | None = None
    id_token: str | None = None
    scopes: list[str] = []
    login_id: str = ""
    """Scopes cached model metadata to a login, not a short-lived token."""

    @property
    def identity(self) -> tuple[str, str, str | None]:
        return self.client_id, self.subject, self.organization


class Saved(BaseModel):
    host_id: str | None = None
    """Names this computer to OpenAI. Kept for good, also when signed out."""
    account: Account | None = None
    others: list[Account] = []

    def accounts(self) -> list[Account]:
        return sorted(
            [*self.others, *([self.account] if self.account else [])], key=lambda a: a.slot
        )

    def get(self, slot: int) -> Account:
        for account in self.accounts():
            if account.slot == slot:
                return account
        raise FerriteError("no such account; use /login")

    def activate(self, account: Account) -> None:
        accounts = self.accounts()
        previous = next((a for a in accounts if a.identity == account.identity), None)
        account.slot = previous.slot if previous else len(accounts) + 1
        self.others = [a for a in accounts if a.slot != account.slot]
        self.account = account

    def signed_in(self) -> tuple[Account, Tokens]:
        if self.account is None or self.account.tokens is None:
            raise FerriteError("not signed in; use /login")
        return self.account, self.account.tokens

    def fresh_token(self) -> str | None:
        """The access token, unless it is about to expire."""
        _, tokens = self.signed_in()
        return tokens.access if tokens.expires_at > time.time() + EARLY else None


class _User(BaseModel):
    uuid: str
    email_address: str


class _Organization(BaseModel):
    uuid: str


class _TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    expires_in: int
    id_token: str | None = None
    scope: str = ""
    account: _User | None = None
    organization: _Organization | None = None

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
    def __init__(
        self, http: "httpx.AsyncClient | LazyClient", service: Service, path: Path
    ) -> None:
        self._http = http
        self.service = service
        self._path = path
        self._refreshing: asyncio.Task[str] | None = None

    def email(self) -> str | None:
        """The signed-in account."""
        account = self._read().account
        return account.email if account and account.tokens else None

    def cache_scope(self) -> str | None:
        account = self._read().account
        if not account or not account.tokens:
            return None
        # A routine token refresh can reorder scopes while discovery is in flight.
        return json.dumps((account.identity, account.login_id))

    def profiles(self) -> list[tuple[int, str, bool, bool]]:
        """Only the fields a picker needs: number, label, active, connected."""
        saved = self._read()
        return [
            (a.slot, a.email, a is saved.account, a.tokens is not None) for a in saved.accounts()
        ]

    async def select(self, slot: int) -> SignedIn:
        async with self._locked():
            saved = self._read()
            account = saved.get(slot)
            if not account.tokens:
                raise FerriteError("sign in again with /login")
            saved.activate(account)
            store.write(self._path, saved)
            return SignedIn(account.email, first=False)

    async def sign_in(
        self, open_page: Callable[[str], object], *, other: bool = False, slot: int | None = None
    ) -> SignedIn:
        service = self.service
        async with self._locked():
            saved = self._read()
            if service.provider == Provider.CHATGPT and saved.host_id is None:
                saved.host_id = f"urn:uuid:{uuid.uuid4()}"
                store.write(self._path, saved)
            known = saved.get(slot) if slot is not None else saved.account
            if other:
                known = None

        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        async with _Callbacks.listen(state, service) as callbacks:
            query = {
                "client_id": known.client_id if known else service.client_id,
                "response_type": "code",
                "redirect_uri": callbacks.address,
                "scope": service.scopes,
                "state": state,
                "code_challenge_method": "S256",
                "code_challenge": _encode(sha256(verifier.encode()).digest()),
            }
            if service.provider == Provider.CHATGPT:
                assert saved.host_id is not None
                query.update(resource=RESOURCE, nonce=nonce, ext_agent_host_id=saved.host_id)
                if known:
                    query["login_hint"] = known.email
                    if known.id_token:
                        query["id_token_hint"] = known.id_token
                else:
                    query["agent_name_hint"] = "ferrite"
            else:
                query["code"] = "true"
            # Never put an ID token in terminal output, history or opener arguments.
            open_page(callbacks.launch(f"{service.authorize}?{urlencode(query)}"))
            async with callbacks.answer() as answer:
                client_id = service.client_id
                extra = {"state": state}
                if service.provider == Provider.CHATGPT:
                    client_id = _registered(answer, known)
                    extra = {"resource": RESOURCE}
                response = await self._ask_for_tokens(
                    grant_type="authorization_code",
                    client_id=client_id,
                    code=answer["code"],
                    code_verifier=verifier,
                    redirect_uri=callbacks.address,
                    **extra,
                )
                account = await self._identity(response, client_id, nonce)
                account.login_id = uuid.uuid4().hex
                if known and account.identity != known.identity:
                    command = "new" if service.provider == Provider.CHATGPT else "anthropic new"
                    raise FerriteError(
                        f"that is a different account; use /login {command} to switch"
                    )
                # Someone else could have logged in or refreshed while the browser was open.
                async with self._locked():
                    saved = self._read()
                    saved.activate(account)
                    store.write(self._path, saved)
        return SignedIn(account.email, first=known is None)

    async def _identity(self, result: _TokenResponse, client_id: str, nonce: str) -> Account:
        scopes = result.scope.split()
        if self.service.provider == Provider.CHATGPT:
            if not result.id_token:
                raise FerriteError("OpenAI sent no identity")
            claims = await self.verify(result.id_token, client_id, nonce)
            if PLAN_SCOPE not in scopes:
                raise FerriteError("ferrite was not allowed to use your ChatGPT plan")
            return Account(
                client_id=client_id,
                subject=claims.sub,
                email=claims.email or "ChatGPT",
                id_token=result.id_token,
                scopes=scopes,
                tokens=result.tokens(),
            )
        if not result.account or not result.organization:
            raise FerriteError("Anthropic did not identify the account and organization")
        if scopes and "user:inference" not in scopes:
            raise FerriteError("Anthropic did not grant permission to use Claude")
        return Account(
            client_id=client_id,
            subject=result.account.uuid,
            organization=result.organization.uuid,
            email=result.account.email_address,
            scopes=scopes,
            tokens=result.tokens(),
        )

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
                    **({"resource": RESOURCE} if self.service.provider == Provider.CHATGPT else {}),
                )
            except SessionEndedError:
                account.tokens = None
                store.write(self._path, saved)
                raise
            if response.scope:
                account.scopes = response.scope.split()
            account.tokens = response.tokens()
            store.write(self._path, saved)
            return account.tokens.access

    async def sign_out(self, slot: int | None = None) -> bool:
        """Forgets only the selected session. True if remote revocation succeeded."""
        async with self._locked():
            saved = self._read()
            account = saved.get(slot) if slot is not None else saved.account
            if not account or not (tokens := account.tokens):
                raise FerriteError("not signed in; use /login")
            confirmed = False
            if self.service.revoke:
                form = {
                    "token": tokens.refresh,
                    "token_type_hint": "refresh_token",
                    "client_id": account.client_id,
                }
                try:
                    response = await self._http.post(self.service.revoke, data=form, timeout=10)
                    confirmed = response.is_success
                except httpx.TransportError:
                    pass
            account.tokens = None
            account.id_token = None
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
            url = self.service.token
            if self.service.provider == Provider.ANTHROPIC:
                response = await self._http.post(
                    url, json=form, timeout=30, headers={"anthropic-beta": OAUTH_BETA}
                )
            else:
                response = await self._http.post(url, data=form, timeout=30)
        except httpx.TransportError as error:
            raise FerriteError(f"cannot reach {self.service.name}") from error
        if response.is_success:
            try:
                return _TokenResponse.model_validate_json(response.content)
            except ValidationError:
                raise FerriteError(f"unexpected answer from {self.service.name}") from None
        try:
            body = response.json()
        except ValueError:
            body = None
        match body:
            case {"error": str(code)} | {"error": {"code": str(code)}} if code in _SESSION_ENDED:
                raise SessionEndedError(self.service.name)
            case _:
                pass
        # Error descriptions can echo secrets or contain markup.
        raise FerriteError(f"{self.service.name} refused sign-in ({response.status_code})")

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
            claims.iss != OPENAI
            or client_id not in audience
            or claims.exp <= time.time()
            or claims.nonce != nonce
        ):
            raise FerriteError("the identity is not for this sign-in")
        return claims

    async def _check_signature(self, signed: str, signature: str, key_id: str) -> None:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.padding import PKCS1v15
        from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers
        from cryptography.hazmat.primitives.hashes import SHA256

        try:
            response = await self._http.get(f"{OPENAI}/.well-known/jwks.json", timeout=30)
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

    def __init__(self, state: str, path: str) -> None:
        self._path = path
        self._origin = ""
        self._launch = "/" + secrets.token_urlsafe(16)
        self._destination = ""
        self.address = ""
        self._state = state
        self._arrived: asyncio.Future[tuple[dict[str, str], asyncio.StreamWriter]]
        self._arrived = asyncio.get_running_loop().create_future()

    @classmethod
    @asynccontextmanager
    async def listen(cls, state: str, service: Service) -> AsyncGenerator["_Callbacks"]:
        callbacks = cls(state, service.callback)
        async with AsyncExitStack() as listeners:
            preferred = service.localhost_port
            try:
                port = await callbacks._bind(listeners, preferred)
            except OSError as error:
                if preferred is None or error.errno != errno.EADDRINUSE:
                    raise
                await listeners.aclose()
                port = await callbacks._bind(listeners, 0)
            host = "localhost" if preferred is not None else "127.0.0.1"
            callbacks.address = f"http://{host}:{port}{service.callback}"
            callbacks._origin = f"http://127.0.0.1:{port}"
            try:
                yield callbacks
            finally:
                callbacks._destination = ""

    async def _bind(self, listeners: AsyncExitStack, localhost_port: int | None) -> int:
        primary = await asyncio.start_server(self._serve, "127.0.0.1", localhost_port or 0)
        await listeners.enter_async_context(primary)
        port = primary.sockets[0].getsockname()[1]
        if localhost_port is not None:
            # Browsers may prefer ::1 for localhost. Never share the callback
            # port with another process listening on the other address family.
            try:
                companion = await asyncio.start_server(self._serve, "::1", port)
            except OSError as error:
                if error.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):
                    raise
            else:
                await listeners.enter_async_context(companion)
        return port

    def launch(self, destination: str) -> str:
        self._destination = destination
        return self._origin + self._launch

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
                    "sign-in was declined" if declined else "the provider could not sign you in"
                )
            if "code" not in answer:
                raise FerriteError("the provider sent no sign-in code")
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
        pending = method == "GET" and not self._arrived.done()
        if pending and url.path == self._launch and self._destination:
            writer.write(
                (
                    "HTTP/1.1 302 Found\r\nCache-Control: no-store\r\n"
                    "Referrer-Policy: no-referrer\r\nConnection: close\r\n"
                    f"Location: {self._destination}\r\nContent-Length: 0\r\n\r\n"
                ).encode()
            )
            writer.close()
            return
        ours = method == "GET" and url.path == self._path and answer.get("state") == self._state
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
