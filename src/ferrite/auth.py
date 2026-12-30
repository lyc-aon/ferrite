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
from pydantic import BaseModel, Field, ValidationError

from ferrite import store
from ferrite.errors import FerriteError, SessionEndedError
from ferrite.models import Provider

if TYPE_CHECKING:
    from ferrite.backends.http import LazyClient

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
    localhost_port: int
    fallback_port: int = 0
    """If that one is taken. 0 is any."""
    revoke: str | None = None


OPENAI = "https://auth.openai.com"
CHATGPT = Service(
    Provider.CHATGPT,
    "ChatGPT",
    f"{OPENAI}/oauth/authorize",
    f"{OPENAI}/oauth/token",
    "openid profile email offline_access",
    "/auth/callback",
    # Codex's own, as in other harnesses. Only its two ports are allowed.
    "app_EMoamEEZ73f0CkXaXp7hrann",
    localhost_port=1455,
    fallback_port=1457,
    revoke=f"{OPENAI}/oauth/revoke",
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
    """Outlives its session. Slots stay stable across switches."""

    client_id: str
    subject: str
    email: str
    tokens: Tokens | None = None
    slot: int = 1
    organization: str | None = None
    """For ChatGPT, the workspace whose plan is used."""
    scopes: list[str] = []
    login_id: str = ""
    """Scopes cached model metadata to a login, not a short-lived token."""

    @property
    def identity(self) -> tuple[str, str, str | None]:
        return self.client_id, self.subject, self.organization


class Saved(BaseModel):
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
    refresh_token: str | None = None
    expires_in: int | None = None
    id_token: str | None = None
    scope: str = ""
    account: _User | None = None
    organization: _Organization | None = None

    def tokens(self, before: Tokens | None = None) -> Tokens:
        """A refresh may leave out what stays the same."""
        refresh = self.refresh_token or (before.refresh if before else None)
        expires_at = (
            int(time.time()) + self.expires_in
            if self.expires_in is not None
            else _claims(self.access_token).exp
        )
        if not refresh or not expires_at:
            raise FerriteError("the sign-in answer is incomplete")
        return Tokens(access=self.access_token, refresh=refresh, expires_at=expires_at)


class _Plan(BaseModel):
    chatgpt_account_id: str | None = None


class _Claims(BaseModel):
    sub: str = ""
    exp: int | None = None
    email: str | None = None
    plan: _Plan = Field(default=_Plan(), alias="https://api.openai.com/auth")


def _claims(token: str) -> _Claims:
    """What a token says. It came straight from the service over TLS, so its
    signature has nothing to add."""
    try:
        return _Claims.model_validate_json(_decode(token.split(".")[1]))
    except (ValueError, LookupError):
        raise FerriteError("malformed identity") from None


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

    def organization(self) -> str | None:
        account = self._read().account
        return account.organization if account else None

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
            known = saved.get(slot) if slot is not None else saved.account
            if other:
                known = None

        state, verifier = (secrets.token_urlsafe(32) for _ in range(2))
        async with _Callbacks.listen(state, service) as callbacks:
            query = {
                "client_id": service.client_id,
                "response_type": "code",
                "redirect_uri": callbacks.address,
                "scope": service.scopes,
                "state": state,
                "code_challenge_method": "S256",
                "code_challenge": _encode(sha256(verifier.encode()).digest()),
            }
            if service.provider == Provider.CHATGPT:
                query.update(
                    id_token_add_organizations="true",
                    codex_cli_simplified_flow="true",
                    originator="ferrite",
                )
            else:
                query["code"] = "true"
            # Keep the attempt's secrets out of terminal output, history and arguments.
            open_page(callbacks.launch(f"{service.authorize}?{urlencode(query)}"))
            async with callbacks.answer() as answer:
                extra = {"state": state} if service.provider == Provider.ANTHROPIC else {}
                response = await self._ask_for_tokens(
                    grant_type="authorization_code",
                    client_id=service.client_id,
                    code=answer["code"],
                    code_verifier=verifier,
                    redirect_uri=callbacks.address,
                    **extra,
                )
                account = self._identity(response)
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

    def _identity(self, result: _TokenResponse) -> Account:
        client_id, scopes = self.service.client_id, result.scope.split()
        if self.service.provider == Provider.CHATGPT:
            if not result.id_token:
                raise FerriteError("OpenAI sent no identity")
            claims = _claims(result.id_token)
            if not claims.sub or not claims.plan.chatgpt_account_id:
                raise FerriteError("this account has no ChatGPT plan to use")
            return Account(
                client_id=client_id,
                subject=claims.sub,
                organization=claims.plan.chatgpt_account_id,
                email=claims.email or "ChatGPT",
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
                )
            except SessionEndedError:
                account.tokens = None
                store.write(self._path, saved)
                raise
            if response.scope:
                account.scopes = response.scope.split()
            account.tokens = response.tokens(tokens)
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
                    response = await self._http.post(self.service.revoke, json=form, timeout=10)
                    confirmed = response.is_success
                except httpx.TransportError:
                    pass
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
            try:
                port = await callbacks._bind(listeners, service.localhost_port)
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                await listeners.aclose()
                port = await callbacks._second(listeners, service)
            callbacks.address = f"http://localhost:{port}{service.callback}"
            callbacks._origin = f"http://127.0.0.1:{port}"
            try:
                yield callbacks
            finally:
                callbacks._destination = ""

    async def _second(self, listeners: AsyncExitStack, service: Service) -> int:
        try:
            return await self._bind(listeners, service.fallback_port)
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            raise FerriteError(
                f"ports {service.localhost_port} and {service.fallback_port} are in use; "
                "finish or close any other sign-in first"
            ) from None

    async def _bind(self, listeners: AsyncExitStack, wanted: int) -> int:
        primary = await asyncio.start_server(self._serve, "127.0.0.1", wanted)
        await listeners.enter_async_context(primary)
        port = primary.sockets[0].getsockname()[1]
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
