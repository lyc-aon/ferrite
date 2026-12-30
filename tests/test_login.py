"""Real loopback callbacks, isolated credentials and offline provider responses."""

import asyncio
import json
import time
from base64 import urlsafe_b64encode
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from conftest import STOP, events, text, usage

from ferrite import cli, store, tools
from ferrite.auth import ANTHROPIC, CHATGPT, Account, Auth, Saved, Tokens
from ferrite.backends import Backends, anthropic, deepseek, request_body, responses
from ferrite.errors import FerriteError
from ferrite.keys import DEEPSEEK, KeyAuth
from ferrite.login import Choice, Menu, choices
from ferrite.models import Effort, Json, Provider, Request, UserText


def account(slot: int) -> Account:
    return Account(
        client_id=f"registration-{slot}",
        subject="person",
        email="me@example.com",
        slot=slot,
        tokens=Tokens(
            access=f"access-{slot}", refresh="refresh", expires_at=int(time.time()) + 600
        ),
    )


async def test_switching_between_workspaces_with_the_same_email(config: Path):
    path = config / "chatgpt.json"
    store.write(path, Saved(account=account(1), others=[account(2)]))
    async with httpx.AsyncClient() as http:
        auth = Auth(http, CHATGPT, path)
        picker = choices([auth], "login", [])
        assert isinstance(picker, Menu)
        assert picker.options[0].label != picker.options[1].label
        assert "Active" in picker.options[0].detail
        await picker.options[1].run(lambda _: pytest.fail("should not need a browser"))
        assert await auth.token() == "access-2"
        await auth.select(1)
        assert await auth.token() == "access-1"


def test_shell_account_picker_and_logout(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    path = config / "anthropic.json"
    store.write(path, Saved(account=account(1), others=[account(2)]))

    def pick(prompt: str) -> str:
        return "3"

    monkeypatch.setattr("builtins.input", pick)
    assert cli.main(["login"]) == 0
    output = capsys.readouterr().out
    assert "ChatGPT" in output and "Anthropic #2" in output and "access-" not in output
    assert store.read(path, Saved).signed_in()[1].access == "access-2"
    assert cli.main(["logout", "anthropic", "2"]) == 0
    saved = store.read(path, Saved)
    assert saved.get(2).tokens is None and saved.get(1).tokens is not None
    assert cli.main(["login", "wrong"]) == 1
    assert cli.main(["login", "anthropic", "99"]) == 1


async def test_anthropic_busy_callback_port(config: Path):
    def close(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.close()

    async with await asyncio.start_server(close, "127.0.0.1", 0) as busy:
        port = busy.sockets[0].getsockname()[1]
        service = replace(ANTHROPIC, localhost_port=port)
        async with httpx.AsyncClient(trust_env=False, timeout=2) as browser:
            auth = Auth(browser, service, config / "anthropic.json")
            link: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            async with asyncio.TaskGroup() as tasks:
                login = tasks.create_task(auth.sign_in(link.set_result))
                launch = await browser.get(await asyncio.wait_for(link, 2))
                query = dict(parse_qsl(urlsplit(launch.headers["location"]).query))
                redirect = urlsplit(query["redirect_uri"])
                assert redirect.hostname == "localhost" and redirect.port != port
                assert redirect.path == "/callback"
                response = await browser.get(redirect.geturl(), params={"state": "wrong"})
                assert response.status_code == 404
                login.cancel()


async def test_anthropic_login_refresh_and_stream(config: Path):
    state = ""
    challenge = ""
    redirect = ""
    org = "organization"
    refreshed = 0
    sent: list[Json] = []

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal refreshed
        if request.url.host == "local":
            assert "authorization" not in request.headers
            assert request.headers["x-api-key"] == "local-key"
            return httpx.Response(200, json={"data": []})
        assert request.url.host == "api.anthropic.com"
        assert "x-api-key" not in request.headers
        assert "oauth-2025-04-20" in request.headers["anthropic-beta"]
        if request.url.path == "/v1/oauth/token":
            body = json.loads(request.content)
            assert body["client_id"] == ANTHROPIC.client_id
            if body["grant_type"] == "refresh_token":
                refreshed += 1
                assert body["refresh_token"] == "r1" and "resource" not in body
                return httpx.Response(
                    200, json={"access_token": "second", "refresh_token": "r2", "expires_in": 3600}
                )
            assert body["code"] == "auth-code" and body["state"] == state
            assert body["redirect_uri"] == redirect
            assert (
                urlsafe_b64encode(sha256(body["code_verifier"].encode()).digest())
                .decode()
                .rstrip("=")
                == challenge
            )
            return httpx.Response(
                200,
                json={
                    "access_token": "first",
                    "refresh_token": "r1",
                    "expires_in": 1,
                    "scope": "user:inference user:profile",
                    "account": {"uuid": "user", "email_address": "me@example.com"},
                    "organization": {"uuid": org},
                },
            )
        assert request.headers["authorization"] == "Bearer second"
        assert request.headers["user-agent"] == "claude-code/2.1.358 (external, cli)"
        assert request.headers["x-app"] == "cli"
        assert request.headers["anthropic-beta"].split(",") == [
            "interleaved-thinking-2025-05-14",
            "fine-grained-tool-streaming-2025-05-14",
            "claude-code-20250219",
            "oauth-2025-04-20",
        ]
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "test-claude",
                            "display_name": "Claude",
                            "max_input_tokens": 9999,
                            "max_tokens": 256,
                            "capabilities": {
                                "effort": {"high": {"supported": True}},
                                "thinking": {"types": {"adaptive": {"supported": True}}},
                            },
                        }
                    ]
                },
            )
        assert request.url.path == "/v1/messages"
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=events(*usage(20, 3), text("Hello"), STOP))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        auth = Auth(http, ANTHROPIC, config / "anthropic.json")
        backends = Backends(
            server=anthropic.Client(http, "http://local", "local-key"),
            chatgpt=responses.Client(
                http, "http://openai", Auth(http, CHATGPT, config / "chatgpt.json")
            ),
            claude=anthropic.Subscription(http, auth),
            deepseek=deepseek.Client(http, KeyAuth(http, DEEPSEEK, config / "deepseek.json")),
        )
        assert not (await backends.catalog()).models

        async def login() -> None:
            nonlocal state, challenge, redirect
            link: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            choice = choices(backends.accounts, "login", ["anthropic"])
            assert isinstance(choice, Choice)
            task = asyncio.create_task(choice.run(link.set_result))
            async with httpx.AsyncClient(trust_env=False, timeout=3) as browser:
                launch = await browser.get(await asyncio.wait_for(link, 2))
                url = urlsplit(launch.headers["location"])
                assert url.netloc == "claude.ai"
                query = dict(parse_qsl(url.query))
                assert "id_token_hint" not in query
                challenge, state, redirect = (
                    query["code_challenge"],
                    query["state"],
                    query["redirect_uri"],
                )
                assert redirect == f"http://localhost:{launch.url.port}/callback"
                assert (await browser.get(redirect + "?code=bad&state=bad")).status_code == 404
                await browser.get(redirect, params={"code": "auth-code", "state": state})
            await task

        await login()
        catalog = await backends.catalog()
        model = catalog.find(Provider.ANTHROPIC, "test-claude")
        assert model and model.efforts == (Effort.HIGH,) and model.context_len == 9999
        request = Request(
            model.id,
            [UserText("Hi")],
            Effort.HIGH,
            1000,
            system="You are ferrite.",
            tools=True,
        )
        assert await backends.text(model.provider, request_body(model.provider, request)) == (
            "Hello",
            False,
        )
        assert sent[0]["system"] == [
            {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
            {"type": "text", "text": "You are ferrite."},
        ]
        assert [t["name"] for t in sent[0]["tools"]] == [f"mcp__{t.name}" for t in tools.ALL]
        assert sent[0]["max_tokens"] == 256
        assert sent[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert refreshed == 1
        org = "other"
        with pytest.raises(FerriteError, match="different account"):
            await login()
        assert await auth.token() == "second"
        assert not (config / "chatgpt.json").exists()
        await auth.sign_out()
        assert not (await backends.catalog()).models


@pytest.mark.parametrize(
    ("headers", "message", "expected"),
    [
        ({}, "Error", "Your Claude plan may not allow access from Ferrite"),
        ({"retry-after": "12"}, "Error", "retry in 12s"),
        ({"retry-after-ms": "1501"}, "Too many requests", "Too many requests · retry in 2s"),
        ({"anthropic-ratelimit-unified-status": "rejected"}, "Error", "429 Too Many Requests"),
        ({}, "Monthly limit reached", "Monthly limit reached"),
    ],
)
async def test_claude_subscription_limits(
    config: Path, headers: dict[str, str], message: str, expected: str
):
    path = config / "anthropic.json"
    store.write(path, Saved(account=account(1)))
    posts = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-claude"}]})
        posts += 1
        error = {"type": "rate_limit_error", "message": message}
        return httpx.Response(429, headers=headers, json={"type": "error", "error": error})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = anthropic.Subscription(http, Auth(http, ANTHROPIC, path))
        (model,) = await client.models()
        with pytest.raises(FerriteError) as failure:
            async with client.reply({"model": model.id, "max_tokens": 8}):
                pytest.fail("a rejected request cannot start a stream")
        assert expected in str(failure.value)
        assert posts == 1


def test_claude_replays_signed_thinking_before_the_tool():
    from ferrite.chat import Chat, Prompt
    from ferrite.models import Model

    model = Model(Provider.ANTHROPIC, "test-claude", "Claude", 32_768, (Effort.HIGH,))
    chat = Chat(model=model)
    chat.ask(Prompt(prompt="read it"))
    decoder = anthropic.Decoder(subscription=True)
    signed = {"type": "thinking", "thinking": "check", "signature": "signed"}
    for data in [
        {"type": "content_block_start", "content_block": {"type": "thinking"}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "check"}},
        {
            "type": "content_block_delta",
            "delta": {"type": "signature_delta", "signature": "signed"},
        },
        {"type": "content_block_stop"},
        {
            "type": "content_block_start",
            "content_block": {"type": "tool_use", "id": "a", "name": "mcp__read"},
        },
        {"type": "content_block_stop"},
        STOP,
    ]:
        if (event := decoder.decode(data)) is not None:
            chat.receive(event)
    assert chat.pending_calls[0].name == "read"
    replay = anthropic.messages(chat.items(), subscription=True)
    assert replay[1]["content"][0] == signed
    assert replay[1]["content"][1]["id"] == "a"
    assert replay[1]["content"][1]["name"] == "mcp__read"
