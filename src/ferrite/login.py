"""The same account choices in the shell, Tern and the text terminal."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto

from ferrite.auth import Auth
from ferrite.errors import FerriteError


class Operation(Enum):
    ADD = auto()
    RECONNECT = auto()
    SWITCH = auto()
    LOGOUT = auto()


@dataclass(frozen=True)
class Choice:
    auth: Auth
    operation: Operation
    label: str
    detail: str
    slot: int | None = None

    async def run(self, launch: Callable[[str], object]) -> str:
        name = self.auth.service.name
        if self.operation == Operation.LOGOUT:
            if await self.auth.sign_out(self.slot):
                return f"Signed out of {name}."
            if self.auth.service.revoke:
                return f"Signed out here. {name} did not confirm revocation; check its settings."
            return f"Signed out of {name} on this machine."
        if self.operation == Operation.SWITCH:
            assert self.slot is not None
            profile = await self.auth.select(self.slot)
        else:
            profile = await self.auth.sign_in(
                launch, other=self.operation == Operation.ADD, slot=self.slot
            )
        return f"Using {name} as {profile.email}."


@dataclass(frozen=True)
class Menu:
    title: str
    options: list[Choice]


def choices(accounts: Sequence[Auth], command: str, args: Sequence[str]) -> Menu | Choice:
    """An explicit provider can go straight to the browser. A bare login
    always offers the picker, including when nothing has been saved yet."""
    logout = command == "logout"
    providers = {auth.service.provider.value: auth for auth in accounts}
    # /login new predates the provider picker.
    if not logout and list(args) == ["new"]:
        args = ["chatgpt", "new"]
    if args:
        if args[0] not in providers or len(args) > 2:
            raise FerriteError(f"use {command} followed by {' or '.join(providers)}")
        accounts = [providers[args[0]]]
    options: list[Choice] = []
    for auth in accounts:
        name = auth.service.name
        profiles = auth.profiles()
        for slot, email, current, connected in profiles:
            label = f"{name} #{slot} · {email}"
            if logout:
                if not connected:
                    continue
                action, detail = Operation.LOGOUT, "Sign out"
            elif not connected or current:
                action, detail = Operation.RECONNECT, "Sign in again"
            else:
                action, detail = Operation.SWITCH, "Switch"
            if current and connected:
                detail = "Active · " + detail
            options.append(Choice(auth, action, label, detail, slot))
        if not logout:
            label = f"Add {name} account" if profiles else f"Continue with {name}"
            options.append(Choice(auth, Operation.ADD, label, "Browser sign-in"))
    if not options:
        raise FerriteError("no signed-in account")
    if len(args) == 2:
        for choice in options:
            if args[1] == (str(choice.slot) if choice.slot else "new"):
                return choice
        raise FerriteError("no such account; run login to list accounts")
    if len(options) == 1 or (args and not logout and len(options) == 2):
        return options[0]
    return Menu("Sign out" if logout else "Accounts", options)
