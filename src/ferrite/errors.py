"""What can go wrong in ways the user should hear about, in their words."""


class FerriteError(Exception):
    """Something the user can understand, and often do something about."""


class TooLongError(FerriteError):
    """The request does not fit the model's context."""


class SessionEndedError(FerriteError):
    """The saved sign-in no longer works."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"your {provider} sign-in has ended; use /login to sign in again")
