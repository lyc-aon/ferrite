"""OpenCode Go, a subscription to open models and a few others, with an API key.

Its models have different formats of their own. All of them also take Chat
Completions, which the service translates.
https://opencode.ai/docs/console/go/
"""

from ferrite.backends import completions
from ferrite.keys import KeyService
from ferrite.models import Effort, Json, Model, Provider


class Client(completions.Client):
    url = "https://opencode.ai/inference/go/openai/v1"
    service = KeyService(
        Provider.OPENCODE,
        page="https://opencode.ai/console",
        check=f"{url}/models",
        variable="OPENCODE_API_KEY",
    )

    def headers(self, session: str) -> dict[str, str]:
        return {"x-opencode-session": f"ses_{session}"}

    def model(self, entry: Json) -> Model | None:
        can: Json = entry.get("capabilities") or {}
        # The free ones only work in OpenCode itself.
        tools: Json = can.get("tools") or {}
        if not tools.get("supported") or entry["id"].endswith("-free"):
            return None
        thinks: Json = can.get("reasoning") or {}
        levels = {"off" if x == "none" else x for x in thinks.get("effort") or ()}
        limit: Json = entry.get("limit") or {}
        return Model(
            Provider.OPENCODE,
            entry["id"],
            entry.get("name") or entry["id"],
            limit.get("input") or limit.get("context"),
            tuple(x for x in Effort if x in levels)
            or (Effort.HIGH if thinks.get("supported") else Effort.OFF,),
            max_tokens=limit.get("output"),
        )


TRAITS = completions.traits()
