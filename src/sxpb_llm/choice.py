"""Single-question choices through an OpenAI-compatible Decisions endpoint."""

import json
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    probabilities: dict[str, float]
    request: dict
    response: dict


class ChoiceAPIError(Exception):
    """A failed request (response is None) or an invalid answer."""

    def __init__(self, message: str, request: dict, response: dict | None = None):
        super().__init__(message)
        self.request = request
        self.response = response


def call_choice_api(
    model: str,
    context: str,
    question: str,
    choices: list[str] | dict[str, str | None],
    *,
    api_url: str,
    timeout: int | None = 0,
    api_key: str | None = None,
    name: str = "choice",
) -> ChoiceResult:
    """Ask once, with string values or a mapping from values to optional descriptions.

    Raises ValueError for invalid options and ChoiceAPIError for request or
    response failures. Missing probabilities produce an empty mapping.
    """
    if not isinstance(choices, (list, dict)) or len(choices) < 2:
        raise ValueError("Expected a list or mapping of at least two choices")
    values = dict.fromkeys(choices) if isinstance(choices, list) else choices
    if len(values) != len(choices):
        raise ValueError("Choice values must be distinct")
    options = []
    for value, description in values.items():
        if not isinstance(value, str) or not isinstance(description, (str, type(None))):
            raise ValueError(
                "Choices require string values and optional string descriptions"
            )
        option = {"value": value}
        if description is not None:
            option["description"] = description
        options.append(option)

    payload = {
        "model": model,
        "input": context,
        "questions": [
            {
                "type": "choice",
                "name": name,
                "instructions": question,
                "choices": options,
            }
        ],
    }
    base = (
        api_url.rstrip("/").removesuffix("/chat/completions").removesuffix("/decisions")
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{base}/decisions", data=json.dumps(payload).encode(), headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout or None) as response:
            result = json.load(response)
    except (OSError, ValueError) as exc:
        raise ChoiceAPIError(f"Decisions request failed: {exc}", payload) from exc

    if not isinstance(result, dict):
        raise ChoiceAPIError("Expected a Decisions response object", payload)
    match result.get("answers"):
        case [{"type": "choice", "name": key, "choice": str(choice)} as answer] if (
            key == name and choice in values
        ):
            entries = answer.get("probabilities", [])
        case _:
            raise ChoiceAPIError(
                "Expected one answer selecting an offered choice", payload, result
            )

    probabilities = {}
    if not isinstance(entries, list):
        raise ChoiceAPIError("Expected a list of choice probabilities", payload, result)
    for entry in entries:
        match entry:
            case {"value": str(value), "probability": (int() | float()) as p} if (
                value in values
                and value not in probabilities
                and not isinstance(p, bool)
                and 0 <= p <= 1
            ):
                probabilities[value] = float(p)
            case _:
                raise ChoiceAPIError("Invalid choice probability", payload, result)
    return ChoiceResult(choice, probabilities, payload, result)
