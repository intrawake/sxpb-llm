import io
import json
import urllib.request

import pytest

from sxpb_llm import ChoiceAPIError, call_choice_api


URL = "https://example.invalid/v1"


def test_described_choice_with_probabilities_and_trace(monkeypatch):
    response = {
        "answers": [
            {
                "type": "choice",
                "name": "choice",
                "choice": "ship",
                "probabilities": [
                    {"value": "wait", "probability": 0.1},
                    {"value": "ship", "probability": 0.9},
                ],
            }
        ],
        "usage": {"input_tokens": 42},
    }
    sent = []

    def serve(request, timeout):
        assert request.full_url == URL + "/decisions"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout is None
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    result = call_choice_api(
        "model",
        "Ready",
        "Next step?",
        {"ship": "Release now", "wait": None},
        api_url=URL,
        api_key="test-key",
    )
    assert result.request["questions"][0]["choices"] == [
        {"value": "ship", "description": "Release now"},
        {"value": "wait"},
    ]
    assert sent == [result.request]
    assert result.response == response
    assert result.choice == "ship"
    assert result.probabilities == {"ship": 0.9, "wait": 0.1}


@pytest.mark.parametrize(
    "answer",
    [
        {"choice": "skip"},
        {"choice": "ship", "probabilities": [{"value": "wait", "probability": 1.2}]},
    ],
)
def test_invalid_answer_keeps_both_sides_of_exchange(monkeypatch, answer):
    response = {"answers": [{"type": "choice", "name": "choice", **answer}]}
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **kw: io.BytesIO(json.dumps(response).encode()),
    )
    with pytest.raises(ChoiceAPIError) as error:
        call_choice_api("model", "Ready", "Next step?", ["ship", "wait"], api_url=URL)
    assert error.value.response == response
    assert error.value.request["questions"][0]["choices"] == [
        {"value": "ship"},
        {"value": "wait"},
    ]


def test_systemone_preserves_conversation_and_keyed_answer(monkeypatch):
    weights = {"ship": 0.9, "wait": 0.1}
    answer = {"type": "choice", "choice": "ship", "probabilities": weights}
    response = {"answers": {"next": answer}}

    def serve(request, timeout):
        assert request.full_url == URL + "/systemone"
        body = json.loads(request.data)
        assert body["state"] == {"messages": [{"role": "user", "content": "Ready"}]}
        assert body["questions"]["next"]["criteria"] == {
            "ship": "Release",
            "wait": "wait",
        }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    result = call_choice_api(
        "model",
        "Ready",
        "Next step?",
        {"ship": "Release", "wait": None},
        name="next",
        api_url=URL,
        systemone=True,
    )
    assert result.choice == "ship" and result.probabilities == weights
    assert result.response == response


def test_timeout_is_not_retried_or_mistaken_for_a_bad_answer(monkeypatch):
    calls = []

    def fail(request, timeout):
        calls.append(timeout)
        raise TimeoutError

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(ChoiceAPIError) as error:
        call_choice_api(
            "model", "Ready", "Next step?", ["ship", "wait"], api_url=URL, timeout=5
        )
    assert calls == [5]
    assert error.value.response is None
