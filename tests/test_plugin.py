"""The plugin against the stand-in in stand_in.py, through the SDK's own invoke(). No request leaves this computer."""

from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from dify_plugin.entities.model import AIModelEntity, ModelFeature, ModelPropertyKey
from dify_plugin.entities.model.message import (
    ImagePromptMessageContent,
    PromptMessageTool,
    TextPromptMessageContent,
    UserPromptMessage,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from models import api
from models.llm.llm import AIAPINetworkLargeLanguageModel
from provider.aiapi_network import AIAPINetworkProvider
from tests.stand_in import COST, KEY, TEXT

ROOT = Path(__file__).resolve().parents[1]
PREDEFINED = [
    AIModelEntity.model_validate({**yaml.safe_load(path.read_text()), "fetch_from": "predefined-model"})
    for path in sorted((ROOT / "models/llm").glob("*.yaml"))
    if path.name != "_position.yaml"
]
MODEL = "deepseek-v4.1-flash"
OTHER = "glm-5.3-flash"
TOOL = PromptMessageTool(name="get_time", description="The time", parameters={"type": "object", "properties": {}})
PICTURE = ImagePromptMessageContent(format="png", mime_type="image/png", base64_data="iVBORw0KGgo=")


def ask(stream=True, model=MODEL, key=KEY, content="Hello", tools=None, **parameters):
    llm = AIAPINetworkLargeLanguageModel(PREDEFINED)
    messages = [UserPromptMessage(content=content)]
    return list(
        llm.invoke(model, {"api_key": key}, messages, parameters, tools=tools, stream=stream, user="end-user-7")
    )


def text(chunks):
    return "".join(chunk.delta.message.content or "" for chunk in chunks)


def models(stand_in):
    return [request["model"] for request in stand_in.requests]


@pytest.mark.parametrize("stream", [True, False])
def test_answer_and_its_cost(stand_in, stream):
    chunks = ask(stream)
    usage = chunks[-1].delta.usage
    assert text(chunks) == TEXT
    assert (usage.prompt_tokens, usage.completion_tokens) == (12, 9)
    assert usage.total_price == Decimal(str(COST)) and usage.currency == "USD"


def test_no_cost_in_the_answer_is_shown_as_zero(stand_in):
    stand_in.plan = ["no-cost"]
    assert ask()[-1].delta.usage.total_price == 0


def test_what_is_sent(stand_in):
    ask(temperature=0.2, retries=1, fallback_model=OTHER)
    assert stand_in.requests == [
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.2,
            "max_tokens": 8192,
        }
    ]
    assert stand_in.headers[0]["X-Title"] == "Dify"


@pytest.mark.parametrize("stream", [True, False])
def test_tool_call(stand_in, stream):
    calls = [call for chunk in ask(stream, tools=[TOOL]) for call in chunk.delta.message.tool_calls]
    assert [call.function.name for call in calls] == ["get_time"]


def test_json_schema(stand_in):
    ask(response_format="json_schema", json_schema='{"name": "a", "schema": {"type": "object"}}')
    schema = {"name": "a", "schema": {"type": "object"}}
    assert stand_in.requests[0]["response_format"] == {"type": "json_schema", "json_schema": schema}


@pytest.mark.parametrize("stream", [True, False])
def test_retries_wait_as_long_as_asked(stand_in, stream):
    stand_in.plan = ["429", "502"]
    assert text(ask(stream)) == TEXT
    assert models(stand_in) == [MODEL] * 3
    assert stand_in.waits == [3.0, 2.0]


def test_retries_can_be_turned_off(stand_in):
    stand_in.plan = ["503"]
    with pytest.raises(InvokeServerUnavailableError, match="503 model_unavailable .request req_stand_in"):
        ask(retries=0)
    assert len(stand_in.requests) == 1


def test_no_wait_beyond_twenty_seconds(stand_in):
    stand_in.plan = ["503-long"]
    with pytest.raises(InvokeServerUnavailableError):
        ask(retries=3)
    assert stand_in.waits == []


def test_fallback_model_answers_after_the_retries(stand_in):
    stand_in.plan = ["503", "503", "503"]
    chunks = ask(fallback_model="custom-model", max_tokens=5000)
    assert text(chunks) == TEXT and chunks[-1].model == "custom-model"
    assert models(stand_in) == [MODEL] * 3 + ["custom-model"]
    assert stand_in.requests[-1]["max_tokens"] == 2000  # the most this model writes


def test_fallback_for_a_model_that_is_gone(stand_in):
    stand_in.plan = ["404"]
    ask(fallback_model=OTHER)
    assert models(stand_in) == [MODEL, OTHER]


def test_fallback_is_tried_once(stand_in):
    stand_in.plan = ["503", "503"]
    with pytest.raises(InvokeServerUnavailableError, match=f"{MODEL}: 503 .*{OTHER}: 503"):
        ask(retries=0, fallback_model=OTHER)
    assert models(stand_in) == [MODEL, OTHER]


@pytest.mark.parametrize(
    ("wanted", "missing"),
    [
        ({"content": [TextPromptMessageContent(data="What is this?"), PICTURE]}, "vision"),
        ({"tools": [TOOL]}, "multi-tool-call"),
        ({"response_format": "json_object"}, "structured-output"),
    ],
)
def test_fallback_that_cannot_take_the_request_is_skipped(stand_in, wanted, missing):
    stand_in.plan = ["503"]
    with pytest.raises(InvokeServerUnavailableError, match=f"plain-model was not used: it does not support {missing}"):
        ask(retries=0, fallback_model="plain-model", **wanted)
    assert models(stand_in) == [MODEL]


def test_unknown_fallback_is_named(stand_in):
    stand_in.plan = ["503"]
    with pytest.raises(InvokeServerUnavailableError, match="no-such-model was not used: That model does not exist"):
        ask(retries=0, fallback_model="no-such-model")


@pytest.mark.parametrize(
    ("step", "error"),
    [
        ("400", InvokeBadRequestError),
        ("402", InvokeBadRequestError),
        ("403", InvokeBadRequestError),
        ("html", InvokeServerUnavailableError),
        ("drop", InvokeConnectionError),
    ],
)
def test_never_sent_again(stand_in, step, error):
    stand_in.plan = [step]
    with pytest.raises(error):
        ask(fallback_model=OTHER)
    assert models(stand_in) == [MODEL]


def test_key_that_is_not_ready_does_not_use_the_fallback(stand_in):
    stand_in.plan = ["503-key"] * 3
    with pytest.raises(InvokeServerUnavailableError, match="still being set up"):
        ask(fallback_model=OTHER)
    assert models(stand_in) == [MODEL] * 3


def test_started_answer_is_not_repeated(stand_in):
    stand_in.plan = ["break"]
    with pytest.raises(InvokeError, match="upstream_error"):
        ask(fallback_model=OTHER)
    assert models(stand_in) == [MODEL]


def test_closed_port_is_tried_again(stand_in, monkeypatch):
    monkeypatch.setattr(api, "BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(InvokeConnectionError, match="Could not connect"):
        ask(fallback_model=OTHER)
    assert stand_in.waits == [1.0, 2.0]


def test_monthly_limit_is_not_reported_as_a_wrong_key(stand_in):
    stand_in.plan = ["402"]
    with pytest.raises(InvokeBadRequestError, match="monthly limit.*402 key_limit_reached"):
        ask()


def test_rate_limit_and_wrong_key_keep_their_type(stand_in):
    stand_in.plan = ["429"]
    with pytest.raises(InvokeRateLimitError):
        ask(retries=0)
    with pytest.raises(InvokeAuthorizationError) as caught:
        ask(key="wrong-key")
    assert "wrong-key" not in str(caught.value)


def test_key_check(stand_in):
    provider = AIAPINetworkProvider.__new__(AIAPINetworkProvider)
    provider.validate_provider_credentials({"api_key": KEY})
    with pytest.raises(CredentialsValidateFailedError, match="The API key is not valid. .401 invalid_api_key"):
        provider.validate_provider_credentials({"api_key": "wrong-key"})
    assert stand_in.requests == []  # no model was run


def test_model_added_by_id(stand_in):
    llm = AIAPINetworkLargeLanguageModel(PREDEFINED)
    credentials = {"api_key": KEY}
    llm.validate_credentials("custom-model", credentials)
    schema = llm.get_model_schema("custom-model", credentials)
    rules = {rule.name: rule for rule in schema.parameter_rules}
    assert schema.label.en_us == "Custom Model"
    assert schema.model_properties[ModelPropertyKey.CONTEXT_SIZE] == 64000
    assert (rules["max_tokens"].max, rules["max_tokens"].default) == (2000, 2000)
    assert ModelFeature.VISION in schema.features and "json_schema" in rules
    assert text(ask(model="custom-model")) == TEXT
    for wrong in ("no-such-model", "picture-model"):
        with pytest.raises(CredentialsValidateFailedError):
            llm.validate_credentials(wrong, credentials)


def test_token_count_of_a_tool_conversation():
    llm = AIAPINetworkLargeLanguageModel(PREDEFINED)
    assert llm.get_num_tokens(MODEL, {}, [UserPromptMessage(content="Hello")], [TOOL]) > 0


def test_predefined_models_have_no_price():
    position = yaml.safe_load((ROOT / "models/llm/_position.yaml").read_text())
    assert [model.model for model in PREDEFINED] == position
    assert all(model.pricing is None for model in PREDEFINED)
