import json
from collections.abc import Generator
from decimal import Decimal
from typing import Any

from dify_plugin import OAICompatLargeLanguageModel
from dify_plugin.entities import I18nObject
from dify_plugin.entities.model import (
    AIModelEntity,
    FetchFrom,
    ModelFeature,
    ModelPropertyKey,
    ModelType,
    ParameterRule,
    PriceInfo,
    PriceType,
)
from dify_plugin.entities.model.llm import LLMMode, LLMResult, LLMUsage
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessage,
    PromptMessageFunction,
    PromptMessageTool,
)
from dify_plugin.errors.model import CredentialsValidateFailedError

from models.api import MAX_RETRIES, post_chat, read_model

DEFAULT_RETRIES = 2
DEFAULT_MAX_TOKENS = 8192

# What the features in AI API's model list are called in Dify.
FEATURES = {
    "tools": [ModelFeature.TOOL_CALL, ModelFeature.MULTI_TOOL_CALL, ModelFeature.STREAM_TOOL_CALL],
    "reasoning": [ModelFeature.AGENT_THOUGHT],
    "vision": [ModelFeature.VISION],
    "json_mode": [ModelFeature.STRUCTURED_OUTPUT],
}
FALLBACK_HELP = (
    "The ID of another model. The request goes to it once when this model still fails after its retries, before any of "
    "the answer has arrived. You pay the price of the model that answers. Empty: no other model is tried."
)
RETRIES_HELP = (
    "How often a request is sent again after 429, 500, 502, 503 or a connection that could not be opened. Waits as "
    "long as the API asks, up to 20 seconds in total. A timeout or a started answer is never repeated."
)


def parameter_rules(max_output: int, structured: bool) -> list[dict[str, Any]]:
    """The settings of a model. scripts/generate_models.py writes the same ones into the predefined models."""
    rules: list[dict[str, Any]] = [
        {"name": "temperature", "use_template": "temperature"},
        {"name": "top_p", "use_template": "top_p"},
        {
            "name": "max_tokens",
            "use_template": "max_tokens",
            "required": True,
            "default": min(DEFAULT_MAX_TOKENS, max_output),
            "min": 1,
            "max": max_output,
        },
    ]
    if structured:
        rules += [
            {
                "name": "response_format",
                "label": {"en_US": "Response Format"},
                "type": "string",
                "required": False,
                "options": ["text", "json_object", "json_schema"],
            },
            {"name": "json_schema", "use_template": "json_schema"},
        ]
    rules += [
        {
            "name": "retries",
            "label": {"en_US": "Retries"},
            "type": "int",
            "help": {"en_US": RETRIES_HELP},
            "required": False,
            "default": DEFAULT_RETRIES,
            "min": 0,
            "max": MAX_RETRIES,
        },
        {
            "name": "fallback_model",
            "label": {"en_US": "Fallback Model"},
            "type": "string",
            "help": {"en_US": FALLBACK_HELP},
            "required": False,
        },
    ]
    return rules


class AIAPINetworkLargeLanguageModel(OAICompatLargeLanguageModel):
    def validate_credentials(self, model: str, credentials: dict) -> None:
        read_model(credentials.get("api_key") or "", model)

    def get_customizable_model_schema(self, model: str, credentials: dict) -> AIModelEntity:
        """A model added by ID takes its name, sizes and features from the model list of AI API."""
        entry = read_model(credentials.get("api_key") or "", model)
        features = entry.get("features") or []
        return AIModelEntity(
            model=model,
            label=I18nObject(en_US=entry.get("name") or model),
            model_type=ModelType.LLM,
            fetch_from=FetchFrom.CUSTOMIZABLE_MODEL,
            features=[feature for name in features for feature in FEATURES.get(name, [])],
            model_properties={
                ModelPropertyKey.MODE: LLMMode.CHAT.value,
                ModelPropertyKey.CONTEXT_SIZE: entry["context_length"],
            },
            parameter_rules=[
                ParameterRule.model_validate(rule)
                for rule in parameter_rules(entry["max_output_tokens"], "json_mode" in features)
            ],
        )

    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: list[PromptMessageTool] | None = None,
        stop: list[str] | None = None,
        stream: bool = True,
        user: str | None = None,
    ) -> LLMResult | Generator:
        del user  # the end user's ID stays in Dify
        api_key = credentials.get("api_key") or ""
        parameters = dict(model_parameters)
        retries = int(parameters.pop("retries", DEFAULT_RETRIES))
        fallback = (parameters.pop("fallback_model", None) or "").strip()
        if not self._has(model, credentials, ModelFeature.MULTI_TOOL_CALL):
            tools = None
        body = self._body(model, prompt_messages, parameters, tools, stop, stream)

        response, tried = post_chat(api_key, body, retries)
        note = ""
        if response is None and fallback and fallback != model and tried[-1].can_fall_back:
            note = self._fit(body, fallback, credentials)
            if not note:
                model = fallback
                response, failures = post_chat(api_key, body, 0)
                tried += failures
        if response is None:
            raise tried[-1].to_error(tried, note)

        response.encoding = "utf-8"
        chat = _chat(credentials)
        if stream:
            return self._handle_generate_stream_response(model, chat, response, prompt_messages, tools)
        with response:
            return self._handle_generate_response(model, chat, response, prompt_messages, tools)

    def _body(
        self,
        model: str,
        prompt_messages: list[PromptMessage],
        parameters: dict[str, Any],
        tools: list[PromptMessageTool] | None,
        stop: list[str] | None,
        stream: bool,
    ) -> dict[str, Any]:
        response_format = parameters.pop("response_format", None)
        json_schema = parameters.pop("json_schema", None)
        body: dict[str, Any] = {
            "model": model,
            "messages": [self._convert_prompt_message_to_dict(message, _chat({})) for message in prompt_messages],
            "stream": stream,
            **parameters,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}  # brings the token counts and the cost
        if response_format == "json_schema":
            try:
                body["response_format"] = {"type": "json_schema", "json_schema": json.loads(json_schema or "")}
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON Schema is not valid JSON: {error}") from None
        elif response_format:
            body["response_format"] = {"type": response_format}
        if tools:
            body["tools"] = [PromptMessageFunction(function=tool).model_dump() for tool in tools]
        if stop:
            body["stop"] = stop
        return body

    def _fit(self, body: dict[str, Any], fallback: str, credentials: dict) -> str:
        """Point the request at the fallback model, or say why that model cannot take it."""
        try:
            schema = self.get_model_schema(fallback, credentials)
        except CredentialsValidateFailedError as error:
            return f"The fallback model {fallback} was not used: {error}"
        contents = [message["content"] for message in body["messages"] if isinstance(message["content"], list)]
        needs = {
            ModelFeature.VISION: any(part["type"] != "text" for content in contents for part in content),
            ModelFeature.MULTI_TOOL_CALL: "tools" in body,
            ModelFeature.STRUCTURED_OUTPUT: body.get("response_format", {}).get("type", "text") != "text",
        }
        missing = [
            feature.value for feature, needed in needs.items() if needed and feature not in (schema.features or [])
        ]
        if missing:
            return f"The fallback model {fallback} was not used: it does not support {', '.join(missing)}."
        limit = next(rule.max for rule in schema.parameter_rules if rule.name == "max_tokens")
        body["model"] = fallback
        body["max_tokens"] = min(body["max_tokens"], int(limit))
        return ""

    def _has(self, model: str, credentials: dict, feature: ModelFeature) -> bool:
        return feature in (self.get_model_schema(model, credentials).features or [])

    def _get_response_usage(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        message: AssistantPromptMessage,
        usage: dict | None,
        tools: list[PromptMessageTool] | None = None,
    ) -> LLMUsage:
        """The total price is `cost_usd`: what the request took from the balance at AI API."""
        result = super()._get_response_usage(model, credentials, prompt_messages, message, usage, tools)
        cost = (usage or {}).get("cost_usd")
        if isinstance(cost, int | float):
            result.total_price = Decimal(str(cost))
        return result

    def get_price(self, model: str, credentials: dict, price_type: PriceType, tokens: int) -> PriceInfo:
        """No price list here: prices change, and AI API reports the cost of each request itself."""
        zero = Decimal(0)
        return PriceInfo(unit_price=zero, unit=zero, total_amount=zero, currency="USD")

    def get_num_tokens(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        tools: list[PromptMessageTool] | None = None,
    ) -> int:
        return super().get_num_tokens(model, _chat(credentials), prompt_messages, tools)


def _chat(credentials: dict) -> dict:
    """The settings the SDK's OpenAI format helpers expect."""
    return {**credentials, "mode": LLMMode.CHAT.value, "function_calling_type": "tool_call"}
