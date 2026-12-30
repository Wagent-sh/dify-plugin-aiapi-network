"""Requests to AI API (aiapi.network): the key check, the model list, and chat with retries.

What may be sent again follows https://docs.aiapi.network/api-reference/errors: a request refused with 429 or 503,
or failed with 500 or 502, cost nothing. A request that timed out or lost its connection may have finished and used
credit, so it is never repeated.
"""

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import requests
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from urllib3.exceptions import NewConnectionError

BASE_URL = "https://api.aiapi.network/v1"
CHAT_TIMEOUT = (10, 600)
LIST_TIMEOUT = (10, 30)
MODEL_CACHE_SECONDS = 300

MAX_RETRIES = 3
WAITS = (1.0, 2.0, 4.0)
WAIT_BUDGET = 20.0
# These concern the key or the whole service, so another model would be refused too.
NOT_ABOUT_THE_MODEL = frozenset({"key_not_ready", "capacity_reached"})
MODEL_GONE = frozenset({"model_not_found", "model_unavailable"})


@dataclass(frozen=True)
class Failure:
    """Why one attempt got no answer. `status` is None when no connection was opened."""

    model: str
    status: int | None = None
    code: str = ""
    message: str = ""
    request_id: str = ""
    retry_after: float | None = None

    @property
    def can_repeat(self) -> bool:
        if self.status in (500, 502):
            return bool(self.code)  # without a code the error is not from the API itself, and the request may have run
        return self.status in (None, 429, 503)

    @property
    def can_fall_back(self) -> bool:
        if self.status is None or self.code in NOT_ABOUT_THE_MODEL:
            return False
        return self.can_repeat or (self.status == 404 and self.code in MODEL_GONE)

    def __str__(self) -> str:
        if self.status is None:
            return f"{self.model}: no connection to api.aiapi.network"
        details = " ".join(part for part in (str(self.status), self.code) if part)
        request = f" (request {self.request_id})" if self.request_id else ""
        return f"{self.model}: {details}{request}"

    def to_error(self, tried: list["Failure"], note: str = "") -> InvokeError:
        text = " ".join(
            part
            for part in (
                self.message or "AI API did not answer this request.",
                note,
                "Tried " + "; ".join(str(failure) for failure in tried) + ".",
            )
            if part
        )
        kinds: dict[int | None, type[InvokeError]] = {
            None: InvokeConnectionError,
            401: InvokeAuthorizationError,
            429: InvokeRateLimitError,
        }
        fallback = InvokeServerUnavailableError if (self.status or 0) >= 500 else InvokeBadRequestError
        return kinds.get(self.status, fallback)(text)


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key.strip()}", "X-Title": "Dify"}


def _failure(model: str, response: requests.Response) -> Failure:
    with response:
        try:
            body = response.json()
        except ValueError:
            body = None
    body = body if isinstance(body, dict) else {}
    error = body.get("error")
    error = error if isinstance(error, dict) else {}
    try:
        retry_after = max(0.0, float(response.headers.get("Retry-After", "")))
    except ValueError:
        retry_after = None
    return Failure(
        model=model,
        status=response.status_code,
        code=str(error.get("code") or ""),
        message=str(error.get("message") or ""),
        request_id=str(body.get("request_id") or response.headers.get("X-Request-Id") or ""),
        retry_after=retry_after,
    )


def _never_connected(error: requests.exceptions.ConnectionError) -> bool:
    before = (requests.exceptions.ConnectTimeout, requests.exceptions.SSLError, requests.exceptions.ProxyError)
    reason = getattr(error.args[0], "reason", None) if error.args else None
    return isinstance(error, before) or isinstance(reason, NewConnectionError)


def _get(path: str, api_key: str) -> dict[str, Any]:
    try:
        response = requests.get(
            f"{BASE_URL}{path}", headers=_headers(api_key), timeout=LIST_TIMEOUT, allow_redirects=False
        )
    except requests.exceptions.InvalidHeader:
        raise CredentialsValidateFailedError("The API key has characters that a key cannot have.") from None
    except requests.exceptions.RequestException as error:
        raise CredentialsValidateFailedError(f"Could not reach api.aiapi.network ({type(error).__name__}).") from None
    if response.status_code != 200:
        failure = _failure(path.rsplit("/", 1)[-1], response)
        reason = failure.message or "AI API did not accept this request."
        raise CredentialsValidateFailedError(f"{reason} ({failure.status} {failure.code})".replace(" )", ")"))
    return response.json()


def check_key(api_key: str) -> None:
    """Reading the model list runs no model and costs nothing."""
    _get("/models", api_key)


@lru_cache(maxsize=256)
def _model(api_key: str, model: str, _period: int) -> dict[str, Any]:
    return _get(f"/models/{quote(model, safe='')}", api_key)


def read_model(api_key: str, model: str) -> dict[str, Any]:
    """Name, sizes and features of one text model, kept in memory for up to five minutes."""
    entry = _model(api_key, model, int(time.time() // MODEL_CACHE_SECONDS))
    if entry.get("type") != "text":
        raise CredentialsValidateFailedError(f"{model} is not a text model.")
    return entry


def post_chat(api_key: str, body: dict[str, Any], retries: int) -> tuple[requests.Response | None, list[Failure]]:
    """Send one chat request, and send it again while that is safe. Returns the answer, or what went wrong."""
    failures: list[Failure] = []
    waited = 0.0
    while True:
        try:
            response = requests.post(
                f"{BASE_URL}/chat/completions",
                headers=_headers(api_key),
                json=body,
                timeout=CHAT_TIMEOUT,
                stream=body["stream"],
                allow_redirects=False,
            )
        except requests.exceptions.ConnectionError as error:
            if not _never_connected(error):
                raise _lost(error) from None
            failure = Failure(model=body["model"], message="Could not connect to api.aiapi.network.")
        except (requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError) as error:
            raise _lost(error) from None
        else:
            if response.status_code == 200:
                return response, failures
            failure = _failure(body["model"], response)
        failures.append(failure)
        repeats = len(failures) - 1
        if repeats >= retries or not failure.can_repeat:
            return None, failures
        wait = failure.retry_after if failure.retry_after is not None else WAITS[repeats]
        if waited + wait > WAIT_BUDGET:
            return None, failures
        time.sleep(wait)
        waited += wait


def _lost(error: Exception) -> InvokeConnectionError:
    return InvokeConnectionError(
        f"The connection to api.aiapi.network was lost before the answer arrived ({type(error).__name__}). "
        "The request may have run and used credit, so it was not sent again. See Logs on aiapi.network."
    )
