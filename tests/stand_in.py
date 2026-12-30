"""A stand-in for AI API, not the service and not a model. It answers in the same format, from this computer.

Tests put what it should do next into `plan`. For a run by hand, a prompt can carry the plan: `[plan 503 503 ok]`.
python tests/stand_in.py [port] [certificate and key in one file]
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "stand-in-key"
TEXT = "STAND-IN answer, not from a model."
COST = 0.000123
FEATURES = ["tools", "reasoning", "vision", "json_mode"]
MODELS = {
    "custom-model": {"type": "text", "features": FEATURES},
    "plain-model": {"type": "text", "features": []},
    "picture-model": {"type": "image"},
}
# step: status, error code, message, Retry-After
ERRORS = {
    "400": (400, "invalid_request", "messages: This field is wrong.", None),
    "402": (402, "key_limit_reached", "This request could cost more than what is left of the monthly limit.", None),
    "403": (403, "model_not_allowed", "This key may not use this model.", None),
    "404": (404, "model_not_found", "That model does not exist.", None),
    "429": (429, "rate_limit_exceeded", "Too many requests.", "3"),
    "500": (500, "internal_error", "Something went wrong on our side. Try again.", None),
    "502": (502, "upstream_error", "The model could not finish this request. Try again.", None),
    "503": (503, "model_unavailable", "This model is not available right now.", "5"),
    "503-long": (503, "price_unavailable", "This model is not available right now.", "60"),
    "503-key": (503, "key_not_ready", "This key is still being set up.", "2"),
}


class StandIn(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address):
        super().__init__(address, Handler)
        self.plan: list[str] = []
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.planned = ""


class Handler(BaseHTTPRequestHandler):
    server: StandIn

    def log_message(self, *_):
        pass

    def reply(self, status, body, headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html" if isinstance(body, bytes) else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-Id", "req_stand_in")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def refuse(self, status, code, message, retry_after=None):
        error = {"error": {"type": "error", "code": code, "message": message}, "request_id": "req_stand_in"}
        self.reply(status, error, {"Retry-After": retry_after} if retry_after else None)

    def signed_in(self):
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self.refuse(401, "invalid_api_key", "The API key is not valid.")
        return False

    def do_GET(self):
        print("[stand-in] GET", self.path, flush=True)
        if not self.signed_in():
            return
        if self.path == "/v1/models":
            return self.reply(200, {"object": "list", "data": []})
        name = self.path.removeprefix("/v1/models/")
        if name not in MODELS:
            return self.refuse(404, "model_not_found", "That model does not exist, or this key may not use it.")
        sizes = {"context_length": 64000, "max_output_tokens": 2000}
        self.reply(200, {"id": name, "name": name.replace("-", " ").title(), **sizes, **MODELS[name]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.signed_in():
            return
        self.server.requests.append(body)
        self.server.headers.append(dict(self.headers))
        prompt = json.dumps(body["messages"][-1]["content"])
        planned = re.search(r"\[plan (.*?)\]", prompt)
        if planned and not self.server.plan:
            self.server.plan = planned[1].split()
        step = self.server.plan.pop(0) if self.server.plan else "ok"
        print(
            f"[stand-in] POST {self.path} model={body['model']} stream={body['stream']} "
            f"max_tokens={body.get('max_tokens')} tools={len(body.get('tools', []))} -> {step}",
            flush=True,
        )
        if step in ERRORS:
            return self.refuse(*ERRORS[step])
        if step == "html":
            return self.reply(502, b"<html>502 Bad Gateway</html>")
        if step == "drop":
            return self.connection.close()
        tools = body.get("tools") if body["messages"][-1]["role"] != "tool" else None
        (self.stream if body["stream"] else self.whole)(body, step, tools)

    def usage(self, step):
        usage = {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21}
        return usage if step == "no-cost" else {**usage, "cost_usd": COST}

    def whole(self, body, step, tools):
        message = {"role": "assistant", "content": TEXT}
        if tools:
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", **call(tools)}]}
        choice = {"index": 0, "message": message, "finish_reason": "tool_calls" if tools else "stop"}
        answer = {"id": "req_stand_in", "object": "chat.completion", "model": body["model"], "choices": [choice]}
        self.reply(200, {**answer, "usage": self.usage(step)})

    def stream(self, body, step, tools):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

        def send(**fields):
            self.wfile.write(
                f"data: {json.dumps({'id': 'req_stand_in', 'model': body['model'], **fields})}\n\n".encode()
            )
            self.wfile.flush()

        def choice(delta, reason=None):
            send(choices=[{"index": 0, "delta": delta, "finish_reason": reason}])

        self.wfile.write(b": ping\n\n")
        if tools:
            choice({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", **call(tools)}]})
        else:
            for word in re.findall(r"\S+\s*", TEXT):
                choice({"content": word})
                if step == "break":
                    return send(error={"code": "upstream_error", "message": "The model could not finish this request."})
        choice({}, "tool_calls" if tools else "stop")
        send(choices=[], usage=self.usage(step))
        self.wfile.write(b"data: [DONE]\n\n")


def call(tools):
    return {"type": "function", "function": {"name": tools[0]["function"]["name"], "arguments": "{}"}}


if __name__ == "__main__":
    server = StandIn(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8787))
    if len(sys.argv) > 2:
        import ssl

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(sys.argv[2])
        server.socket = context.wrap_socket(server.socket, server_side=True)
    print("[stand-in] listening on", server.server_port, flush=True)
    server.serve_forever()
