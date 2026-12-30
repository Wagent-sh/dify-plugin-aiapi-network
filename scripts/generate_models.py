"""Write the predefined models from https://aiapi.network/models. Run it from the repository root.

Dify reads the predefined models from files in the package, so their sizes and features are fixed in each version.
No prices are written: the plugin takes the cost of each request from the answer. The pages are public; no key needed.
"""

import html
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.llm.llm import FEATURES, parameter_rules  # noqa: E402, I001
import requests  # noqa: E402  (after the SDK, which patches the network modules)

# In the order of the alphabet. Any other text model can be added in Dify by its ID.
MODELS = [
    "claude-sonnet-5.6",
    "deepseek-v4.1-flash",
    "gemini-3.8-flash",
    "glm-5.3-flash",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
]
SHOWN_AS = {"Tool calling": "tools", "Reasoning": "reasoning", "Vision": "vision", "Structured output": "json_mode"}


def read_page(model: str) -> dict:
    response = requests.get(f"https://aiapi.network/models/{model}", timeout=30)
    response.raise_for_status()
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", response.text, flags=re.S)
    texts = [part.strip() for part in html.unescape(re.sub(r"<[^>]+>", "\n", text)).split("\n") if part.strip()]

    def after(label: str) -> int:
        return int(texts[texts.index(label) + 1].removesuffix("tokens").replace(",", ""))

    price = texts.index("API pricing")  # the heading of the price table, with the name of the model before it
    return {
        "name": texts[price - 1],
        "features": [SHOWN_AS[part] for part in texts[:price] if part in SHOWN_AS],
        "context": after("Context window"),
        "max_output": after("Longest answer"),
    }


def main() -> None:
    folder = Path("models/llm")
    for old in folder.glob("*.yaml"):
        old.unlink()
    for model in MODELS:
        page = read_page(model)
        entry = {
            "model": model,
            "label": {"en_US": page["name"]},
            "model_type": "llm",
            "features": [feature.value for name in page["features"] for feature in FEATURES[name]],
            "model_properties": {"mode": "chat", "context_size": page["context"]},
            "parameter_rules": parameter_rules(page["max_output"], "json_mode" in page["features"]),
        }
        (folder / f"{model}.yaml").write_text(yaml.safe_dump(entry, sort_keys=False, width=1000))
        print(model, page)
    (folder / "_position.yaml").write_text(yaml.safe_dump(MODELS))


if __name__ == "__main__":
    main()
