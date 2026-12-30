from collections.abc import Mapping

from dify_plugin import ModelProvider

from models.api import check_key


class AIAPINetworkProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: Mapping) -> None:
        check_key(credentials.get("api_key") or "")
