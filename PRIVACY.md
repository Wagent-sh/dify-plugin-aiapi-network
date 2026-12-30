# Privacy

This plugin sends what your Dify apps ask a model to AI API (aiapi.network), which is run by Wagent, LLC. Its privacy policy is at https://aiapi.network/privacy.

## What the plugin sends

Everything goes over HTTPS to `api.aiapi.network` and to no other address.

- **Chat requests:** the messages with their images, tool definitions, tool results and model settings. They can contain personal data if your users type it. A retry, or a request to the fallback model you chose, sends the same content again to the same address.
- **Your API key**, in the `Authorization` header. Dify stores it as a secret.
- **The word "Dify"** as the name of the app, so that you can find these requests in your logs at AI API.
- **Model list:** checking a key, and adding or using a model by its ID, reads the model list with your key.

The ID that Dify gives an end user is not sent.

## What the plugin stores

Nothing on disk. It has no logging of its own, no analytics and no telemetry. For models added by ID it keeps their name, sizes and features in memory for up to five minutes, together with the key they were read with.

## What happens after that

AI API does not store prompts, files or answers. It keeps the model, token counts, cost, time, status and key of each request, for billing and logs. To answer a request, it sends the content to independent AI providers, which have their own policies. Some keep data for a time to check for abuse. Details: https://docs.aiapi.network/data and https://aiapi.network/privacy

## Contact

support@aiapi.network
