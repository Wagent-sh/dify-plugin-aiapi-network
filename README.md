# AI API (aiapi.network)

Model provider plugin for [Dify](https://dify.ai). It adds chat models from AI API (aiapi.network), a hosted API that serves models from several labs through an OpenAI-compatible endpoint, with prepaid credit and optional monthly limits on each key or sub-key. It is not AI/ML API (aimlapi.com), which is a different company.

Source repository: https://github.com/wagent-sh/dify-plugin-aiapi-network

## Setup

1. Create an account at https://aiapi.network and add credit.
2. Create a key at https://aiapi.network/keys. A key only for Dify keeps its cost apart, and you can give it a monthly limit.
3. In Dify, open **Integrations**, then **Model Provider**, find **AI API (aiapi.network)**, choose **Add API Key** and paste the key. The plugin checks it by reading the model list, which runs no model and costs nothing.
4. Pick one of the models in an app or a workflow.

The plugin comes with six models from several labs. To use another text model, choose **Add Model** and enter its ID from https://aiapi.network/models. Its name, context size, longest answer and features are read from AI API, so there is nothing else to fill in.

**Connection:** Dify's plugin runtime needs outbound HTTPS to `api.aiapi.network`. The address is fixed: `https://api.aiapi.network/v1`.

## What the plugin does

Each model has these settings in Dify.

### Retries

**Retries** (0 to 3, default 2) is how often a request is sent again to the same model after `429`, `500`, `502`, `503` or a connection that could not be opened. The plugin waits as long as the API asks in `Retry-After`, otherwise 1, 2 and 4 seconds. It never waits more than 20 seconds in total.

A request that may already have run, and so may already have cost credit, is never sent again: not after a timeout, not after a lost connection, and not once an answer has started.

### Fallback model

**Fallback Model** (empty by default) takes the ID of another model. The request goes to that model once when the first one still fails after its retries, or no longer exists. Before that, the plugin

- checks that the other model supports the images, tools or structured output in the request, and otherwise says in the error why it was not used,
- lowers **Max Tokens** to the longest answer of the other model.

You pay the price of the model that answers. The fallback is not used for a problem with your key, your credit or its limit.

### Cost of each request

The total price in Dify is what the request took from your balance. It comes from the `cost_usd` field of the answer, not from a price list in the plugin. Dify shows 0 when an answer has no such field. The amount is then in Logs on https://aiapi.network.

### Limits

You set a monthly limit on the key at https://aiapi.network/keys. Every request is checked against it before it starts. Once the limit is reached, further requests are refused, and Dify shows `402 key_limit_reached` with an explanation. The plugin cannot show how much of the limit is left.

**Max Tokens** is always sent (default 8192), because AI API sets aside the most a request could cost before it starts.

## Errors

| In the error | What to do |
|---|---|
| `401 invalid_api_key` | Check the key. It may have been deleted or replaced |
| `402 key_limit_reached` | Raise the limit of the key, lower Max Tokens, or wait for the 1st of the month (00:00 UTC) |
| `402 insufficient_credit` | Add credit, or lower Max Tokens |
| `403 model_not_allowed` | Add the model to the key |
| `404 model_not_found` | Pick another model |
| `429 rate_limit_exceeded` | Send fewer requests at once |

Each error names every attempt and its request ID. All codes: https://docs.aiapi.network/api-reference/errors

## Privacy

See [PRIVACY.md](PRIVACY.md).

## Support

support@aiapi.network, or an issue in the source repository. Send the request ID, never your key.

AI API is run by Wagent, LLC and is not affiliated with Dify or with any model lab.
