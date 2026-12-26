# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.34.6 - 2026-12-26
- Add a minimum version for `docutils`: `>=0.23.1`.
- Add a minimum version for `httpcore2`: `>=2.10.0`.
- Add a minimum version for `httpx2`: `>=2.12.0`.
- Raise the minimum `langgraph-sdk` version from `>=0.4.6` to `>=0.4.16`.
- Raise the minimum `langsmith` version from `>=0.8.18` to `>=0.16.11`.
- Raise the minimum `litellm` version from `>=1.96.2,<2.0.0` to `>=1.101.0,<2.0.0`.
- Raise the minimum `opentelemetry-api` version from `>=1.45.1,<2.0.0` to `>=1.45.2,<2.0.0`.
- Raise the declared requirement `langgraph>=1.0.0,<2.0.0` to `langgraph>=1.2.14,<2.0.0` to match a
  CVE fix this repo already enforces.
- Raise the declared requirement `litellm>=1.96.2,<2.0.0` to `litellm>=1.101.0,<2.0.0` to match a
  CVE fix this repo already enforces.
- Raise the declared requirement `opentelemetry-api>=1.45.1,<2.0.0` to
  `opentelemetry-api>=1.45.2,<2.0.0` to match a CVE fix this repo already enforces.
- Raise the declared requirement `pypdf>=6.21.2` to `pypdf>=6.21.4` to match a CVE fix this repo
  already enforces.
- Raise the declared requirement `pypdf>=6.21.2,<7.0.0` to `pypdf>=6.21.4,<7.0.0` to match a CVE fix
  this repo already enforces.
- Raise the `litellm` override from `>=1.96.2,<2.0.0` to `>=1.101.0,<2.0.0` to meet a CVE fix.
- Raise the `opentelemetry-api` override from `>=1.45.1,<2.0.0` to `>=1.45.2,<2.0.0` to meet a CVE
  fix.

## 0.34.5 - 2026-12-18
- Require `datarobot-moderations` 11.5.8 or later, the first release that works on pandas 3.
- This repository now locks and tests on pandas 3.1.2. `nvidia-nat-core` still pins `pandas~=2.2`,
  so an application that wants pandas 3 needs its own uv override.

## 0.34.4 - 2026-12-15
- `dragent`: the `datarobot_otelcollector` exporter no longer exports request credentials in the
  `nat.metadata` span attribute. NAT records the whole incoming request there. Now header values
  are exported only for a short allow-list (`content-type`, `user-agent`, `traceparent` and
  similar); every other header keeps its name with the value `[REDACTED]`, and so do all cookies
  and query parameters.

## 0.34.3 - 2026-11-26
- `dragent`: `mcp_client_with_xaa_support` exchanges the newest caller token its MCP session has
  seen. Each call hands the session its request's token, and the session keeps it unless it
  expires sooner than the one it holds. Before, every call used the token of the request that
  opened the session, because NAT's MCP client sends from a task started at that moment. About an
  hour after the session opened, that token expired, the exchange was refused and the call hung
  for `auth_flow_timeout` (300 seconds).
- `dragent`: `mcp_client_with_xaa_support` connects again before a call when NAT's MCP client is
  down. Before, once NAT's own reconnect failed (the MCP server restarting, for example during a
  redeploy), every tool call failed with "MCPBaseClient not initialized" until some other call
  happened to bring the session back. On HADR that took 5 minutes.
- `dragent`: a tool call in flight when the MCP session dies now fails right away with
  `ConnectionError`, instead of waiting out `auth_flow_timeout` (300 seconds). It is not retried,
  because the server may already have run the tool.

## 0.34.2 - 2026-11-24
- `dragent`: When the agent card registry rejects the agent's own API key (HTTP 401 or 403, for
  example after the key's owner was deactivated), lookups with the caller's credentials keep
  working. Before, the rejection started the failure cooldown, which skipped caller lookups too.
  Now it skips only requests with the agent's key, for the same 30 to 60 seconds.
- `dragent`: When a caller lookup falls back to the agent's key and that fails too, the error also
  says why the caller lookup failed.
- Require `datarobot-moderations` 11.5.0 or later. A model guard whose deployment the agent's key
  can't read is now scored by deployment ID instead of failing.
- `dragent` eval: the faithfulness and task adherence evaluators await the moderations scoring
  helpers, which are async since 11.5.0. The task adherence score is now the score alone, and its
  reason moves to `reasoning`. Before, the score held the whole (score, reason) pair.
- `dragent` eval: the LLM judge for faithfulness and guideline adherence makes its async calls
  with the chat model's `ainvoke`. LlamaIndex's `LangChainLLM` ran them synchronously, which
  blocked the event loop, so items were scored one at a time.

## 0.34.1 - 2026-11-23
- Drop the `[async]` extra from `llama-index-llms-bedrock-converse` and require `>=0.15.3`. The
  extra pulled in `aioboto3`, which pins `aiobotocore` and caps `boto3` below 1.40.62. Every
  `litellm` release at or above the CVE floor (`>=1.100.4`) requires `boto3>=1.43.1`, so the two
  could not resolve together. `aioboto3`, `aiobotocore` and `aioitertools` leave the lock.
- Async Bedrock Converse calls (the moderations guards) keep working: from 0.15.3,
  `llama-index-llms-bedrock-converse` runs them on a worker thread when `aioboto3` is absent.
- Exclude `aioboto3` in `[tool.uv]` for the root and `e2e-tests` so nothing pulls it back in.

## 0.34.0 - 2026-11-20
- `dragent`: A2A now runs on `a2a-sdk` 1.x. Agents still publish a v0.3 agent card and answer
  v0.3 callers. The `a2a_client` helper functions `get_task`, `cancel_task`, `send_message` and
  `send_message_streaming` return the same v0.3 objects as before.
- `dragent`: The A2A server now enforces its request size limit on the bytes it receives, so a
  chunked request, or one that understates `Content-Length`, can no longer exceed it.
- `dragent`: Agents no longer serve the deprecated v0.3 routes `GET /.well-known/agent.json` and
  `GET /agent/authenticatedExtendedCard`. Use `/.well-known/agent-card.json` and the JSON-RPC
  method `agent/getAuthenticatedExtendedCard`, which is unchanged.
- `dragent`: A2A clients and the agent card registry now read A2A v1.0 agent cards as well as
  v0.3 ones, and call each agent with the protocol version its card advertises. They also read
  v0.3 cards whose OAuth2 scheme lists several flows, keeping the client credentials flow.

## 0.33.0 - 2026-11-18
- `dragent`: move `mem0ai` to the 2.x line. The declared requirement goes from
  `mem0ai>=1.0.8,<2.0.0` to `mem0ai>=2.0.18,<3.0.0` to meet the CVE floor for CVE-2026-115324,
  CVE-2026-116575 and CVE-2026-7597, which no 1.x release fixes. Projects that pin `mem0ai` below
  2.0 can no longer install `datarobot-genai[dragent]`.
- mem0 2.x calls the `/v3/memories/` endpoints for `add` and `search`, where 1.x used `/v1/` and
  `/v2/`. The DataRobot memory client points mem0 at the DataRobot memory service, so that service
  has to serve the v3 routes.
- `core/memory` and `dragent/plugins/datarobot_mem0_memory`: stop sending the legacy `version="v1"`
  and `output_format="v1.1"` fields on `add` and `search`. mem0 2.x ignores them for routing and
  forwards them as-is in the request body. An `output_format` set in `add_params` or
  `search_params` is still passed through.
- mem0 2.x requires `posthog>=7.14.0`, which moves several packages that capped `posthog` below 6:
  `chromadb` 1.1.1 to 1.5.9, `crewai` 1.15.21 to 1.15.39 (it pins `chromadb~=1.5.9`), and
  `deepeval` 3.9.6 to 4.3.3.
- Add a minimum version for `dnspython`: `>=2.9.0`.
- Add a minimum version for `langgraph`: `>=1.2.14`.
- Add a minimum version for `oauthlib`: `>=4.0.1`.
- Raise the minimum `authlib` version from `>=1.7.1` to `>=1.9.1`.
- Raise the minimum `hydra-core` version from `>=1.3.7` to `>=1.3.8`.
- Raise the minimum `joserfc` version from `>=1.6.8` to `>=1.7.6`.
- Raise the minimum `langgraph-sdk` version from `>=0.4.4` to `>=0.4.6`.
- Raise the minimum `mem0ai` version from `>=1.0.8` to `>=2.0.18`.
- Raise the minimum `nltk` version from `>=3.10.3` to `>=3.10.4`.
- Raise the minimum `pyasn1` version from `>=0.6.4` to `>=0.6.5`.
- Raise the minimum `pypdf` version from `>=6.21.2` to `>=6.21.4`.

## 0.32.0 - 2026-11-18
- `dragent`: The A2A server and client no longer depend on `nvidia-nat-a2a`. dragent now ships
  its own copy of the parts it uses, which prepares the move to A2A v1.0. A2A behaviour is
  unchanged, and workflows that use `_type: a2a_client` or `_type: authenticated_a2a_client`
  keep working.

## 0.31.7 - 2026-11-18
- Added `datarobot_genai.core.auth.workload_identity`, which obtains and refreshes a DataRobot workload
  identity token. Configuration comes from env, with one of two auth modes:
  - Federation: exchanges the Kubernetes ServiceAccount token in `DATAROBOT_WORKLOAD_TOKEN_FILE`
    (RFC 8693). Takes precedence when both modes are configured.
  - private_key_jwt: signs a `client_credentials` assertion with `DATAROBOT_CLIENT_PRIVATE_KEY`
    (PKCS#8 PEM), `DATAROBOT_CLIENT_KEY_ID` and `DATAROBOT_CLIENT_KEY_ALG` (default RS256).
- The token endpoint is discovered from `DATAROBOT_PUBLIC_API_ENDPOINT` (RFC 8414, then OIDC), or set
  with `DATAROBOT_OAUTH_DISCOVERY_URL` / `DATAROBOT_OAUTH_TOKEN_ENDPOINT`.
- `WorkloadTokenSource` refreshes in the background at 80% of the token lifetime, and keeps the
  current token through failures until it expires. `DATAROBOT_WORKLOAD_TOKEN_REFRESH_SECONDS`
  (default 3600, minimum 300) refreshes sooner when that comes first; `0` or `none` turns this off.
  It accepts an `audience` override and `scopes`. `token()` raises `WorkloadTokenError` when no
  valid token is held.
- Added `WorkloadTokenAuth` (requests) and `WorkloadTokenHttpxAuth` (httpx), in
  `workload_identity.auth`, to send the token as `Authorization: Bearer`.
- Core now requires `pyjwt[crypto]`.

## 0.31.6 - 2026-11-12
- `dragent`: Fixed the moderation middleware not reporting guard counters, scores and violation
  count for non-streaming requests and blocked prompts; only totals and latencies were reported.
  Reporting runs in the background, one row at a time, instead of delaying the response.
- `crewai`: Fixed overlapping requests failing with HTTP 422 "Executor is already running"; runs
  are now queued per event loop. The queue is freed as soon as a crew finishes, not when a slow
  client has read the stream, and a closed request (e.g. a dropped stream) stops its crew at once.
  A run started inside an active run does not wait for its parent.
- `crewai`: Fixed agent spans reporting the agent's running token total instead of the run's own
  tokens, which inflated token usage.

## 0.31.5 - 2026-11-10
- `drmcp`: Fixed tools that call DataRobot through the Python SDK sending JWTs, such as the
  caller's external identity provider token (from `x-datarobot-external-access-token`) or a
  service token, as `Token`, which DataRobot rejects. They now send every token as
  `Authorization: Bearer`, which DataRobot also accepts for API keys.
- `drmcp`: Changed dynamic deployment tools to authenticate a call with the caller's external
  identity provider token when the request uses one. Before, every call used the token captured
  at registration. Calls made with any other token still do.

## 0.31.4 - 2026-11-10
- `drmcp`: Fixed the MCP server exiting at startup when DataRobot rejected its API key (HTTP 401
  or 403), for example after the key's owner was deactivated. It logs one warning, skips dynamic
  tool and prompt registration and the MCP lineage sync, and serves the items registered so far.
- `drmcputils`: Added log redaction for `Token <key>` Authorization values and for the DataRobot
  SDK's authentication error, which quotes the API key.
- `drmcp`: Fixed tool error messages returned to the MCP client carrying secrets, such as the
  token quoted in the DataRobot SDK's authentication error. They are redacted the same way as
  the logs, which also masks email addresses.
- `drmcp`: Fixed the same secrets reaching OpenTelemetry in the spans `drmcp` creates for a failed
  request or tool call (status, exception message and stack trace) and in the tool error log.

## 0.31.3 - 2026-10-30
- `dragent`: You can now choose where agents read agent cards from. Nothing changes unless you set
  one of the two new settings.
  - `AGENT_CARD_REGISTRY_SOURCE` picks the base URL. The default, `datarobot_endpoint`, uses
    `DATAROBOT_ENDPOINT`. `prefer_enclave` uses the enclave's own API when the agent runs on an
    enclave, and `DATAROBOT_ENDPOINT` everywhere else.
  - `AGENT_CARD_REGISTRY_PATH` sets the path after the base. The default is `/agentCards/`.
  - The registry URL is logged at startup as `registry_url=...`.

## 0.31.2 - 2026-10-26
- `dragent/plugins/datarobot_moderation_middleware`: `MODERATION_ALLOW_EXTERNAL_ACCESS_TOKENS` and `DISABLE_MODERATION` are now read through `DataRobotAppFrameworkBaseSettings`, like other runtime parameters, so the plain env var works on every runtime: Custom Models, the Workload API runtime and a local `.env`. They were read with `datarobot_dome`'s reader, which only checks the `MLOPS_RUNTIME_PARAM_<NAME>` JSON form, so on the Workload API runtime and locally they were ignored. A string payload of `"false"` now reads as off; the old reader coerced it with `bool()`, which turned it on. A value that isn't a boolean now raises a validation error instead of being read as true or false.

## 0.31.1 - 2026-10-27
- Add a minimum version for `filelock`: `>=4.2.1`.
- Add a minimum version for `mem0ai`: `>=1.0.8`.
- Add a minimum version for `nbconvert`: `>=7.17.2`.
- Raise the minimum `opentelemetry-api` version from `>=1.43.0,<2.0.0` to `>=1.45.1,<2.0.0`.
- Raise the minimum `pypdf` version from `>=6.21.1` to `>=6.21.2`.
- Raise the minimum `setuptools` version from `>=83.0.0` to `>=84.1.0`.
- Raise the minimum `virtualenv` version from `>=21.14.9` to `>=21.14.13`.
- Raise the declared requirement `mem0ai>=1.0.4,<2.0.0` to `mem0ai>=1.0.8,<2.0.0` to match a CVE fix
  this repo already enforces.
- Raise the declared requirement `opentelemetry-api>=1.22.0,<2.0.0` to
  `opentelemetry-api>=1.45.1,<2.0.0` to match a CVE fix this repo already enforces.
- Raise the declared requirement `opentelemetry-api>=1.43.0,<2.0.0` to
  `opentelemetry-api>=1.45.1,<2.0.0` to match a CVE fix this repo already enforces.
- Raise the declared requirement `pypdf>=6.21.1` to `pypdf>=6.21.2` to match a CVE fix this repo
  already enforces.
- Raise the declared requirement `pypdf>=6.21.1,<7.0.0` to `pypdf>=6.21.2,<7.0.0` to match a CVE fix
  this repo already enforces.
- Raise the `opentelemetry-api` override from `>=1.43.0,<2.0.0` to `>=1.45.1,<2.0.0` to meet a CVE
  fix.

## 0.31.0 - 2026-10-23
- Raise the minimum `datarobot-moderations` version from `>=11.3.7` to `>=11.4.1`.
- `dragent/plugins/datarobot_moderation_middleware`: add `allow_external_access_tokens` (default off), so guards keep working when the agent's DataRobot API key is missing or disabled. When it's on, a dead key no longer fails startup, and guard calls to DataRobot authenticate with the caller's Okta (or other IdP) token from `x-datarobot-external-access-token`. Requests without that header use the configured key. Turn it on in `workflow.yaml`, or per deployment with the `MODERATION_ALLOW_EXTERNAL_ACCESS_TOKENS` runtime parameter; the YAML field wins when both are set. The caller's token also goes to `faas_url` and NIM guards unless they set `forward_token: false`.
- `dragent/frontends/session`: per-user workflows now read each request's own headers. NAT builds a per-user workflow inside the user's first request and restores that request's context on every later run, so `Context.get().metadata` returned the first request's headers: a stale caller Okta token for the A2A exchange and moderation, and stale headers forwarded to MCP. `DRAgentAGUISessionManager` now leaves the request metadata out of that replay; every other context value is replayed as before.
- e2e: add the `custom-model-external-access-token` moderation case. The agent starts with an invalid `DATAROBOT_API_TOKEN`, and the test checks that the Emotion Classifier guard authenticates with the real key sent in the header.

## 0.30.8 - 2026-10-22
- `dragent/plugins/okta_a2a_auth`: check the caller's access token for expiry before the XAA token cache and the Okta exchange. The cache key leaves out `exp`, so an expired caller token was served a cached exchanged token for up to an hour. Once that entry expired, the Okta exchange failed with an unclear error and the agent lost A2A. An expired token now fails at once with `InboundTokenExpiredError`, which says the caller must forward a refreshed token. A 30s allowance covers clock skew, and tokens without a readable `exp` still go to Okta.
- `dragent/plugins/okta_a2a_auth`: add `cache_refresh_margin_in_second` (default 60). A cached XAA access token is dropped this long before it expires, so it can't expire during a remote agent call.
- `dragent/plugins/auth_a2a_client`: A2A error messages now name an expired caller token instead of reporting a generic authentication or protocol error.

## 0.30.7 - 2026-10-22
- Raise the minimum `pypdf` version from `>=6.19.0` to `>=6.21.1`.
- Raise the minimum `virtualenv` version from `>=21.7.13` to `>=21.14.9`.
- Raise the declared requirement `pypdf>=6.19.0` to `pypdf>=6.21.1` to match a CVE fix this repo
  already enforces.
- Raise the declared requirement `pypdf>=6.19.0,<7.0.0` to `pypdf>=6.21.1,<7.0.0` to match a CVE fix
  this repo already enforces.

## 0.30.6 - 2026-10-21
- Add a minimum version for `certifi`: `>=2026.10.19`.
- Add a minimum version for `pillow`: `>=13.0.0,<14`.
- Drop the minimum version for `pillow`, which the shared list no longer carries.
- Add an override `pillow>=13.0.0,<14` so a CVE fix gets past a dependency that holds it back.

## 0.30.5 - 2026-10-20
- `eval`: `response_similarity` gains an `embedding_cosine` metric. It scores closeness in meaning with a local fastembed model (`benchmark.params.embedding_model`, default `BAAI/bge-small-en-v1.5`), so paraphrases that share no words still score well. It tracks topic, not facts: with the default model unrelated text scores about 0.4 and a near-miss wrong answer can score as high as a right one, so set a higher `run.pass_threshold` and list likely wrong answers in `unacceptable_responses`. The model downloads (~70MB) on first use to `FASTEMBED_CACHE_PATH`; if it can't load, the case is inconclusive.
- `eval`: the `eval` extra now depends on `fastembed`.

## 0.30.4 - 2026-10-20
- Raise the minimum `aiohttp` version from `>=3.14.3` to `>=3.14.4`.
- Raise the declared requirement `aiohttp>=3.14.3,<4.0.0` to `aiohttp>=3.14.4,<4.0.0` to match a CVE
  fix this repo already enforces.

## 0.30.3 - 2026-10-20
- `eval`: add the `response_similarity` benchmark (judge-free). Each case lists `acceptable_responses`, and the score is the raw lexical similarity to the closest one, from 0 to 1. The metric is `token_recall` (default), `token_f1`, or `rouge_l`, and each case's `reason` explains in plain words what its number means.
- `eval`: add the `response_acceptability` benchmark, the judge-based twin that reads the same dataset. A judge rates the response 1-5 on how well it matches the examples in substance, so paraphrases still score well.
- `eval`: a pipeline can set `benchmark.params`, exported to the benchmark as JSON in `BENCHMARK_PARAMS`. This is how `response_similarity` picks its metric.
- `eval`: a pipeline can set `run.pass_threshold` (default 0.5) to choose where `passed` flips. The value used is reported as `summary.pass_threshold` in `eval_results.json`.
- `eval`: `task generate --pipeline` knows both new benchmarks and requires `acceptable_responses` on generated cases.

## 0.30.2 - 2026-10-19
- `dragent/plugins/datarobot_otelcollector`: keep Japanese and other non-ASCII text readable in exported span attributes (`input.value`, `output.value`, `input.value_obj`, `output.value_obj` and metadata). NAT serializes these with `json.dumps`'s default `ensure_ascii=True`, which stored the text as `\uXXXX` escapes. `DataRobotOTLPSpanAdapterExporter` now re-encodes them with `ensure_ascii=False`.

## 0.30.1 - 2026-10-19
- Raise the minimum `mcp` version from `>=1.28.1,<2` to `>=1.30.0,<2`.
- Add a minimum version for `tinytag`: `>=2.3.0`.
- Raise the `mcp` override from `>=1.28.1,<2` to `>=1.30.0,<2` to meet a CVE fix.

## 0.30.0 - 2026-10-15
- `dragent`: bump the `nvidia-nat` family (`nvidia-nat`, `-a2a`, `-opentelemetry`, `-langchain`, `-mcp`, `-crewai`, `-llama-index`) from 1.7.0 to 1.9.0.
- `dragent`: keep the NAT 1.7 wire format on `/generate/stream`. NAT 1.8+ wraps each chunk in a `{"value": "<json string>"}` envelope that AG-UI consumers don't unwrap; the stream cancellation patch now skips that envelope for `DRAgentEventResponse` chunks and is ported to the 1.9 signature.
- `dragent`: request the `nvidia-nat-langchain[litellm]` extra, since `langchain-litellm` became optional in NAT 1.9.
- `dragent/plugins/llm_clients`: use our own `patch_llm_based_on_config` for the LangChain gateway, deployment, NIM, component and router clients. NAT 1.9's private helper wraps the model in `configurable_fields`, which breaks `isinstance(llm, BaseChatModel)`.
- `dragent/frontends/converters`: register `convert_run_agent_input_to_chat_request`, since NAT 1.9's tool-calling agent converts its input straight to `ChatRequest`. It reuses the existing `DRAgentRunAgentInput` conversion, so `tools` and `forwarded_props` carry through as before.
- `e2e-tests`: fail loudly when a stream chunk arrives wrapped in NAT's payload envelope instead of parsing it as zero events.

## 0.29.72 - 2026-10-15
- Remove the panel tools. They were never enabled anywhere and are no longer needed. This removes
  `drtools/panels` (all 23 panel tools), `drmcputils/panels`, `drmcpbase/panels` (the `panels://`
  resources), and `drmcputils/files/store.py` (the `BlobStore` that only panels used). It also
  removes the `enable_panels_tools` setting, the `panels` tool type, the `dr_panels` tool category,
  and the nightly `Live Integration (Files API)` workflow, which only tested panel storage. A stale
  `ENABLE_PANELS_TOOLS` env var is ignored. `dr_visual` stays, with only the `dr_mcpapps`
  placeholder under it.
- Remove `drtools/core/sandbox` (`Sandbox`, `DataRobotWorkloadSandbox`, `InstrumentedSandbox`,
  `execute_code`) along with its `sandbox.*` SLI metrics, the e2e test for them, and the now-unused OTLP metrics
  parsing in the e2e mock collector. The panel tools were its only caller.

## 0.29.71 - 2026-10-14
- Add a minimum version for `hpack`: `>=4.2.0`.

## 0.29.70 - 2026-10-14
- `dragent`: add jitter and exponential failure backoff to the agent card registry
  background refresh loop, plus a short process-local cooldown after owner-key
  registry HTTP failures so many agents do not stampede Control Hub during an
  outage. Caller-credential lookup failures do not start that cooldown, so the
  owner-key fallback can still run.

## 0.29.69 - 2026-10-13
- Raise the minimum `banks` version from `>=2.4.5` to `>=2.5.1`.
- Add a minimum version for `fsspec`: `>=2026.6.0`.
- Raise the minimum `hydra-core` version from `>=1.3.4` to `>=1.3.7`.
- Add a minimum version for `langgraph-sdk`: `>=0.4.4`.
- Add a minimum version for `multidict`: `>=6.9.1`.
- Add a minimum version for `virtualenv`: `>=21.7.13`.
- Add a minimum version for `werkzeug`: `>=3.1.9`.

## 0.29.68 - 2026-10-13
- Enable automerge for cve-sync PRs

## 0.29.67 - 2026-10-12
- `dragent`: Registry agent card lookups now follow the `authenticated_a2a_client` auth provider.
  With Okta cross-application access, a request-time cache miss fetches `/agentCards/` with the
  caller's Okta token (Bearer), falling back to the owner's `DATAROBOT_API_TOKEN` if the token is
  missing or rejected. `datarobot_api_key` peers, startup prefetch, the refresh loop and L2 keep
  using the owner key.

## 0.29.66 - 2026-10-08
- Remove transitive dependencies that were declared directly in the framework extras:
  `pybase64` (crewai), `langgraph-prebuilt` (langgraph), and `llama-index`,
  `llama-index-llms-openai`, and `pypdf` (llamaindex). Each is still installed through the
  packages that actually need it.

## 0.29.65 - 2026-10-07
- Fix flakes in many E2E tests

## 0.29.64 - 2026-10-07
- Move this repo's cve-sync overrides out of the central `datarobot-oss/cve-sync` policy and into
  `.cve-sync-overrides.toml` files beside each resolution root: the repo root, `e2e-tests/`, and an
  empty one for `docs/`, which takes no overrides. The entries are unchanged, so no dependency
  moves. No change to the published package.

## 0.29.63 - 2026-10-02
- Raise the minimum `litellm` version from `>=1.91.1,<2.0.0` to `>=1.96.2,<2.0.0` in `setup.py`.
- Require `llama-index-llms-bedrock-converse[async]>=0.15.0` in the `core` extra so async Bedrock Converse keeps `aioboto3` after the litellm floor bump.

## 0.29.62 - 2026-10-02
- Raise the declared requirement `aiohttp>=3.13.3,<4.0.0` to `aiohttp>=3.14.3,<4.0.0` to match a CVE
  fix this repo already enforces.
- Raise the declared requirement `mkdocs-material>=9.5.0` to `mkdocs-material>=9.7.7` to match a CVE
  fix this repo already enforces.
- Raise the declared requirement `openai>=2.0.0,<3.0.0` to `openai>=2.30.0,<3.0.0` to match a CVE
  fix this repo already enforces.
- Raise the declared requirement `pydantic-settings>=2.1.0,<3.0.0` to
  `pydantic-settings>=2.14.2,<3.0.0` to match a CVE fix this repo already enforces.
- Raise the declared requirement `pypdf>=6.10.1` to `pypdf>=6.19.0` to match a CVE fix this repo
  already enforces.
- Raise the declared requirement `pypdf>=6.10.1,<7.0.0` to `pypdf>=6.19.0,<7.0.0` to match a CVE fix
  this repo already enforces.
- Raise the declared requirement `requests>=2.32.4,<3.0.0` to `requests>=2.33.0,<3.0.0` to match a
  CVE fix this repo already enforces.
- Raise the declared requirement `starlette>=1.0.1` to `starlette>=1.3.1` to match a CVE fix this
  repo already enforces.

## 0.29.61 - 2026-10-02
- Raise the minimum `jupyterlab` version from `>=4.5.10` to `>=4.6.4`.
- Raise the minimum `litellm` version from `>=1.91.1,<2.0.0` to `>=1.96.2,<2.0.0`.
- Raise the minimum `notebook` version from `>=7.5.6` to `>=7.6.3`.
- Raise the minimum `pypdf` version from `>=6.16.1` to `>=6.19.0`.

## 0.29.60 - 2026-10-02
- Raise the published `pyjwt` extra floor from `>=2.12.0` to `>=2.15.0`. The cve-sync constraint already required 2.15.0; the extras still allowed 2.13.0.

## 0.29.59 - 2026-10-02
- Raise the minimum `tornado` version from `>=6.5.8` to `>=6.5.9`.

## 0.29.58 - 2026-09-30
- Raise the minimum `pyjwt` version from `>=2.14.0` to `>=2.15.0`.
- Raise the minimum `urllib3` version from `>=2.7.0` to `>=2.8.0`.

## 0.29.57 - 2026-09-30
- Add a minimum version for `pyjwt`: `>=2.14.0`.
- Drop the minimum version for `pyjwt`, which the shared list no longer carries.

## 0.29.56
- `dragent`: add `tensile>=0.12.0,<1.0.0` for trajectory capture. Tensile's NAT plugin loads at startup and records each LLM call's exact request and response, made through the OpenAI SDK or LiteLLM, as an OTel log record linked to the current span. No code change is needed in the agent. Set `TENSILE_OTEL_DISABLED=1` to turn capture off.

## 0.29.55
- Bump `langchain-nvidia-ai-endpoints` to 1.4.2 to fix a CVE.

## 0.29.54
- `dragent/plugins/datarobot_user_mcp_xaa_client`: Improve error handling of mcp_client_with_xaa_support_function_group.

## 0.29.53
- Unpin `anyio` which is preventing cve fixes everywhere with its == pin.
- Bump cve-sync fixes manually to get locks back in sync

## 0.29.52
- `dragent/plugins/okta_a2a_auth`: Add support of caching XAA access token in memory.

## 0.29.51
- `dragent`: add `a2a.redacted_agent_card.enable_skills` opt-in, under a new `redacted_agent_card` group that placeholder-groups options shaping the card served to unauthenticated callers (future ones land here rather than as unrelated top-level `a2a.*` fields). Off by default (redacted agent cards served to unauthenticated callers keep `skills` empty, as before); when set to `true` alongside `a2a.enable_unauthenticated_well_known_route`, the redacted card's `skills` match the authenticated card's.

## 0.29.50
- Bump `datarobot-moderations` floor to `>=11.3.7` (Python 3.13 support, drops EOL 3.10).

## 0.29.49
- `dragent/plugins/datarobot_user_mcp_xaa_client`: the exchange asks for the server's published `scopes_supported` rather than only `cross_application_access.token_request.scopes`. Asking for the latter alone produced a token that opened exactly the tools declaring no scope — every scoped tool was hidden from `tools/list` and refused on `tools/call`, which reads as the server exposing one tool rather than as a token short of a scope. Also tolerates a missing or empty `scopes` list in the published block: the client asks for none and lets the IdP decide.
- `drmcpbase/oauth_protected_resource_metadata`: `scopes_supported` is now the **union** of the tool-declared scopes and the Cross-Application Access scopes (`MCP_XAA_SCOPES`), sorted, deduplicated. RFC 9728 asks for the scopes "used in authorization requests to request access to this protected resource" — not the ones this resource enforces — and the exchange asks for the Cross-App scopes on its second hop, so a client that asks for exactly `scopes_supported` (`mcp-remote`, and with it Cursor and Claude Code) could not otherwise reproduce a token the exchange would produce. Enforcement is unchanged: each `tools/call` is still checked against the called tool's own declarations. **Publishing-affecting**: a server whose only scopes come from its XAA block now advertises them where it previously advertised none.
- `drmcp/core/config`: `mcp_oauth_scope_source` defaults to `"both"` on the field rather than `None` (the parser already treated `None` / `""` / unrecognised as `both`). The type stays nullable so an explicit `None` from callers does not fail validation.
- `drmcp/core/routes`: user-mcp `GET /static/*` is registered with no `gate` argument at all. It had been gated on `ENABLE_MCP_TOOLS_GALLERY_SUPPORT` for the *container's* service account, and `register_gated_get` fails closed to 404 — so a flag nobody remembered turning on, on an account nobody was looking at, made a route that exists indistinguishable from one that does not. global-mcp still wires its own gate for `/static/*` and `/toolGallery/toolSets/*`, where the flag is per *caller* and the 404 is the intended answer.

## 0.29.48
- `core/config`: **`Config` no longer declares `max_history_messages` or `assume_native_tool_calling_when_unmapped`.** Both are component settings, and `af-component-agent` already declares them on the config it registers, so genai carrying its own copies only added environment variables no component could rename or override. `get_max_history_messages_default()` and `default_assume_native_tool_calling_when_unmapped()` stay and are unchanged for components: they read the registered config and fall back to `DEFAULT_MAX_HISTORY_MESSAGES` (20) and `False` when nothing declares the field.
- `core/config`: added `test_config_field_set_is_closed`, which freezes the set of fields `Config` may declare and fails with an explanation of where a new setting belongs instead. Adding a field deliberately means adding its name to `_ALLOWED_CONFIG_FIELDS` in the same commit.

## 0.29.47
- Enable cve-sync[bot] to open CVE PRs, add dependabot for updating actions, and dr-auto-merge automation to automatically merge 100% safe PRs

## 0.29.46
- `dragent`: add ``AGENT_CARD_REGISTRY_SOFT_CACHE_TTL`` for a separately configurable soft TTL. ``AGENT_CARD_REGISTRY_CACHE_TTL`` remains the hard bound for stale-if-error; soft TTL controls fresh cache hits and on-demand refresh. Background refresh polls at half the soft TTL (minimum 60s). Defaults to the hard TTL when unset.

## 0.29.45
- `dragent`: fixed dragent crash-looping under `use_gunicorn: true` on Python 3.12+ by forcing gunicorn's `UvicornWorker` onto the standard asyncio event loop instead of uvloop (which `nest_asyncio2` can't patch), matching the loop policy NAT's direct-uvicorn path already uses.

## 0.29.44
- `dragent`: **the caller's IdP access token is now read only from `x-datarobot-external-access-token`.** The DataRobot API Gateway does not forward IdP tokens through `authorization` — that header carries DataRobot's own credentials instead, and the gateway alone is positioned to authenticate them and route them to the right header. **Behaviour-affecting:** some of those credentials happen to be well-formed JWTs, so with `a2a.oauth_claim_validation: true`, a DataRobot-authenticated call could be misread as carrying an external IdP token and refused. Only the gateway's dedicated header carries a token this library is entitled to audience-check; it is populated with the external token the gateway has already validated, so a value there is in scope by construction. The same function feeds the cross-application-access provider's token exchange, so validation and exchange still read exactly the same carrier and nothing exchangeable goes unchecked.

## 0.29.43
- `drmcp/core/routes`: user-mcp ``GET /static/*`` discovery routes (tools, categories, providers) are no longer gated on ``ENABLE_MCP_TOOLS_GALLERY_SUPPORT``.

## 0.29.47
- `dragent`: close the registry L2 Memory Service HTTP client after import-time `asyncio.run` provision and recreate it on the app event loop. Reusing the bootstrap `httpx.AsyncClient` after a pod restart caused L2 reads to fail with `RuntimeError: bound to a different event loop`, which was logged as an L2 miss even when the space was already populated.
- `dragent`: `try_resolve_memory_space_id()` returns an already-provisioned registry L2 space id even from a running event loop, so YAML parse (`get_default_registry_sync`) and `AgentCardRegistry.__init__` attach MemorySpace write-behind instead of locking the singleton to L1-only after import-time bootstrap.
- `dragent`: add INFO-level logging for the agent card registry L2 read-through path (L1 miss → MemorySpace hit/miss, stale-if-error, and cache-only prefetch) so enclave pod restarts show a clear sequence when the control hub is down.
- `dragent`: migrated the agent card registry L2 MemorySpace KV cache from the stable `datarobot.models.memory.Session` API to the Memory Service light ORM in `datarobot.application_utils.persistence` (`DRMemorySpace`, `DRSession`, `DREvent`, `DRMemoryServiceClient`). Session lookup now uses `DRDeduplicationKey` point reads instead of `Session.list(description=...)`, and cache reads/writes are fully async over `httpx`.
- `dragent`: provision the registry L2 MemorySpace from async lifespan warmup and `get_default_registry` instead of swallowing `_run_async`'s running-loop error as a failed create (which left enclave workloads on L1-only caching and leaked an unawaited provision coroutine).
- Raise the `datarobot` floor from `>=3.18.0` to `>=3.19.0` and add `datarobot[application-utils]` to the `dragent` extra.
- `core/config`: dropped the local pre-rename LLM parameter shim now that `datarobot>=3.19` ships it in `datarobot.core`.

## 0.29.41
- `drmcpbase/oauth_scopes`: removed the tool-level *authentication* added in 0.27.3 — the `JWTVerifier`-based bearer-token reading and verification (`request_scopes` reading headers, `require_verified_token`, `apply_token_floor`, `probe_verification_keys`, the per-request memoisation), `ScopeSettings`' `issuer`/`audience`/`jwks_uri`/`enforced`, the `MCP_OAUTH_JWKS_URI` and `MCP_OAUTH_AUDIENCE` settings (nothing reads them anymore) and the partial-verifier / multi-issuer startup warnings; `drmcp/core/oauth_scopes.build_scope_settings` no longer reads any of those settings. Authentication is the DataRobot gateway's job. The tool-level *scope check* stays: `require_scopes(...)` (still `@dr_mcp_tool(auth=require_scopes(...))`, exported from `datarobot_genai.drmcp`) and the `MCP_OAUTH_TAG_SCOPES_<TAG>` rules enforce the subset test (`satisfies`) against the scopes on the request's token — the token the gateway authenticated and `OAuthJWTTokenHandlerMiddleware` parsed into `request.scope["user"]`, which FastMCP hands to the check as `ctx.token` — so an under-scoped token does not see the tool in `tools/list`, and the scope-validation middleware refuses its `tools/call` with 403 `insufficient_scope` first. A request with no token is admitted, so enforcement follows `MCP_ENABLE_OAUTH_CLAIM_VALIDATION` alone (no token is parsed while it is off); setting `MCP_OAUTH_AUTHORIZATION_SERVERS` no longer activates anything by itself.
  - `declared_scopes_for_one_tool` — what the middleware checks a token against — now honours `MCP_OAUTH_SCOPE_SOURCE`, so a declaration the source silences (whose check already admits everyone) is not enforced by the middleware either. It delegates to the new `declared_scopes_of_component`, one reader for every consumer of "what does this component require".
  - New `without_component_auth_checks()` context manager makes FastMCP skip per-component `auth` checks for the listings inside it (through FastMCP's public `set_transport`). For code that describes the server rather than serving a caller — the `/static/*` catalog (`resolve_catalog`) and the lineage sync — whose `list_tools()` would otherwise be filtered by the REST caller's own token.
- `drmcp/core/oauth_scopes.wire_scopes`: warns at startup when scopes are declared but `MCP_ENABLE_OAUTH_CLAIM_VALIDATION` is off — the gate disables the token, audience and scope middlewares together and no token is parsed, so declared requirements would otherwise be published in `scopes_supported` while every `tools/call` passes, silently.
- `drmcpbase/routes/static`: each `/static/tools/` item now carries `required_scopes` — the OAuth scopes a `tools/call` token must cover, combined across both declaration spellings (`require_scopes(...)` on the tool, `MCP_OAUTH_TAG_SCOPES_<TAG>`), honouring `MCP_OAUTH_SCOPE_SOURCE`. Read with `declared_scopes_of_component`, the same reader the scope-validation middleware enforces with, so what the API reports is exactly what is enforced. `merge_tool_info` grew an optional `scopes_provider` argument for callers outside drmcpbase.
- `drmcp`: `dr_mcp_tool` / `dr_core_mcp_tool` wrap FastMCP-native checks passed on `auth=` (`fastmcp.server.auth.require_scopes`, `restrict_tag`, custom checks) so they admit every caller while `MCP_ENABLE_OAUTH_CLAIM_VALIDATION` is off (the flag is read when the check runs) and run unchanged when it is on, with a warning at registration naming the tool. FastMCP evaluates those against `ctx.token`, which is `None` while the gate is off, so unwrapped they would hide the tool from every caller. Our own `require_scopes` and tag checks are left untouched: they already admit a tokenless request.

## 0.29.40 - 2026-09-11
- Raise the minimum `aiofiles` version from `>=25.1.0` to `>=25.1,<26`.
- Add a minimum version for `crewai-tools`: `>=1.15.21`.

## 0.29.39
- Upgraded `crewai` to 1.15.21 and `crewai-tools` to 1.15.21 (from 1.13.0 and 0.76.0), clearing `CVE-2026-62240` (crewai-tools SSRF redirect bypass). `crewai-tools` was renumbered upstream into lockstep with `crewai`, jumping 0.76 straight to 1.15.x, so the previous `<0.77.0` ceiling could never reach the new release line. The pins are now `crewai[litellm]>=1.15.21,<2.0.0` and `crewai-tools[mcp]>=1.15.21,<2.0.0`.
- Added an `aiofiles>=25.1.0` override. crewai 1.15 pins `aiofiles~=24.1.0` while `nvidia-nat-core` requires `>=25.1`; resolution already selected 25.1.0, so the override only holds that pin. This conflict is what previously blocked moving off the 1.13.x line.
- Excluded `pymupdf`, which crewai-tools 1.15 added as a non-optional dependency. It is AGPL-3.0-or-commercial, and both of its import sites are function-local, so it is not needed at runtime.
- `crewai/kickoff_storage`: revalidated the kickoff-outputs neutralization against crewai 1.15. `Crew._task_output_handler` is still a `PrivateAttr` typed `TaskOutputStorageHandler` backed by `KickoffTaskOutputsSQLiteStorage`, and that storage still opens `sqlite3.connect(...)` blocks that commit but never close, so the workaround is still required. The version sentinel test now pins 1.15.x.

## 0.29.38
- `dragent/plugins/datarobot_user_mcp_xaa_client` Fixed MCP well-known endpoint in NAT MCP XAA client.

## 0.29.37
- Removed `register_metadata_routes` from `drmcpbase/routes` — global-mcp owns `GET /metadata` locally. user-mcp's inline `/metadata` route in `drmcp/core/routes.py` is unchanged.

- Renamed `parse_gallery_filters` → `parse_list_filters` and `apply_gallery_filters` → `apply_list_filters` in `drmcpbase/routes/helpers.py` (generic names for static and gallery list routes). `register_static_routes` and `STATIC_BASE_PATH` are exported from `drmcpbase/routes`.

- `drmcpbase/routes`: renamed `register_tool_gallery_routes` to `register_static_routes`; discovery routes moved from `GET /toolGallery/*` to `GET /static/*`. Shared query helpers (`parse_pagination`, `parse_list_filters`, `apply_list_filters`) are now public in `drmcpbase/routes/helpers.py`. user-mcp mounts at `{prefix}/static/*`.

- `drmcpbase/routes`: moved shared tool gallery HTTP routes (`register_tool_gallery_routes`, `GET /toolGallery/*`) and route gating helpers from `drmcputils/routes`. Import from `datarobot_genai.drmcpbase.routes` instead of `datarobot_genai.drmcputils.routes`.

## 0.29.36
- `dragent`: replaced the mixed-batch splitting workaround in the streaming moderation path with `datarobot_dome.agui.moderate_agui_stream` (shipped in `datarobot-moderations 11.3.6`)
- Fixed Nemo Guardrails moderation e2e tests
- Raise the `datarobot-moderations` floor from `>=11.2.47` to `>=11.3.6`.

## 0.29.35
- `drmcp/core/middleware`: Improve MCP JWT token handler middleware error handling

## 0.29.34
- `dragent`: the agent card registry L2 MemorySpace is created at runtime on enclave workloads only (`DR_WORKLOAD_EXTERNAL_URL_HOST` + `DR_WORKLOAD_EXTERNAL_URL_PREFIX` and `WORKLOAD_ID`, with registry-backed A2A clients). Uses a workload-scoped `deduplication_key` so replicas share one space. Other runtimes use in-process L1 caching only.
- `dragent`: the Mem0 DataRobot memory client stays on the control hub (`DATAROBOT_PUBLIC_API_ENDPOINT` / `DATAROBOT_ENDPOINT`). Agent memory spaces are provisioned there via Pulumi / `task deploy-dev`; the enclave API gateway is only for the agent card registry L2 cache.
- `dragent`: bootstrap registry L2 cache provisioning at import and lifespan warmup so enclave workloads adopt MemorySpace L2 without recipe-side wiring. Skips `dr.Client()`'s `/version/` probe on enclave gateways (memory API only) and resets the registry singleton after provisioning.

## 0.29.33 - 2026-09-08
- Raise the minimum `banks` version from `>=2.4.2` to `>=2.4.5`.
- Add a minimum version for `langchain-core`: `>=1.3.3`.
- Raise the minimum `mistune` version from `>=3.3.0` to `>=3.3.3`.

## 0.29.32
- `langgraph/llm`: fixed `base_url` being silently dropped when constructing an external `ChatLiteLLM` client.

## 0.29.31
- `dragent`: A2A can now be mounted under a configurable `a2a.mount_path` (default `a2a`); the advertised agent card URL follows it across the gateway, deployment, workload and local-dev tiers. Mounting at the application root is rejected.
- `dragent`: the agent card is also served at the root `/.well-known/agent-card.json` as a discovery fallback, whatever suffix A2A is mounted under. It shares the mounted route's handler, so the unauthenticated-access policy — including the generic `404` from 0.29.29 — holds on both paths.
- `dragent`: `a2a.mount_path` is validated at config load instead of accepted verbatim: every segment must be RFC 3986 unreserved characters (letters, digits, `- . _ ~`) and must not start with a dot. Values that used to fail silently are now rejected — Starlette path-parameter syntax (`{id}`, `{path}`), URI syntax (`?`, `#`, `%`), empty segments, and the RFC 8615 `.well-known` namespace.
- `dragent`: mounting A2A where another route already answers now fails at startup, naming that route; a merely overlapping prefix warns instead. An exact collision would otherwise suppress the redirect that makes the slashless `POST /{mount_path}` reach the JSON-RPC endpoint, silently serving the other route's response.
- `dragent`: fixed `HEAD` on the health, agent-manifest, and root agent-card routes returning 405 instead of 200; FastAPI's `APIRoute` does not add `HEAD` alongside a registered `GET` the way Starlette's `Route` does.

## 0.29.30
- `drmcp/core/runtime_identity.py`: Fix MCP deployment URL generation error (URL_PREFIX related)

## 0.29.29
- `dragent/frontends`: **an agent that has not opted in to unauthenticated agent-card access now returns the generic `404 {"detail": "Not Found"}`, not a `401` explaining the opt-in.** The old refusal was an existence oracle twice over: the status code alone distinguished a live, not-opted-in agent from a nonexistent one, so an anonymous scanner could enumerate agents without reading a body, and the body then named `enable_unauthenticated_well_known_route` and its two required scopes. A blocked request is now indistinguishable from one for an agent that does not exist. The reason is logged server-side instead, so the refusal stays debuggable. Behaviour is unchanged for authenticated callers (full card) and for agents that have opted in (redacted card).

## 0.29.28
- `drmcp/core/config`: **`oauth_claim_validation` is renamed `mcp_enable_oauth_claim_validation for MCP. The Agent config (oauth_claim_validation) stays the same.
- `drmcp/core/middleware`: the flag now gates **every** AuthZ validator, not just the token handler. `BaseAuthZMiddleware` applies it once in `dispatch`; subclasses implement `run_authz`.


## 0.29.27
- `drtools`: reworked every tool's gallery tags into human-readable UI tags (e.g. `DataRobot, Predictive, Catalog`; action tags like `Delete`/`Promote` on the run-action tools), replacing the lowercase functional tags. Tags are now declared as ordered tuples so the gallery reports them in declaration order.
- `drtools/perplexity`: renamed the `perplexity_search` display name from "Perplexity — Search" to "Perplexity — Search Web".
- `drmcputils` tool gallery (`GET /toolGallery/*`):
  - `tools/` items report `tags` in declaration order (no longer alphabetized), a new `ui_display_name` (the action half of the display name, e.g. "Workload — List bundles" → "List bundles"), and a new `provider_name` carrying the provider's brand ("DataRobot", "Perplexity", "Atlassian", ...; `null` for proxied user-MCP tools).
  - each item's `categories` entries are now `{name, label, kind}` dicts (`kind` is `parent` or `leaf`) instead of bare `dr_*` strings; `categories_for_tool` returns the same shape.
  - `categories/` nodes (and their children) are ordered alphabetically by label.
  - `providers/` label for `third_party` is now "Third-party".

## 0.29.26
- `drmcp/core/runtime_identity.py`: Fix logic of resolving MCP deployment URL

## 0.29.24
- `dragent`: agent card registry MemorySpace L2 and the Mem0 DataRobot memory client talk to the enclave memory service when `DR_WORKLOAD_EXTERNAL_URL_HOST` and `DR_WORKLOAD_EXTERNAL_URL_PREFIX` are set. Both use `{host}/api/v2` instead of `DATAROBOT_PUBLIC_API_ENDPOINT` / `DATAROBOT_ENDPOINT`, which point at the control hub and are unreachable from an isolated enclave.
- `dragent`: agent tracing now sets `datarobot.session_id` from AG-UI `thread_id`, and tool-call spans now carry `gen_ai.agent.name` so Datavolt can attribute tool usage to the invoking agent.

## 0.29.23 - 2026-09-03
- `dragent`: fixed the `X-DataRobot-Model-Monitoring` response header never being set when the server runs under a `--root_path`.

## 0.29.22 - 2026-09-02
- Raise the minimum `pypdf` version from `>=6.15.0` to `>=6.16.1`.
- Raise the minimum `tornado` version from `>=6.5.7` to `>=6.5.8`.

## 0.29.21
- `dragent`: set `X-DataRobot-Model-Monitoring` response header on OpenAI-compatible chat-completions responses to delegates chat-completions monitoring to the predictions-gateway; unrelated routes remain excluded.

## 0.29.20
- `dragent`: the A2A agent card's `url` now honours the API gateway route. Envoy-fronted clusters serve a workload from a per-enclave host and path prefix that `DATAROBOT_ENDPOINT` cannot derive, so the composed `{endpoint}/endpoints/workloads/{id}/a2a/` URL is unreachable there. When both `DR_WORKLOAD_EXTERNAL_URL_HOST` and `DR_WORKLOAD_EXTERNAL_URL_PREFIX` are set, the card advertises `{host}/{prefix}/a2a/` instead; otherwise nothing changes.

## 0.29.19
- `drmcp/core/middleware.py`: Add well-known metadata info in MCP 403 authorization error response

## 0.29.18 - 2026-09-01
- Add a minimum version for `hydra-core`: `>=1.3.4`.
- Raise the minimum `nltk` version from `>=3.10.2` to `>=3.10.3`.

## 0.29.17 - 2026-09-01
- `crewai`, `dragent`, `langgraph`, `llama_index`: `gen_ai.agent.name` is now propagated as OTel Baggage for the duration of an agent's own execution.
- Adds `datarobot_genai.core.telemetry.agent_identity`

## 0.29.16
- `drtools/core/sandbox`: `sandbox.execute` spans now carry `sandbox.image` and `sandbox.image_version`, so telemetry says which sandbox image a run used. Set before the backend is invoked, so they are present on the failure path too — the case where the question matters most. Backends with no image (local process) omit both.

## 0.29.15 - 2026-08-31
- `dragent`: simplified the agent card registry's MemorySpace L2 cache event encoding to store the payload directly as the event's `content` field, dropping the now-redundant `v`/`payload` envelope (`content` already carried the same value, so existing cache entries remain readable). Brings the stable-`datarobot[core]`-based cache's shape closer to the `datarobot[application-utils]` Memory Service ORM design from BUZZOK-32180 without taking the pre-release `datarobot-early-access` dependency — see the module docstring in `memory_space_cache.py` for what still differs and why.
- `dragent`: fixed the agent card registry's MemorySpace (L2) cache raising `requests.exceptions.ConnectionError` (`RemoteDisconnected`/`ProtocolError`, "Remote end closed connection without response") when a pooled keep-alive connection sat idle across the infrequent L1-cache-miss / 30-minute registry-refresh calls in `memory_space_cache.py` for longer than the remote end's idle-connection timeout. That error isn't retried by the DataRobot client's own `handle_connection_reset` wrapper (which only retries `ConnectionResetError`), so it previously surfaced on every stale-connection hit even though the cache already degrades gracefully to a miss. All memory-space Session API calls in the module now retry once on `ConnectionError` before giving up.

## 0.29.14 - 2026-08-31
- Raise the `nltk` floor from `>=3.10.0` to `>=3.10.2`.

## 0.29.13 - 2026-08-28
- Narrow the cve-sync residue block to the packages this project actually resolves, dropping 36 that could never affect its lock. No dependency floor moved.

## 0.29.12
- Prefer `DATAROBOT_PUBLIC_API_ENDPOINT` when constructing the memory space URL.

## 0.29.11 - 2026-08-26
- `dragent`: tool-call spans now carry `gen_ai.tool.name` instead of the bare legacy `tool_name` attributeg.

## 0.29.10 - 2026-08-26
- `dragent`, `langgraph`, `llama_index`: **agent spans now carry `gen_ai.agent.name`.
- Adds `datarobot-opentelemetry>=0.4.0,<1.0.0` to the `llamaindex` and `dragent` extras.

## 0.29.9
- `dragent`: `registry` in `workflow.yaml` accepts `workload_id` alongside `deployment_id` and `external_id`, so an agent served by the Workload API runtime — where its card is keyed by workload rather than deployment — is reachable through the central agent card registry. Lookups query `workloadIds`, cache under a `workload:` key (L1 and MemorySpace L2), and take part in startup prefetch, background refresh and stale-if-error like the other two kinds. A workload card that also publishes an `external.id` stays reachable by either ID.
- `dragent`: each registry request now carries exactly **one** ID kind. `deploymentIds` + `workloadIds` in one request is rejected by the API with HTTP 400 (not an empty result like `deploymentIds` + `externalIds`), so the client fetches one kind per call and raises before issuing a request that mixes the two.
- `dragent`: **fixed** registry requests exceeding the API's cap of 20 IDs per parameter — a workflow with more than 20 registry-backed function groups sent them all in one `deploymentIds`/`externalIds` value and got an HTTP 400. ID lists are now split into chunks of 20; entries from every chunk are merged before parsing, so `AGENT_CARD_REGISTRY_ON_DUPLICATE` still applies across the whole result set.

## 0.29.8
- `dragent`: agent card registry MemorySpace L2 uses write-behind instead of write-through so connect-time registry fetches are not blocked on MemorySpace round-trips.
- `dragent`: layered agent card cache skips L2 on soft-expired L1 hits; cold-path fresh L2 reads are bounded by a short timeout so a slow MemorySpace cannot delay registry fetch (stale-if-error L2 reads are not bounded).
- `dragent`: agent card registry L2 lookups pass deployment/external key type to avoid probing both MemorySpace aliases; MemorySpace KV cache reuses resolved session IDs in-process to skip repeated ``Session.list`` calls.
- `dragent`: agent card registry skips MemorySpace L2 when ``AGENT_CARD_REGISTRY_CACHE_TTL=0``.
- `dragent`: agent card registry evicts MemorySpace L2 synchronously on successful miss so a deregistered card cannot be resurrected from L2 before background eviction completes.

## 0.29.7
- `drmcp/core/config`: Added `oauth_claim_validation` MCP config.
- `drmcp/core/middleware.py`: Refactored MCP authorization validation middlewares

## 0.29.6 - 2026-08-26
- Add a `authlib` floor at `>=1.7.1`.
- Raise the `pip` floor from `>=26.1.2` to `>=26.2`.

## 0.29.5
- Enable `cve-sync` automation in the repo

## 0.29.4
- `dragent`: agent card registry uses in-process L1 cache with optional DataRobot MemorySpace L2 (read-through/write-through over the agentic memory Session API) when `AGENT_CARD_REGISTRY_MEMORY_SPACE_ID` is set; falls back to L1-only when no memory space is configured.
- `dragent`: pluggable agent card registry cache backends with stale-if-error bounded by `AGENT_CARD_REGISTRY_CACHE_TTL`.
- `dragent`: L1 read-through of an L2 agent card hit preserves the original ``fetched_at``, so soft TTL and max-staleness are not reset on promotion.

## 0.29.3
- `dragent`: **fixed `authenticated_a2a_client` groups overwriting each other's agent card on a shared `auth_provider`.** Function groups are built per user, but `WorkflowBuilder.get_auth_provider` returns one instance per configured name and `PerUserWorkflowBuilder` delegates to it — so every group called `set_agent_card()` on the same object and the last one to connect decided `target_audience`, `token_url` and `id_jag_scopes` for all of them. Two A2A function groups sharing an `auth_provider`, or two users active at once, could mint a token for the wrong agent; the receiving agent rejects it on the audience check, so this failed closed, but it showed up as intermittent auth failures.
- A group that resolves an `AgentCardAware` auth provider now takes its own copy of it, so the card it fetched stays with the agent it fetched it from. Configuration and credentials are unchanged and still shared.

## 0.29.2
- `dragent`: prefetch central agent card registry lookups at FastAPI startup for all `authenticated_a2a_client` function groups with a `registry` block.
- `dragent`: agent card registry stale-if-error for in-memory cache — serve last-known-good cards when a registry fetch fails.
- `dragent`: background agent card registry refresh loop for registered IDs past the soft cache TTL (every 30 minutes).

## 0.29.1
- `docs/` and `e2e-tests/`: **re-locked to match the root.** Both are separate resolution roots with their own `uv.lock`, and nothing re-locks them when the root's dependencies change, so they had been drifting since 0.28.0. `docs/uv.lock` still carried the `datarobot-early-access` pin that 0.28.3 gave up, and `e2e-tests/uv.lock` still resolved `datarobot` 3.17.0; both now take stable `datarobot>=3.18.0,<4.0.0` with the matching extra specifiers, and both pick up `pydantic-settings` for the `auth`, `drmcpbase`, `drmcputils`, and `drtools` extras. Neither lock ships in the wheel, so this changes no published dependency; it stops the docs build and the e2e suite from installing a resolution the package itself no longer describes.
- Every root's lock now stamps the same `datarobot-genai` version. The satellites install the root as an editable path dependency and record its version, which the release bump does not update on its own, so `docs/` sat at 0.28.3 and `e2e-tests/` at 0.28.5 against a 0.29.0 root. Left alone this is the same drift the rest of this entry removes.

## 0.29.0
- *Breaking change*: `okta_token_header` and `fallback_token_headers` on `okta_cross_app_access` are retired. The carrier set is fixed so that audience validation and the XAA provider cannot read different headers. Setting either to the value it used to default to still loads, with a deprecation warning; any other value is rejected at startup — including `fallback_token_headers: []`, which used to disable the `authorization` fallback and would otherwise be silently switched back on. **Delete the field from `workflow.yaml`.**
- `dragent/frontends`: **an inbound IdP access token is now rejected unless its `aud` claim names this agent** — `401`, or `422` if the value is not a decodable JWT. The gateway validates that a JWT is signed and trusted but forwards it as-is, so a token minted for another agent was accepted and exchanged. Opt in with `a2a.oauth_claim_validation: true`, beside `enable_unauthenticated_well_known_route`; off by default, and with the flag on but no `a2a.cross_application_access.token_request.audience` to enforce, startup fails rather than pretending to. The flag covers `scope` too when that lands.
- **An audience check, not authentication**: a request with no IdP token passes through, since an agent may be called with a DataRobot API token instead. Signature, issuer and expiry are not re-verified. No route is exempt: agent-card discovery has optional auth, so an unauthenticated request still reaches the handler and `enable_unauthenticated_well_known_route` decides, while a token that is present is validated first.
- **Every route, not just `/a2a`** — NAT copies inbound headers into the workflow context on every route and the XAA provider reads the token from there, so scoping the check to A2A would leave the same token usable via `/chat/completions`.
- **Token headers now have one definition** (`dragent/inbound_token.py`), shared with the XAA provider so the validated and exchanged sets cannot drift: `x-datarobot-external-access-token`, then `authorization` for local runs. The latter also carries DataRobot API tokens, so a value there counts only if it decodes as a JWT.

## 0.28.5
- `drtools/core/sandbox`: the marker wait no longer gives up on a container that is still running. 0.28.2 required stdout to stay unchanged for 5s before declaring a run markerless, but stdout can sit frozen at the runner's first line for longer while the OTEL collector flushes the marker — observed on staging holding at 97 bytes across three polls (~10s), with the marker available 3s after we gave up, at 17s of a 324s budget. Stillness is now only consulted for NON-EMPTY output, where it means something: the image runner prints its marker after its own `try/except BaseException/finally`, so any container that started emits one, and output therefore means a marker is in flight (bounded at 30s of stillness to cover a container SIGKILLed before the print). Empty output keeps polling to the deadline and gets no stillness rule at all, because it is indistinguishable from a container that has not started yet — a transient `ErrImagePull` marks the workload errored before the runner starts, k8s retries, and the pull's records are ERROR level so they route to stderr and leave stdout empty meanwhile.

## 0.28.4
- `core/datarobot_otel`: `resolve_entity_id_from_env` now falls back to `otel_entity_id` loaded via `DataRobotAppFrameworkBaseSettings` (env vars, `.env` files, Pulumi outputs, and DataRobot runtime parameters) when `MLOPS_DEPLOYMENT_ID` is not set.

## 0.28.3
- **Back to stable `datarobot`** for the `core`, `auth`, and `fs` extras (`>=3.18.0,<4.0.0`), replacing the `datarobot-early-access` pin taken in 0.28.0. The config API that pin was waiting on has settled: stable 3.18.0 ships `datarobot.core.config`'s `LLMConfig`, `LLMType`, and `DataRobotAppFrameworkBaseSettings.resolve_llm_config`, which is everything `datarobot_genai.core.config` consumes. With only one `datarobot` distribution in play again, the `tool.uv.exclude-dependencies` entry that dropped stable `datarobot` in favor of early access is gone, and `datarobot-moderations` and `datarobot-predict` are satisfied by the same copy genai uses. Consumers no longer need to exclude or override one of the two packages to keep a single `datarobot` on the import path.
- `core/config`: **the pre-rename bare parameter names keep working on stable 3.18.** The fallback that reads `NIM_DEPLOYMENT_ID` and `USE_DATAROBOT_LLM_GATEWAY` when the namespaced field was not set explicitly lives in `datarobot.core` from 3.19, which stable 3.18 predates, so `resolve_config()` now applies it: it fills the `{name}_*` field on the config object before core reads it, and warns. Scope is two fields on one namespace: the app's default instance only (a second LLM never inherits the bare names), and only when that name is really an LLM namespace, meaning the config declares its `{name}_deployment_id` / `{name}_default_model` / `{name}_nim_deployment_id` fields. It is deliberately not restricted to a literal `llm_` prefix, because pre-rename `af-component-llm` exported `{NAME}_DEPLOYMENT_ID` namespaced but `USE_DATAROBOT_LLM_GATEWAY` bare, so an app whose component is named anything else is exactly the case being bridged. A namespaced value always wins over a legacy one, and the field is marked as explicitly set, so core's own bridge stands down on 3.19+ instead of warning twice. Behavior is unchanged from 0.28.0; without this, an app still emitting the old names would silently revert to the defaults (gateway on, no NIM deployment). Removed once the floor is 3.19.

## 0.28.2
- `drtools/core/sandbox`: a partially flushed OTEL log stream is no longer mistaken for a run that produced no result marker. The wait previously stopped as soon as two consecutive reads returned identical stdout, which — with reads 0.5s apart and remaining lines ~0.4s behind — abandoned the wait about a second in and reported `no result marker in logs` for workloads that had actually succeeded. Stdout must now stay unchanged for a quiet window (5s) before the run is declared markerless, so genuine crashes still fail fast instead of waiting out the full budget.

## 0.28.1
- `core.mcp`: `MCPConfig` now accepts `mcp_workload_id` (env `MCP_WORKLOAD_ID`) to connect to a Workload API MCP server (MODEL-24379), with the same auth headers as custom-model deployment mode, and mutually exclusive with `mcp_deployment_id` / `external_mcp_url`. Its URL comes only from the platform (`GET /api/v2/workloads/<id>/` → `endpoint` + `/mcp`), never from a URL template, because Envoy-fronted clusters serve workloads from a per-enclave Host that `DATAROBOT_ENDPOINT` cannot derive; if the lookup cannot answer, the agent gets no MCP server rather than a guessed URL. MCP URL construction moves to `dragent/deployment_urls`.

## 0.28.1
- `drmcp/core`: Added an MCP middleware which performs general OAuth claim validation.
- `drmcputils/auth.py`: Added JWTTokenClaimsValidator which performs validations on claims in JWT token.

## 0.28.0
- `core/config`: **`LLMConfig` and `LLMType` now come from `datarobot.core.config`** rather than being defined here, and are re-exported from `datarobot_genai.core.config` along with `deployment_url` and `llm_gateway_url`. Existing imports from `datarobot_genai.core.config` keep working. The routing logic (`get_llm_type`, `to_litellm_params`) moved with them, so there is one definition of "how a DataRobot LLM config becomes litellm params" shared by genai and the rest of the DataRobot Python ecosystem instead of a copy in each.
- **Per-LLM settings are namespaced by their instance name (breaking).** A global config can describe any number of LLM instances, and each instance's routing fields are read under its own prefix. The default instance is named `llm`, so for the fields that were previously global: `USE_DATAROBOT_LLM_GATEWAY` becomes `LLM_USE_DATAROBOT_LLM_GATEWAY`, and `NIM_DEPLOYMENT_ID` becomes `LLM_NIM_DEPLOYMENT_ID`. `LLM_DEPLOYMENT_ID` and `LLM_DEFAULT_MODEL` already carried the prefix and are unchanged, as are `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN`, which are shared by every instance. The same rename applies to the `workflow.yaml` fields on `datarobot-llm-component`, `datarobot-nim`, and the router's `primary` / `fallbacks` entries: `use_datarobot_llm_gateway` becomes `llm_use_datarobot_llm_gateway`, `nim_deployment_id` becomes `llm_nim_deployment_id`. **Rename these in `workflow.yaml` when you upgrade:** unknown keys are ignored there, so an unrenamed field does not fail, it silently reverts to its default (gateway on, no NIM deployment). For the two environment variables, `datarobot.core` reads the old bare names as a fallback when the namespaced field was not set explicitly, warns when it does, and drops that bridge in 3.21.
- `core/config`: **added the app config injection seam** so an application owns the authoritative global config and genai reads through it. An app registers a zero-arg provider returning its own `DataRobotAppFrameworkBaseSettings` subclass with `register_config_provider(provider, default_llm_name=...)`; `resolve_config()` returns that config (or genai's own env-reading `Config` when nothing is registered). Per-LLM config is then resolved off that object with `resolve_config().resolve_llm_config(name=...)`, which maps one instance's `{name}_*` fields plus the two globals into an `LLMConfig`. There is deliberately **no module-level `resolve_llm_config()` in genai**: a free function that hands back an `LLMConfig` invites callers to import, monkeypatch, and extend it, and every such override lives in genai instead of on the app's config object, so it stops working the moment an app registers its own `config.py`. Call sites name the instance explicitly, using `registered_default_llm_name()` when they have no name of their own. Registration happens during NAT plugin discovery, before the workflow config is validated, so the provider is in place before genai first reads config. The provider is called on every resolve, so values re-resolve through the app's settings sources rather than being frozen at import. A provider returning something that is not a settings object raises `TypeError` naming what it got, instead of failing later on a missing attribute. The invariant that keeps this from drifting: nothing in genai reads a config attribute directly, everything goes through the base class `resolve_*` methods.
- `core/router`: `build_litellm_router` fills each entry's endpoint and API token from the ambient global config before rendering litellm params. Router entries are parsed straight from `workflow.yaml` with the two globals unset, and core's `to_litellm_params` is self-contained (it never reaches back into genai for them), so the hydration has to happen at the call site. Explicit per-entry `datarobot_endpoint` / `datarobot_api_token` still win.
- **Depends on `datarobot-early-access` instead of `datarobot`** for the `core`, `auth`, and `fs` extras (`>=3.19.0.2026.8.10`). `datarobot.core.config` is still changing between stable releases, and pinning a stable version means waiting on a release for every correction. Both packages ship the same `datarobot` module, and `datarobot-moderations` and `datarobot-predict` each require the stable one, so installing both would write two copies over the same directory. `datarobot` is therefore excluded from resolution via `tool.uv.exclude-dependencies`, and early access satisfies those requirements. This goes back to stable `datarobot` once the config API settles.
- docs: `llm.md`, `index.md`, and `fallback.md` updated for the namespaced variable and field names, with a note on what the `LLM_` prefix actually is.

## 0.27.14
- `drtools/predictive`: `catalog_list_datastores` now requests `type=all` from `GET externalDataStores/` (the API defaults to JDBC-only and returns `[]` when the user only has native-database or connector stores). Agents listing connections no longer report none connected. Optional `datastore_type` still filters (`jdbc`, `dr-database-v1`, `dr-connector-v1`, `databases`); each row includes `type`.

## 0.27.13
- `drmcp/core/telemetry`: MCP server startup no longer blocks on unreachable OTLP endpoints — span export uses ``BatchSpanProcessor`` (background thread) instead of ``SimpleSpanProcessor`` (synchronous export on every span end).

## 0.27.12
- `drtools/core/sandbox`: workload scheduling and image-pull time no longer consume the caller's `timeout_s` (which bounds user code, enforced in-container). A separate `provisioning_timeout_s` allowance (default 300s, constructor-tunable) bounds the infra wait — a cold node's first pull of the sandbox image (60-90s) used to surface as `SandboxTimeout` before user code ever ran.
- `drtools/core/sandbox`: a workload marked terminal-failure by a transient `ErrImagePull` (k8s retries the pull and the container then runs) no longer fails with "no result marker in logs"; on failure statuses the marker wait extends to the remaining overall budget instead of the fixed 30s flush budget.

## 0.27.11
- Fix CVEs for pdpdf, h2, and pymdown-extensions

## 0.27.10
- `dragent/frontends/converters` + `core/chat/completions`: **non-streaming chat completions now return only the final assistant message.** A multi-node agent emits one assistant message per node, but a chat completion carries a single `content` string. `convert_dragent_event_response_to_str` joined every text delta in the run, so the recipe template's default two-node LangGraph graph (`researcher_node -> responder_node`) returned the researcher's notes glued onto the responder's answer with no separator — `"Paris"` came back as `"ParisParis"`. That converter is what the deployed dragent `/chat/completions` route uses, so it was unaffected by the earlier AG-UI boundary fix (BUZZOK-31531) to `langgraph/agent.py`, which only corrected the SDK helper's path. The rule now lives in one place, `core.chat.completions.final_assistant_text`, used by both: a `TextMessageStartEvent` (or a changed `message_id` on a delta, for chunk-only streams that emit no START) opens a new message and discards what preceded it. Single-message runs are unchanged. Also drops a tool-calling agent's pre-tool preamble in favour of its final answer, and makes moderation postscore evaluate the text the caller actually receives.

## 0.27.9
- Added a local tracing example to the quickstart notebook and the DRAgent tracing guide.

## 0.27.8
- Fixed DataRobot logo image path for `README.md`.

## 0.27.7
- `drtools/workload`: synced the workload tools with the Workload API MCP server's `datarobot-workload-api` skill alignment:
  - `artifact_get_build` now normalizes build-status variants (`completed`, `in-progress`, …) and annotates single-build responses with `deployable` and `status_guidance` — `BUILT` means built but **not yet pushed** to the registry and is not deployable; only `COMPLETED` is. `artifact_build_run_action(action='trigger')` responses now tell callers to wait for `COMPLETED`.
  - `workload_create` and `workload_artifact_replace` 422 errors mentioning `runtime_image_uri` include a hint naming the BUILT-not-pushed cause and how to recover.
  - new `read_openapi_spec` tool: queries the Workload API OpenAPI spec

## 0.27.6
- `eval`: a successful run now keeps its own copy of the results instead of overwriting the previous run's. Alongside the fixed `output/eval_results.json` pointer, the runner writes a per-run archive named after the pipeline and run ID, e.g. `output/answer_quality_20260807_142530_481922.json`. Both files come from one serialization, so the pointer and the archive can never disagree about what a run produced. Use `--output-name` to choose the archive filename (bare filename, `.json` appended if omitted) or `--no-archive` for the previous single-file behavior; the two flags are mutually exclusive. An invalid `--output-name` (a path, a leading dot, or one of the reserved `eval_results.json` / `eval_status.json` names) is reported as an input validation error with exit code 1 before the evaluation runs, leaving any existing results untouched.
- `eval`: `make_run_id()` moves from second to microsecond precision (`%Y%m%d_%H%M%S_%f`). The run ID names both `output/raw/<run_id>/` and the archived results file, so two runs starting within the same second previously overwrote each other's output. IDs remain lexically sortable. `run_id` is an opaque string in the output contract, so this is not a schema change.
- This supersedes the results archiving that `dr-experimentation-cli` performed in its Go wrapper after each run; that copy is removed there in a companion change. The archive filenames now carry the same run ID the file's `run_id` field reports, which the Go wrapper's own timestamp did not.

## 0.27.5
- CLI Validation for split cases for xp

## 0.27.4
- `drmcpbase/fastmcp_transforms`: **search mode no longer pins category-derived tools into the listing.** Under `mode=search`, the allowlist previously pinned every matched tool — including names expanded from a category — so a session filtered by e.g. `x-datarobot-mcp-tools: dr_db` listed every tool in that category alongside `tool_search` / `call_tool`. That degenerated the session into tools mode: the model saw the full category surface and never called `tool_search` (inspector R48). Pinning now uses only `allowlist.explicit` (client-named tools and Tool Sets expansions, which name functions one by one). Category- and bucket-derived entries still scope the search *index* via `get_tool_catalog`; they just no longer appear in `tools/list`. Explicit pins and the post-search re-list flow (`x-datarobot-mcp-tools=<found names>`) are unchanged.

## 0.27.3
- Added per-component OAuth scope enforcement (`drmcpbase/oauth_scopes.py`). A component's scope requirement can be declared in code with `require_scopes(...)` — exported from `datarobot_genai.drmcp` — or in configuration with one `MCP_OAUTH_TAG_SCOPES_<TAG>` variable per tag the component already declares. `MCP_OAUTH_SCOPE_SOURCE` selects which is read and **defaults to `both`**, so each simply applies wherever it is declared; set `code` or `tags` only to silence the other. Matching is a subset test — every required scope must be present, extra scopes in the token are not examined — and requirements stack with AND, so a component declared in both places requires the union. Nothing is any-of. On the serverless hosting path the platform delivers these variables as runtime parameters wrapped in a JSON envelope (`{"type": "string", "payload": ...}`); the envelope is unwrapped, so both spellings configure the same requirement rather than a garbled one.
- **Import `require_scopes` from `datarobot_genai.drmcp`, not from `fastmcp.server.auth`.** FastMCP's version captures the scope names in a closure that cannot be read back, so they can never be published, and it returns `False` whenever `ctx.token` is `None` — which is every request on a gateway-authenticated deployment with no auth provider, hiding the component from *everyone*. Ours keeps the names readable and verifies the request's own bearer token, so it needs no auth provider and adds no 401 of its own.
- `scopes_supported` is now **always derived** from the requirements actually enforced, and is no longer configurable. The server therefore cannot advertise a scope it does not check, and nobody maintains a second list by hand. `MCP_OAUTH_SCOPES_SUPPORTED` is removed, and `MCPOAuthProtectedResourceMetadataConfig.from_settings` accordingly takes `scopes_supported` as a list rather than a comma-string — its only source is the derived rules, so there is nothing to parse and callers never hand-join one.
- **Enforcement is derived, not configured, and there is no `MCP_OAUTH_SCOPE_ENFORCEMENT`.** A caller with no verifiable OAuth token is turned away exactly when the server can verify tokens at all — issuer, audience and JWKS URI all resolve. A server that cannot verify anything cannot tell an IdP token from a DataRobot API key, so denying there would take access away over a question it was never configured to answer; API-key deployments keep working, unchanged. This removes the state where a requirement is declared and quietly does not apply.
- **An unidentified caller is now served nothing, not just the guarded components.** Once tokens can be verified, `require_verified_token()` sits beneath the scope rules on every component, so "who is this?" is answered before "what may they reach?". Previously a caller with no verifiable token still received every component that declared no scope, which is a half-open shape that is hard to reason about and hands a working tool surface to a caller the deployment's own configuration says should be identified. A caller holding a verifiable token is unaffected and reaches exactly the components whose scopes it covers. **Consequence worth stating plainly: configuring OAuth verification closes the server to DataRobot API-key callers**, because an opaque API key carries no identity the server can check — a deployment that must serve both should leave verification unconfigured. The floor is attached per component rather than as a provider-level 401, so the protected-resource metadata stays reachable and a shut-out caller can still discover which authorization server to go to.
- **OAuth bearer tokens are read from `x-datarobot-external-access-token` first, then `Authorization`.** The gateway forwards the end user's IdP token in the first, and it names the principal the call is made on behalf of, so it wins where both verify; `Authorization` is retained for callers reaching the container directly (local runs, tests, non-gateway deployments) rather than as a gateway path. `x-datarobot-authorization` belongs to the global MCP path and is deliberately not read here, as are the API-key headers `x-datarobot-api-key` / `x-datarobot-api-token`, which never carry an IdP token.
- Scope requirements are validated at startup rather than failing silently: a `MCP_OAUTH_TAG_SCOPES_<TAG>` whose tag no component carries is reported with the tags actually in use (the tag comes from the variable name, so a typo guards nothing), requirements shadowed by `MCP_OAUTH_SCOPE_SOURCE` are called out as inert, and the server logs whether what it advertises is being enforced or merely published. A *partially* configured verifier — an issuer without an audience, say — is warned about naming what is missing, even when no requirement is declared, since whoever set it believed OAuth was on and nothing else about the server's behaviour would ever say otherwise. The JWKS is fetched once at startup, so an unreachable or wrong URI is a warning in the log rather than a server that silently serves nothing to anyone; and listing more than one authorization server warns that tokens are verified against the first only.
- **Every bearer-token header is now tried until one verifies**, rather than only the first one carrying a value. Several are routinely populated at once on a DataRobot deployment, so stopping at the first non-empty header handed the verifier an opaque API key and reported the caller as holding no scopes, hiding every guarded component from a caller who did present a valid token. An `Authorization` header holding the scheme and nothing else now presents no token instead of the literal string `Bearer`. Verification runs once per request — whichever component's check asks first, the answer is memoised on the request for the rest, where a tool listing over N components previously verified the same token up to 2N times. The first request whose tokens all fail verification logs one WARNING with the likely causes (later ones log at DEBUG), so a shut-out caller has a visible reason without API-key traffic flooding the log.
- Scope wiring runs once every component exists — after dynamic tool and prompt registration and after `pre_server_start`, not at server construction — and re-runs whenever the `registeredDeployments` / `registeredPrompts` routes add, refresh or remove a component at runtime. A component registered after wiring would otherwise carry no checks at all, which on an OAuth-verified server means it alone is served to the very callers the floor shuts out; removal re-wires too, so the published `scopes_supported` stays derived from the components actually registered. Wiring is idempotent: re-running replaces its own previous checks rather than stacking a second copy, and leaves checks declared in code alone. The startup inventory is logged *before* wiring — the public listers apply the very auth checks being attached, and with no request to read a token from, an enforcing server would report its own inventory as empty.
- `resource` in the published protected-resource document is now resolved from the container's own runtime identity when unset (`drmcp/core/runtime_identity.py`), composed locally from `MLOPS_DEPLOYMENT_ID` or `WORKLOAD_ID` — no API call, so it cannot fail at runtime. `DATAROBOT_PUBLIC_API_ENDPOINT` takes priority over `DATAROBOT_ENDPOINT`, because an on-prem install commonly points the latter at an internal cluster address and RFC 9728 §7.3 has the client compare the metadata URL it fetched against `resource`. The verification audience falls back through the same chain — `MCP_OAUTH_AUDIENCE`, then `MCP_OAUTH_RESOURCE`, then the resolved URL — so the `aud` a discovering client mints its token for is the one this server checks; without that last step a runtime-resolved `resource` published an identity the server never verified. On a DataRobot deployment, setting `MCP_OAUTH_AUTHORIZATION_SERVERS` alone therefore activates verification.
- `ToolKwargs` now declares `auth`, so `@dr_mcp_tool(auth=require_scopes(...))` type-checks without an ignore.

## 0.27.2
- `drmcp`: **`MCP_OAUTH_METADATA` is removed.** OAuth protected-resource metadata is configured from discrete settings instead of a YAML blob, so each value is an ordinary runtime parameter or env var and nothing has to hand-maintain a document: `MCP_OAUTH_RESOURCE`, `MCP_OAUTH_AUTHORIZATION_SERVERS`, `MCP_OAUTH_SCOPES_SUPPORTED`, `MCP_XAA_TRUSTED_ISSUER`, `MCP_XAA_EXCHANGE_AUDIENCE`, `MCP_XAA_TOKEN_URL`, `MCP_XAA_TOKEN_AUDIENCE`, `MCP_XAA_SCOPES`, `MCP_XAA_TOKEN_ENDPOINT_AUTH_METHOD`. Lists are comma-separated. The served document is unchanged in shape, including `cross_application_access` under its own name so it matches the agent-side config block. `MCPOAuthProtectedResourceMetadataManager` now takes a built `MCPOAuthProtectedResourceMetadataConfig` rather than a YAML string, and the `from_dict` constructors are replaced by `from_settings`. A partial `MCP_XAA_*` set publishes no `cross_application_access` block and logs a warning naming exactly the variables that are missing; the served metadata is also assembled once at startup, so on an HTTP server that warning lands in the boot log rather than on the first discovery request. Deliberately a warning, not a boot failure — the block is optional metadata, and the deployment tooling already rejects a partial set outright before it ships.
- `drmcpbase/oauth_protected_resource_metadata`: **`x_mcp_enable_unauthenticated_well_known_route` is no longer published.** How a deployment is routed is not something the protected resource declares about itself, and a client that received the document unauthenticated has already observed the answer. `mcp_enable_unauthenticated_well_known_route` remains a server config field, unpublished. As with the A2A agent card, unauthenticated access also requires platform-level opt-in per cluster; with only the server flag set, anonymous requests never reach the route.
- `drmcpbase/oauth_protected_resource_metadata`: an incomplete Cross-Application Access configuration is dropped with a warning instead of publishing a partial block. All of `MCP_XAA_TRUSTED_ISSUER`, `MCP_XAA_EXCHANGE_AUDIENCE`, `MCP_XAA_TOKEN_URL` and `MCP_XAA_SCOPES` are required together.

## 0.27.1
- `drtools/predictive/deployment_info`: clarified MCP tool descriptions for `deployment_get_info` and `deployment_generate_prediction_sample` so agents route sample/example/template row requests to the sample generator and use get-info for scoring semantics (types, importance) without expecting rows from it.

## 0.27.0
- `dragent`: added `enable_unauthenticated_well_known_route` to `DRAgentA2AConfig` as the per-agent developer opt-in for unauthenticated `GET /.well-known/agent-card.json`. Unauthenticated access also requires platform-level opt-in per cluster (routing is configured outside this library). Both must be enabled: when the agent flag is disabled (default), unauthenticated requests receive 401 regardless of platform settings; when enabled, anonymous callers receive a redacted agent card. Authenticated callers always receive the full card.

## 0.26.31
- `dragent`: A2A agent cards always include `securitySchemes`. Agents without `server_auth` or `cross_application_access` advertise HTTP Bearer auth (`bearerAuth`) for DataRobot API tokens; OAuth-configured agents continue to publish `oauth2` schemes.

## 0.26.30
- `drmcputils/categories` + `drmcpbase/fastmcp_transforms`: **`x-datarobot-mcp-tools: dr_user_tools` now selects the user's tools instead of hiding every tool.** The marker-resolved buckets (`dr_user_tools`, `dr_dynamic_tools`) name no static tools — membership comes from each tool's `meta.tool_category` marker at request time — so `resolve_to_tool_names`, a pure function over the taxonomy with no view of the catalog, expanded them to the empty set. A present-but-empty allowlist is a hard deny (deliberately, since 0.26.30's Tool Sets change), so picking "Your own tools" in a category picker returned nothing at all. The header now parses into a **`ToolAllowlist`** that records *how* each name arrived, because "the client named this tool" and "this name fell out of expanding a category" are different permissions that a flat `frozenset[str]` could not tell apart:
  - `explicit` — names the client wrote (and unknown tokens, which simply match nothing). Admits any tool with that name.
  - `derived` — names produced by expanding a *static* category. These describe DataRobot's own built-ins, so they admit **only built-ins**.
  - `buckets` — the marker-resolved categories, matched against a tool's own marker.

  `is_tool_allowed` applies them with the tool in hand, and `get_tool` defers its reject until after resolution (`ToolAllowlist.may_admit_name` settles the half a bare name can), so `tools/call` and `tools/list` always agree. This also closes a second disagreement in the same family: `?category=dr_db` correctly reported no tools on a user MCP whose author had named a tool `vdb_query`, while `x-datarobot-mcp-tools: dr_db` admitted it — the static category expands to *names*, and one collided. A `USER_TOOL` is now admitted only by an explicit name or its bucket, never by a name a category it does not belong to expanded to. Tool Sets expansion counts as explicit (a bundle lists tool functions by name), unknown tokens still match nothing, and proxied user-MCP tools — a marker but no category — are admitted by no bucket. Filtering cost is unchanged for plain name lists (the rule provably collapses to one set lookup per tool) and adds a single `meta` read per *candidate* tool otherwise — measured at +15µs on a 141-tool catalog for the heaviest case.
- `drmcpbase/tool_metrics`: **per-tool OTel metrics** for MCP tool calls (shared by user-mcp and global-mcp), recorded by `OpenTelemetryMiddleware.on_call_tool`: `mcp.server.operation.duration` (histogram, OTel GenAI MCP semconv — `mcp.method.name=tools/call`, `gen_ai.tool.name`, `gen_ai.operation.name=execute_tool`, `error.type` on failure), `datarobot.mcp.tool.calls_total` (counter, by tool + `outcome`), and `datarobot.mcp.tool.call_failure_total` (counter, by tool + `error.kind` — the `ToolErrorKind` value — + `error.type`). Meter scope `datarobot_genai.mcp`. Ships through the OTLP MeterProvider `initialize_telemetry` bootstraps; a no-op provider without OTLP env.
- `drmcputils/exceptions`: added `tool_error_kind_from_message()` — the inverse of `log_execution`'s client-facing `"[kind] message"` prefix, so consumers holding only the wire message (metrics labels, dashboards, the MCP inspector) can recover the `ToolErrorKind` without the original exception.
- `drmcputils/routes`: **`GET /toolGallery/categories/` is now the one category endpoint** — the predefined taxonomy tree with per-node live tool counts, scoped to the tools the hosting server actually exposes. Each node is `{value, label, count, dynamic, appliesTo, toolNames, children}`: `value` is the `dr_*` string a tool item reports and `?category=` accepts, so a filter selection round-trips without translation; `label` comes from `TOOL_CATEGORY_LABELS`; `appliesTo` is `["global","user"]` for the static taxonomy and `["user"]` for the marker-resolved `dr_user_tools`/`dr_dynamic_tools` buckets. Registered by `register_tool_gallery_routes` on BOTH servers under the shared gallery gate, so a user MCP (deployment- or workload-backed) describes its own categories instead of a UI having to fetch the taxonomy from global-mcp and intersect it. Tree building lives in the new `drmcputils/category_tree.py`; `drmcputils/routes/tool_categories.py` is deleted.
- `drmcputils/routes`: added `GET /metadata` (`register_metadata_routes`) — shared live tools/prompts/resources catalog summary for servers without one (global-mcp foremost). Tool items carry the hosted `toolCategory` marker; a `config` block is provider-injected (absent by default). user-mcp keeps its own inline `/metadata` route (it carries a `config` block the shared one does not), now reading the same unfiltered catalog.
- `drmcputils/categories`: added **`dr_user_tools`** — the marker-resolved category for user-authored tools (`dr_mcp_tool`'s default `USER_TOOL` marker), which live outside the predefined static taxonomy. Gallery items classify them `provider: datarobot`, `hosted: false`, `categories: ["dr_user_tools"]`; the `toolGallery/categories/` tree gets a matching dynamic bucket. user-mcp's `/metadata` tool items now also carry the additive `toolCategory` marker field.
- `drmcputils/categories`: `TOOL_CATEGORY_LABELS` now covers **every** `MCPToolCategory` member, children included, and `category_label()` resolves one (falling back to the raw name). A test pins full coverage, so adding a category without a label fails CI instead of shipping a node labelled with its own `dr_*` string. Which categories are *filterable* is decided by the taxonomy's shape (its top-level nodes) rather than by a hand-kept subset that can fall behind it. **This retires 0.26.29's `TestToolCategoriesFilterEnum`**, which asserted the map was parents-only and excluded internal categories — both untrue of a complete label map. (One of its two cases also named `MCPToolCategory.DR_PROXIED_USER_MCP`, removed earlier in this release, so it raised `AttributeError` before reaching an assert.) `TestFilterableCategories` replaces it and keeps the original intent — which categories are offered as filters — read off `ordered_top_level()`: no child is offered beside its parent, every offered value is a real category string, and the marker buckets sort last.
- `drmcputils/categories`: **removed the `dr_proxied_user_mcp` category** (breaking for consumers of the taxonomy). Proxying itself is unchanged — `UserMCPProvider` still injects user-MCP tools into global-mcp and the `x-datarobot-mcp-enable-proxy` gate still targets the `PROXIED_USER_MCP` marker — but proxied tools now report no category: gallery items return `categories: []` and the `toolGallery/categories/` tree no longer contains the bucket. A stale `dr_proxied_user_mcp` token in `x-datarobot-mcp-tools` passes through as an unknown (never-matching) tool name.
- `drmcputils/routes`: **`TrailingSlashNormalizer` now serves every registered route with or without its trailing slash**, on both servers. An ASGI scope rewrite, never a 307 — a redirect's `Location` is built from the path the *container* saw and does not resolve back through the deployment directAccess gateway, so it dead-ends instead of correcting. This replaces `drmcp`'s `MCPTrailingSlashNormalizer`, which covered only the MCP mount and lived in a package global-mcp imports nothing from: global-mcp had no normalization at all, and on both servers `/toolGallery/tools`, `/toolGallery/categories`, `/metadata/` and `/toolGallery/toolSets/{id}` still redirected. **It asks the app's own router which spellings exist** and rewrites only to one that does, so there is nothing to configure — `Middleware(TrailingSlashNormalizer)` — no table to keep in step with the routes, and a mounted server (`URL_PREFIX`) is followed for free because the router holds the prefixed paths. A rules table was the first design and its prefixes were the hazard: `("/toolGallery", True)` asserted a fact about routes not yet written, so a sibling registered *without* a trailing slash would be rewritten to a spelling the router does not serve, Starlette's `redirect_slashes` would 307 it straight back, and the two would bounce forever — strictly worse than the 404 you get with no middleware. Asking the router cannot produce that. It also covers routes no table listed (the MCP mount, `/.well-known/*`, health). `/metadata` stays registered bare to match user-mcp's inline route; with normalization that asymmetry is no longer something callers have to know. **Breaking for callers of the old API**: `default_slash_rules`, `shared_route_slash_rules`, `mcp_slash_rule`, `SlashRule` and `DEFAULT_MCP_PATH` are gone, and the middleware takes no `rules`.
- `drmcpbase/fastmcp_transforms`: added `register_toolsets_allowlist_expander` so global-mcp can expand `x-datarobot-mcp-toolsets` bundle names to tool function names on the MCP catalog allowlist (async, Mongo-backed in global-mcp). Added `parse_toolset_names_header` in `drmcputils/categories`. Tool Sets REST is global-mcp only (`/toolGallery/toolSets/*`), not in genai.
- `drmcpbase/fastmcp_transforms`: **a present `x-datarobot-mcp-toolsets` header now always caps the request**. `effective_tool_allowlist` returns an empty allowlist — not `None` — when the header is present but expands to nothing, so an unreachable Mongo, a disabled Tool Sets feature, a deleted set, or a server with no expander registered costs the session its tools instead of silently granting it the full catalog. Previously an empty expansion fell through to `ctx.tool_allowlist`, which is `None` when the toolsets header was the only filter sent — a session scoped to one bundle then saw every tool, in `tools/list` and in `tools/call`. A server that does not implement Tool Sets (user-mcp) logs a warning and allows nothing for that header. The expansion is also memoized per request context, so the Mongo lookup happens once instead of on every `get_tool_catalog`/`transform_tools`/`get_tool`.
- `drmcputils/routes`: `/toolGallery/tools/`, `/toolGallery/categories/` and `/metadata` now take an optional `catalog_provider` and no longer let the caller's session headers reshape what they report. `list_tools(run_middleware=False)` suppresses middleware but **not** registered catalog transforms, so with a session filter applied these describe-the-server routes returned a narrowed gallery, all-zero category counts under `mode=search`, and a 500 under `mode=code` — and a UI cannot offer back a category its own filter excluded. Servers running the catalog transform pass `drmcpbase.fastmcp_transforms.unfiltered_catalog_provider(mcp)` (wired in user-mcp and global-mcp); the parameter defaults to the previous behaviour. `/toolGallery/tools/` also answers a JSON error body instead of letting a transform exception escape as a bare 500. **user-mcp's own inline `GET /metadata` reads through the same provider** — it was the one describe-the-server route still calling `mcp.list_tools()` directly, so it kept reporting the caller's slice, and once a present `x-datarobot-mcp-toolsets` header became a hard cap (user-mcp registers no expander) it reported no tools at all.
- `drmcputils/category_tree`: **the category tree and `GET /toolGallery/tools/?category=` can no longer disagree.** The tree now reads its bucketing from `build_tool_gallery_items` — the same function behind the tools route — instead of re-deriving it. Deriving it twice is what made them drift: the tree UNIONed the static taxonomy with the marker bucket while the gallery treats the two as mutually exclusive, so a user-authored tool whose name collides with a built-in (`file_read`, `vdb_query`, `workload_get` — all plausible) was filed under both `dr_user_tools` and Development → Files, and clicking Files returned nothing. A UI built from one endpoint and clicked through to the other hit a dead end. **Proxied user-MCP tools were the worse half**: `marked_kind(...)["category"]` is `None` for them, so the "add the bucket" branch was skipped while the static names it should have replaced were left in place — the gallery reported `categories: []` and the tree still counted the tool under a taxonomy node. Both cases are gone: the marker is authoritative for every marker-classified tool, and a proxied tool now belongs to no node at all.
- `drmcpbase/tool_metrics`: `record_tool_call` can no longer break a tool call — it swallows its own errors, having run on the success path *before* the result is returned. A `tools/call` naming a tool the server does not have is now recorded under a `<unknown>` sentinel instead of the caller-supplied name, which any client could otherwise loop to mint unbounded time series on all three instruments.

## 0.26.29
- `drmcputils/tool_gallery`: added two tool-filtering enum endpoints — `GET /toolGallery/categories/` and `GET /toolGallery/providers/` — each returning `{value, label}` items so the tool gallery UI filter panel is backend-driven instead of hardcoded (MODEL-24384). The returned values are the raw `dr_*` category and `datarobot`/`third_party` provider strings a tool item already emits, so filter selections round-trip against `GET /toolGallery/tools/`. Backed by new single-source-of-truth maps `TOOL_CATEGORY_LABELS` (a curated, UI-ordered subset of the `MCPToolCategory` taxonomy that excludes internal/standalone categories) and `TOOL_PROVIDER_LABELS`. Both routes join the existing `/toolGallery` group and inherit its feature-flag gate (404 when disabled) and `{resource, count}` envelope. Ownership filtering is intentionally out of scope.
- `drmcputils/tool_gallery`: extended `GET /toolGallery/tools/` with a `category` filter (match-any against a tool's `dr_*` categories), alongside the `name` and `provider` filters from MODEL-24276. `provider` and `category` are multi-valued to mirror the gallery's multi-select checkboxes, accepted as comma-separated (`?category=dr_connectors,dr_web_search`) and/or repeated params; values are OR-ed within a dimension and AND-ed across dimensions. An unrecognised value simply matches no tools (empty page, not a 500).

## 0.26.28
- `dragent`: `datarobot_moderation` middleware now honors `target` on `DataRobotModerationConfig`. A `moderation` block with multiple `targets` (e.g. `workflow_overall`, `devex-agent`) previously had every target's guards merged into one pipeline regardless of which target a middleware instance was attached to; setting `target` scopes it to a single named `TargetBlock`, so different `workflow.yaml` functions (the overall workflow vs. an individual agent) can each apply a different guard set from one shared config. Omitting `target` preserves the existing whole-workflow behavior. A `target` with no matching block is a no-op rather than silently applying every guard.

## 0.26.27
- `drtools/panels`: new `get_time_series_scoring_dataset_panel` tool — ported from wren-mcp's time-series scoring facade. Introspects a time-series deployment's datetime partitioning + forecast settings via the DataRobot SDK (target, datetime partition column, multiseries id column, feature derivation window, forecast distance/basis unit, known-in-advance features, date format), infers the forecast point from the latest timestamp when not supplied, builds a forward-looking scoring frame (recent history + future forecast window with known-in-advance values carried forward) in polars, and stores it as a derived Dataset panel (Parquet payload) with lineage to the source panel. Like the other wren-ported panel builders (`create_chart_panel`, the composition tools), the default `source` stays wren's session-scoped `staging` (not `main`) for BPA facade-delegation parity; promote via `move_panel`. Prerequisite for the upcoming TS predict / what-if panel flows.

## 0.26.26
- `crewai`: added `assume_native_tool_calling_when_unmapped` (env `ASSUME_NATIVE_TOOL_CALLING_WHEN_UNMAPPED`, or `workflow.yaml` on `datarobot-llm-component` / `datarobot-nim`) for NIM LLMs. LiteLLM has no catalog entry for many NIM model strings (e.g. `openai/gpt-oss-20b`), so `supports_function_calling()` is false and CrewAI falls back to the ReAct text path; this flag opts NIM into native API tool calling instead. NIM e2e sets it in `llms-nim.yaml`.

## 0.26.25
- Unify LiteLLM logs with the rest of the dragent logs

## 0.26.24
- Initial cve-sync resync of constraints and overrides.
- Address CVEs for a large number of packages

## 0.26.23
- `drmcputils/toolGallery`: Added `name` (exact match) and `provider` (`datarobot`/`third_party`) query filters to `GET /toolGallery/tools/`, applied before pagination so `totalCount`/`hasMore` describe the filtered set. An unrecognised `provider` value matches nothing; blank values are ignored.

## 0.26.22
- `drmcpbase/oauth_protected_resource_metadata`: the OAuth protected-resource metadata config renames `xaa_metadata` to `cross_application_access`, matching the agent-side config block of the same name. The old key is not accepted; because unknown keys are ignored, a config still using `xaa_metadata` publishes no Cross-Application Access metadata. `XAAMetadata` is renamed to `CrossApplicationAccessMetadata` with no alias.
- `drmcpbase/oauth_protected_resource_metadata`: `token_endpoint_auth_method` is now optional and defaults to `private_key_jwt` (the only implemented method). `resource`, `authorization_servers` and `scopes_supported` are optional too — nothing enforces them yet, and unset fields are omitted from the served document instead of raising `KeyError`. A config declaring only `cross_application_access` is valid.
- `drmcpbase/oauth_protected_resource_metadata`: the document served at `/.well-known/oauth-protected-resource` now `x_`-prefixes DataRobot additions to distinguish them from the registered RFC 9728 parameters — currently the new `x_mcp_enable_unauthenticated_well_known_route` (configurable from the metadata YAML instead of only the env var). `cross_application_access` is a deliberate exception to that convention, published under its own name so it matches the agent-side config block exactly.
- `dragent`: **fixed** `mcp_client_with_xaa_support` never being able to discover Cross-Application Access parameters from an MCP server. It read the metadata document's `urn:datarobot:nat_mcp_xaa_client` member, which no MCP server published, so an agent that omitted `cross_application_access` failed with a `KeyError`. It now reads `cross_application_access` — the member the server actually publishes — and a missing or incomplete block raises an actionable error instead. Note the agent fetches the well-known route unauthenticated, so the MCP server must serve it without auth for discovery to work.
- `dragent`: `mcp_client_with_xaa_support` no longer requires `token_endpoint_auth_method` in the discovered metadata; it defaults to `private_key_jwt`.

## 0.26.21
- `dragent`: A2A agent cards are now redacted for anonymous callers on the public `GET /.well-known/agent-card.json` route. Same-tenant authenticated callers (via `X-DataRobot-Authorization-Context` or `X-DataRobot-User-Id`) receive the full card on that route; cross-tenant access is rejected by the API gateway. The redacted public view strips skills and internal/external identity extensions while preserving auth and cross-application-access metadata. An authenticated extended card is also available through `agent/getAuthenticatedExtendedCard` (`supports_authenticated_extended_card=True`).

## 0.26.20
- `drtools/panels`: **panel-composition tools** — ported the 7 BPA panel-composition tools from wren-mcp into the new `drtools/panels/compose.py` module (MODEL-24090). They compose the DataRobot SDK, the panel store, and the predictive delegates: materialize an AI Catalog dataset as a Dataset panel, upload a panel back to the Catalog, run SQL across Catalog datasets (bound as `t0`, `t1`, ... via the polars SQL engine), store a deployment's prediction history as a panel, report AutoPilot progress, score a panel with a deployment into a lineage-linked child panel, and apply deterministic what-if adjustments (mul/add/set, optionally scoped by inclusive date window and series) on datetime-partitioned deployments. All are gated by the `ENABLE_MCP_SANDBOX` entitlement and registered under the `dr_panels` category. wren → genai name mapping: `get_datarobot_dataset_as_panel` → `create_dataset_panel_from_catalog`, `upload_panel_dataset_to_datarobot` → `upload_dataset_panel_to_catalog`, `query_datarobot_dataset` → `query_datasets_to_panel`; `get_prediction_history`, `get_autopilot_status`, `predict_with_deployment`, and `apply_what_if` keep their names.

## 0.26.19
- Fix datarobot-moderations middleware after dome updated chunk optimization
- `dragent`: moderated streams no longer rescan the queued source responses per moderated chunk, which made a buffered stream quadratic in delta count and stalled the event loop on long responses.
- `dragent`: a terminal upstream `RUN_FINISHED` is now held aside like `RUN_ERROR`, so a moderation block no longer ends the stream with no terminal event, and the event can no longer overtake the last segment's trailing deltas.

## 0.26.18
- `dragent`: restored FastAPI ASGI instrumentation (removed in 0.21.2). Each request opens a server span continuing the caller's `traceparent`, so agent spans nest under it instead of fragmenting into disconnected roots. Health probes (incl. the mount-prefixed k8s probe) and per-chunk SSE `send` spans are excluded. Adds `opentelemetry-instrumentation-fastapi` to the `dragent` extra.
- `core.telemetry`: fixed later chats on a warm server losing their agent spans. NAT's `Runner.__aenter__` re-applied the first request's context every run, leaking its trace into later chats and leaving the NAT root parentless; `instrument()` now re-pins per-request trace vars and seeds `_root_span_id` so the NAT tree nests under the request's server span.
- `core.telemetry`: stopped tracing the OTel exporter's own POST to the collector (a self-referential span per export).

## 0.26.17
- Fix stream option and stop parameter for crewai and azure

## 0.26.16
- Added `mcp_enable_unauthenticated_well_known_route` MCP config.

## 0.26.15
- `drmcpbase/mcp_oauth_metadata`: Renamed mcp_oauth_protected_resource_metadata into mcp_oauth_metadata.

## 0.26.14
- `dragent`: agent `invoke` now frames a mid-run exception as a terminal AG-UI `RUN_ERROR` at the source (all frameworks), so failures surface even without middleware.
- `dragent`: streaming agent/workflow errors now end the run with a terminal AG-UI `RUN_ERROR` (adapted to an OpenAI-shaped error chunk on `/chat/completions`) instead of NAT's bare `workflow_error` JSON that `data:`-only clients silently drop.
- `dragent`: the agent OpenTelemetry span is now marked `ERROR` on a `RUN_ERROR` event or raised agent exception, so failed runs are no longer traced as successful.
- `dragent`: moderation now fails closed on guard errors by emitting a terminal `RUN_ERROR` that the frontend converters adapt per route (non-streaming surfaces as HTTP 422, streaming as a framed `RUN_ERROR`), for prescore, postscore, and mid-stream failures.

## 0.26.13
- `drmcpbase/oauth_protected_resource_metadata`: Added OAuth protected resource metadata supports in user MCP.

## 0.26.12
- Re-dropped the `ragas` dependency (re-applies the 0.25.3 removal, which was temporarily reverted in 0.26.2 while a `datarobot-moderations` regression was investigated). Agent pipeline interactions again come from the local `datarobot_genai.core.pipeline_interactions` module reusing the message primitives shipped by `datarobot-moderations`, and the LangGraph / LlamaIndex trace converters are the local reimplementations rather than `ragas.integrations`.
- `dragent`: fixed moderated streaming failing with `ValueError: <Token ...> was created in a different Context`, which reached clients as a bare NAT `workflow_error` frame instead of a response. `ModerationPipeline.stream_response_async` drains the chunk iterator we hand it from inside its own feed task, while the moderation middleware's peek-ahead loop pulls the leading non-text events in the request task. NAT's `Function.astream` holds a `function_path_stack` token open across every `yield`, so splitting consumption across the two contexts made the token reset raise. The upstream stream is now pinned to a single `contextvars.Context` for the whole of its life, including teardown.
- Bumped the `datarobot-moderations` floor to `>=11.2.47`. The `11.2.46` build (the previous floor) crashed at import whenever a NAT tracer provider was active: `datarobot_dome.api` decorated its `ModerationPipeline` methods with `@_tracer.start_as_current_span(...)` evaluated at class-definition time, and NAT's `start_as_current_span` returns a `_NatWorkflowSpanContextManager` that is not callable, so using it as a decorator raised `TypeError` and took the whole module down. The result was the `datarobot_moderation` dragent middleware failing to register, so dragent runs errored with `middleware type 'datarobot_moderation' not found`. `11.2.47` defers the span to call time, which fixes the crash.

## 0.26.11
- Disable litellm local cost map fetching to fix flakes in e2e tests

## 0.26.10
- `dragent`: NAT batch evaluation (`nat eval`) plugins for DataRobot moderation metrics — `agent_goal_accuracy`, `faithfulness`, `task_adherence`, and `agent_guideline_adherence` — scoring in-process via `datarobot-moderations` OOTB judges (no NeMo Evaluator microservice).

## 0.26.9
- `drtools/vdb`: fixed `vdb_query` falsely rejecting valid vector database deployments when validating via `dr.Deployment.get()`

## 0.26.8
- `llama_index`: strip `parallel_tool_calls` from tool requests for OpenAI o-series reasoning models (o1/o3/o4-mini), which reject it. gpt-5/gpt-4o keep it. Fixes tool-using agents failing on o-series with `Unsupported parameter: 'parallel_tool_calls'`.

## 0.26.7
- `dragent`: Improve forward header logic in `OAuth2CrossApplicationAccessOAuth2AuthProvider`.

## 0.26.6
- `drmcpbase`: added `x-datarobot-mcp-mode: search` — the catalog collapses to a synthetic `tool_search` (BM25 lexical ranking over the catalog, no new dependencies) plus a `call_tool` proxy that executes discovered tools, so generic MCP clients need no re-listing loop. Allowlisted tools stay pinned in the listing. Ranking is pluggable via `ToolSearchBackend` (`register_mcp_catalog_transform(mcp, tool_search_backend=...)`) so a semantic backend can replace the lexical default later.
- `drmcpbase`: the tool allowlist (`x-datarobot-mcp-tools`) is now a hard cap in every mode. Security fix: code mode used to skip it, so switching the mode header made every non-allowlisted tool resolvable and callable again; the synthetic discovery tools also read the catalog through a bypass that skipped both the allowlist and the category gates. Gates and the allowlist now apply to listing, resolution/calling, and the catalog the synthetic discovery/search/execute tools read; the synthetic mode-interface tools themselves stay exempt.
- `drmcpbase` renamed the `x-datarobot-mcp-mode` value `code_execute` to `code` (`MCPRequestMode.CODE_EXECUTE` → `MCPRequestMode.CODE`).

## 0.26.5
- `drmcputils/global_mcp_tools`: register `files_api` and `workload` packages for global-mcp (`DR_FILE` and `DR_WORKLOAD` categories); `file_upload` remains excluded.

## 0.26.4
- `drmcp/test_utils`: integration tests reuse one MCP stdio server subprocess per server configuration (env/command) instead of spawning a fresh server (~4s) for every test; tests passing an `elicitation_callback` or `shared=False` still get an isolated server. Integration tests now run on a single session-scoped event loop, and the suite runs under `pytest-xdist` (`-n auto --dist loadfile`).

## 0.26.3
- `drmcputils/panels`: **fix** scoped panel id resolution against the live Files API — the exact-path existence probes introduced in 0.26.1 passed a file path as a listing `prefix`, which `list_contained_files` rejects with a 400 (`Prefix must end with a forward slash "/"`), breaking every scoped `get`/`delete`/`move` in production (panel routes returned 500). Probes now list the candidate `<source>/<scope>/` *directory* (one bounded prefix query) and match the exact path client-side; `DataRobotFilesBlobStore.list` fails fast with the API's own message on non-directory prefixes, the `BlobStore` protocol documents the constraint, and the test fakes enforce it so the mismatch can't reappear.

## 0.26.2
- Revert `datarobot-moderations` to 11.2.33 due to a regression thread based in context switching.

## 0.26.1
- `drmcputils/files`: **shared-container blob storage** — `BlobStore` is now path-based: all blobs live in one shared Files container (created via `Files.create_empty_catalog_item_dir`, discovered by the `dr_panel_root` marker tag, oldest wins on create races) under `/`-separated paths uploaded with `upload_file(prefix=...)`. This is the Files API's sanctioned folder mechanism: a path embedded in an uploaded *filename* is stripped to its basename server-side as a disk-traversal defense, so the previous per-blob-container + folder-style-name design could never produce real folders in production. Listing is one server-side prefix query (`list_contained_files(prefix=...)`) instead of client-side AND-filtering over the whole catalog (catalog tag search matches with OR semantics), and the registry shows a single `panels` folder row instead of one row per blob.
- `drmcputils/panels`: **conversation-scoped panel storage** — a `PanelStore` can be scoped to a conversation (`PanelStore(blobs, conversation_id=...)`); the shared store factory resolves the id per request from the `x-datarobot-conversation-id` header (the same header the previous panel-library MCP server used). Panels are stored at `<source>/<conversation_id>/<panel_id>.json` (unscoped: `<source>/_shared/`), so `list_panels` / `panels://{source}` return only the current conversation's panels instead of every panel across all conversations and applications. Panel ids are client-generated (`uuid4().hex`) and embedded in the path; conversation ids are normalized to `[0-9A-Za-z_]` and capped at 128 chars; `source` and `panel_id` inputs are validated to a path-safe alphabet. Scoping is enforced on every id-based operation, not just listings: a scoped store resolves ids only against its own conversation and `_shared` (other conversations' panels are invisible — not-found, no existence leak), and it can read `_shared` panels but not delete or move them. Id resolution is O(1): exact manifest-path probes across the hinted + known sources (`get`/`delete`/`move`/`get_payload` accept an optional `source` hint, and the `panels://` resources pass theirs through) instead of a container-wide listing-and-scan; only exotic sources fall back to a scope-filtered listing. Unscoped consumers keep the legacy global view and may modify anything; panels stored before the shared-container layout stay reachable (get/payload/delete) by id, but no longer appear in listings and cannot be moved.
- `drtools/panels`: new `move_panel` tool and `PanelStore.move` — promote a panel between sources (staging→main) by renaming its blob paths in place, **preserving the panel id** (no copy+delete, external references stay valid) and the panel's own conversation scope. Panels with bulky payloads expose `payload_files_id` (the shared container's Files id) + `payload_path` (the file path within it) — together exactly the Files download API's `(id, fileName)` pair; `payload_name` stays the caller's display name.

## 0.26.0
- *Breaking change*: Removed subpackage `application_utils`.

## 0.25.4
- `drtools/vdb`: `vdb_query` validates that the deployment is a vector database before calling the prediction server

## 0.25.3
- Dropped the `ragas` dependency. Agent runs still record their pipeline interactions as a `MultiTurnSample`, but that type (and the `HumanMessage` / `AIMessage` / `ToolMessage` / `ToolCall` primitives) now come from the new `datarobot_genai.core.pipeline_interactions` module, which owns a slim Pydantic `MultiTurnSample` and reuses the message primitives shipped by `datarobot-moderations` (>=11.2.45). The LangGraph and LlamaIndex trace converters, previously imported from `ragas.integrations`, are reimplemented locally. Removing `ragas` also drops its `diskcache` and `scikit-network` exclusions. The serialized `pipeline_interactions` payload is unchanged apart from a few always-null fields that are no longer emitted.

## 0.25.2
- `dragent`: Added NAT `mcp_client_with_xaa_support` type MCP client.

## 0.25.1
- `drtools`: `vdb_get` rejects malformed `vector_database_id` values before calling the platform and returns a clean not-found error matching the well-formed missing-ID case; API calls use `allow_redirects=False` so unexpected 3xx/HTML responses surface as structured errors instead of raw frontend pages.
- `drtools`: `vdb_deploy` submits the deploy request and polls for the new deployment record instead of blocking on the SDK's long async wait, avoiding false MCP timeouts while the deployment is actually created.

## 0.25.0
- *Breaking change*: Deprecated `datarobot-genai.nat`. Moved:
  - `nat_tool` from `datarobot_genai.nat.tool` to `datarobot_genai.dragent.tool`
  - `extract_authorization_from_context` from `datarobot_genai.nat.helpers` to `datarobot_genai.dragent.context`
  - `extract_datarobot_headers_from_context` from `datarobot_genai.nat.helpers` to `datarobot_genai.dragent.context`
  - `load_workflow` usage moved from deprecated `datarobot_genai.nat.helpers` to `nat.runtime.loader.load_workflow` directly; inline execution publishes `DRAGENT_CONFIG_FILE` via `publish_dragent_config_file_env` before loading (without DRUM-only header injection or moderation stripping; those remain on the deprecated `NatAgent` path)
- Removed `headers` from `datarobot-llm-deployment` and `datarobot-llm-component` LLM provider configs; identity headers are read from NAT request context at runtime instead.

## 0.24.3
- `dragent`: keep the first streaming tool-call id per OpenAI index when later chunks re-emit a Gemini ``__thought__``-suffixed id (fixes invalid AG-UI ``TOOL_CALL_ARGS`` sequences on NAT).

## 0.24.2
- `dragent`: Made audience attribute optional in `class CrossAppTokenRequest`.

## 0.24.1
- `application-utils`: **Memory Service Light ORM** — new standalone extra `datarobot-genai[application-utils]` that wraps the DataRobot Agentic Memory Service with a Pydantic v2 / SQLModel-style async ORM.  Declare typed session and event models with annotation-driven routing markers (`DRDeduplicationKey`, `DRRangeKey`, `DRConcurrencyField`); the ORM handles wire serialization, camelCase mapping, description-path encoding for range-key prefix queries, optimistic concurrency (`If-Match` for sessions; `createdAt` token for events), and idempotent create via 409-adopt.  Public import: `from datarobot_genai.application_utils.persistence import DRMemorySpace, DRSession, DREvent`.  Dependencies: `httpx>=0.28.1,<1.0.0` + `pydantic>=2.6.1,<3.0.0` only (no core / OTel weight).  Unit tests cover encoding, routing, transport, space CRUD, session CRUD, and event CRUD.

## 0.24.0

- *Breaking change*: Native NAT agents now require a middleware `datarobot_dragent_normalization` in order to adopt AG-UI interface
- Simplified type conversion strategy to make it AG-UI aligned throughout `dragent`
- Added `datarobot_moderations` response for inline execution and `/chat/completions` route
- Rework E2E examples to use memory streaming agent (as agentic templates)

## 0.23.27
- `dragent`: Extended `mcp_client_with_xaa_support` type MCP client with XAA supports in NAT plugin to read XAA params from NAT config.

## 0.23.26
- e2e: `MockOtelCollector` now parses OTLP/HTTP **metrics** bodies (`metrics()` / `wait_for_metrics()`, `/otel/v1/metrics` path) alongside spans; new `test_otel_metrics.py` drives the real `InstrumentedSandbox` SLI instruments through a real `OTLPMetricExporter` into the mock collector and asserts the sandbox SLIs + DataRobot auth headers arrive on the wire.

## 0.23.25
- `drtools/vdb`: added `vdb_create` to create a DataRobot vector database from an AI Catalog dataset linked to a use case; applies platform-valid default chunking parameters (embedding model, recursive chunking, chunk size 256, separators) and validates inputs before calling the API; returns applied settings and a polling note.
- `drtools/vdb`: added `vdb_deploy` to deploy a built vector database to a live MLOps deployment for querying via `vdb_query`; requires build status COMPLETED, returns deployment `status` and a polling note for launch readiness.
- `drtools/vdb`: added `vdb_get` for non-blocking build and deployment status checks with optional `target_status` (`completed` / `active`), following the same poll pattern as `file_get_status` and `workload_get`.
- `drtools/vdb`: fixed `vdb_query` to score through the deployment prediction server with the `promptText` JSON payload expected by vector database deployments, instead of posting to the main API `deployments/{id}/predictions/` route.
- `drtools/vdb`: fixed `vdb_list` 400 from the deployments API by removing unsupported `modelTargetType` query param; list all deployments and filter vector-database targets client-side (same pattern as MCP deployment discovery).

## 0.23.24
- `dragent`: Raised the gunicorn worker timeout default to 600s, overridable via `AGENT_GUNICORN_WORKER_TIMEOUT`.

## 0.23.23
- `crewai`: strip the per-tool `strict` flag on native tool calls.

## 0.23.22
- Fix streaming interruption with response guards

## 0.23.21
- Fix multi-node agents (e.g. the default researcher -> responder template) concatenating every node's text into one response instead of returning only the final node's answer. AG-UI text boundaries keyed on `message.id` alone, so nodes whose streamed messages shared or omitted an id emitted no boundary event: an empty id silently fused both nodes' text (and, with a null id, produced a malformed stream). Boundaries are now keyed on `(langgraph_node, message_id)` with a minted id when the node omits one, so the non-streaming chat-completion path (used by evaluations) returns only the final node's output.

## 0.23.20
- `eval`: endpoint health check now probes `<scheme>://<host>:<port>/health` (path stripped) before falling back to pinging the literal `--endpoint`, so dragent/DRUM-fronted agents log a clean 200 instead of a `404 Not Found` on the bare `/v1` base URL during validation and `--dry-run`.

## 0.23.19
- `drtools/files_api`: Tweak `description` and `description_ui` fields for file-related tools to improve agent operations and user understanding.

## 0.23.18
- `core`/`drmcp`: replaced `datarobot-early-access` with the stable `datarobot` package (`datarobot[fs]>=3.17`).

## 0.23.17
- Bumped `litellm` floor from `>=1.83.0` to `>=1.91.1` to pick up the upstream fix for an `IndexError: list index out of range` in litellm's streaming handler (`raise_on_model_repetition` accessed `.choices[0]` on usage-only chunks without guarding for empty `choices`). Older litellm crashed intermittently on streaming calls that set `stream_options={"include_usage": True}` (which the LLM wrapper always does), surfacing as false `skipped_model_error` / HTTP 422 results in streaming agents and BYOB evaluation runs (BUZZOK-31535).

## 0.23.16
- Fix `eval_status.json` not updated to failed on early input validation errors.

## 0.23.15
- `drtools/core/clients` (MODEL-24077): fixed `WorkloadApiClient.list_workload_logs()` (used by the `workload_logs_get` tool) raising `AssertionError: Wrong type` on every call — it built its request `params` as a `list[tuple[str, Any]]` instead of the `dict[str, Any]` the DataRobot SDK's REST client requires; `includes`/`excludes` still encode as repeated query keys since `requests` accepts list-valued dict entries.

## 0.23.14
- `e2e-tests`: acceptance E2E tests for the DataRobot Memory Service through DRAgent.

## 0.23.13
- `dragent`: Added `mcp_client_with_xaa_support` type MCP client with XAA supports in NAT plugin.

## 0.23.12
- `core`: Added workload-shaped URL builders and runtime-detection helpers (`is_workload_mode`, `is_hosted_runtime`, etc.); OTel bootstrap now emits `workload-<id>` entity identity when running on Workload Api.
- `dragent`: `get_a2a_endpoint_url` and `build_internal_identity_extension` are now workload-aware.

## 0.23.11
- `drtools/files_api` (MODEL-24055): fixed `file_manage(action='delete')` reporting `{"deleted": true}` when a non-recursive delete targeted a non-empty directory — it now raises a validation `ToolError` telling the caller to pass `recursive=True`. Deleting a nonexistent path remains a silent no-op.
- `drtools/files_api` (MODEL-24056): made `file_manage(action='clone')`'s `files_to_omit` tolerate a JSON-encoded string (some MCP clients serialize array arguments this way) and treat an empty list the same as omitting the argument (the platform rejects an empty list outright).

## 0.23.10
- `drmcp`: made log secret-redaction targeted — removed the catch-all that redacted any 20+-char alphanumeric string (ObjectIds, request/trace ids and class names became `[REDACTED]`); now redacts JWTs, `Bearer`/`Basic` authorization values and secret-shaped key assignments (`token=…`, `api_key: …`, `DATAROBOT_API_TOKEN=…`), and broadened OpenAI-key matching to `sk-proj-…` style keys of any length.
- `drmcputils`: added `log_redaction` (`SECRET_PATTERNS`, `redact_secrets`) as the shared home for the log-redaction patterns so global-mcp and the user-MCP formatter apply the same rules; `drmcp.core.logging.SecretRedactingFormatter` now delegates to it.

## 0.23.9
- Added a new function for ARD support add changed the Global MCP tool registration to have one source of truth for both Global MCP Tools and Agentic Resource Discovery

## 0.23.8
- Updated `workflow.yaml` for LangGraph and LlamaIndex to enable reasoning and fix reasoning tests.
- Removed llm model specific override yamls and instead added a helper function `default_reasoning_extra_body` to add the corresponding `extra_body`
- `dragent`: added `reasoning` boolean under `llms` in `workflow.yaml` (default `false`) to enable or disable LLM extended reasoning via `extra_body`
- Added `reasoning=False` keyword to LangGraph, LlamaIndex, and CrewAI `get_*_llm()` / `get_llm()` helpers so extended thinking works without `workflow.yaml`.

## 0.23.7
- Merge `quality_score` and `answer_match_score` in eval package into a single `score`.
- Add `has_judge` and `benchmark` to outputs in eval package.

## 0.23.6
- `drtools.core.sandbox`: capture the one-shot sandbox workload's result reliably — treat an `errored`/`stopped` workload status as success when the runner's `__DR_SANDBOX_RESULT__` marker is present (the workload-api flags a one-shot "service" errored when its process exits), join OTEL log messages with newlines so the marker survives `parse_result_marker`, and poll the OTEL logs endpoint until the marker flushes instead of a single early read.

## 0.23.5
- `drtools/sandbox`: sandbox SLO/SLI observability — `InstrumentedSandbox` wrapper emitting `sandbox.execution_total{outcome}`, `sandbox.execution_duration_seconds{outcome}`, `sandbox.execution_failure_total{reason}` and a `sandbox.execute` span; `classify_outcome` failure taxonomy (timeout/oom/infra/crash); `SandboxError.exit_code`/`stderr`, new `SandboxInfraError`.
- `drmcpbase`: `bootstrap_metrics_provider` — OTLP/HTTP `MeterProvider` bootstrap; endpoint/headers resolve the standard OTLP way from `OTEL_EXPORTER_OTLP_*` (idempotent, no-op without an endpoint, never raises).
- `drmcp`: `initialize_telemetry` installs the metrics provider next to the trace/log providers, and `execute_code` runs through `InstrumentedSandbox` — sandbox SLIs turn on with the existing `OTEL_ENABLED` config.
- `drmcp`: fixed `_setup_otel_env_variables` resolving endpoint/headers as a pair — with `otel_entity_id` set (validator-assembled headers) the endpoint was never bridged and exporters silently targeted the OTLP localhost default; the two env vars now resolve independently.
- OTel (`opentelemetry-api`/`-sdk`/`-exporter-otlp-proto-http`) is now a regular dependency of the `drtools` and `drmcpbase` extras (module-level imports; no lazy-import fallbacks).

## 0.23.4
- Upgrade github-actions to the latest releases with bug fixes, label validation and backport/cherry-picking capabilities

## 0.23.3
- `drmcp`: added per-request MCP tool category gates via `x-datarobot-mcp-enable-proxy` and `x-datarobot-mcp-enable-dynamic-tools` (default enabled; explicit `false` disabled `PROXIED_USER_MCP` or `USER_TOOL_DEPLOYMENT` for that request). Category gates took precedence over mode and tool allowlists — gated tools were hidden from listing and could not be resolved or called. `UserMCPProvider` short-circuited the proxied user-MCP fan-out when the proxy gate was disabled.

## 0.23.2
- `drtools/files_api`: expose `overwrite` on `file_manage` copy/move (defaults to `rename`; use `replace` to overwrite existing files). Reject recursive `file_list` at `dr://` and return browse hints to reduce agent listing loops.

## 0.23.1
- `drtools`: polished MCP tool metadata across connectors, predictive, panels, files API, workloads, and web search — sentence-case display names, capitalized JSON/ID in user-facing text, clearer agent descriptions and parameter help, and ampersands spelled out as "and".
- `drtools/workload`: renamed workload MCP tools for clearer naming — `workload_create_payload`→`workload_create_payload_build`, `workload_action`→`workload_action_run`, `bundle_list`→`workload_bundle_list`, `workload_replacement`→`workload_artifact_replace`, `workload_stats`→`workload_stats_get`, `workload_logs`→`workload_logs_get`, `workload_activity`→`workload_activity_get`, `proton_get`→`workload_proton_get`, `artifact_build_get`→`artifact_get_build`, `artifact_build_action`→`artifact_build_run_action`, `artifact_action`→`artifact_action_run`. Update allowlists and agent configs that reference the old names.
- `drmcputils`: made `dr_use_cases` and `dr_deployments` standalone leaf categories (they are no longer expanded by `dr_predictive`).

## 0.23.0
- *Breaking change*: `dr_mem0_memory` agent memory TTL is now specified in days instead of seconds. Renamed `default_ttl_seconds` → `default_ttl_days` on `DRMem0MemoryClientConfig` and `AGENT_MEMORY_TTL_SECONDS` → `AGENT_MEMORY_TTL_DAYS` for the runtime parameter / env var.

## 0.22.1
- `crewai`: stream AG-UI `ToolCall*` and per-agent `Step*` events so crews render like the langgraph/llamaindex agents — per-agent steps, per-turn message bubbles, and tool calls (errors surfaced as the result), with injected tools reliably reaching the model.
- `crewai`: preserve the MCP server's raw `inputSchema` instead of mcpadapt's lossy pydantic round-trip (which dropped property `type`s / added null keys that azure rejects), matching langgraph/llamaindex.

## 0.22.0
- *Breaking change*: `core.telemetry.agent.instrument` no longer provide instrumentation for specific agent frameworks. Instrumentation for specific frameworks moved to subpackages, and should be called explicitly: `from datarobot_genai.llama_index.telemetry import instrument`.
- Implemented instrumentation to CrewAI new async API `akickoff`.
- Fixed issue with trace id not passed to NAT during inline execution.

## 0.21.3
- Added the ProperDocs-powered documentation site and GitHub Pages publishing workflow.
- Limited the CI version bump check to changes that touch the library package.
- Updated a few generated API docstrings to match the current parameter names.

## 0.21.2
- Removed `fastapi` OpenTelemetry instrumentation from `dragent`
- Attach `datarobot_agent` spans to NAT workflow trace context

## 0.21.1
- Added `cryptography>=48.0.1` and `PyJWT>=2.13.0` to `override-dependencies` in pyproject.toml to address CVE-2026-54283 / CVE-2026-54282 (starlette) and related cryptography/JWT CVEs

## 0.21.0
- *Breaking change*: Removed the `memory` optional extra; `mem0ai` is now installed with `[nat]` (and therefore `[dragent]`). Replace `datarobot-genai[memory]` or `datarobot-genai[nat,memory]` with `datarobot-genai[nat]` (or `datarobot-genai[dragent]`).
- *Breaking change*: Moved `datarobot_mem0_memory` from `datarobot_genai.nat` to `datarobot_genai.dragent.plugins`. Update imports from `datarobot_genai.nat.datarobot_mem0_memory` to `datarobot_genai.dragent.plugins.datarobot_mem0_memory`.

## 0.20.1
- `crewai` MCP: unreachable local (loopback) MCP server → skip the adapter and log one clean warning, instead of a ~30s stall + background-thread traceback before continuing without tools.

## 0.20.0
- Added `dragent` middleware `datarobot_otel_conventions` which sets up attributes in agent spans according to DataRobot Open Telemetry conventions
- Instrumented `fastapi` in `dragent`
- *Breaking change*: consolidated telemetry modules in one parent module:
  - `core.telemetry_agent`=>`core.telemetry.agent`
  - `core.telemetry_memory` => `core.telemetry.memory`
  - `core.telemetry_nat_context` => `core.telemetry.nat_context`
  - `core/telemetry_nat_tracer` => `core/telemetry.nat_tracer`
  - `core.datarobot_otel`=>`core.telemetry.datarobot_otel`

## 0.19.10
- `core`: add `get_model_info(model)` — resolves `datarobot/`-prefixed gateway models for `litellm.get_model_info`.
- `crewai`: native tool calling for gateway models — `supports_function_calling` now resolves them via `get_model_info` (was wrongly `False` → prompt path), and `LitellmStopWordLLM` streams native calls itself (CrewAI's handler drops them), sanitizing schemas and tracking usage.
- `crewai`: the router LLM returns tool calls as a bare list (not a json string) and reads `supports_function_calling` from its whole failover chain.
- `crewai`: reset each agent's executor per request — a reused crew leaked `messages`/`iterations` across requests (bedrock "tool calling without tools=" errors; text-leaked tool calls).
- `core/datarobot_otel`: `resolve_entity_id_from_env` now falls back to `otel_entity_id` loaded via `DataRobotAppFrameworkBaseSettings` (env vars, `.env` files, Pulumi outputs, and DataRobot runtime parameters) when `MLOPS_DEPLOYMENT_ID` is not set.

## 0.19.9
- `drmcp`/`drtools/files_api`: acceptance E2E tests for read-only Files API tools (`file_list`, `file_info`, `file_read`, `file_sign`) against a live MCP server with `ENABLE_FILES_API_TOOLS=true`.

## 0.19.8
- `drmcp`/`drtools/files_api`: integration tests for all 9 Files API MCP tools

## 0.19.7
- MCP - Added pre-defined MCP tool category filters and improved tool registration.

## 0.19.6
- `drmcp`/`drtools/workload`: acceptance E2E tests for read-only workload tools (`workload_list`, `bundle_list`, `artifact_get`, `workload_get`, `workload_stats`) against a live MCP server with `ENABLE_WORKLOAD_TOOLS=true`.

## 0.19.5
- `drmcp`/`drtools/workload`: integration tests for all 21 workload API MCP tools

## 0.19.4
- Added x-datarobot-external-access-token header support for okta integration

## 0.19.3
- Fixed OTEL traces endpoint resolution.

## 0.19.2
- Updated dependency constraints to fix CVEs.

## 0.19.1
- `crewai`: an empty `agent_role` streaming chunk (CrewAI's `[] Working on task:` task boundary) no longer opens an AG-UI step that is never closed → fixes the `RUN_FINISHED while steps are still active` verifier error.
- `e2e-tests` (crewai): lower `max_iter` to 5 in the dragent crewai workflow config (was 20) so a runaway ReAct loop is forced to a final answer instead of stalling the stream past the 60s httpx read timeout (the pytest global timeout is 300s).
- `crewai`: added a logging event listener that logs the agent/task/tool lifecycle in real time (tool calls with args, results, and attempt count at INFO; failures at WARNING; reasoning at DEBUG), so a dragent run shows what the agent is doing instead of only a stream of LiteLLM calls.

## 0.19.0
- LLM clients and LLM providers moved out from subpackage `nat` to `dragent` and respective framework folders.

## 0.18.14
- `drmcputils/panels`: **fix** panel Files-API tags used `-` (e.g. `dr-panel-source:…`), which the DataRobot Files API rejects with a 422 (`Tag cannot contain '-'`), so every panel create/list failed against the real backend (only ever exercised against an in-memory store in tests). Tags now use `_` (`dr_panel`, `dr_panel_payload`, `dr_panel_source:…`, `dr_panel_type:…`). Verified end to end against staging.
- `drmcpbase/panels` + `drmcp`: panels are now served by DRMCP — exposed as read-only MCP resources (`panels://{source}`, `panels://{source}/{id}`, `panels://{source}/{id}/content`) with the panel tool domain enabled via `enable_panels_tools`; adds `inspect_panel` and `view_json_panel` review tools.
- `drmcpbase/panels`: the panel resource handlers live in `drmcpbase` (the shared resources layer) and are registered onto a server's FastMCP instance via `register_panel_resources(mcp)`, so both DRMCP and global-mcp can reuse them without reaching either server's mcp singleton.
- `drtools/panels` + `drtools/sandbox`: **fix** the entitlement the panel/sandbox gate evaluates — it was `MCP_SANDBOX`, which the platform rejects as an invalid entitlement name (422), so the fail-closed gate denied every user. Corrected to the registered `ENABLE_MCP_SANDBOX`.
- `drtools/sandbox`: **fix** the workload-api request to match the current API — submit to `workloads/` (not `console/workloads/`), declare the service artifact `type`/named container groups + a primary-container `port`, and carry resources as `runtime.containerGroups[].containers[].resourceAllocation` instead of the now-rejected per-container `resourceRequest` / `runtime.replicaCount`. Verified end to end against staging (workload now schedules).

## 0.18.13
- drmcp - removed the api key enforcment on startup, we get it through the headers and if not provided we will skip the startup functionality, still required for deploy through pulumi.
- drtools - Removed the local_path from file_write.

## 0.18.12
- `eval`: moved the evaluation CLI into the package so the thin `run.py`/`generate.py`/`summarize.py` component wrappers just call into it.
  - **CLI** (`eval/cli.py`): `run_main` (validate → run BYOB → normalize, with `--dry-run`), `generate_main` (synthetic generation or CSV→JSON `--convert`), and `summarize_main`. Each takes an optional `argv` and `repo_root` (defaults to cwd).
  - **Runner** (`eval/eval.py`): new `EvalRunner` orchestrating a single batch run — input validation, judge preflight, status writes, BYOB execution, and output normalization to the fixed `output/eval_status.json` / `output/eval_results.json` paths.
  - **Generator** (`eval/generator.py`): `generate()` now takes an optional `benchmark_name` that tailors good/bad case guidance and enforces benchmark-required fields (e.g. `canary`, `context`, `constraints`); without one it uses a generic, non-safety-biased context.

## 0.18.11
- Fixed flaky NAT test. Writer being set as `return_direct` prevented reasoning models output to be ignored

## 0.18.10
Added to `e2e-tests` for moderations:
- ootb custom_metric guard
- Custom model guard
- All NeMo Evaluator guards

## 0.18.9
- `core`/`drtools`: upgraded `pyarrow` from `21.0.0` to `>=23.0.1,<24.0.0` to fix CVE-2026-25087 (HIGH). `pyarrow` is not imported directly; it backs the polars→pandas conversion in `drtools/predictive` and other Arrow boundaries. The full unit suite and a polars/pandas/pyarrow round-trip pass on 23.0.1.

## 0.18.8
- `drtools/files_api`: local-disk upload — `file_upload` streams files, directory trees, or globs from the server's filesystem into a catalog path (no inline size cap; batched `put`), and `file_write` accepts an optional `local_path` for small files still bounded by `MAX_INLINE_SIZE`. Both require `FILES_API_LOCAL_ALLOWED_ROOTS` (comma-separated allowlist; empty disables local access). Backed by new `DataRobotFileSystemStore.upload`.
- `drmcp`: `MCPServerConfig` and `MCPToolConfig` now extend `DataRobotAppFrameworkBaseSettings`, consolidating env, `.env`, file secrets, pulumi config, and `MLOPS_RUNTIME_PARAM_` resolution; removed `drtools.core.config_utils` and its re-exports from `datarobot_genai.drmcp`, config attributes renamed to `mcp_server_tool_registration_allow_empty_schema`, `mcp_server_tool_registration_duplicate_behavior`, and `mcp_server_prompt_registration_duplicate_behavior`.

## 0.18.7
- `drtools/files_api`: async import tools for large or remote files — `file_import` (background ingest from a URL or data source, returns a `status_id`) and `file_get_status` (single non-blocking status fetch with optional `target_status` / `target_reached`, raises on terminal failure). Backed by new store methods on `DataRobotFileSystemStore` (`import_from_url`, `import_from_data_source`, `get_status`).

## 0.18.6
- `drtools/files_api`: write and structural tools for the DataRobot Files API filesystem — `file_write` (inline UTF-8/base64 content, `overwrite`/`create` modes, capped at `MAX_INLINE_SIZE`) and `file_manage` (consolidated `create_dir` | `delete` | `copy` | `move` | `clone` lifecycle actions). Backed by new store methods on `DataRobotFileSystemStore` (`write`, `create_dir`, `delete`, `copy`, `move`, `clone`); shared path/content helpers live in `common_utils.py`.

## 0.18.5
- `e2e-tests`: overrided WORKFLOW_FILE when run agent inline and in CLI
- `dragent`: ensured that conventional OTLP_EXPORTER environment variables are used by default to configure exporter, and fixed OTEL context propagation in `execute_dragent_inline`

## 0.18.4
- `llama_index`: omit `temperature` when unconfigured so the model uses its own default (matching langgraph/crewai/nat). LlamaIndex's `LiteLLM` baked in `temperature=0.1`, breaking Anthropic extended thinking. Explicit values are still forwarded.
- `e2e-tests`: set `temperature: 0` on the non-reasoning dragent configs for deterministic runs; reasoning overlays unset it (`temperature: ~`) because extended thinking is incompatible with any temperature modification.

## 0.18.3
- `e2e-tests`: test cases to test different LLM scenarios with all tests: NIM, external, variety of LLMs in LLMGW.

## 0.18.2
- `drtools/files_api`: new read-only DataRobot Files API tool surface for browsing the hierarchical `dr://<catalog_id>/path` filesystem — `file_list` (ls/recursive/glob/tree with pagination), `file_info` (single file/directory metadata), `file_read` (inline UTF-8/base64 content with byte-range reads, capped at `MAX_INLINE_SIZE`), and `file_sign` (temporary signed download URLs for large files). Gated behind the new `enable_files_api_tools` config flag (`ENABLE_FILES_API_TOOLS`), disabled by default, and registered as the `files_api` tool type. Moved the `datarobot-early-access[fs]` dependency into `drmcputils` and dropped the now-redundant `datarobot` pins from `drtools`/`drmcpbase`.

## 0.18.1
- Fixing runtime error thrown during E2E tests

## 0.18.0
-  CrewAI + anthropic/claude-sonnet-4-6: tool calling issues fix

## 0.17.9
- `e2e-tests`: nemo-guardrails moderation — dropped the invalid `datarobot/` prefix from the guard `llm_gateway_model_id` (the LLM Gateway catalog keys on bare `provider/model`; the prefixed id 404'd and the "stay on topic" guard silently failed open). Added a `dragent_tests` test that asserts the guard blocks disallowed input, so a fail-open guard turns the suite red.

## 0.17.8
- `crewai`: `CrewAIAgent.invoke` now calls `crew.akickoff` instead of the deprecated `kickoff_async`.
- `crewai`: apply client-side stop-word truncation in ``LitellmStopWordLLM.acall`` so native async kickoff preserves ReAct tool-loop behavior, including inline hallucinations after ``Action Input``.
- `crewai`: emit ``LLMStreamChunkEvent`` from router ``acall`` so ``Crew.akickoff`` streaming receives text chunks.

## 0.17.7
- `drtools/workload`: consolidated the workload/artifact tool surface from 39 tools to 21 for agent ergonomics, following MCP tool-design guidance. No functionality was lost; every tool still issues a single non-blocking REST call (no client-side polling or waiting).

## 0.17.6
- `drtools/predictive`: raised the `catalog_query_datastore` datastore-preview cap (`_PREVIEW_QUERY_MAX_ROWS`) from 999 to 9999, matching the `externalDataStores/<id>/previewQuery/` route's server-side `maxRows` limit (the `DataStorePreviewQueryValidator` allows up to 10000). Lets `offset`-based paging reach deeper before requiring SQL-level paging.

## 0.17.5
- `e2e`: fixed NeMo-guardrails dragent tests crashing (SIGILL) on non-AVX-512 runners — excluded `annoy` (an sdist-only `-march=native` AVX-512 build) from the e2e resolution.

## 0.17.4
- `drtools/workload`: submit-and-poll lifecycle workflow — `workload_start` and `workload_stop` return immediately after the request is accepted (202) with `accepted` and a `note` directing the agent to poll status; `workload_stop` no longer accepts `wait_stopped` or `timeout_seconds`. **`workload_wait_for_status` is replaced by `workload_get_status`** (`workload_id`, optional `target_status`): a lightweight single status fetch returning `status`, `target_reached`, and `raw`, raising on terminal `errored` without blocking. Removed `WorkloadApiClient.wait_for_workload_status` server-side polling.

## 0.17.3
- `drtools/panels`: filter and transform Dataset panels with sandboxed code execution (`filter_panel`, `transform_panel`), saving results as derived child panels with lineage.

## 0.17.2
- `llamaindex`: ``LlamaIndexAgent.invoke`` now prepends the ``streaming_memory_agent`` memory injection (system message immediately before the latest user turn) to the processed user prompt so retrieved memory reaches the workflow.

## 0.17.1
- Added E2E test cases for moderations: OOTB and NeMo Guardrails

## 0.17.0
- **Breaking** `core/agents`: removed opt-in long-term memory from framework base agents (`BaseAgent`, LangGraph, LlamaIndex, CrewAI, and `NatAgent`). The `memory_client` constructor argument, `{memory}` prompt placeholder handling, and automatic retrieve/store hooks are gone. Use NAT `auto_memory_agent` or `streaming_memory_agent` with the `dr_mem0_memory` provider instead (see `docs/nat/memory.md`).

## 0.16.19
- `drtools/workload`: artifact replacement / rolling update.
  - **Client** (`WorkloadApiClient`): added `get_workload_replacement`, `create_workload_replacement`, `delete_workload_replacement` against `GET/POST/DELETE /api/v2/workloads/{id}/replacement`.
  - **Tools** (`replacement_tools`): `workload_replacement_get` — fetch current replacement status (candidate artifact, proton ids, config, timestamps); `workload_replacement_create` — start a rolling update by deploying a new artifact alongside the running version with optional warmup/retention config and runtime override; `workload_replacement_delete` — cancel an in-progress replacement and revert traffic to the original version.

## 0.16.18
- `nat/datarobot_moderation_middleware`: streaming moderation now attaches prescore guard metrics to `TEXT_MESSAGE_START` chunks (matching DRUM/dome first-chunk semantics) and keeps postscore metrics on moderated `TEXT_MESSAGE_CONTENT` chunks.

## 0.16.17
- `crewai`: fixed a file-descriptor leak that crashed long-running `nat dragent serve` with `[Errno 24] Too many open files`. crewai's kickoff-outputs SQLite storage leaks connections (unclosed `with sqlite3.connect(...)`); the agent now runs crews with an in-process no-op task-output handler, so no database is opened.

## 0.16.16
- `drtools/workload`: artifact builds and repositories.
  - **Client** (`WorkloadApiClient`): added `list_artifact_builds`, `trigger_artifact_build`,
    `get_artifact_build`, `get_artifact_build_logs` (text/plain response), `delete_artifact_build`
    targeting `GET/POST /artifacts/{id}/builds` and `GET/DELETE /artifacts/{id}/builds/{build_id}`;
    added `list_artifact_repositories`, `get_artifact_repository`, `delete_artifact_repository`
    targeting `GET /artifactRepositories` and `GET/DELETE /artifactRepositories/{id}`.
  - **Build Tools** (`drtools/workload/build_tools.py`): `artifact_build_list`, `artifact_build_trigger`,
    `artifact_build_get`, `artifact_build_logs`, `artifact_build_delete`.
  - **Repo Tools** (`drtools/workload/repository_tools.py`): `artifact_repository_list` (filterable by
    search/type), `artifact_repository_get`, `artifact_repository_delete`.

## 0.16.15
- `drtools/workload`: artifact core management.
  - **Client** (`WorkloadApiClient`): added `list_artifacts`, `get_artifact`, `create_artifact`,
    `put_artifact`, `patch_artifact`, `delete_artifact`, and `clone_artifact` methods targeting
    `GET/POST /artifacts/`, `GET/PUT/PATCH/DELETE /artifacts/{id}`, and
    `POST /artifacts/{id}/clone`.
  - **Tools** (`drtools/workload/artifact_tools.py`): `artifact_list` (paginated, filterable by
    status/type/repository/search), `artifact_get`, `artifact_create`, `artifact_update` (PATCH
    helper for name/description/spec), `artifact_lock` (PATCH shortcut to set status→locked),
    `artifact_clone`, and `artifact_delete`.

## 0.16.14
- Fix `ResultsSummarizer.print_summary` crash when a case has `expected_behavior: null` or `id: null`

## 0.16.13
- `dragent/frontends`: `POST /chat/completions` now reports the agent's configured LLM model (via `core/config.default_response_model`) instead of NAT's `"unknown-model"`, on the non-streaming body and streaming content chunks. The request's `model` is ignored (the agent runs its `workflow.yaml`/env-configured LLM) and need not be sent; moderation's `MODERATION_MODEL_NAME` is preserved. Known gap: NAT's terminal `finish_reason="stop"` streaming chunk still reports `"unknown-model"`.

## 0.16.12
- A2A per-user workflow keys use gateway identity headers instead of caller-supplied `context_id`; invalid auth context is rejected.

## 0.16.11
- Fix datarobot_genai.eval.benchmarks pipeline YAML reference retrievals

## 0.16.10
- `drtools/panels`: create Dataset panels from any saved datastore connection via SQL (`create_dataset_panel_from_connector`) and preview their contents (`preview_dataset_panel`).
- `drtools/predictive`: fixed `catalog_query_datastore` to use the supported `previewQuery` API route.

## 0.16.9
- `drtools/panels`: added a server-side panel store — typed panel models (Dataset, Chart, Text, Json) persisted via the Files API, with CRUD and schema-validation tools.
  - Fix import sorting (ruff I001) in drtools modules left behind by the 0.16.8 merge.

## 0.16.8
- `drmcputils/files`: added a `BlobStore` protocol with a DataRobot Files API backend for storing and retrieving blobs (`put`/`get`/`delete`/`list`), in the shared base so both tools and resources can use it.

## 0.16.7
- `drmcputils`: moved the shared, fastmcp-free base (DataRobot client, auth, credentials, errors, feature flags) here from `drtools.core`, so both the tools and MCP-server layers depend on one foundation.

## 0.16.6
- Updated CODEOWNERS to include common files like .gitignore

## 0.16.5
- `drtools/workload`: Proton inspection and OTel log tools.
  - **New tools** (`proton_tools.py`): `proton_list` (paginated list of proton instances for a workload), `proton_get` (single proton by id), `proton_status_details` (per-replica pod status — CrashLoopBackOff, OOMKilled, container readiness; returns `{status: pending}` when no update received yet), `workload_logs` (OTel log lines with level, time-window, includes/excludes, span/trace-id filters).
  - **Client additions** (`WorkloadApiClient`): `list_protons`, `get_proton`, `get_proton_status_details` (204 → `None`), `list_workload_logs` (GET `/otel/workload/{id}/logs/`).

## 0.16.4
- Add `drmcputils` subpackage for shared drtools and drmcpbase utilities e.g clients and common code

## 0.16.3
- Migrate benchmark helper classes to genai[eval] package

## 0.16.2
- Replace `anthropic` with `litellm` calls in the eval package

## 0.16.1
- `core/agents`: a prior-turn reasoning message is folded into the following assistant message's `content` as `<reasoning>…</reasoning>` text during history extraction, so chain-of-thought round-trips to the model across all agent frameworks and ingress paths (AG-UI `AssistantMessage` has no reasoning field). The text `{chat_history}` summary and the langgraph/llama_index structured converters both surface it; a reasoning turn with no following assistant turn is dropped. Consumer note: turns that carry reasoning now replay their full chain-of-thought into history, which adds tokens — tune `max_history_messages` if context budget is tight.

## 0.16.0
- `core/agents/events.py`: `events_to_messages` folds an AG-UI event stream back into `Message` objects (assistant text + its tool calls on one `AssistantMessage`, paired `ToolMessage` results, reasoning) for replay as history — the Python port of the TS client's `defaultApplyEvents` (messages slice).
- `llama_index`: tool-call events now carry `parent_message_id`, so a client folding the stream keeps a turn's text and tool calls on one assistant message.
- `dragent` e2e-tests: multi-turn conversation test (tool calls + reasoning) for langgraph/nat/llama_index; langgraph + llama_index replay structured history. The langgraph e2e agent drops `{chat_history}` and only interrupts for the interrupt/resume case.
- `core/agents`: the text `{chat_history}` summary now keeps tool calls even when the assistant turn also has text (previously dropped), so all frameworks surface prior tool steps.
- `langgraph`/`llama_index`: prior turns now replay to the model as native messages with tool calls preserved (`structured_history`), default **on** when the prompt has no `{chat_history}` (opt out with `structured_history=False`). Breaking: such agents now replay prior turns (bounded by `max_history_messages`) where before they got none.

## 0.15.127
- `drtools/workload`: settings and observability tools.
  - **New tools** (`observability_tools.py`): `workload_settings_get`, `workload_settings_update` (triggers rolling replacement via PATCH /settings), `workload_stats` (aggregated perf stats with quantile + slow-request controls), `workload_history` (artifact deployment history), `workload_events` (status-change and error events), `workload_promote` (lock running draft artifact), `workload_related` (linked artifacts and related entities).
  - **Client additions** (`WorkloadApiClient`): `get_workload_settings`, `update_workload_settings`, `get_workload_stats`, `list_workload_history`, `list_workload_events`, `promote_workload_artifact`, `get_workload_related`.

## 0.15.126
- Removed user MCP lineage feature flag logic

## 0.15.125
- `dragent/frontends/converters`: registered `convert_run_agent_input_to_chat_request_or_message` so plain `RunAgentInput` from the DRUM `NatAgent.invoke` / `streaming_memory_agent` passthrough boundary converts to NAT `ChatRequestOrMessage` for inner `per_user_tool_calling_agent` workflows.

## 0.15.124
- Moved `drmcp` dynamic tools core functionality to `drmcpbase` to be used by the global MCP

## 0.15.123
- `drtools/workload`: lifecycle tools.
  - **New tools**: `workload_create_payload` (builds and validates a create payload without an API call; supports both existing `artifactId` and inline artifact via `artifact_name`, `image_uri`, `port`, `cpu`, `memory_bytes`), `workload_create`, `workload_start`, `workload_stop` (with optional `wait_stopped` polling), `workload_delete`, `workload_update` (PATCH name/description/importance), `workload_wait_for_status`.
  - **Client additions** (`WorkloadApiClient`): `create_workload`, `start_workload`, `stop_workload`, `delete_workload`, `patch_workload`, and `wait_for_workload_status` polling method (raises `RuntimeError` on `errored`, `TimeoutError` on deadline).
  - Runtime payload uses the canonical `runtime.containerGroups[].resourceBundles` schema from the OpenAPI spec.

## 0.15.122
- `nat/helpers`: `NatAgent` (DRUM path) now strips `datarobot_moderation` middleware from the loaded `workflow.yaml` automatically. DRUM applies guardrails via `moderation_config.yaml` outside NAT; keeping the middleware in YAML for DRAgent deployments no longer requires a separate DRUM copy of the file. DRAgent entry points (`load_workflow` default, inline runner, CLI) are unchanged.

## 0.15.121
- `drmcp/core/config`: `MCPServerConfig` assembles `otel_exporter_otlp_headers` dynamically from `OTEL_ENTITY_ID` + `DATAROBOT_API_TOKEN` when the header is not explicitly set, avoiding stale API tokens baked at `pulumi up` time.
- `dragent/cli/commands`: `_bridge_pulumi_otel_env()` reads `OTEL_ENTITY_ID` from `pulumi_config.json` and assembles OTel headers with the live `DATAROBOT_API_TOKEN`.

## 0.15.120
- Test cases runner for `dragent` e2e-tests.

## 0.15.119
- `drtools/workload`: workload lifecycle tools — `workload_create_payload` (payload builder helper), `workload_create`, `workload_start`, `workload_stop` (with optional `wait_stopped` polling), `workload_delete`, `workload_update` (PATCH name/description/importance), and `workload_wait_for_status` (async polling with terminal-status detection and configurable timeout). Client gains `create_workload`, `start_workload`, `stop_workload`, `delete_workload`, `patch_workload` methods. Payload builder supports both existing-artifact (`artifactId`) and inline-artifact modes, fixed and autoscaling replica configurations, and resource bundle selection — following the source-of-truth `WorkloadRuntime.containerGroups` schema.

## 0.15.118
- `eval`: migrated third-party dependent modules from `af-component-evaluation` into `datarobot_genai.eval` — `validation` (pyyaml), `generator` (anthropic), `judge` (nemo_evaluator). `judge` fixes a cross-provider incompatibility where NeMo always sends `temperature` + `top_p` together, which Anthropic/Bedrock Claude rejects. Judge sessions are now thread-local to be safe under `parallelism > 1`. Full test coverage added; `nemo_evaluator` is stubbed in `conftest.py` so tests run without flask.

## 0.15.117
- Initialize `_dask_client` to exit cleanly and not throw error during shutdown

## 0.15.116
- `nat/datarobot_mem0_memory`: when no memory backend is configured (no `agent_memory_space_id` + `DATAROBOT_API_TOKEN`, and no `api_key` / `MEM0_API_KEY`), the provider yields an `UnconfiguredMemoryEditor` no-op instead of raising at startup. Workflows can declare `dr_mem0_memory` unconditionally and enable memory later via runtime parameters or env vars. The mutually-exclusive guardrail against setting both `agent_memory_space_id` and `api_key` is unchanged.
- `dragent/plugins/streaming_memory_agent`: passes through to the inner agent when the referenced memory backend is unconfigured (`is_memory_editor_configured` returns false), so a fixed `memory_name` in `workflow.yaml` works with or without credentials wired at deploy time.

## 0.15.115
- `drmcpbase`: added `class UserMCPProvider` to support user MCP proxy

## 0.15.114
- `eval`: migrated stdlib foundation layer from `af-component-evaluation` into `datarobot_genai.eval` — `utils`, `status`, `output`, `converter`, `dataset`, `summarize`, `runner`, and JSON schemas. Full test coverage added under `tests/eval/`. Third-party modules (`validation`, `generator`, `judge`), benchmarks subpackage, and top-level orchestrator follow in subsequent PRs.

## 0.15.113
- `nat/datarobot_mem0_memory`: renamed the `memory_space_id` config field to `agent_memory_space_id` (endpoint path follows: `{datarobot_endpoint}/memory/{agent_memory_space_id}`), and added a default factory that reads `AGENT_MEMORY_SPACE_ID` from env via `DataRobotAppFrameworkBaseSettings`. This lets a minimal `workflow.yaml` memory block target the DataRobot Memory Service when the recipe's agent runtime wires the env var, without requiring an explicit field in YAML. Error messages, docstrings, and the mutually-exclusive guardrail against `api_key` were updated to reference the new field name.

## 0.15.112
- Upgrade github actions to release 0.0.9

## 0.15.111
- Bump `datarobot-moderations` to 11.2.33 to fix a bug with `ModerationIterator`

## 0.15.110
- `nat/datarobot_mem0_memory`: emit OpenTelemetry GenAI memory spans (`update_memory`, `search_memory`, `delete_memory`) for Mem0/DataRobot Memory Service access through `DRMem0Editor`, with `gen_ai.memory.store.*`, query/result counts, and per-user scope attributes. Spans export through the same OTel SDK bootstrap used by `instrument()` in `register.py`.
- `dragent/datarobot_otelcollector`: bridge NAT intermediate-step span context into the OTel SDK so memory and framework spans share the workflow trace instead of exporting as a separate tree. Falls back to NAT `workflow_trace_id` when the exporter bridge is unavailable.
- `core/telemetry_nat_tracer`: patch the SDK `TracerProvider` installed by `bootstrap_otel_provider_for_datarobot()` so LangChain/LangGraph, HTTP client, and other auto-instrumentor spans join the active NAT workflow trace. Adds a single-active-run fallback when NAT `Context` is unavailable in framework worker threads.

## 0.15.109
- `drtools/sandbox`: added a `Sandbox` protocol and `DataRobotWorkloadSandbox` (workload-api backend) plus the `execute_code` function; credentials come from the request/config helpers (not `os.environ`), container stderr is surfaced from OTEL logs, and the security context is gated by `ENABLE_WORKLOAD_API_SECURITY_CONTEXT`.
- `drtools.core.feature_flags`: added `is_tool_feature_enabled(flag, *, evaluator)`, the shared tool-gating policy reused by `drmcp` and global-mcp registries.

## 0.15.108
- `drtools` Atlassian (Jira/Confluence): added `AtlassianAuth` with OAuth Bearer (HTTP) and API token Basic auth (config). Config fields: `ATLASSIAN_API_TOKEN`, optional `ATLASSIAN_EMAIL` and `ATLASSIAN_SITE_URL` for Basic auth (cloud ID from `/_edge/tenant_info`); token alone is treated as a static OAuth Bearer token.
- Docs: added `docs/drtools/auth-atlassian.md` for Atlassian config auth.
- Tests: added Atlassian API token Basic auth tests for Jira/Confluence clients.

## 0.15.107
- `drmcpbase`: MCP catalog transforms live in `datarobot_genai.drmcpbase.fastmcp_transforms` (`DataRobotMCPCatalogTransform`, `register_mcp_catalog_transform`). Removed `conditional_code_mode` and `mcp_catalog_transform` modules.
- `drmcpbase`: in tools mode (`x-datarobot-mcp-mode=tools` or unset), optional header `x-datarobot-mcp-tools` (comma-separated tool names, exact match) filters `tools/list` and `tools/call` resolution; header names are matched case-insensitively; unknown tool names are logged and skipped.

## 0.15.106
- `drtools`: added `auth_resolution_strategy` on `ToolsAuthCredentials` (`AUTH_RESOLUTION_STRATEGY`: `http` or `config`, default `http`). `AuthResolutionStrategy` is a `StrEnum` so env values parse correctly.
- `drtools.core.auth`: runtime adapters inject per-request data via `set_request_headers` / `set_auth_context`; resolvers `resolve_datarobot_token`, `resolve_secret`, and `get_oauth_access_token_with_header_fallback` honor `auth_resolution_strategy`. Removed legacy helpers `set_request_headers_for_context`, `resolve_token_from_headers`, and `get_api_key_from_headers`. `get_datarobot_access_token(headers_auth_only=False)` falls back to the server `DATAROBOT_API_TOKEN` when strategy is `http` and no request headers are present (dynamic tool/prompt registration at startup).
- `drmcpbase`: added FastMCP middleware (`read_http_headers`, `OAuthMiddleWare`, `RequestHeadersMiddleware`, `register_oauth_middleware`) with injectable callbacks so `drmcpbase` stays free of `drtools` imports.
- `drmcp`: thin `core.middleware` wires `drmcpbase` middleware to `drtools.core.auth` (`initialize_oauth_middleware`, `create_oauth_middleware`). Tool clients use `resolve_datarobot_token` / `resolve_secret`.
- Docs: added `docs/drtools/auth.md` (MCP/http, LangChain/http, LangChain/config examples) and `AUTH_RESOLUTION_STRATEGY` to `docs/README.md`.
- Tests: added `tests/drmcp/unit/test_resolve_auth.py` for strategy-aware token/secret resolution; updated middleware, config, and OAuth fallback tests for the new injection model.

## 0.15.105
- `langgraph`: fix `APIConnectionError: 'str' object has no attribute 'get'` when re-sending streamed reasoning-model history. To align with AG-UI model, reasoning content is sent back to the model as usual text.
- `langgraph`/`llamaindex`: emit AG-UI Reasoning chunks under their own message id (derived from the text id) so frontends render reasoning as its own block instead of folding it into the assistant text bubble.

## 0.15.104
- Added new standalone `eval` extra (`datarobot-genai[eval]`) with `nemo-evaluator-launcher`, `anthropic`, and `pyyaml`, and a new `datarobot_genai.eval` subpackage for agent evaluation utilities.
- Excluded `leptonai` (Lepton AI cloud backend pulled in by `nemo-evaluator-launcher`); it is unused and pins `httpx==0.27.2`, which conflicts with the `auth` extra.
- Added `eval` to the CI per-module test matrix with a temporary stub test (`tests/eval/`); the full eval implementation will follow in a separate PR.

## 0.15.103
- `drtools`: refactored tool credentials to `ToolsAuthCredentials` and nested `DataRobotCredentials` using `DataRobotAppFrameworkBaseSettings` (env, runtime params, `.env`, file secrets, `pulumi_config.json`). Renamed fields to `datarobot_api_token` and `datarobot_endpoint` (`DATAROBOT_API_TOKEN`, `DATAROBOT_ENDPOINT`). Replaced `MCPServerCredentials`; added third-party config fields (`tavily_api_key`, `perplexity_api_key`, `atlassian_api_token`, `atlassian_email`, `atlassian_site_url`). Public export is `ToolsAuthCredentials`.

## 0.15.102
- `drtools` Jira: `Issue` model tolerates real Jira payloads—optional `emailAddress`, optional unassigned `assignee`, and `as_flat_dict()` falls back to `displayName` or `accountId` when email is missing.

## 0.15.101
- `drmcp`: removed OAuth provider startup gating (`IS_*_OAUTH_PROVIDER_CONFIGURED`, `is_*_oauth_configured`, and `oauth_check` in `tool_config`). Tool enablement is controlled only by `ENABLE_*_TOOLS` flags; OAuth tokens are resolved at request time.
- `drmcp`: `enable_predictive_tools` default is now `false` (opt in via env, `MCP_CLI_CONFIGS`, or runtime params). Integration and acceptance test harnesses set `ENABLE_PREDICTIVE_TOOLS=true` so predictive tool suites keep running.
- `drmcp`: `/metadata` tool config reports `enabled` only (dropped `oauth_required` / `oauth_configured`).

## 0.15.100
- Renamed MCP tools and updated unit, integration and acceptance tests

## 0.15.99
- `dragent/workflow_paths`: added `discover_workflow_yaml()` and `publish_dragent_config_file_env()` to locate `workflow.yaml` and set `DRAGENT_CONFIG_FILE` (from the env var, `$CODE_DIR/workflow.yaml`, or a walk up from CWD). Wired into the DRAgent CLI, FastAPI frontend startup, and `load_workflow()` so middleware can resolve guard assets without relying on the process working directory.
- `nat/datarobot_moderation_middleware`: default `model_dir` is now the directory containing `workflow.yaml` (via `DRAGENT_CONFIG_FILE`) instead of CWD, so `moderation_config.yaml` loads correctly in DataRobot custom-model deployments where CWD is not the agent code root. The middleware retries discovery on first use if `workflow.yaml` was not available at startup (e.g. gunicorn parent process).

## 0.15.98
- Added `datarobot_genai.drmcpbase.fastmcp_transforms.conditional_code_mode.ConditionalCodeMode`: This allows users to switch to fast mcp's CodeMode (tools are limited to {"search", "get_schema", "execute"}) if they pass the header: `x-datarobot-mcp-mode=code_execute`

## 0.15.97
- `nat/datarobot_moderation_middleware`: fixed moderated DRAgent streams that ended on a moderation `content_filter` without emitting `TEXT_MESSAGE_END` for open assistant text segments; the middleware now synthesizes those end events so AG-UI clients can close text messages cleanly.
- `nat/datarobot_moderation_middleware`: closed upstream and moderation async generators when the consumer stopped early (e.g. client disconnect), avoiding leaked iterators during stream teardown.

## 0.15.96
- Fix tool call sequense of ag-ui events for dragent+nat

## 0.15.95
- Surface reasoning/thinking from reasoning models as AG-UI Reasoning events (LangGraph, LlamaIndex DRAgent adapters) and fix the LangGraph crash on list-form `AIMessage.content`.

## 0.15.94
- CI: cache only `~/.cache/uv`, not `.venv`, so each job rebuilds a clean venv. Caching `.venv` under a shared key could restore a stale environment, intermittently breaking the `drmcpbase` test job (`ModuleNotFoundError: No module named 'datarobot'`).

## 0.15.93
- Per-user DataRobot API access (MODEL-23521): added `request_user_dr_client` and `request_user_dr_sdk` in `drtools.core.clients.datarobot`, both scoped via `client_configuration()` (ContextVar) instead of the global `dr.Client()`, so concurrent MCP tool requests do not share tokens.
- Removed `drtools.core.rest_client`; consolidated token resolution into `get_datarobot_access_token(*, headers_auth_only=...)` alongside the new context managers.
- `ThreadSafeDataRobotClient.request_user_client()` replaces `get_client_context_with_token_from_request_header`; predictive, use case, and VDB tools now call the scoped client context.
- Removed `drmcp.core.clients.get_sdk_client()` and `get_api_client()`; drmcp dynamic tool/prompt registration and deployment controllers use `request_user_dr_sdk` / `request_user_dr_client` from drtools. Public export is `request_user_dr_sdk` (was `get_sdk_client`). `drmcp.core.clients` still provides `RequestHeadersMiddleware` and `setup_and_return_dr_api_client_with_static_config_in_container()` for the container application account (lineage).
- Refactored `DataRobotClient.get_client()` to use `client_configuration()` (ContextVar-based) instead of the global `dr.Client()`, preventing token mixing between concurrent MCP tool invocations.
- Added `dr_client()` async context manager to eliminate repeated two-line boilerplate across predictive tool functions.

## 0.15.92
- `nat/datarobot_moderation_middleware`: `DataRobotModerationMiddleware` loads guard configuration from the inline `moderation` block in `workflow.yaml` when present, otherwise from `moderation_config.yaml` in `model_dir` (defaults to the process working directory). The middleware is a no-op when neither source has guards configured.

## 0.15.91
- LangGraph `dr_fs_checkpointer`: renamed `DataRobotFileSystemSaver` to `DataRobotFileSystemCheckpointSaver`.
- Updated `hitl.md` and comments/doc strings in `dr_fs_checkpointer` to be more descriptive.
- Removed `use_datarobot_fs_checkpointer` and its mentions

## 0.15.90
- `e2e-tests`: Enabled A2A server in all agent workflows and added A2A protocol end-to-end tests (agent card, `message/send`).

## 0.15.89
- Added `drtools.core.rest_client.request_user_dr_client`: a request-user-scoped DataRobot REST client reachable from `drtools` alone, so consumers pinning `datarobot-genai[drtools]` (e.g. global-mcp) and agents importing `drtools` directly can call the DataRobot API as the requesting user without depending on `drmcp`. It is a context manager backed by `client_configuration()` (ContextVar-scoped), so it does **not** mutate the global `dr.Client()` and won't mix tokens across concurrent requests (MODEL-23521). Also exposes `resolve_request_user_token`.
- Added `drtools.core.feature_flags.FeatureFlag`: per-user, entitlements-backed feature-flag evaluation keyed by `(flag, principal)` with a TTL cache (`ttl_seconds=0` bypasses the cache for live checks). Reachable from `drtools`, it is the building block for per-user, live tool gating (e.g. hiding a tool unless an entitlement is enabled). Distinct from `drmcp.core.feature_flags`, which evaluates the application-static MCP-container account.

## 0.15.88
- `core/datarobot_otel`: `bootstrap_otel_provider_for_datarobot()` now attaches a DataRobot-pointed `BatchSpanProcessor` to a pre-existing SDK `TracerProvider` instead of skipping. The `dragent_fastapi` server installs its own provider at startup before the agent module loads; under the previous skip behaviour, framework auto-instrumentor spans (CrewAI, Langchain, LlamaIndex) bound to that provider and never reached the DataRobot OTel ingest. Framework spans now show up in the deployment's Tracing tab alongside the existing exporter's output.
- `dragent/plugins/datarobot_otelcollector`: new NAT telemetry exporter that sends OTLP traces to the DataRobot OTel ingest endpoint with `X-DataRobot-Api-Key` / `X-DataRobot-Entity-Id` headers (NAT's built-in `otelcollector` doesn't support headers). `endpoint`, `datarobot_api_key`, and `datarobot_entity_id` auto-derive from deployment env (`MLOPS_DEPLOYMENT_ID`, `DATAROBOT_API_TOKEN`, `DATAROBOT_(PUBLIC_)ENDPOINT`), so the minimal `workflow.yaml` block is `_type: datarobot_otelcollector` + `project`. `project` maps to `service.name`.
- `core/telemetry_agent`: `instrument()` installs a global `TracerProvider` wired to the same DataRobot OTel endpoint when deployment env is present, so framework auto-instrumentors (Langchain, CrewAI, LlamaIndex) emit spans to the deployment's Tracing tab alongside the NAT exporter. No-ops when env is incomplete or another component has already set a `TracerProvider`. Shared env-resolution helpers live in `core/datarobot_otel`.

## 0.15.87
- `dragent/plugins/streaming_memory_agent`: registered via `register_per_user_function` (instead of `register_function`) so the wrapper builds lazily inside a `PerUserWorkflowBuilder` and `builder.get_function(inner_agent_name)` resolves per-user inner agents from the per-user cache (shared inner agents still resolve via fall-through). Switched the wrapper's I/O from NAT `ChatRequest` / `ChatResponseChunk` to AG-UI `RunAgentInput` and `DRAgentEventResponse`, so inner agents' native AG-UI events pass straight through without the intermediate `convert_chunks_to_agui_events` step. Added `stream_to_single_fn` so the function is also usable in non-streaming contexts.

## 0.15.86
- `nat/datarobot_mem0_memory`: added `default_ttl_seconds` to `dr_mem0_memory` config (defaults from the `AGENT_MEMORY_TTL_SECONDS` env var / DataRobot runtime parameter via `DataRobotAppFrameworkBaseSettings`). When set to a positive value, `DRMem0Editor.add_items` sends `expiration_date = today + ttl` (UTC, `YYYY-MM-DD`) to Mem0's `add` API so memories auto-expire on the platform's expiration sweep. A per-call `expiration_date` in `add_params` overrides the default; `None` / `0` leaves the field unset (no expiration), matching prior behavior.

## 0.15.85
- Expanded the `e2e-dragent-llmgw` job in `.github/workflows/e2e.yml` to cover multiple model providers. Matrix is now loaded from a new `e2e-tests/llmgw_matrix.yaml` file (5 agents × 4 models). The `default` model (bedrock) runs the full `dragent_tests` suite; other models (gpt, sonnet, gemini) run `test_streaming.py` only as a fast cross-model smoke check. This pre-empts model-specific framework bugs (like the LlamaIndex `tool_choice` issue below) before they reach downstream consumers.
- Tightened the planner/writer system prompts in `e2e-tests/dragent/{langgraph,crewai,llamaindex,nat}/` to reduce input tokens, output verbosity, and TTFT during e2e runs. Dropped the `make_system_prompt` boilerplate wrapper from test agents and shortened outputs to "1 bullet" + "1 short sentence". Test contracts (tool calls, HITL interrupt, multi-agent handoff) are preserved.
- `llama_index/llm.py`: Fixed `DataRobotLiteLLM` sending `tool_choice` and `parallel_tool_calls` in requests when no tools are provided. LlamaIndex's `_prepare_chat_with_tools` unconditionally emits both fields, which the DR LLM gateway rejects for Azure/GPT backends. Override strips both from the request when `tools` is absent.

## 0.15.84
- Refactored DataRobot feature flag logic and moved it to drmcpbase
- Added datarobot api client with async API in drmcpbase

## 0.15.83
- `dragent`: CLI now reads env vars `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` from `pulumi_config.json` at startup, so local OTel tracing works without manual env var setup.

## 0.15.82
- `drmcp`: removed the `memory_management` package (`MemoryManager`, S3-backed agent storage, and memory MCP tools), the `enable_memory_management` / `ENABLE_MEMORY_MANAGEMENT` config flag, memory-aware tool wrapping (`agent_id` / `storage_id` injection from `X-Agent-Id`), and the `/agent/...` storage REST routes.
- `drtools`: removed AWS/S3 credential fields and helpers from `MCPServerCredentials` (`aws_credential`, `aws_access_key_id`, `has_aws_credentials`, `get_aws_credentials`, `aws_predictions_s3_*`); they were only used by memory management.
- `drmcp` extra: dropped the `boto3` dependency.

## 0.15.81
`drmcp`: `MCPServerConfig` now reads `pulumi_config.json` via `PulumiConfigSettingsSource` (lowest priority) and accepts standard `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_HEADERS` fields. Telemetry setup bridges these to `os.environ` so local OTel tracing works without manual env var configuration.

## 0.15.80
- `nat/datarobot_moderation_middleware`: `DataRobotModerationMiddleware` is now a no-op when the `moderation` block is omitted or has no guards configured, so it can be listed unconditionally in `workflow.yaml` without requiring DataRobot credentials or emitting a warning. `load_llm_moderation_pipeline` returns `None` in those cases and skips `ModerationPipeline.from_config`.

## 0.15.79
- Added `drmcpbase` subpackage and standalone extra `datarobot-genai[drmcpbase]` (`fastmcp` only, no core). The `drmcp` extra now composes `drmcpbase` + `drtools` + template-server dependencies. Documented both extras in `README.md`.
- Import lint (`scripts/check_imports.py`): scans `drmcpbase`; `drmcp` may import `drtools`, `drmcp`, and `drmcpbase`; `drmcpbase` may only import `drmcpbase` (must not import `drtools`, `drmcp`, or `core`); `drtools` forbids `drmcpbase`.
- CI / tests: `drmcpbase` added to the `test-module` matrix; `tests/drmcpbase/` smoke test runs with `--confcutdir` so the root `tests/conftest.py` (core) is not loaded under the `drmcpbase` extra.
- `e2e-tests/uv.lock` regenerated to include the `drmcpbase` extra.
- `drtools` Jira/Confluence: replaced `get_atlassian_access_token` with `get_jira_access_token` and `get_confluence_access_token` (OBO provider types `jira` / `confluence`; fallbacks `x-datarobot-jira-access-token` and `x-datarobot-confluence-access-token`).
- `drtools`: `get_api_key_from_headers` now performs case-insensitive header lookup.
- `drtools`: `list_use_cases`, `list_vector_databases`, and `query_vector_database` map `ClientError` to `ToolError` via `raise_tool_error_for_client_error`.
- `drmcp`: `set_prompt_mapping` removes superseded prompt versions via FastMCP 3.x `local_provider.remove_prompt` instead of `prompt.disable()`.
- DRMCP tests: shared stub `DATAROBOT_*` constants for integration subprocesses; integration tests force `MCP_USE_CLIENT_STUBS=true` so a developer `.env` is not used; acceptance tests set `MCP_USE_CLIENT_STUBS=false` and require real credentials.

## 0.15.78
- `dragent/frontends/converters`: fixed dropped `datarobot_moderations` in dragent workflow chunk conversion paths by preserving moderation metadata on both NAT `ChatResponseChunk` and OpenAI `ChatCompletionChunk` streaming outputs.

## 0.15.77
- A non-existent `deployment_id` or `external_id` in the agent card registry now returns an actionable error message instead of a generic JSON-RPC `-32603 Internal error`.

## 0.15.76
- Pinned `starlette>=1.0.1` on the `drmcp` extra and switched MCP middleware to `request.scope["path"]` to harden against CVE-2026-48710 (BadHost)

## 0.15.75
- Upgrade to `nvidia-nat` 1.7.0, and pin `starlette>=1.0.1` to mitigate CVE-2026-48710

## 0.15.74
- Fixed `datarobot_api_key` auth provider not forwarding `Authorization: Bearer` header on A2A RPC calls when the agent card has no `security_schemes`.
- Fixed `asyncio.isasyncgenfunction` error on Python 3.12+

## 0.15.73
- Unhandled exceptions in A2A remote calls (auth failures, network errors, timeouts) no longer crash the agent. Errors are caught and sanitised.
- Fixed agent card registry returning at most 25 cards by adding pagination support.

## 0.15.72
- `dragent/plugins/streaming_memory_agent`: new `streaming_memory_agent` function (registered on the `nat.plugins` entry point) that wraps an inner agent with NAT's mem0 capture/retrieve semantics while preserving its `ChatResponseChunk` stream. The wrapper `astream`s the inner agent and pipes chunks through `convert_chunks_to_agui_events` so token deltas and tool-call deltas surface as AG-UI `TextMessage*` / `ToolCall*` events (NAT's upstream `auto_memory_agent` collapses the stream to a single `DEFAULT_NAT_RESPONSE`). `StreamingMemoryAgentConfig` inherits from upstream `AutoMemoryAgentConfig`, so the configuration surface (`memory_name`, `inner_agent_name`, `save_user_messages_to_memory`, `retrieve_memory_for_every_response`, `save_ai_messages_to_memory`, `search_params`, `add_params`) is identical to `auto_memory_agent`; switching wrappers is a `_type` rename in `workflow.yaml`. mem0 errors are logged and swallowed so partial output still reaches the client. Includes unit-test coverage for config registration/inheritance/defaults, the helper functions, all-flags-off streaming, user-message capture and AI-response persistence, memory retrieval and system-message injection, param forwarding, and the swallow-and-log error semantics.

## 0.15.71
- Fixed issue with empty `chunk.content` value for CrewAI.

## 0.15.70
- Added `prompt.py` for prompt templates integration in `langgraph` and `llamaindex`.

## 0.15.69
- `nat/datarobot_mem0_memory`: `_UserManagerShim.get_id()` now reads `Context.user_id` instead of re-decoding the `X-DataRobot-Authorization-Context` header. Identity resolution already happens upstream in `DRAgentAGUISessionManager` (via `DRAgentUserManager`, added in 0.15.60) and is stored on `ContextState.user_id`, so the shim just forwards it. Removed `_memory_user_uuid()` and the `AuthContextHeaderHandler` / `UserInfo` imports from the module. Per-user-workflow `default-user` fallback now flows through to the editor when no identity is present (previously the shim returned `None` and the editor fell back to the api-key owner).

## 0.15.68
- `nat/datarobot_moderation_middleware`: refactored DRAgent and NAT chat moderation to use OpenAI `ChatCompletionChunk` at the dome streaming boundary only. Shared AG-UI delta extraction and NAT↔OpenAI chunk converters live in `dragent/frontends/converters.py` (`convert_dragent_event_response_to_openai_chat_completion_chunk`, `convert_nat_chat_response_chunk_to_openai_chat_completion_chunk`).
- Prescore prompt extraction now delegates to `get_chat_prompt` from `datarobot_moderation_interface` (via `workflow_input_to_completion_dict`), matching DRUM integration behavior for multimodal content and tool context.
- Per-invoke moderation state stores the moderated prompt string instead of a prescore `DataFrame`; postscore reads `state.prompt`. Invoke context is not set when prescore blocks the prompt (post_invoke and streaming are skipped).
- `pre_invoke` fails closed with `TypeError` when the workflow argument is not `RunAgentInput`, `ChatRequest`, or `ChatRequestOrMessage`.

## 0.15.67
- Bump `datarobot-moderations` to 11.2.30 to use the async interface with `DataRobotModerationMiddleware`

## 0.15.66
- Added `datarobot_genai.dragent.execute_dragent_inline` (plus an async variant) — an in-process runner so `datarobot-user-models`'s `run_agent.py` can route between DRUM and dragent with a single env-var-gated branch. Workflow YAML is taken from the `config_file` argument when supplied, otherwise from `<custom_model_dir>/workflow.yaml`. Always returns a single aggregated OpenAI `ChatCompletion`; the `stream` flag on the request is ignored because the agentic playground only renders the final assistant message.

## 0.15.65
- Fix `extra_body` passthrough for `workflow.yaml` LLM configs (e.g. `mock_response`). PR #274 switched from `ChatOpenAI` to `ChatLiteLLM`/`LiteLLM` which silently drop unknown kwargs; `extra_body` is now routed through `model_kwargs` (langgraph) and `additional_kwargs` (llamaindex) so it reaches the underlying DataRobot LLM gateway API call.

## 0.15.64
- `dragent`: agent card XAA extension params now use camelCase (`tokenExchange`, `tokenRequest`, `tokenEndpointAuthMethod`, etc.) for consistency with the rest of the agentCard API response. The parser accepts both camelCase and snake_case for backward compatibility with previously generated cards.

## 0.15.63
- `nat/datarobot_mem0_memory`: the `dr_mem0_memory` provider now routes on config. When `memory_space_id` is set, requests go to the DataRobot Memory Service's mem0-compatible endpoint at `{datarobot_endpoint}/memory/{memory_space_id}` (authenticated with `datarobot_api_token` / `DATAROBOT_API_TOKEN`); otherwise `api_key` / `MEM0_API_KEY` is used against Mem0 SaaS. Both routes share the same `DRMem0Editor` because the DR endpoint is API-compatible with mem0 (PBMP-7431). New config fields: `memory_space_id`, `datarobot_endpoint`, `datarobot_api_token`.
- `nat/datarobot_mem0_memory`: providing both `memory_space_id` and `api_key` now raises `RuntimeError("...mutually exclusive...")` at factory time. The fields target different services with different tokens, so silently picking one would mask misconfiguration (e.g. a stray `MEM0_API_KEY` in env hydrating `api_key` via its default factory). The error message documents the `api_key=None` escape hatch for the env-contamination case.

## 0.15.61
- Added central agent card registry support to `authenticated_a2a_client`. Set `registry.deployment_id` or `registry.external_id` instead of `url` to resolve agent cards from the tenant-wide DataRobot registry.

## 0.15.60
- `dragent`: replace the `UserManager` monkey-patch with a `DRAgentUserManager` subclass that resolves `user_id` from the signed `X-DataRobot-Authorization-Context` header (then NAT's standard extractors). `DRAgentAGUISessionManager.session()` invokes it explicitly and, for per-user workflows only, falls back to a constant `default-user` key when no identity is present so the workflow does not crash (e.g. direct API-token calls to a deployed agent). The identity resolver and the per-user workflow fallback are kept separate so callers that need real identity are not silently handed a default.

## 0.15.59
- [MODEL-23506] `drmcp` dynamic tools: route chat-capable deployments to `/chat/completions` instead of `/predictions`. `DrumMetadataAdapter` now honors a `supports_chat_api` flag in metadata (sourced from the deployment's `/capabilities/` API by `get_mcp_tool_metadata`). When the flag is true the adapter returns endpoint `/chat/completions`, drops the `text/csv` Content-Type header, and uses the agentic (messages) fallback input schema. Defaults to `False` so legacy TextGeneration custom models served on `/predictions` retain their current routing. Fixes the 503 "Inference server is starting" reported when registering Guarded RAG / LLM-blueprint / NIM-served TextGeneration deployments as dynamic MCP tools.

## 0.15.58
- Update User ID for mem0 client to be per user

## 0.15.57
- Registered DataRobot moderation middleware on the `nat.plugins` entry point `datarobot_moderation_middleware` so `_type: datarobot_moderation` is available when NAT loads plugins.
- NAT / dragent moderation: `DataRobotModerationConfig` no longer uses `model_dir` to locate guard YAML. Configure guards with the optional `moderation` field (`ModerationConfig` from `datarobot_dome`). In `workflow.yaml`, nest guard definitions under `middleware.datarobot_guardrails.moderation` instead of setting `model_dir` to a directory that contained `moderation_config.yaml`.
- The `core` extra declares `datarobot-moderations[all]>=11.2.29,<12.0.0` (full moderation extras). Stack extras built on core (`nat`, `langgraph`, `crewai`, `llamaindex`, `dragent`, and `[core]` itself) install it; it is no longer listed only on the `dragent` extra. Standalone extras `auth`, `drtools`, and `drmcp` are unchanged.
- The `llamaindex` extra now pins `llama-index-llms-langchain` to `>=0.8.0,<1.0.0` (previously `>=0.6.1,<0.8.0`); 0.6.x and 0.7.x are no longer in range.

## 0.15.56
- `AgentKernel.custom_model`: HTTP 4xx/5xx now raise `requests.HTTPError` (via `response.raise_for_status()`) instead of plain `Exception`, so callers can classify failures by status code.

## 0.15.55
- Fixes related to the agent card parsing and mapping to the xaa (cross-application access) token exchange flow.
- Added two versions of xaa (cross-application access) token exchange flow: one using the `okta-client-python` SDK. Set `XAA_TOKEN_EXCHANGE_IMPL=okta_sdk` (default) or `http` for implementation making direct HTTP calls.
- Renamed XAA environment variables: `PRINCIPAL_ID` → `IDP_AGENT_ID` and `PRIVATE_JWK` → `IDP_AGENT_PRIVATE_KEY_JWK`. The old names are still accepted for backward compatibility but are deprecated.

## 0.15.54
- `langgraph/mcp.py`: Fixed `RuntimeError: generator didn't stop after athrow()` in `mcp_tools_context` when a connection-type exception (`ConnectionError`, `OSError`, `TimeoutError`, `ExceptionGroup`) is raised by the consumer inside the `async with` block. A `connected` flag now distinguishes setup-phase failures (graceful fallback to empty tools) from consumer exceptions (re-raised so the caller sees them). Without this guard the except clause would execute a second `yield []`, violating the `@asynccontextmanager` single-yield contract.

## 0.15.53
- LangGraph `LangGraphAgent`: DR FS checkpointing is opt-in via `use_datarobot_fs_checkpointer=True` when `checkpointer` is omitted (no longer automatic). Optional `langgraph_checkpoint_base` sets the `dr://` prefix for the default saver (typically from application settings); when omitted, the default root is `dr://`. Process exit cleanup removes only `<prefix>/checkpoints`, not the entire prefix (so other DR FS objects under the same root are preserved).
- `DataRobotFileSystemSaver` (`dr_fs_checkpointer`): checkpoint files use length-prefixed binary (`struct`, `.bin` suffix) without pickle or per-file magic headers; layout is implied by directory (`blobs/`, `cpts/`, `writes/`).

## 0.15.52
- `langgraph/agent.py`: Fixed `ValueError: Invalid message event` crash in `_stream_generator` when an intermediate LangGraph node (e.g. a planner-to-writer relay) emits a `HumanMessage` as a state update. `HumanMessage` events from relay nodes are now silently skipped rather than raising, which also prevents the cascading `RuntimeError: generator didn't stop after athrow()` from the MCP tools context manager failing to clean up.

## 0.15.51
- Bump ragas to "ragas>=0.4.3,<0.5.0" to align with execution environments

## 0.15.50
- `crewai/mcp.py`: Fixed `BadRequestError` from Azure OpenAI when an MCP tool has no input schema. `MCPServerAdapter` would leave `args_schema = None` on such tools; litellm then serialized `"parameters": null`, which Azure rejects. Tools with a `None` args schema now fall back to an empty-object schema (`_EmptyArgsSchema`) so the function-calling payload is always valid.

## 0.15.49
- `is_eligible_for_timeseries_training`: Surfaced median timestep, per-series gap percentage, and max-gap-seconds as a `cadence` field so agents can pick between TS and row-based partitioning before calling `start_autopilot`. Treated an entirely-null target as a scoring dataset (downgraded from blocking error to INFO). Detected row-level duplicates per (datetime, series_id) and reported up to three offending keys. Updated error messages to follow what + why + how-to-fix format, listed available columns on column-name mismatches, and showed sample bad values on unparseable datetimes.

## 0.15.48
- Added vector database tools: list_vector_databases and query_vector_database (MODEL-22811)
- Fixed `test_list_vector_databases_success` mock to return only deployments matching API `modelTargetType=VectorDatabase` filtering
- Refactored VDB tools to use `tool_metadata` and plain dict returns (no fastmcp/drmcp imports in drtools)
- Fixed mypy in `dr_client_stubs` deployment list filter (`model` dict narrowing)

## 0.15.47
- Fixed default `okta_token_header` value in `OAuth2CrossApplicationAccessAuthProviderConfig`: renamed `x-datarobot-okta-access-token` → `x-datarobot-external-access-token` to match the actual header name used by the DataRobot API gateway when forwarding Okta access tokens.

## 0.15.46
- Fixed CrewAI tool calling by enforcing client-side stop-word truncation when upstream APIs ignore the `stop` parameter

## 0.15.45
- `drtools/predictive/predict.py`: **Submit-and-poll batch workflow** — `predict_by_ai_catalog` and `predict_from_project_data` return immediately after submit (removed `timeout` and server-side `wait_for_completion` plus download-link polling); responses include `job_id`, `batch_job_status`, optional early `url`, and a `note` for follow-up instead of only completed-job metadata. **New tool `get_batch_prediction_job_status`** (`job_id`) returns status, optional download `url`, and progress fields without fetching CSV. **`get_batch_prediction_results`** is documented and used after polling for completion; passes `download_timeout` / `download_read_timeout` through to the SDK download. **`BatchPredictionJob.score` / `get`** use the same configured SDK client as `Dataset.get`.
- `drtools/predictive/training.py` (`get_exploratory_insights`): optional `feature_col` plus `include_feature_histogram` add a DataRobot catalog API-backed column profile (allFeaturesDetails statistics and optional feature histogram) alongside existing EDA output; helpers resolve catalog `DatasetFeature` rows by name and serialize them for the tool response.
- `drtools/predictive/predict_realtime.py`: clarified `predict_by_ai_catalog_rt` tool metadata so async batch scoring is described as submit-and-poll via `predict_by_ai_catalog` and `get_batch_prediction_job_status`.

## 0.15.44
- Added HTTP request headers forwarding into the NAT `Context` for A2A JSON-RPC routes.
- Renamed `OktaCrossApplicationAccessAuthProvider` → `OAuth2CrossApplicationAccessOAuth2AuthProvider` and `OktaCrossApplicationAccessAuthProviderConfig` → `OAuth2CrossApplicationAccessAuthProviderConfig` to satisfy the NAT SDK's name-based OAuth2 compatibility check.

## 0.15.43
- Fixed dragent A2A + per-user workflows when no Bearer JWT is present: `DRAgentAGUISessionManager.session` now forwards a preset `ContextState.user_id` (set from the A2A `context_id` by the FastAPI executor) into NAT’s explicit `user_id` argument. NAT 1.6+ otherwise replaced the context value with `None`, causing per-user workflows to fail in local dev and message-only A2A scenarios.

## 0.15.42
- Added NAT middleware for DataRobot LLM guardrails (`datarobot_genai.nat.datarobot_moderation_middleware`), ported from the agent application recipe. The `dragent` extra includes `datarobot-moderations` (there is no separate `moderation` extra); import the middleware module in your NAT workflow registration so `@register_middleware` runs (same pattern as `import agent.datarobot_moderation_middleware` in app templates). Extended `DRAgentEventResponse` with optional `datarobot_moderations` for serialized pipeline metadata.
- Declared `uv` `override-dependencies` for OpenTelemetry (`opentelemetry-api` / `sdk` / `instrumentation` and OTLP exporters at 1.39.x / 0.60b1) so `datarobot-moderations` can coexist with optional extras such as CrewAI when resolving `datarobot-genai[dragent]` together with other stacks.

## 0.15.41
- Added a NAT `dr_mem0_memory` provider that adapts `datarobot-genai[memory]`'s Mem0 client to NAT's `MemoryEditor` interface for `auto_memory_agent`.
- Documented Mem0 automatic-memory workflow configuration for NAT.

## 0.15.40
- Simplified cross-application access `workflow.yaml` config: IETF URNs and auth method defaults are now injected by the AgentCard generator rather than declared by the developer.
- Added `urn:datarobot:agent:identity:internal` and `urn:datarobot:agent:identity:external` AgentCard extensions, and an optional external URL override (`general.frontend.a2a.external.url`).

## 0.15.39
- Added documentation `docs/nat/a2a-auth.md` on how to configure various auth options for A2A agents.

## 0.15.38
- Fixed NAT MCP tool calls failing with `Enum` field `ValidationError` (e.g. Tavily) by setting `use_enum_values=True` on tool input schemas.

## 0.15.37
- Added an optional `model` identifier to `BaseAgent`. Updated CrewAI, LangGraph, and LlamaIndex agents to use explicit named `__init__` parameters (instead of forwarding arbitrary kwargs). Possible breaking change moving away from `kwargs` to named parameters.

## 0.15.36
- Fixed AG-UI tool call lifecycle in dragent frontends.

## 0.15.35
- Added Okta Cross-Application Access (XAA) support for A2A agent-to-agent calls via the new `okta_cross_app_access` auth provider.
- Server-side XAA parameters are declared in `workflow.yaml` under `cross_application_access` and published on the AgentCard: OpenAPI `clientCredentials` security scheme plus a JWT Bearer capability extension containing the two-step flow parameters (RFC 8693 → RFC 7523).
- Client-side: `OktaCrossApplicationAccessAuthProvider` reads the AgentCard extension at runtime, performs the two-step token exchange via `okta-client-python`, and requires only `PRINCIPAL_ID` / `PRIVATE_JWK` env vars.
- Added `okta-client-python` dependency into the `auth` extra.
- Server-side config tag was renamed from `oauth_token_exchange` into `cross_application_access`.

## 0.15.34
- Fixed AG-UI event lifecycle in the LlamaIndex agent adapter: each agent step emits its own message bubble and a matching `STEP_FINISHED`.

## 0.15.33
- Fixed CrewAI AG-UI streaming so each agent role in a multi-agent crew emits its own assistant message with a unique `messageId`.

## 0.15.32
- Implemented pagination for predictive model MCP tool

## 0.15.31
- Improved MCP lineage sync logic and made it always run during user MCP startup.

## 0.15.30
- Implemented pagination for predictive data MCP tools

## 0.15.29
- Added LangGraph human-in-the-loop (HITL) support and parameterization of LangGraph agent.

## 0.15.28
- Added `datarobot_genai.core.agents.verify` for validating AG-UI event streams against the protocol state machine. Re-enabled the previously skipped sequence checks in dragent e2e tests.

## 0.15.27
- Fixed LangGraph MCP integration so a single failing MCP tool no longer aborts the entire agent run.

## 0.15.26
- Categorized ToolErrors, OAuth access tokens with x-datarobot-*-access-token fallback, MCP logging that surfaces kinds to FastMCP, SDK ClientError → tool errors in predictive tools and improved third party APIs tool_metadata descriptions.

## 0.15.25
- Improved predictive drtools for MCP agents: rich tool_metadata descriptions, robust batch download polling and async-safe waits, safer CSV/JSON parsing for realtime predict, and more resilient deployment CSV validation (importance + whitespace/empty rows).

## 0.15.24
- Fixed NAT `per_user_tool_calling_agent` leaking prior assistant messages from chat history back into the response stream as a single trailing chunk.

## 0.15.23
- OAuth2 token exchange configuration now use a nested `subject_token_constraints` and `token_exchange_request`, with AgentCard extension.

## 0.15.22
- Removed `posthog` and `qdrant-client` from `e2e-tests/pyproject.toml` exclude list to mirror the main pyproject.toml fix in 0.15.21; both are imported eagerly by upstream libs and excluding them would break e2e test collection.

## 0.15.21
- Restored `posthog` and `qdrant-client` as runtime dependencies. Both are imported eagerly at module load by `deepeval/telemetry.py` and `mem0`'s `Memory` class respectively; excluding them broke pytest collection and any memory-enabled agent on startup.

## 0.15.20
- Added `DataRobotLLMRouterConfig` (`datarobot-llm-router`) to NAT to configure primary and fallback LLM providers via `litellm.Router`.
- Added `get_router_llm` for CrewAI and `RouterLLM` support for LangGraph and LlamaIndex to expose the same fallback router behavior across frameworks.
- Added fallback E2E coverage and updated docs for workflow-router fallback behavior.

## 0.15.19
- Removed unnecessary packages with exclude to reduce the dependency footprint

## 0.15.18
- Refactored event rendering: decouple it from NAT console and make it all go to stdout
- Added Agent.invoke_simple: method to simply call an agent class with a single request, and output a stream of rendered colored events

## 0.15.17
- Added option to configure OAuth2 token exchange flow for server

## 0.15.16
- Pinned ag-ui-protocol to version 0.1.15

## 0.15.15
- E2E testing for example notebooks
- Promp Management added to the quickstart example notebook

## 0.15.15
- Fixed interleaved event ordering in the stream converter to emit sequential text and tool call blocks
- Fixed input converter to handle tool and reasoning role messages during replay

## 0.15.14
- Removed custom chat completions implementations and set the default workflow config to generate it instead

## 0.15.13
- Changed CLI model placeholder to `unknown` so the agent resolves the model from config (LLM_DEFAULT_MODEL)

## 0.15.12
- Updated documentation for agents: added quickstart guide
- Updated documentation for LLMs: getting models for LLM GW, and additional details for each route
- Fixed an issue with `datarobot-deployed-llm`: this one should only be the default for the deployment case

## 0.15.11
- Added backward compatible route `/chat/completions` route to `dragent`
- Revised documentation based on feedback
- Added example Jupyter Notebook walktrough of setting a LangGraph agent in DataRobot

## 0.15.10
- Fixed `NatAgent` text extraction for `DRAgentEventResponse` objects.

## 0.15.9
- Adding parameters to Crew AI and LlamaIndex Agents

## 0.15.8
- **Dependencies**: Removed the python<3.13 restriction from mem0ai when including the memory dependency.

## 0.15.7
- **Dependencies**: Moved `datarobot-early-access` from the `drtools` extra to `drmcp`.

## 0.15.6
- Added cli.py-compatible aliases (`--user_prompt`, `--deployment_id`) to `nat dragent run` and `query` for Taskfile passthrough.
- Added `--file` / `--input-file` option to `nat dragent run` and `query`: reads a text file and uses its contents as the prompt.

## 0.15.5
- **Security**: Raised minimum `pypdf` to `>=6.10.1` for CVE-2026-40260 (fixed in 6.10.0) and GHSA-jj6c-8h6c-hppx (fixed in 6.10.1).

## 0.15.4
- Added README.md and standalone documentation
- Documented AG-UI integration, multi-agent patterns, and the unified DataRobot-compatible LLM layer (`get_llm()`, shared `Config` / environment) in the root and docs READMEs

## 0.15.3
- Wired `LangchainProfilerHandler` into LangGraph agent config so `nat dragent run` streams intermediate LLM events to the console frontend.
- Broadened CrewAI MCP exception handling to catch all exceptions on connection failure, so `nat dragent run` continues without MCP tools instead of crashing.

## 0.15.2
- Removed the dedicated S3 client module from `drtools.core.clients` (S3 is no longer exposed as a first-class tool client here).
- Removed the `predict_by_file_path` predictive tool; use catalog or dataset-based prediction flows instead.
- `predict_realtime` now accepts inline prediction payload data only (for example CSV/JSON text via `dataset`); local `file_path` is no longer supported.
- `validate_prediction_data` now takes inline CSV content (`csv_string`) only; local file paths are no longer supported.
- `upload_dataset_to_ai_catalog` uploads via `file_content_base64` and `dataset_filename`, or `file_url`; local filesystem paths are no longer accepted for remote-safe MCP usage.
- `score_dataset_with_model` takes an AI Catalog `dataset_id`, copies it into the project with `Project.upload_dataset_from_catalog`, then runs `Model.request_predictions` on the prediction dataset (catalog datasets are not valid for `request_predictions` alone; `Model.score` does not exist); dataset URL parameters were removed.
- Refactored deployment helper logic into `drtools.core.deployment_utils` and trimmed `deployment.py` to orchestration on top of it.
- Adjusted the DataRobot SDK client wrapper, shared constants, and tool error messaging in `utils.py` to align with the updated prediction and upload flows.
- Updated tests to align with the changes.

## 0.15.1
- Added opt-in memory retrieval and storage to the NAT base agent when prompts declare `{memory}`.

## 0.15.0
- Migrated NAT dependencies from 1.4.1 to 1.6.0
    - Updated import path for tool_calling_agent (nat.agent -> nat.plugins.langchain.agent)
    - Monkey-patched UserManager.extract_user_from_connection for DR auth context user_id resolution
    - Registered health routes in build_app() for NAT 1.6 compatibility
    - Stripped internal NAT params (verify_ssl) from crewai LLM config
    - Wrapped tool_calling_agent stream_fn for AG-UI event conversion
    - Removed CrewAI callback handler compatibility patch (fixed upstream in NAT 1.6)
    - Excluded flask transitive dependency from nvidia-nat-core 1.6.0

## 0.14.6
- Fixed MCP tool calls to deployments silently swallowing HTTP error responses instead of surfacing them as tool errors.

## 0.14.5
- Relaxed `langgraph` and `langgraph-prebuilt` version constraints from `<1.1.0` to `<2.0.0`

## 0.14.4
- Pinned crewai to 1.11.0: fixed is_litellm issues and CrewAI attempts to load a native provider

## 0.14.3
- Added `nat dragent` shell frontend for NAT - provides `nat dragent serve`, `nat dragent run`, and `nat dragent query` commands
- MCP tool loading now gracefully falls back to empty tools on connection errors (CrewAI, LangGraph, LlamaIndex)

## 0.14.2
- Implemented functions to instantiate LLM classes for LLM Gateway, deployment, NIM, and external

## 0.14.1
- Added opt-in memory retrieval and storage to the LlamaIndex base agent when input messages declare `{memory}`.

## 0.14.0
- Reworked agents to only accept `llm`: its not the job of an agent to instantiate the LLM
- Implemented functions to convert native agentic primitives into DataRobot agents

## 0.13.3
- Enabled functionalities of synchronizing MCP item metadata within MCP server (still behind the feature flag).

## 0.13.2
- Updated to remove prints, but instead use `logging` instead in our agents outputs

## 0.13.1
- Added opt-in memory retrieval and storage to the CrewAI base agent when kickoff inputs declare `memory`.

## 0.13.0
- Upgraded fastmcp from 2.x to 3.2.0+ (CVE-2026-32871, CVE-2026-27124, CVE-2025-64340)
- Replaced `on_duplicate_tools`/`on_duplicate_prompts` with unified `on_duplicate` (fastmcp 3.x API)
- Replaced `enabled` parameter with `mcp.disable()` for tool/prompt/resource registration (fastmcp 3.x API)
- Made `Context.set_state`/`get_state` calls async (fastmcp 3.x API)

## 0.12.0
- **Breaking** Update Langgraph template to support mem0 store and retrieve long term memory

## 0.11.0
- Reworked legacy interface to support mcp_tool_context being external to an agent.

## 0.10.3
- Updated `openai` and `litellm`, and removed unused transitive dependencies.

## 0.10.2
- Fixed multi-turn tool-calling by preserving assistant `tool_calls` on `AssistantMessage` and retaining tool-call metadata in chat history summaries.

## 0.10.1
- Fixed multi-turn tool-calling: preserving tool_calls on AssistantMessage and passing structured native messages to all agent frameworks when conversation history is present.

## 0.10.0
- **Breaking**: Decoupled agents and MCP tools. Now mcp_tools_context has to be called explicitly outside of an agent invoke.
- Reworked `mcp_tools_context`arguments to use `MCPConfig` explicitly.
- Fixed issue with `RuntimeError: generator didn't stop after athrow()` in MCP context.
- Fix CrewAI streaming steps and reasoning: enable CrewAI streaming by default
- Unify logging for CrewAI

## 0.9.2
- Added AG-UI Events for CrewAI

## 0.9.1
- Suppressed known-harmless NAT warnings

## 0.9.0
- Removed side-effects in MCPConfig
- Renamed datarobot_genai.core.mcp.common to datarobot_genai.core.mcp.config

## 0.8.17
- Fixed prompt for calculator to make output for LlamaIndex agents stable

## 0.8.16
- **Security**: Upgraded `aiohttp>=3.13.3` to fix CVE-2025-69229 (DoS via chunked messages) and CVE-2025-69230 (cookie parser warning storm)
- **Security**: Upgraded `pypdf>=6.9.2` to fix CVE-2026-33699 (infinite loop in DictionaryObject recovery) and CVE-2026-33123 (inefficient stream decoding)
- **Security**: Upgraded `pyjwt>=2.12.0` to fix CVE-2026-32597 in core and drmcp dependencies
- **Security**: Verified authlib CVE-2026-27962 is patched via fastmcp transitive dependency (1.6.9+)

## 0.8.15
- Did a major refactor to decouple `drtools` from `drmcp`
- Added dependency lint check task to the ci
- Moved auth/token extraction (`_extract_token_from_headers`, `_extract_token_from_auth_context`, `AuthContextHeaderHandler`) from `drmcp.core.clients` to `drtools.core.auth`; exposed a single `resolve_token_from_headers()` entrypoint consumed by `get_sdk_client`
- Updated all `drmcp` tests to align with the `drtools` refactor: corrected import paths, exception types, async mock targets, and direct error propagation expectations
- Fixed `MCPToolConfig` loading `.env` independently of `MCPServerConfig(_env_file=None)`; introduced `_MCPToolConfigNoEnvFile` subclass so config default assertions reflect true code defaults

## 0.8.14
- Isolated publish secrets to an environment

## 0.8.13
- Added base agent for retrieving and storing memory

## 0.8.12
- Removed fastmcp dependency from drtools
- Fixed all unit tests to handle dict returns instead of ToolResult objects after refactoring
- Removed ToolResult dependencies from test assertions and mock setups
- Fixed import paths and lint errors across all test files
- Updated test expectations to work with plain dictionary responses from tools
- Updated helpers.py to use FastMCP's get_http_headers with safe import handling

## 0.8.11
- Made build_workflow async

## 0.8.10
- Added GitHub Actions workflow `integration.yml`: path-filtered **Integration Tests** job for drmcp (runs when `src/datarobot_genai/drmcp`, `src/datarobot_genai/drtools`, `setup.py`, `tests/drmcp/integration`, or the workflow file changes; aligned with the e2e workflow pattern)
- DRMCP integration/ETE: `tests/drmcp/stub_credentials.py` plus `ete_test_server.py` default stub `DATAROBOT_*` env so `task drmcp-integration` can start the MCP server without a real API token in `.env`; shared stub token constant wired from `tests/drmcp/conftest.py`
- `test_interactive.py`: read `DR_LLM_GATEWAY_MODEL` and optional `LLM_TEMPERATURE` into the LLM Gateway client config (consistent with ETE helpers)

## 0.8.9
- Pin LiteLLM to safe version to prevent exploit (see https://github.com/BerriAI/litellm/issues/24518)

## 0.8.8
- When constructing the agent card, prefer the DATAROBOT_PUBLIC_API_ENDPOINT over DATAROBOT_API_ENDPOINT, avoiding connection issues in onprem environments.

## 0.8.7
- Rework NAT AG-UI integration
- Do not return final response from NAT twice

## 0.8.6
- Locked upperbound for dragent dependencies (fastapi, starlette) to avoid compatibility issues
- Locked lowerbound for AG-UI because of a change in reasoning events validation

## 0.8.5
- Added logic to sync MCP server deployment associated metadata with items in MCP server.

## 0.8.4
- Added use case tools: list_use_cases and list_use_case_assets (MODEL-22810)
- Added ToolType registrations for use_case, vdb, code_execution, and optimization
- Added corresponding config fields and CLI options for new tool types

## 0.8.3
- Added AG-UI Events for Llamaindex

## 0.8.2
- Added model and deployment tools: get_model_details (with optional feature impact and ROC curve), is_eligible_for_timeseries_training, get_prediction_history (MODEL-22809)
- CODEOWNERS: MCP team owns drtools; default Buzok with MCP overrides (last match wins)

## 0.8.1
- Fixed issue with NAT profiler interacting with MCP tools for langgraph
- Enabled MCP and tool tests for all agents
- Implemented decorator `nat_tool` which allows registering a function in NAT with a single line

## 0.8.0
- Allowed configuring step adaptor
- Reorganized `dragent` to submodules
- Disabled step adaptor for custom DataRobot models to prevert reporting events twice
- Added example of producing a single (non-streaming) response

## 0.7.8
- Updated enum values under DataRobotMCPPromptCategory and DataRobotMCPToolCategory to make them align with accepted enums of DataRobot public API.
- Removed UNKNOWN enum value from DataRobotMCPPromptCategory, DataRobotMCPToolCategory, and DataRobotMCPResourceCategory.

## 0.7.7
- Forwarded `x-untrusted-*` headers alongside `x-datarobot-*` headers in NAT `extract_datarobot_headers_from_context()`

## 0.7.6
- Added base agent e2e example under `e2e-tests/dragent/base/` demonstrating how to extend `BaseAgent` directly with litellm

## 0.7.5
- Added `authenticated_a2a_client` function group to dragent, to authenticate all api calls including calls to `/.well-known/agent-card.json`.

## 0.7.4
- Allowed running nat agents with per-user workflows with drum

## 0.7.3
- Added `temperature` parameter support to LLM MCP clients (`BaseLLMMCPClient`, `DRLLMGatewayMCPClient`): read from config dict and forwarded to `chat.completions.create`
- Added `LLM_TEMPERATURE` env var support in `get_openai_llm_client_config()` and `get_dr_llm_gateway_client_config()` to control LLM temperature in acceptance tests
- Switched tool parameter matching in `ToolBaseE2E` from exact equality to subset matching (`_check_dict_params_match`) to reduce test flakiness

## 0.7.2
- Added `nvidia-nat-crewai` support with crewai >= 1.1.0 compatibility patches

## 0.7.1
- Migrate Data MCP tools from wren mcp (MODEL-22804)

## 0.7.0
- **Breaking**: drop Python 3.10 support because of using NAT in all agents
- Pass forwarded DataRobot headers to agents, MCP clients, and LLMs
- Pass authorization context to agents and MCP clients
- Register MCP function group per user as it depends on the current user authorization context
- Rework dependencies in order to install only necessary libraries

## 0.6.21
- Added `x-datarobot-authorization` to `HEADER_TOKEN_CANDIDATE_NAMES` to fix auth when connecting through the API gateway

## 0.6.20
- Fixed an issue where the API token loaded via an environment variable was not properly serialized in NAT

## 0.6.19
- Enable A2A endpoints for per-user workflows with configurable skills via `DRAgentA2AConfig`
- **Breaking**: `DRAgentFastApiFrontEndConfig.a2a` type changed from `A2AFrontEndConfig` to `DRAgentA2AConfig`; update `workflow.yaml` by nesting the existing A2A fields under `server:`
- Added new data tools: get_dataset_details, list_datastores, browse_datastore, query_datastore
- Added "daria" tag to existing overlapping tools

## 0.6.17
- Fixed CVE-2026-25580: removed unused `pydantic-ai-slim` dependency and `pydanticai` install extra
- Added e2e tests for dragent server covering streaming, tool use, and MCP integration
- Added CI workflow for e2e tests with path-based triggers across langgraph, crewai, llamaindex, and nat

## 0.6.16
- Align MCP OpenTelemetry spans with OTel semantic conventions.

## 0.6.15
- Added Agent2Agent (A2A) server endpoints to `DRAgentFastApiFrontEndPluginWorker`, mounted at `/a2a`.
- Extended DRAgentFastApiFrontEndConfig with configuration options for the A2A server.
- A2A endpoints can be enabled by the `expose_a2a_server_endpoints` setting in the workflow.yaml file.
- Added `per_user_tool_calling_agent` workflow type
- Fixed `ToolCallArgsEvent.delta` encoding

## 0.6.14
- Fix loading JSON schemas from the package directory in DRUM adapter to work from wheel or source
- Fix dynamic tool deployment registration to filter deployments with `tool` tag name and value using strict AND logic
- Fix configuration parsing to correctly disable predictive tools when `MCP_CLI_CONFIGS` is empty

## 0.6.13
- Added `x-datarobot-identity-token` to `HEADER_TOKEN_CANDIDATE_NAMES`

## 0.6.12
- Add Mem0 for storing agent memory capabilities

## 0.6.11
- Fixed AG-UI event serialization

## 0.6.10
- Updated cursorbot review instructions with correct names

## 0.6.9
- Added cursorbot review instructions

## 0.6.8
- Make model required for MCP clients acceptance tests

## 0.6.7
- When getting api key in perplexity/tavily try to get it from 2 different headers (as fallback)

## 0.6.6
- Refactor drtools to use Polars for data handling, removing pandas dependency
- Enhance acceptance tests for realtime predictions with inline CSV dataset support

## 0.6.5
- Update task file to enable integration tests

## 0.6.4
- Created prompt stubs for MCP integration tests

## 0.6.3
- Created model stubs for MCP integration tests

## 0.6.2
- Created MCP predict test stubs and added stub predict client attribute integrated with MCP server

## 0.6.1
- Add e2e test scaffolding for CrewAI, LangGraph, and LlamaIndex agent frameworks

## 0.6.0
- Unify `InvokeReturn` type from `str | Event` to `Event` across all agent implementations
- All agents (CrewAI, LangGraph, LlamaIndex, NAT) now emit AG-UI lifecycle events
- Remove `str` code path from streaming/completions layer

## 0.5.15
- Restructure the tools and move them to drtools instead of drmcp.tools

## 0.5.14
- Fix unit tests to not depend on .env
- Update MCP dependencies to remove core extra
- Fix root conftest loads without error for drmcp tests by using inline imports.

## 0.5.13
- Add `dragent`: frontserver for DataRobot Agents
- Add placeholder for E2E tests of `dragent` and `drmcp`

## 0.5.12
Update MCP item metadata related enums
- DataRobotMCPToolCategory
- DataRobotMCPPromptCategory
- DataRobotMCPResourceCategory

## 0.5.11
- Created DR MCP test stubs and added stub `client` attribute integrated with MCP server

## 0.5.10
- Add DataRobotMCPServer APIs to retrieve registered tools/prompts/resources.

## 0.5.9
- Add MCP tool `deploy_custom_model` for deploying custom inference models (e.g. `.pkl`, `.joblib`) to DataRobot MLOps
- Custom model deployment: validation for prediction servers (consistent with `deploy_model`), optional execution environment, model file discovery in folder.

## 0.5.8
- Added "DR docs" tools: a tool for searching DataRobot Agentic AI docs and returning most relevant doc pages (includes title, URL, content) using TF-IDF, and a tool for fetching any DataRobot docs page. Note: only supported for English documentation, not Japanese.

## 0.5.7

- Updated NAT MCP client for 1.4.1 changes
- Update default transport for NAT MCP client to `streamable_http`
- Log error and fall back to empty function group when NAT MCP client is misconfigured

## 0.5.6

- Bump NAT libraries to 1.4.1
- Add `nvidia-nat-a2a` as a dependency for the `nat` extra

## 0.5.5

## 0.5.5
- Added upper bound to `crewai` dependency (`>=1.1.0,<2.0.0`)

## 0.5.4

- Added dr_mcp_prompt as prompt function decorator
- Added dr_mcp_resource as resource function decorator

## 0.5.3

- Added chat history support for all agent types (CrewAI, LangGraph, LlamaIndex, NAT)
- History is opt-in per agent; configurable via `max_history_messages` constructor param or `DATAROBOT_GENAI_MAX_HISTORY_MESSAGES` env var (default: 20)

## 0.5.2

- Dependency groups are converted into the optional `extra` options for installation, without list of default dependencies.

## 0.5.1

- Added the CHANGELOG.md file
- GitHub Action to verify changelog entries in pull requests

## 0.5.0

- No dependencies installed by default
- Optional `extra` options were converted into dependency groups and require `uv` for installation
- Added `auth` dependency group for authentication utilities
- Pandas dependency moved from the `core` to the `drmcp` dependency group
