# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `ProviderFailure.CONTEXT_OVERFLOW` (`context_overflow`), for a provider's refusal of a prompt longer than the model's context window (#1). It is recognised for Anthropic and Claude in Microsoft Foundry ("prompt is too long", on a call or as a stream error event), Claude through bedrock-mantle, Amazon Bedrock on a call or a stream (Claude, Amazon Nova, Mistral, the vLLM-served families and gpt-oss), Titan embeddings, OpenAI, X.AI and Microsoft Foundry (`context_length_exceeded`), and Ollama embeddings. Gemini and Ollama chat report no such refusal and stay `rejected`.
- Only a client error is an overflow, never a 429, 5xx, timeout or broken stream. Every other refusal, an output-limit refusal included, stays `rejected`, and the provider's message is read only to choose the class and is never kept.
- The integration guide documents the class and a trim-and-retry recipe, and the providers guide gains a "Context-window refusals" section.
- `tests/live/test_context_overflow.py` checks each provider live.

### Fixed

- Amazon Nova on Bedrock no longer receives a cache point in a message holding tool use or tool results; the breakpoint moves to the nearest earlier message that takes one (or is dropped), so Nova tool turns succeed with prompt caching on.
- OpenTelemetry sink tests no longer fail on opentelemetry-sdk 1.46, which logs span processor errors itself (test change only).

## [0.1.0] - 2026-11-21

First release. 0.1.0 is 0.1.0rc7 released as final, with no change to the code. The sections below record each pre-release on the way to it.

### Changed

- The README describes 0.1.0 as released, and installation no longer asks for a pre-release.

## [0.1.0rc7] - 2026-11-21

Seventh release candidate. Wave 14 lets each connection choose the Regions its requests are processed in, lists the Regions each provider documents, and rebuilds the opt-in live catalogue pass on the provider listing (`feat/0.1.0-provider-regions`).

### Added

- **Region choice per connection.**
  - Each adapter's settings take the person's choice of where requests are processed, validated against the Regions the provider documents, and build a `RegionChoice`.
  - The choice is checked after the deployment's `ResidencyPolicy` at start-up, in discovery, in `build` and `build_embedder`, and on every call of an unassigned provider; it only narrows.
  - An endpoint that guarantees where it processes declares that residency per model.
  - Bedrock `processing` (AWS Regions and `allow_global`); Anthropic `inference_geo` (`us` or `global`, sent on every request, and a reply from another geography fails the call); OpenAI `data_residency` (the regional host; in au, jp and in, only `gpt-6-luna` and its dated snapshots are processed in-region, and every other model is global); X.AI `endpoint_region: us`; Foundry `deployment` (deployment type and Azure region).
- **Region listings.** `ProviderRegistry.regions(kind)` returns each adapter's documented Regions as `RegionListing` and `OfferedRegion` values, for a product to show as choices.
- **Exports.** `RegionChoice`, `Residency`, `OfferedRegion` and `RegionListing` are exported from `conduit`.

### Changed

- **Region validation.** A Bedrock `region` must be one where the bedrock-runtime endpoint is offered, and a bedrock-mantle `region` one where the mantle endpoint is offered (including ap-southeast-4); any other is refused when the settings are validated. A connection that chooses nothing is otherwise unchanged.
- **Residency checks.** `ResidencyPolicy.check` takes the connection's settings (`provider=`). `join_discovered` takes `connection=`. `DiscoveryResult` reports the `choice` it was held to.
- **The opt-in live catalogue pass.** It takes Bedrock and bedrock-mantle routes from each configured Region's listing, held to the run's Region choice (`CONDUIT_LIVE_BEDROCK_PROCESSING_REGIONS`, `CONDUIT_LIVE_BEDROCK_ALLOW_GLOBAL`), never from catalogue entry Regions.

## [0.1.0rc6] - 2026-11-21

Sixth release candidate. Wave 13 keeps Amazon Nova's reasoning apart from its answer text (`fix/0.1.0-nova-reasoning`).

### Fixed

- Amazon Nova's `<thinking>` spans are no longer returned as answer text. The Bedrock adapter reports each span as a reasoning state block with state type `thinking_text` (same payload shape as Claude's reasoning), for Converse and ConverseStream, with tags split across chunks, several spans and tool use handled. Other models' text is not parsed. `thinking_text` is never sent back to any model. An assistant turn that holds only such state (from any model) is left out of the next request and the user messages around it merged, instead of being sent as an empty message; a cache point on it moves to the earlier message. Native reasoning keeps its existing send-back rule.

## [0.1.0rc5] - 2026-11-21

Fifth release candidate. Wave 13 makes each provider's own model listing the source of truth for which models exist and where a request is processed, replacing the declared-catalogue rule, to end catalogue drift against live provider listings (`feat/0.1.0-discovery-led-catalogue`).

### Changed

- **C18 is revised:** each provider's own model listing is the source of truth for which models a configured provider can use and where each request is processed.
  - **Start-up.** `start` and `start_embeddings` list every provider a task class is assigned to (only those), once, before anything is built, and keep the results on `Runtime.discovery` and `EmbeddingRuntime.discovery`. A listing that fails stops start-up. Start-up therefore needs the listing permissions: Bedrock needs `bedrock:ListFoundationModels` and `bedrock:ListInferenceProfiles`, and the other providers use their Models APIs with the same key.
  - **Matching.** Each listed model is matched to the catalogue by its id or by the base model the listing names.
  - **Residency** is the listing's: a Bedrock inference profile's destination Regions from its model ARNs (`global` for a `global.` profile or an ARN with no Region); `global` for the Anthropic, OpenAI, X.AI and Gemini APIs; `local` for an Ollama model unless the server forwards it (`remote_host` or `remote_model`).
  - **Capabilities and limits** come from an overlay, the limits the listing reports, the default entry, or a conservative floor: an 8,192-token window, a 4,096-token output, and only the capability flags the listing reports as supported.
  - **Refused although listed:** a model an overlay withdraws, and an uncatalogued embedding model (one the listing marks as embedding, or whose id names embeddings).
- **The default catalogue holds only capabilities and limits** (version 2026.11.21, 109 entries, down from 190). Bedrock entries are keyed by foundation model, and no entry carries Region data. The Bedrock and bedrock-mantle entries declare no residency scope. As a result, `ProviderRegistry.build` used directly, without a listed catalogue, under a policy that names Regions refuses every Bedrock and bedrock-mantle model unless an overlay declares its residency.
- **Catalogue mode.** `ConduitSettings.discovery` puts a provider in catalogue mode: declared models only, with the residency an entry declares, `global` where it declares none. Adapters that cannot list (Claude in Foundry, Foundry's OpenAI v1 endpoint, `endpoint_url`) work this way.
- **Discovery results.** `DiscoveryResult.drift` reports catalogue drift (`uncatalogued`, `unlisted`, `limits_differ`, `capabilities_differ`, `regions_declared`), and `DiscoveryFinishedEvent` counts each reason. `DiscoveryFinishedEvent.undeclared` is removed. `DiscoveryOutcome.UNDECLARED` and `DiscoveryResult.undeclared` are removed: use `ModelAvailability.catalogued` and `DiscoveryResult.uncatalogued`. `join_discovered` now returns a pair, the models and the drift.
- **Catalogue entries and overlays.** `ModelEntry.residency_scope` is optional. `Catalogue.apply` no longer refuses withdrawing a model the catalogue lacks: it logs a warning, and a withdrawal no listed model matches is reported as `unlisted` drift.
- **Gemini discovery** lists embedding models (`embedContent`) as well as chat models.
- **`StubFactory()`** without `models` reports discovery unsupported; pass `models=DEFAULT_STUB_MODELS` to list the catalogue's stub models.
- **CLI.** `conduit check` lists each assigned provider and resolves assignments on the listings; `conduit models` shows residency as `listed`.

### Added

- `CatalogueDrift`, `DriftReason`, `ReportedCapabilities`, `FLOOR_CONTEXT_WINDOW` and `FLOOR_OUTPUT_LIMIT` are exported from `conduit`.
- `ModelAvailability` gains `catalogued`, `scope` and `regions`. `DiscoveryResult` gains `drift`, `uncatalogued`, `get` and `listed_catalogue`.
- `DiscoveredModel` takes `kind`, `scope`, `regions`, `base_model_id`, `context_window`, `output_limit` and `capabilities`.
- `ProviderRegistry.discovery_supported`.
- `build` and `build_embedder` take `catalogue=`.
- `resolve_assignments` takes `listings=`.
- `Catalogue.overlaid` and `Catalogue.withdrawn`.

## [0.1.0rc4] - 2026-11-18

Fourth release candidate. Wave 12 moves the MCP client to MCP Python SDK 2.x (`build/0.1.0-mcp-v2`).

### Changed

- The README's status and installation notes name 0.1.0rc4 as the release candidate on PyPI.
- The `mcp` extra, and the `cli` extra through it, now requires `mcp>=2.3,<3` (was `mcp>=1.30,<2`). It brings mcp-types (MIT), httpx2 and httpcore2 (BSD-3-Clause), truststore (MIT) and opentelemetry-api (Apache-2.0), and no longer installs httpx, httpx-sse, httpcore, certifi, pydantic-settings or python-dotenv.
- `conduit.mcp` uses httpx2, which the SDK's HTTP transports require. `McpConnection` and `OAuthClient` take an httpx2 transport as `http_transport`, and `OAuthClient.httpx_auth()` returns an `httpx2.Auth`. HTTPS certificates are checked against the operating system's trust store. The rest of the public API, the transports (stdio, streamable HTTP and SSE) and the failure mapping are unchanged.
- An MCP server's JSON-RPC error is `McpFailure.REJECTED` with the connection left open, including code -32000, which the SDK also uses for a request its closed connection abandoned. conduit reports `McpFailure.CLOSED` only when the connection has really ended (lost, or a ping on it refused as closed or unanswered within `close_timeout`).
- On streamable HTTP, a 401 or 403 part-way through a session fails the call at once as `McpFailure.REJECTED`; under SDK 1.x it waited for the call timeout. A 401 or 403 while connecting is still `McpFailure.AUTH`.
- The SSE transport follows same-origin redirects, as SDK 2.x does.
- The import tripwire confines httpx2 and mcp_types to `conduit.mcp`.
- The MCP guide names the SDK range, httpx2, the SDK's loggers and its OpenTelemetry spans, which carry the trace context to MCP servers once a product configures OpenTelemetry.

## [0.1.0rc3] - 2026-11-16

Third release candidate. Wave 11 adds model discovery (`feat/0.1.0-model-discovery`): a product can list the models each configured provider reaches and see which the catalogue declares and allows.

### Added

- Model discovery: `ProviderRegistry.discover` lists the models a configured provider reaches, through the registry-built client, and joins each to the catalogue, the residency policy and the Region (allowed, refused with the start-up reason, or undeclared). It never makes a model usable. `DiscoveringFactory`, `DiscoveredModel`, `DiscoveryResult`, `ModelAvailability`, `DiscoveryOutcome`, `join_discovered` and `DiscoveryFinishedEvent` are exported from `conduit`; `SyncRuntime.discover` serves sync code. Every discovery whose settings validate emits a `DiscoveryFinishedEvent`, a secret or client failure included.
- Discovery for Bedrock (foundation models and inference profiles on a control-plane client), bedrock-mantle (the endpoint's OpenAI-compatible listing, Claude models), Anthropic, OpenAI, X.AI, Gemini (chat-capable models), Ollama (a model tagged `latest` reported under its bare name) and the stub (`StubFactory(models=...)`). Claude in Foundry and Foundry's OpenAI v1 endpoint are reported unsupported.
- Live discovery checks per provider in tests/live.

### Changed

- The README's status and installation notes name 0.1.0rc3 as the release candidate on PyPI.
- `BedrockFactory.create_client` returns `BedrockClients`, the runtime client with a control-plane client beside it; it behaves as the runtime client, and closing it closes both.

### Fixed

- `ProviderRegistry.build` closes the client it made when the factory's `create_provider` raises.

## [0.1.0rc2] - 2026-11-11

Second release candidate. Wave 10 brings the default model catalogue up to each provider's documented models (`fix/0.1.0-catalogue-coverage`), and the licence audit admits a new dependency of the warden extra.

### Added

- The default catalogue (version 2026.11.11, 190 entries, up from 66) declares every current, documented model of each provider:
  - on the Anthropic API, Claude Fable 5.2 and 5, Opus 5, 4.8, 4.7, 4.6 and 4.5, and Sonnet 5;
  - on Bedrock, those Claude models with their in-Region ids and geographic and global profiles, and the current Converse chat models of Amazon Nova, DeepSeek, Mistral AI, OpenAI, Qwen, MiniMax, Moonshot AI, NVIDIA, Writer and Z.AI;
  - Claude Fable 5 on bedrock-mantle;
  - seven more OpenAI chat models and text-embedding-3-large;
  - seven more X.AI chat models;
  - Gemini 4 Carbon.

  Each value is taken from the provider's own documentation. Bedrock entries from vendors other than Anthropic are tested against recorded responses until the next live verification pass.

### Changed

- The README's status and installation notes name 0.1.0rc2 as the release candidate on PyPI.
- The licence audit names fido2 as an agreed exception: cognisn-warden requires it from 0.1.0b18, so the warden extra installs it. It is BSD-2-Clause with some files under Apache-2.0 and MPL-2.0, and is matched by exact package name only. The README's warden package count is now 33 beyond the core (38 in all).

### Fixed

- Bedrock: Amazon Nova requests carry no cache point after their tools, which Nova refuses.
- Bedrock: a request with tools for a model that refuses tool use on ConverseStream (Llama 3.1, 3.3 and 4, Mistral Large 24.02 and 24.07, Pixtral Large, Palmyra X4 and X5) is sent through Converse.
- The catalogue's text-embedding-3-small context window is 8,192 tokens, as OpenAI documents it.
- The catalogue's gpt-6-astra and gpt-6.1-sol declare no tools, because OpenAI serves their tool calls only through the Responses API, which conduit does not use.

## [0.1.0rc1] - 2026-11-07

First release candidate, from 0.1.0b9 with no change to the code, and the first version published to PyPI.

### Changed

- The README's status and installation notes describe the release candidate on PyPI.

### Added

- A publish workflow, run by pushing a version tag such as `v0.1.0rc1`, that builds, checks and publishes to PyPI with trusted publishing. It refuses a tag that does not match the tagged commit's version file, a pre-release whose commit is not on a release branch, and a final version whose commit is not on `main`.

## [0.1.0b9] - 2026-11-07

Wave 9: one hidden-character rule for the untrusted-content sanitiser and the MCP bridge (`fix/0.1.0-mcp-schema-hidden`).

### Added

- `is_hidden_character`, the sanitiser's hidden-character rule for one character, exported from `conduit` and `conduit.core.untrusted`, and used by `sanitise_untrusted`.

### Changed

- The MCP bridge leaves out a tool whose schema keys or raw schema values hold a default-ignorable character (such as U+3164 or a variation selector), as it already did for control and format characters, using the core's `is_hidden_character`.

## [0.1.0b8] - 2026-11-06

Wave 8, fourth and last merge: default-ignorable characters and more angle lookalikes in the untrusted-content sanitiser (`fix/0.1.0-sanitiser-ignorables`).

### Changed

- `sanitise_untrusted` treats every Unicode default-ignorable character as hidden, among them U+034F, the variation selectors, U+180B to U+180F and the Hangul fillers: a frame marker broken up by one is escaped, and each is shown as `[U+XXXX]`, including a variation selector in ordinary text such as an emoji's U+FE0F.
- `sanitise_untrusted` reads U+27E8, U+1438 and U+29FC as `<` when matching frame markers.
- The sanitiser's documentation states which white space it keeps, and what it does not cover in 0.1.0: visible combining marks and cross-script homoglyphs inside a marker.

## [0.1.0b7] - 2026-11-06

Wave 8, third merge: terminal interface and documentation follow-ups (`refactor/0.1.0-cli-docs-follow-ups`).

### Added

- `conduit` re-exports the untrusted-content sanitiser and frame: `sanitise_untrusted`, `frame_untrusted`, `untrusted_text_block`, `UntrustedText`, `UntrustedBlock` and `FRAMING_NOTE`.
- The guides document `Runtime.events` and `Runtime.capture` and the agent runner's defaults to them, untrusted content and what the sanitiser covers, summaries charged to the run's budget, a compaction hook that fails, starting chat and embedding task classes from one list, the MCP result frame and the `testing` extra's install line.

### Changed

- The terminal interface imports every name from the package that exports it (`conduit` for core names, `conduit.stores` for the stores), never from `conduit.core` or a module a package covers, and its public-API test refuses such an import.
- The documentation test refuses an example that imports a private module path. It skips a guide whose examples need an extra that is not installed, naming the extra, unless `CONDUIT_ALL_EXTRAS=require`, which fails instead (any other value is refused); its checks that import nothing run even for a skipped guide.
- The README gives the warden extra's package count on Linux and Windows and its psycopg licence exception, and lists the `testing` extra.
- The terminal interface's MCP sign-in tests take ports from the MCP tests' port plan.

## [0.1.0b6] - 2026-11-06

Wave 8, second merge: agent runner, compaction and MCP follow-ups (`fix/0.1.0-runner-mcp-follow-ups`).

### Changed

- The agent runner ends a run whose compaction hook raises with `RunFailure.COMPACTION_FAILED`, keeping nothing of the error; cancellation still propagates.
- Summary calls made during compaction count against the run's model-call and token budgets (`CompactionRequest.charge`, `ModelCallCharge`): a summary the budget refuses is never made, and one that reaches or passes the run's token budget ends the run as `BUDGET_EXHAUSTED`. `CompactionFailed` gains the reason `budget_exhausted`. Run results include summary calls in `model_calls` and `usage`.
- The agent runner sends its events to the runtime's event sink under the runtime's capture policy unless given its own `events` or `capture`. A product that passed a sink only to `start()` now receives run events, and a runner given its own sink but no capture policy now uses the runtime's policy.
- The agent runner and the MCP bridge use the core's untrusted-content sanitiser and frame (`conduit.core.untrusted`). MCP tool results are framed once, as `<<UNTRUSTED source="mcp" server=".." tool=".." nonce="..">>` blocks in place of `<untrusted-content>` and its note line, with long base64 runs replaced and the truncation note in the core's form; `McpTool` declares `untrusted_framed`.
- MCP tool descriptions, and the descriptions and titles in their input schemas, are made safe before they reach the model, and a tool whose schema keys or other schema text hold hidden characters, line or paragraph separators or frame markers is left out.

### Removed

- `conduit.mcp.frame_untrusted` (use `conduit.core.untrusted.frame_untrusted`).

### Fixed

- `LoopbackSignIn` refuses an authorisation URL without exactly one state.
- Clients of a token store that cannot be weakly referenced or hashed share one refresh, and an unhashable store's refresh lock goes with the store.
- The token store conformance suite round-trips a long token type.
- MCP loopback test servers take free ports when no slot port base is set.

## [0.1.0b5] - 2026-11-06

Wave 8, first merge: core and tripwire follow-ups (`fix/0.1.0-core-follow-ups`).

### Added

- `conduit.core.untrusted` gives every layer one untrusted-content sanitiser and frame:
  - `sanitise_untrusted` escapes anything resembling a frame marker of either style, including fullwidth, small-form, guillemet and HTML-escaped lookalikes and markers broken up by control or format characters; it also shows invisible and surrogate characters and replaces long base64 runs.
  - `frame_untrusted` frames sanitised text with a fresh nonce, a code-chosen source, record and further attributes, and a length cap.
  - `untrusted_text_block` gives a framed content block.
- `Runtime.events` and `Runtime.capture`, read only: the product's event sink under the runtime's capture policy, which cannot be loosened through it, and the policy itself.
- A `testing` extra declaring pytest, which the conformance suites' pytest plugin needs.

### Changed

- `start()` accepts embedding task classes alongside chat ones and leaves them, their assignments and any provider only they use to `start_embeddings`.
- `FanOutSink.policy` is read only.
- The client-construction tripwire also covers `MeteredEmbedder`, the local embeddings client and `SentenceTransformer`.
- The import tripwire names the shared Entra ID module as azure.identity's only owner and lets only `conduit.testing` import pytest.
- The event-content tripwire fails, rather than skips, a module whose extra is missing when `CONDUIT_ALL_EXTRAS=require`, and CI's test job sets it.

### Fixed

- An event sink's cancellation propagates through the fan-out unchanged.
- Closing a sync facade loop leaves no task to be logged as destroyed while pending.

## [0.1.0b4] - 2026-11-06

Wave 7, third and last merge: top-level re-exports and guide text (`feat/0.1.0-public-exports`).

### Added

- The top-level `conduit` package re-exports every core name an integration needs: transcript entries (`TranscriptEntry`, `MessageEntry`, `CompactionPoint`, `SkillUse`), backend models (`TokenSet`, `Skill`, `SkillSummary`, `ApprovalRequest`, `ApprovalDecision`), tool call types (`TaskTools`, `ToolCallContext`, `ToolOutcome`, `ToolExecutor`), `LoopThread`, the remaining errors (`UnknownTaskClass`, `SecretUnavailable`, `FacadeError`, `UnknownTool`, `ToolRegistrationError`, `ReplayMismatch`), the event classes and sinks (`ModelCallStartedEvent`, `ModelCallFinishedEvent`, `ToolCallEvent`, `MemoryEventSink`, `NullEventSink`, `ContentKind`, `CapturedContent`), `Capabilities`, `refusals`, `resolve_assignments`, `Assignments`, `ResolvedAssignment` and `guarded_client`.
- `conduit.stores` exports the in-memory and JSON transcript and token stores and `StoreError`.
- Guide text for building provider clients under the construction guard, the secret resolver, event sink and approval handler conformance suites with their scenario bounds, and evaluating agent tasks.

### Changed

- The guides, README and architecture document import core names from `conduit` and layer names from their package, and the documentation test refuses an example that imports a name from a submodule a parent package covers, imports a core module as a module, or uses `import *`.

## [0.1.0b3] - 2026-11-06

Wave 7, second merge: conformance suites and the evaluation harness (`feat/0.1.0-testing-suites`).

### Added

- Conformance suites for the secret resolver (`SecretResolverSuite`), the event sink (`EventSinkSuite`) and the approval handler (`ApprovalHandlerSuite`, with `ApprovalCall`) in `conduit.testing.conformance`, run against conduit's own resolvers and sinks.
- The evaluation harness, `conduit.testing.evaluation`: cases with a task, a stub script and tools, judged by checks over the run's result, events and executed tools; `StubHarness` for the default test run and `LiveHarness` for a configured runtime in tests marked integration; a report of outcomes, passes, skips and a score.

### Changed

- Every conformance scenario is bounded by `scenario_timeout_s` (60 seconds by default, with a `scenario_cancel_grace_s` grace after cancelling), so a backend that hangs fails rather than hanging the test run.

## [0.1.0b2] - 2026-11-06

Wave 7, first merge: guarded client construction (`fix/0.1.0-client-construction`).

### Added

- `conduit.core.registry.guarded_client`, the construction guard, for products writing their own provider factories.

### Changed

- Every provider and embedding factory resolves its credential and builds its SDK or HTTP client in one guarded step, and the registry builds every client under the same guard.
- A client that cannot be built is refused at start-up with a `ConfigurationError` naming the provider and the exception's class only, with nothing chained.
- conduit's own refusals (a missing extra, an unresolved secret, a refused environment variable) keep their messages, with their traceback, cause, context and notes cleared.

## [0.1.0b1] - 2026-11-06

Wave 6, third and last merge: the live provider suite (`test/0.1.0-live-providers`). Feature complete.

### Added

- A live provider suite (`tests/live`), marked `integration` and deselected by default. It covers:
  - streaming chat, tool loops with provider state, usage with cached second calls, and embeddings;
  - Bedrock (every authentication mode, and a residency refusal of a cross-region profile under an in-region policy), bedrock-mantle, Anthropic and Claude in Foundry, OpenAI, X.AI, Foundry (API key and Entra ID), Gemini, Ollama and local embeddings;
  - a verification pass over the default catalogue that reports each observable mismatch.
- Credentials for the live suite come only from `CONDUIT_LIVE_` variables through `EnvironmentSecretResolver`, and never appear in failure output. The default suite proves that every live test skips with its variables named, and proves every live check against the stub.

### Changed

- Catalogue 2026.11.7: the bedrock chat entries no longer declare structured output, because the adapter does not map an output schema to Converse yet. A capability floor that needs structured output now refuses them at start-up. bedrock-mantle is unchanged.

## [0.1.0a20] - 2026-11-06

Wave 6, second merge: guides and documentation (`docs/0.1.0-guides`).

### Added

- Guides in `docs/guides/`:
  - integrating conduit;
  - setting up each provider, with install lines for each installer and CPU-only torch;
  - embeddings;
  - writing backends, with their conformance suites;
  - skills;
  - MCP with OAuth sign-in;
  - compaction;
  - the warden and otel extras;
  - the terminal interface.
- Adoption notes for VOR, SPARK and Termograph.
- A test that runs every Python example in the README, the architecture document and the guides, and refuses any fence an example could escape the run through.

### Changed

- The README and the architecture document describe the library as built, including the bedrock-mantle and cli extras.

## [0.1.0a19] - 2026-11-05

Wave 6, first merge: the terminal interface (`feat/0.1.0-cli`).

### Added

- The terminal interface: the `conduit` command in the `cli` extra, run with `uvx --from "cognisn-conduit[cli]" conduit`.
  - `providers` lists the adapters, their extras and the configured providers with their authentication modes; `models` lists the catalogue with overlays.
  - `check` builds every configured provider (Bedrock authentication modes included) and resolves every assignment, showing each residency or capability refusal, without calling a model.
  - `mcp` connects the configured MCP servers, signing in with OAuth on a loopback callback.
  - `chat` streams a conversation with tool use under the run budget, skills, MCP tools, forced compaction with its size before and after, and per-call usage with cache reads and writes.
  - It runs on the stub provider without a configuration, uses conduit's public API only, keeps no conversation or token unless `--transcripts` or `--tokens` names a directory, and never prints a secret. Text from models, tools, servers and skills is shown as written, without letting it drive the terminal, and `--log-level` raises only conduit's own loggers.
- The code graph in `graphify-out/`.

### Changed

- The `cli` extra installs rich and the `mcp` extra.
- The import tripwire names `conduit.cli` as rich's only importer.

## [0.1.0a18] - 2026-11-05

Wave 5, third and last merge: audit and telemetry (`feat/0.1.0-audit-telemetry`). Milestone M4 (compaction and audit).

### Added

- The otel extra (`conduit.integrations.otel`): `OtelEventSink` turns conduit events into OpenTelemetry spans and metrics.
  - Spans cover runs, model and embedding calls, tool calls, MCP calls, approvals, skill loads, compactions and hand-offs.
  - Metrics cover all four token counts, cache hits, latency, errors, budget use, hand-offs and compactions, with attribute keys from a fixed low-cardinality set.
  - Attributes are metadata only: identifiers, counts, durations and the hash and size of content, never content.
  - It uses the product's tracer and meter providers, or the global ones. Telemetry failures are logged by class, never raised, and spans are always ended.
- The warden extra (`conduit.integrations.warden`): `WardenAuditSink` records conduit events in warden's hash-chained audit trail as registered `conduit.<event type>` actions, which `register_conduit_actions` registers.
  - Records carry metadata only, never content.
  - It needs cognisn-warden (a pre-release) and its PostgreSQL driver, psycopg.
- The event-content tripwire checks every event class in every layer under each capture policy. Capture-policy tests cover the runner, tools, MCP, skills and compaction through every sink and exporter.

### Changed

- The licence audit names psycopg (LGPL-3.0, required by cognisn-warden for the warden extra) as an agreed exception, matched by exact package name only.
- The architecture document says the otel extra holds the OpenTelemetry API only; the product supplies the SDK and exporters.

## [0.1.0a17] - 2026-11-05

Wave 5, second merge: compaction (`feat/0.1.0-compaction`).

### Added

- Compaction (`conduit.compaction`), the agent runner's compaction hook:
  - strategies drop old tool results, keep the last turns, or summarise through a product-declared task class, whose capability floor is checked at start-up;
  - each strategy is triggered at a share of the assigned model's context window. While the prompt fits, a compaction is applied only when it brings the prompt under its threshold. Once the prompt no longer fits, a compaction is applied whenever its result fits, and fails with a fixed reason when nothing can;
  - a compaction can be forced per session, and runs once even under concurrent calls.
- Cache-stable compaction: the system prompt, tools and loaded skills are never touched, and the summary follows the cached prefix with its own cache breakpoint, so cache reads continue after a compaction.
- Summary requests keep tool calls and results in tool blocks, so the capture policy's tool-content setting applies to them, and they carry only the tools those turns used.
- Compaction points written through the transcript store, with tokens before and after, reloading to the compacted conversation.
- Compaction events carrying strategy, trigger, outcome, tokens and entries replaced, with the summary only as captured prompt content.
- Compaction failures carry fixed reasons only, and leave a conversation that still fits unchanged.

### Changed

- CI's postgres job also runs the compaction store tests against a real Postgres.

## [0.1.0a16] - 2026-11-05

Wave 5, first merge: Bedrock key logging (`fix/0.1.0-bedrock-key-logging`).

### Changed

- Short-term Bedrock API keys for the bedrock and bedrock-mantle providers now come from one presign step, `conduit.providers.bedrock.auth.short_term_keys`. It presigns with botocore's SigV4 query signer, caps the key's lifetime at the credentials' expiry, refreshes within a margin, and generates the first key at start-up.
- The bedrock provider keeps its API keys out of botocore's DEBUG records, in both key modes. botocore.auth `Signature:` records are dropped, and botocore.endpoint records are turned into fixed text when they are logged. Both filters are installed once per process, even when clients are created from several threads. The bedrock auth module documents what a product gives up by removing them, and that botocore's own credential-refresh logging cannot be filtered, so products keep botocore above DEBUG in production.
- `SignatureRecordFilter`, `SIGNER_LOGGER` and `keep_signatures_out_of_logs` have moved from `conduit.providers.bedrock_mantle.auth` to `conduit.providers.bedrock.auth` (the last is now `keep_keys_out_of_logs`).
- bedrock-mantle's refusal when no AWS credentials are found now names `NoCredentialsError`, as the bedrock provider's does.
- The repository working agreement names the shared `devwork` Kvasir library for new project knowledge.

## [0.1.0a15] - 2026-11-05

Wave 4, sixth and last merge: the bedrock-mantle adapter (`feat/0.1.0-provider-bedrock-mantle`). Milestone M3 (agent runner, skills, MCP client and embeddings).

### Added

- The bedrock-mantle adapter (`conduit.providers.bedrock_mantle`, `bedrock-mantle` extra with anthropic and boto3). It serves single-Region Claude through the Anthropic Messages API on Amazon Bedrock's bedrock-mantle endpoint.
  - Short-term Bedrock API keys are generated from AWS credentials and refreshed before they, or their credentials, expire.
  - The key is sent as a bearer token set at send time on every attempt, and is kept out of every log record.
  - Long-term keys are refused unless explicitly allowed. That refusal, and the Region and endpoint checks, hold however the settings were made.
  - Requests, streaming, usage and errors are the anthropic adapter's.
  - Prompt caching is used only where the catalogue says the model caches.
- Catalogue 2026.11.6: in-region bedrock-mantle entries for Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Sonnet 5, Opus 4.8, Opus 4.7 and Haiku 4.5, six of them in ap-southeast-4 (Melbourne).

### Changed

- `builtin_factories()` includes the bedrock-mantle factory.
- The client-construction tripwire covers the bedrock-mantle client.

## [0.1.0a14] - 2026-11-05

Wave 4, fifth merge: embeddings (`feat/0.1.0-embeddings`).

### Added

- Embeddings:
  - an embedding interface in the core, and a registry funnel that checks the model, the dimensions and every vector. The funnel refuses non-numeric, boolean, out-of-range and non-finite vector values as a protocol failure;
  - embedding call events carrying input-token usage under the capture policy;
  - `start_embeddings`, which resolves embedding task classes at start-up, so a chat model cannot serve an embedding task class or the reverse, and refuses dimensions below one;
  - remote embedding providers for Bedrock Titan, OpenAI-compatible services, Gemini and Ollama, sharing the chat adapters' settings and authentication;
  - the `local-embeddings` extra, which runs sentence-transformers on CPU-only torch;
  - a stub embedder for tests.

### Changed

- CI installs torch (`>=2.15,<3`) from the PyTorch CPU index wherever it installs every extra, and refuses any NVIDIA package. tqdm is a named licence exception.

## [0.1.0a13] - 2026-11-05

Wave 4, fourth merge: the MCP client (`feat/0.1.0-mcp-client`).

### Added

- The `mcp` extra (`conduit.mcp`, MCP Python SDK 1.x), which holds:
  - `McpConnection`, for stdio, streamable HTTP and SSE servers, with connection lifecycle, timeouts and clean shutdown;
  - static bearer token and API key credentials as `secret://` references.
- An OAuth 2.1 client for MCP servers (`OAuthClient`):
  - protected-resource and authorisation-server metadata discovery, with audience and issuer checks, and an optional pinned issuer (required with a client secret);
  - dynamic client registration;
  - authorisation code with PKCE (S256), state and redirect URI checks, and the RFC 9207 issuer parameter;
  - refresh token rotation, with one refresh shared by every client of a token store in the process.

  Tokens and the client registration are held only in the product's token store, under `mcp:<server>` and `mcp:<server>:client`. They are bound to the issuer that granted them and are never sent to another one.
- The `SignInHook` protocol for the interactive sign-in, and `LoopbackSignIn` for terminals: a browser and a loopback callback. It completes only on a callback carrying the request's state, and bounds every wait.
- `McpToolBridge`: MCP tools join the tool catalogue as `<server>__<tool>`, restricted to the task classes the product grants. Results are framed as untrusted content with a fresh nonce, invisible characters made visible and a size cap.
- `McpCallEvent` (`mcp_call`), one per MCP tool call, with server, tool, outcome, duration, and hashes and sizes of the arguments and result. Their text appears only under the capture policy's tool-content setting.

## [0.1.0a12] - 2026-11-05

Wave 4, third merge: SKILL.md skills (`feat/0.1.0-skills`).

### Added

- SKILL.md skills (`conduit.skills`):
  - the SKILL.md format, read with the standard library: name, description and optional version, licence, compatibility, allowed tools and metadata. Validation refuses anything outside the format, including control and line-separator characters in single-line fields, with a fixed reason and line, never the file's text;
  - a filesystem skill source over a product-given directory, with every resource path confined to its skill's folder. Traversal, absolute paths, trailing-dot aliases, and links or junctions outside it are refused. Each file is checked again on its open handle, and every read is bounded by the source's limits on file sizes, counts and depth. There is also an in-memory source;
  - progressive disclosure: skill summaries listed for the model, and a `use_skill` tool for a tool catalogue that loads a skill's instructions on demand and its resources on further request. Limits on the loaded skills and the listing count the request prefix as it is rendered;
  - loaded skills placed in the stable request prefix before a cache breakpoint, so they are cached with the system prompt and tools;
  - skill-use transcript markers (loaded, used, unloaded), and skill events carrying names, versions and sizes only.
- A skill source conformance suite (`conduit.testing.conformance.SkillSourceSuite`).

## [0.1.0a11] - 2026-11-05

Wave 4, second merge: the agent runner (`feat/0.1.0-agent-runner`).

### Added

- The agent runner (`conduit.agent`): drives a task on its task class's resolved assignment through model calls and tool calls, as an async stream of typed run events, to a typed result. It can be used from sync code through the facade.
- Run budgets:
  - model calls, tool calls, tokens (the product chooses which of the four counts are charged) and wall time, each stopping the run cleanly with a budget event and a typed failure;
  - budgets hold across hand-offs, and the wall-time budget also bounds the hooks;
  - when output tokens are charged, no call asks for more output than the budget has left.
- Hand-off to another task class the task allows, only through the runtime's resolved assignments, by a `hand_off` tool offered to the model, with hand-off events.
- Output contracts: a pydantic model the final answer must satisfy, retried once with the validation errors (fields and types only), then a typed failure.
- Untrusted-content framing for tool results and other external text, with escaped delimiters, visible invisible characters and a fresh nonce per block. A tool can declare that its executor frames its own results (`preframed`).
- Approvals: tools a product marks go through the approval handler first, and a refusal is a tool result.
- An output filter hook, applied to every assistant message.
- Run events carrying identifiers, sizes, hashes and outcomes, with content only under the capture policy.
- Run transcripts appended through a supplied transcript store, keeping provider state. A run abandoned, cancelled or failing part-way still answers every tool use it left open, so the stored conversation stays loadable.
- Hooks: compaction before each model call, and a per-run system hook and tool-executor wrapper, which the skills layer uses.

## [0.1.0a10] - 2026-11-05

Wave 4, first merge: the providers follow-up (`fix/0.1.0-providers-follow-up`).

### Added

- Anthropic, Gemini and Bedrock round-trip their own provider state: Anthropic thinking and redacted thinking blocks, Gemini thought signatures and Bedrock reasoning content are reported as provider-state blocks in stream order and sent back unchanged in their assistant messages, as tool loops with reasoning need. Malformed own state, including state nested past the decoder's limit, is refused before any call. Every adapter ignores other providers' state, so a conversation can move between providers.
- Claude in Microsoft Foundry takes Microsoft Entra ID as well as an API key (`entra_id`, the same settings as the OpenAI-compatible adapter's Foundry service); the anthropic extra adds azure-identity.

### Changed

- Every adapter takes its capability checks from the catalogue the registry passes to `create_provider`, so product overlays apply; the Bedrock, Ollama and OpenAI-compatible factories no longer take a catalogue, and registering a shipped factory no longer warns. Gemini and Ollama refuse an output schema for a model the catalogue does not mark for structured output.
- Gemini keeps no memory of thought signatures; the `signature_memory` settings are removed.
- X.AI usage counts reasoning tokens as output when `total_tokens` shows they are outside `completion_tokens`.
- Bedrock Converse calls run on their own thread, so a timed-out call holds no executor thread. A ConverseStream worker whose consumer stops taking events gives up after the request's timeout and closes the stream at once.
- Closing a Foundry client that uses Entra ID logs a failing credential close by class name, and that failure never replaces the SDK client's own.

## [0.1.0a9] - 2026-11-05

Wave 3: the core follow-up (`fix/0.1.0-core-follow-up`).

### Added

- `ProviderStateBlock`: opaque provider state (provider kind, type and payload), never rendered as text, carried in assistant messages and responses. The `ProviderStateReported` stream event carries it, and `collect()` keeps it in stream order. The stub can emit state and keeps the stub state sent back to it, and the transcript store suite stores and loads it.
- `start_sync`, returning a `SyncRuntime` whose task bindings (`SyncTaskBinding`) and providers (`SyncProvider`) are blocking views, so sync code never holds an async object.
- `SettingsRefused`: provider settings that fail validation name the provider and the failing fields, never pydantic's text or an input value.

### Changed

- `create_provider` receives the registry's applied catalogue (product overlays included) as the keyword `catalogue`. A factory without it still works for this release, with a `DeprecationWarning` attributed to the code that registered it.
- The provider registry re-validates every settings instance it is given, including ones made with `model_construct` or changed with `model_copy(update=...)`.
- The generic `ProviderSettings` refuses a plaintext credential in an unknown field at any depth: under a credential-like name, or anything held by a key, secret, token, password or credential field, or as an HTTP authorisation value. Only the field is named. Numbers, booleans and null are never treated as credentials.
- An unknown provider kind is named in the error only when it is a well-formed kind.
- `MeteredProvider.aclose` logs an adapter close that raises, by class names only, and never raises it. Leaving a `SyncRuntime` block that is already raising logs a failing close the same way and lets the block's error propagate.
- Errors raised by the core, the stub and the replay helpers keep neither cause nor context. Catalogue and recording load errors name failing locations.
- The Anthropic and Bedrock adapters leave provider state out of their requests until they round-trip their own.

## [0.1.0a8] - 2026-11-04

Wave 2, seventh and last merge: the konfig integration (`feat/0.1.0-konfig`), and the Wave 2 close. Milestone M2 (providers and stores).

### Added

- The konfig integration (`conduit.integrations.konfig`, `konfig` extra with cognisn-konfig):
  - `load_settings` builds `ConduitSettings` (providers, assignments, residency, capture and catalogue overlays) from a konfig configuration section, keeping credentials as `secret://` references, and refuses a missing section;
  - `KonfigSecretResolver` resolves `secret://` references through konfig's stores (encrypted file, keyring or AWS Secrets Manager) in a worker thread, refusing empty, non-text and placeholder values;
  - errors name the field or reference, never a value, and carry no part of the failing exception.
- The `all-providers` extra installs every provider adapter's dependencies: Bedrock, Anthropic, OpenAI-compatible, Gemini and Ollama.


## [0.1.0a7] - 2026-11-04

Wave 2, sixth merge: the Gemini and Ollama adapters (`feat/0.1.0-provider-gemini-ollama`).

### Added

- The Gemini adapter (`conduit.providers.gemini`, `gemini` extra with google-genai):
  - an API key as a secret reference, with the key, backend and base URL pinned against the environment;
  - streaming text and function calls, with Gemini thought signatures remembered per call and returned on the next turn;
  - usage from the final chunk, with cached prompt tokens reported as cache reads;
  - cache breakpoints ignored, as documented in the adapter.
- The Ollama adapter (`conduit.providers.ollama`, `ollama` extra with httpx):
  - an httpx client with a loopback default, ignoring the environment's proxies and never following redirects;
  - `/api/chat` NDJSON streaming with stream lines bounded at 8 MiB; text, tool calls, and usage with cached prompt tokens as cache reads where Ollama reports them;
  - a call whose response finished is not failed by an error closing the body.
- Both adapters map every failure to a provider failure that carries no part of the failing exception, and a failing close never replaces a failure.
- Catalogue: four current Gemini models.
- The import tripwire allows a library several owning layers: httpx is owned by the Ollama adapter and the MCP layer, asyncpg and aiosqlite by the SQL stores, and google.genai is pinned to the Gemini adapter.

### Changed

- `builtin_factories()` includes the Gemini and Ollama factories.
- Catalogue: `nomic-embed-text`'s context window is 2048, and the catalogue's version is 2026.11.5.

### Removed

- Catalogue: Gemini 2.5 Pro and Gemini 2.5 Flash, which Google has deprecated.


## [0.1.0a6] - 2026-11-04

Wave 2, fifth merge: the OpenAI-compatible adapter (`feat/0.1.0-provider-openai-compat`).

### Added

- The OpenAI-compatible adapter (`conduit.providers.openai_compat`, `openai` extra with openai and azure-identity), for OpenAI, X.AI and Microsoft Foundry:
  - Foundry takes an API key or Microsoft Entra ID.
  - Streaming Chat Completions with usage on the final chunk; tool calls assembled from argument deltas; images and tool results.
  - Structured output where the catalogue allows it.
  - Cached prompt tokens reported as cache reads.
  - Errors, including malformed stream chunks and stream close failures, mapped to provider failures with no provider text and no chained exception.
  - Cache breakpoints are ignored, because caching on these services is automatic.
- Catalogue: grok-4.3 on X.AI; GPT-6 Astra and GPT-6.1 Sol on OpenAI.
- Licence audit: certifi (MPL-2.0), the CA bundle httpx and requests require, admitted as a named exception, used unmodified and installed separately (Q0016).

### Changed

- `builtin_factories()` includes the OpenAI-compatible factory.
- The default catalogue's version is 2026.11.4.

### Removed

- Catalogue: the retired grok-4 entry (X.AI now serves grok-4.3 in its place).


## [0.1.0a5] - 2026-11-04

Wave 2, fourth merge: the Anthropic adapter (`feat/0.1.0-provider-anthropic`), and the Bedrock error-chain follow-up.

### Added

- The Anthropic adapter (`conduit.providers.anthropic`, `anthropic` extra) for the direct API and Claude in Microsoft Foundry:
  - streaming text, and tool use assembled from input JSON deltas, reported once a call is known to be whole;
  - all four usage counts, taken from the final message events;
  - cache control from breakpoints, within the four-breakpoint limit;
  - images, tool results, stop reasons and structured output;
  - failures mapped to provider failures that carry no part of the failing exception.
  - Keys are secret references. The client takes its key, endpoint and headers only from conduit's settings, and refuses SDK environment variables that would override them or log request content.

### Changed

- Default catalogue: Claude Sonnet 4.6's output limit is 128K on the Anthropic API, Claude Fable 5.1 is added, and the catalogue's version is 2026.11.3.
- `builtin_factories()` includes the Anthropic factory.
- Bedrock provider and configuration errors carry no part of the failing exception: no cause and no context. A stream event or Converse response whose fields have the wrong type is a protocol failure.

## [0.1.0a4] - 2026-11-04

Wave 2, third merge: the Amazon Bedrock adapter (`feat/0.1.0-provider-bedrock`), and the stores follow-up (Q0018).

### Added

- The Amazon Bedrock adapter (`conduit.providers.bedrock`, `bedrock` extra with boto3):
  - Converse and ConverseStream in worker threads, reading at most a bounded number of stream events ahead.
  - The AWS credential chain with an optional profile, access keys as secret references, short-term Bedrock API keys generated and refreshed before expiry, and long-term keys refused unless explicitly allowed, however the settings were made.
  - Cache points where the catalogue says the model caches; usage with all four counts; tool use; errors mapped to provider failures with no provider text.
- Catalogue: in-region Claude Sonnet 4.6 (eu-west-2) and Claude Sonnet 5 (eu-west-2, ap-northeast-2, ap-southeast-1) on Bedrock, and the Sonnet 5 geographic and global profiles.

### Changed

- `builtin_factories()` includes the Bedrock factory.
- The default catalogue's version is 2026.11.2.
- The SQL stores refuse a stored row they cannot decode with `StoreError`, refuse a session id outside 1 to 256 characters with an error that does not repeat it, and name the driver's error class in `StoreError`. A JSON store write whose directory cannot be synced after the replace is no longer reported as failed (Q0018).

## [0.1.0a3] - 2026-11-04

Wave 2, second merge: JSON and SQL stores (`feat/0.1.0-stores`).

### Added

- JSON file transcript and token stores (`conduit.stores.json`): atomic LF writes, the directory synced on POSIX, per-record locks across tasks, event loops and threads, and refusal of path-like ids and keys.
- The `sql` extra (`conduit.stores.sql`): Postgres and SQLite transcript and token stores, with conduit's own `conduit` schema on Postgres, its own reversible Alembic chain and version table, and `migrate` for products to call.
- `StoreError` (`conduit.stores.errors`): store failures name the store, the operation and the error class, and never carry ids, keys, content or token values.
- `TokenStoreSuite` in `conduit.testing.conformance`; the token and transcript suites pass on the memory, JSON, SQLite and Postgres stores.
- A Postgres CI job, and a Postgres service and Compose template in the worktree recipe.

### Changed

- CI's types and test jobs install every runtime extra the package declares.

## [0.1.0a2] - 2026-11-04

Wave 2, first merge: core hardening (`fix/0.1.0-core-hardening`).

### Added

- `ToolContent` and `CaptureAs` (`conduit.core.events`), for declaring tool-content fields on events.
- `ModelNotAssigned` (`conduit.core.errors`), raised when a call names a model or task class outside the provider's resolved assignments.
- `ModelNotAssigned`, `ToolContent` and `CaptureAs` are re-exported from the top-level `conduit` package.
- The client-construction tripwire covers more SDK construction forms (aiobotocore, `service_name=`, session `create_client`, `getattr` construction) and requires that only the registry wraps a provider in metering.

### Changed

- A provider built at start-up now serves only the task-class assignments resolved for it. A call naming another model, or another task class's model, is refused with `ModelNotAssigned` before any client call. A provider built from the registry with an assignment has each assigned model checked against the registry's residency policy, and one built without is held to that policy (new `residency` argument) on every call.
- Every model call is refused before any client call if its `max_output_tokens` exceeds the model's output limit (`ConfigurationError`), whether or not it was built with `TaskBinding.request`.
- `MeteredProvider` no longer exposes the provider adapter it wraps, so every call goes through admission and metering.
- Every model call now emits exactly one finished event however it ends:
  - cancelled calls and abandoned streams are recorded as failed (`cancelled` or `abandoned`) with the last usage reported;
  - a stream its consumer closes after a complete stop is recorded as ok;
  - the provider's stream is closed before the event.
- The sync facade applies its timeouts on the loop, so a timed-out call has finished its cleanup before `TimeoutError` is raised. A `TimeoutError` raised by the call itself passes through unchanged. Closing the facade's loop cancels pending calls and finalises suspended async generators, and every call it could not finish fails with `FacadeError`, so no caller is left waiting. Closing is refused from the loop's own thread.
- The in-memory transcript store refuses an append that would leave the session unloadable, such as a compaction point replacing later entries. The transcript store conformance suite requires this of every store.
- Tool arguments and results in events are always treated as tool content under the capture policy, whatever kind the emitter labelled them.
- `TaskBinding.request` validates the request and refuses an explicit `max_output_tokens` above the model's output limit.
- The recorded-response scrub check also refuses IPv6 addresses outside 2001:db8::/32 and any 12-digit number other than the documentation account id.

## [0.1.0a1] - 2026-11-04

Wave 1: the core contracts every later layer builds on.

### Added

- Core types (`conduit.core.types`, `conduit.core.streaming`):
  - messages and content blocks (text, image, tool use, tool result, cache breakpoint), tool specifications and the normalised response;
  - typed stream events, ending with a stop event that carries the call's final usage;
  - usage with input, output, cache-read and cache-write tokens kept separate and each required.
- The provider protocol (`conduit.core.provider`), async and streaming first, with a non-streaming call defined as the collected stream.
- The provider registry (`conduit.core.registry`), the only place provider clients are made. It validates settings, resolves secret references, refuses undeclared models and records every model call as an event with its usage.
- Typed settings (`conduit.core.settings`, `conduit.core.runtime`), buildable in code or from a mapping, with credentials only as `secret://` references, and environment and literal secret resolvers.
- The model catalogue (`conduit.core.catalogue`):
  - a versioned default for Anthropic, Amazon Bedrock (from the Bedrock model cards), OpenAI, X.AI, Gemini, Ollama and the stub;
  - product overlays that add, override or withdraw entries;
  - refusal of undeclared models.
- Product-declared task classes with capability floors, and residency policy, both enforced when assignments are resolved at start-up. A cross-region inference profile under an in-region policy is refused.
- Events (`conduit.core.events`), with fan-out to several sinks and a content-capture policy: identifiers, hashes, sizes and outcomes by default; prompt and tool content only when the product opts in.
- The transcript model (compaction points and skill-use markers) and protocols for the transcript store, token store, skill source and approval handler; in-memory transcript and token stores (`conduit.stores.memory`).
- The tool protocol, tool catalogue and per-task tool registries (`conduit.core.tools`).
- The sync facade (`conduit.core.facade`), running calls on a loop thread conduit owns, with timeouts, and refusing to run on that loop's own thread.
- A deterministic, scriptable stub provider (`conduit.providers.stub`), including reactive scripts that answer tool results and cache-token accounting. It is marked not for production.
- Recorded-response replay with a scrubbing check (`conduit.testing.replay`).
- Conformance suites as a pytest plugin (`conduit.testing.conformance`), starting with the transcript store suite.
- Tripwires: no provider client constructed outside the registry; no event carries content the capture policy does not allow.
- The core's main types, the registry, start-up and the sync facade are re-exported from the top-level `conduit` package.

### Changed

- The core install depends on pydantic (MIT), its only runtime dependency.

## [0.1.0a0] - 2026-11-04

Opening stamp of the 0.1.0 release branch: the scaffold, with no library behaviour yet.

### Added

- Repository scaffold: README, MIT licence, project working agreement (`CLAUDE.md`), changelog, `.gitattributes` and `.gitignore`.
- `pyproject.toml` (hatchling, Python 3.12 or later) with the version read from `src/conduit/_version.txt`, no runtime dependencies, and every planned extra declared empty: `bedrock`, `anthropic`, `openai`, `gemini`, `ollama`, `all-providers`, `local-embeddings`, `mcp`, `sql`, `konfig`, `warden`, `otel` and `cli`.
- The `conduit` package and its empty layers: `core`, `providers`, `embeddings` (with `local`), `agent`, `compaction`, `skills`, `mcp`, `stores` (with `sql`), `integrations` (`konfig`, `warden`, `otel`), `testing` and `cli`.
- Import-direction tripwires in `tests/tripwires/`: `conduit.core` imports no other conduit package, each optional third-party library is imported only inside the layer of its extra, and nothing outside `conduit.cli` imports it.
- CI: Ruff, `mypy --strict`, pytest on Linux, macOS and Windows for Python 3.12 and 3.13, a distribution build, and the licence audit.
- `scripts/stamp_version.py`, which stamps a version only on its own `release/vX.Y.Z` branch, and `scripts/licence_audit.py`, the licence policy (no strong copyleft; weak copyleft only as a named exception) for the core and for each extra.
- `dev/worktree.json`, the worktree recipe for the workstation setup script.
- Design documents: `docs/design/architecture.md` and `docs/design/stack.md`.
