import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxProvider, InMemoryModelsStore } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from "vitest";
import {
	buildRelayProviderConfig,
	discoverEnvRelays,
	loadDotEnvCascade,
	loadProjectDotEnv,
	parseDotEnv,
} from "../../../extensions/env-models/env-config.ts";
import { loadFallbackConfig, parseFallbackModelsEnv } from "../../../extensions/llm-fallback/config.ts";
import { createLlmFallbackExtension } from "../../../extensions/llm-fallback/index.ts";
import { classifyFallbackError, FallbackRouter } from "../../../extensions/llm-fallback/router.ts";
import {
	isCacheStale,
	OPENROUTER_FREE_PROVIDER_ID,
	parseOpenRouterFreeModels,
	readFreeModelsCache,
	resolveRefreshIntervalMs,
	writeFreeModelsCache,
} from "../../../extensions/openrouter-free/catalog.ts";
import { createOpenRouterFreeExtension } from "../../../extensions/openrouter-free/index.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { ModelRuntime } from "../src/core/model-runtime.ts";
import { createAgentSession } from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

describe("Phase 1: env-models", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-env-models-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("parses .env files and preserves existing external environment variables", () => {
		const parsed = parseDotEnv(
			[
				"# comment",
				"OPENROUTER_API_KEY='sk-or-test'",
				'export RELAY_1_NAME="XixiAPI"',
				"EMPTY_VAL=",
				"RELAY_1_MODELS=gpt-6.2-sol,gpt-6-luna",
			].join("\n"),
		);
		expect(parsed).toEqual({
			OPENROUTER_API_KEY: "sk-or-test",
			RELAY_1_NAME: "XixiAPI",
			EMPTY_VAL: "",
			RELAY_1_MODELS: "gpt-6.2-sol,gpt-6-luna",
		});

		writeFileSync(
			join(tempDir, ".env"),
			"OPENROUTER_API_KEY=from-dotenv\nRELAY_1_API_KEY=relay-key\nRELAY_1_BASE_URL=https://xixiapi.io/v1\n",
			"utf8",
		);
		const targetEnv: Record<string, string | undefined> = {
			OPENROUTER_API_KEY: "already-set",
			RELAY_1_API_KEY: "",
		};
		const loaded = loadProjectDotEnv(tempDir, targetEnv);
		expect(loaded.found).toBe(true);
		expect(targetEnv.OPENROUTER_API_KEY).toBe("already-set");
		expect(targetEnv.RELAY_1_API_KEY).toBe("relay-key");
		expect(targetEnv.RELAY_1_BASE_URL).toBe("https://xixiapi.io/v1");
	});

	it("discovers active RELAY_N_* definitions and builds Pi ProviderConfig", () => {
		const relays = discoverEnvRelays({
			RELAY_1_ID: "xixiapi",
			RELAY_1_NAME: "XixiAPI",
			RELAY_1_API: "openai-responses",
			RELAY_1_BASE_URL: "https://xixiapi.io/v1/",
			RELAY_1_API_KEY: "sk-relay-1",
			RELAY_1_MODELS: "gpt-6.2-sol, gpt-6-luna",
			RELAY_1_HEADERS: '{"x-openai-actor-authorization":"local-image-extension"}',
			RELAY_1_REASONING: "true",
			// Incomplete relay should be skipped
			RELAY_2_ID: "incomplete",
			RELAY_2_BASE_URL: "https://example.com/v1",
		});

		expect(relays).toHaveLength(1);
		expect(relays[0]).toMatchObject({
			id: "xixiapi",
			api: "openai-responses",
			baseUrl: "https://xixiapi.io/v1",
			models: ["gpt-6.2-sol", "gpt-6-luna"],
			headers: { "x-openai-actor-authorization": "local-image-extension" },
			reasoning: true,
		});

		const providerConfig = buildRelayProviderConfig(relays[0]);
		expect(providerConfig.apiKey).toBe("$RELAY_1_API_KEY");
		expect(providerConfig.models?.map((m) => m.id)).toEqual(["gpt-6.2-sol", "gpt-6-luna"]);
	});

	it("cascades .env files with precedence external > cwd > agentDir > repoRoot", () => {
		const cwdDir = mkdtempSync(join(tempDir, "cwd-"));
		const agentDir = mkdtempSync(join(tempDir, "agent-"));
		const repoDir = mkdtempSync(join(tempDir, "repo-"));

		writeFileSync(join(cwdDir, ".env"), "SHARED=from-cwd\nCWD_ONLY=1\n", "utf8");
		writeFileSync(join(agentDir, ".env"), "SHARED=from-agent\nAGENT_ONLY=2\nFALLBACK_KEY=from-agent\n", "utf8");
		writeFileSync(join(repoDir, ".env"), "SHARED=from-repo\nFALLBACK_KEY=from-repo\nREPO_ONLY=3\n", "utf8");

		const targetEnv: Record<string, string | undefined> = { EXTERNAL: "keep" };
		const loaded = loadDotEnvCascade({ cwd: cwdDir, agentDir, repoRoot: repoDir, targetEnv });

		expect(loaded.filter((item) => item.found)).toHaveLength(3);
		expect(targetEnv).toEqual({
			EXTERNAL: "keep",
			SHARED: "from-cwd",
			CWD_ONLY: "1",
			AGENT_ONLY: "2",
			FALLBACK_KEY: "from-agent",
			REPO_ONLY: "3",
		});
	});
});

describe("Phase 2: openrouter-free", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-openrouter-free-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("filters only :free models that advertise tools support", () => {
		const models = parseOpenRouterFreeModels({
			data: [
				{
					id: "nvidia/nemotron-3.5-super-vl:free",
					name: "Nemotron Free",
					context_length: 1_000_000,
					top_provider: { max_completion_tokens: 32_768 },
					supported_parameters: ["tools", "reasoning"],
					architecture: { input_modalities: ["text", "image"] },
				},
				{
					id: "chat-only/model:free",
					name: "No Tools Free",
					context_length: 32_000,
					supported_parameters: ["temperature"],
				},
				{
					id: "anthropic/claude-sonnet-4-5",
					name: "Paid Model",
					context_length: 200_000,
					supported_parameters: ["tools"],
				},
			],
		});

		expect(models).toHaveLength(1);
		expect(models[0]).toMatchObject({
			id: "nvidia/nemotron-3.5-super-vl:free",
			name: "Nemotron Free",
			reasoning: true,
			input: ["text", "image"],
			contextWindow: 1_000_000,
			maxTokens: 32_768,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		});
	});

	it("persists cache and tracks hourly staleness", () => {
		const cachePath = join(tempDir, "cache.json");
		expect(readFreeModelsCache(cachePath)).toBeUndefined();
		expect(isCacheStale(undefined, 1000, 3_600_000)).toBe(true);

		writeFreeModelsCache(cachePath, {
			updatedAt: 10_000,
			baseUrl: "https://openrouter.ai/api/v1",
			models: [
				{
					type: "chat",
					id: "test/free-tool:free",
					name: "Test Free",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 128_000,
					maxTokens: 16_384,
				},
			],
		});

		const loaded = readFreeModelsCache(cachePath);
		expect(loaded?.models.map((m) => m.id)).toEqual(["test/free-tool:free"]);
		expect(isCacheStale(loaded, 10_000 + 30 * 60 * 1000, 60 * 60 * 1000)).toBe(false);
		expect(isCacheStale(loaded, 10_000 + 60 * 60 * 1000, 60 * 60 * 1000)).toBe(true);
		expect(resolveRefreshIntervalMs({ OPENROUTER_FREE_REFRESH_MINUTES: "60" })).toBe(3_600_000);
	});

	it("refreshes catalog via refreshModels and falls back to cache on network failure", async () => {
		const cachePath = join(tempDir, "openrouter-free-cache.json");
		let shouldFail = false;
		const mockFetch: typeof globalThis.fetch = async () => {
			if (shouldFail) throw new Error("network down");
			return new Response(
				JSON.stringify({
					data: [
						{
							id: "recursive/flint-v1.1:free",
							name: "Flint Free",
							context_length: 262_144,
							supported_parameters: ["tools"],
						},
					],
				}),
				{ status: 200, headers: { "content-type": "application/json" } },
			);
		};

		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const extensionsResult = await createTestExtensionsResult(
			[
				createOpenRouterFreeExtension({
					cachePath,
					fetchFn: mockFetch,
					refreshIntervalMs: 60 * 60 * 1000,
					now: () => 1_700_000_000_000,
				}),
			],
			tempDir,
		);
		const resourceLoader = createTestResourceLoader({ extensionsResult });
		const { session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader,
		});
		onTestFinished(() => session.dispose());

		await runtime.refresh({ providers: [OPENROUTER_FREE_PROVIDER_ID], allowNetwork: true });
		expect(runtime.getModels(OPENROUTER_FREE_PROVIDER_ID).map((m) => m.id)).toEqual(["recursive/flint-v1.1:free"]);
		expect(readFreeModelsCache(cachePath)?.models.map((m) => m.id)).toEqual(["recursive/flint-v1.1:free"]);

		// Subsequent network failure keeps cached catalog intact
		shouldFail = true;
		await runtime.refresh({ providers: [OPENROUTER_FREE_PROVIDER_ID], allowNetwork: true });
		expect(runtime.getModels(OPENROUTER_FREE_PROVIDER_ID).map((m) => m.id)).toEqual(["recursive/flint-v1.1:free"]);
	});
});

describe("Phase 4: llm-fallback", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-llm-fallback-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("parses LLM_FALLBACK_MODELS preserving nested slashes and :free tags", () => {
		const specs = parseFallbackModelsEnv(
			"xixiapi/gpt-6.2-sol, openrouter-free/nvidia/nemotron-3.5-super-vl:free, openrouter-free/*",
		);
		expect(specs).toEqual([
			{ provider: "xixiapi", model: "gpt-6.2-sol" },
			{ provider: "openrouter-free", model: "nvidia/nemotron-3.5-super-vl:free" },
			{ provider: "openrouter-free", model: "*" },
		]);
		expect(classifyFallbackError("HTTP 401: Invalid API key")).toBe("permanent");
		expect(classifyFallbackError("HTTP 429: Rate limit exceeded")).toBe("transient");
	});

	it("prefers fallback.json over LLM_FALLBACK_MODELS env", () => {
		const configPath = join(tempDir, "fallback.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				sources: [{ provider: "relay-a", model: "m1" }],
				cooldownMs: { transient: 5000, permanent: 60000 },
			}),
			"utf8",
		);
		const loaded = loadFallbackConfig({
			configPath,
			env: { LLM_FALLBACK_MODELS: "other/m2" },
		});
		expect(loaded.sourceLabel).toBe(configPath);
		expect(loaded.config.sources).toEqual([{ provider: "relay-a", model: "m1", thinkingLevel: undefined }]);
	});

	it("end-to-end: falls back from failing primary relay to secondary and dynamic wildcard pool", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});

		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [
				{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384 },
				{ id: "gpt-6-luna", contextWindow: 128_000, maxTokens: 16_384 },
			],
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [{ id: "recursive/flint-latest:free", contextWindow: 262_144, maxTokens: 16_384 }],
		});
		runtime.registerNativeProvider(relayFaux.provider);
		runtime.registerNativeProvider(freeFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		let clock = 1_000_000;
		const notifications: string[] = [];
		const extensionsResult = await createTestExtensionsResult(
			[
				createLlmFallbackExtension({
					env: { LLM_FALLBACK_MODELS: "xixiapi/gpt-6.2-sol,xixiapi/gpt-6-luna,openrouter-free/*" },
					configPath: join(tempDir, "nonexistent-fallback.json"),
					now: () => clock,
				}),
			],
			tempDir,
		);
		const resourceLoader = createTestResourceLoader({ extensionsResult });

		relayFaux.setResponses([
			{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "HTTP 401: Invalid API key" },
			{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "HTTP 429: Too many requests" },
		]);
		freeFaux.setResponses([
			fauxAssistantMessage("answered by free model"),
			fauxAssistantMessage("second turn stayed on healthy free model"),
		]);

		const { session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader,
			model: runtime.getModel("xixiapi", "gpt-6.2-sol"),
		});
		onTestFinished(() => session.dispose());
		await session.bindExtensions({
			uiContext: {
				select: async () => undefined,
				confirm: async () => false,
				input: async () => undefined,
				notify: (message) => {
					notifications.push(message);
				},
				onTerminalInput: () => () => {},
				setStatus: () => {},
				setWorkingMessage: () => {},
				setWorkingVisible: () => {},
				setWorkingIndicator: () => {},
				setHiddenThinkingLabel: () => {},
				setWidget: () => {},
				setFooter: () => {},
				setHeader: () => {},
				setTitle: () => {},
				custom: async () => undefined as never,
				pasteToEditor: () => {},
				setEditorText: () => {},
				getEditorText: () => "",
				editor: async () => undefined,
				setEditorComponent: () => {},
				getEditorComponent: () => undefined,
				addAutocompleteProvider: () => () => {},
				getToolsExpanded: () => false,
				setToolsExpanded: () => {},
				getAllThemes: () => [],
				getTheme: () => undefined,
				setTheme: () => ({ success: false }),
				theme: {} as never,
			},
		});

		const fallbackModel = runtime.getModel("fallback", "auto")!;
		expect(fallbackModel).toBeDefined();
		await session.setModel(fallbackModel);

		// Turn 1: primary 401 -> secondary 429 -> openrouter-free succeeds
		await session.prompt("hello");
		const firstAssistants = session.messages.filter((m) => m.role === "assistant");
		expect(firstAssistants).toHaveLength(1);
		expect(firstAssistants[0]).toMatchObject({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			model: "recursive/flint-latest:free",
			stopReason: "stop",
		});
		expect(
			notifications.some((msg) => msg.includes("xixiapi/gpt-6.2-sol") && msg.includes("xixiapi/gpt-6-luna")),
		).toBe(true);
		expect(
			notifications.some(
				(msg) => msg.includes("xixiapi/gpt-6-luna") && msg.includes("openrouter-free/recursive/flint-latest:free"),
			),
		).toBe(true);

		// Turn 2 (within cooldown): skips cooled-down xixiapi models directly to healthy free model
		clock += 30_000;
		await session.prompt("second question");
		const allAssistants = session.messages.filter((m) => m.role === "assistant");
		expect(allAssistants).toHaveLength(2);
		expect(allAssistants[1]).toMatchObject({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			model: "recursive/flint-latest:free",
			stopReason: "stop",
		});
	});

	it("reports cooldown status and resets cooldowns cleanly", () => {
		let clock = 1000;
		const router = new FallbackRouter(
			{
				virtualModel: { provider: "fallback", id: "auto", name: "Auto Fallback" },
				sources: [
					{ provider: "p", model: "a" },
					{ provider: "p", model: "b" },
				],
				cooldownMs: { transient: 10_000, permanent: 60_000 },
				preferPrimaryOnUserTurn: true,
			},
			() => clock,
		);
		const modelA = {
			id: "a",
			name: "A",
			api: "openai-completions",
			provider: "p",
			baseUrl: "https://example.com",
			reasoning: false,
			input: ["text"] as ("text" | "image")[],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		};
		const modelB = { ...modelA, id: "b", name: "B" };

		const failed = router.recordFailure(modelA, "HTTP 401: Unauthorized", [modelA, modelB]);
		expect(failed.kind).toBe("permanent");
		expect(failed.nextCandidate?.key).toBe("p/b");

		const status = router.getStatus([modelA, modelB]);
		expect(status[0]).toMatchObject({ key: "p/a", status: "cooldown", cooldownKind: "permanent" });
		expect(status[1]).toMatchObject({ key: "p/b", status: "ready" });

		router.resetCooldowns();
		expect(router.getStatus([modelA, modelB]).every((s) => s.status === "ready")).toBe(true);
		clock += 100_000;
	});
});
