import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxProvider, InMemoryModelsStore } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from "vitest";
import { createAsyncUpgradeExtension } from "../../../extensions/async-upgrade/index.ts";
import { createLlmFallbackExtension } from "../../../extensions/llm-fallback/index.ts";
import { OPENROUTER_FREE_PROVIDER_ID } from "../../../extensions/openrouter-free/catalog.ts";
import { createUsageTrackerExtension, USAGE_REPORT_MESSAGE_TYPE } from "../../../extensions/usage-tracker/index.ts";
import {
	aggregateUsageRecords,
	formatRecentUsage,
	formatUsageReport,
	LlmUsageStore,
} from "../../../extensions/usage-tracker/store.ts";
import { classifyUsageError } from "../../../extensions/usage-tracker/types.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { ModelRuntime } from "../src/core/model-runtime.ts";
import { createAgentSession } from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

function makeTestUiContext(notifications: string[]) {
	return {
		select: async () => undefined,
		confirm: async () => false,
		input: async () => undefined,
		notify: (message: string) => {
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
	};
}

describe("Phase 8: usage-tracker store and aggregation", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-usage-store-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("persists monthly JSONL records, filters by date range, and aggregates by model and purpose", () => {
		expect(classifyUsageError("HTTP 429: Too Many Requests")).toBe("429");
		expect(classifyUsageError("HTTP 401: Invalid API key")).toBe("auth");
		expect(classifyUsageError("HTTP 404: Model not found")).toBe("not_found");
		expect(classifyUsageError("HTTP 503 overloaded_error")).toBe("5xx");

		const store = new LlmUsageStore(tempDir);
		store.append({
			timestamp: "2026-11-15T10:00:00.000Z",
			sessionId: "s-old",
			purpose: "main",
			provider: "xixiapi",
			model: "gpt-6.2-sol",
			api: "openai-responses",
			status: "ok",
			inputTokens: 1000,
			outputTokens: 500,
			cacheReadTokens: 0,
			cacheWriteTokens: 0,
			reasoningTokens: 0,
			totalTokens: 1500,
			costTotal: 0.02,
			durationMs: 1200,
		});
		store.append({
			timestamp: "2026-12-31T08:00:00.000Z",
			sessionId: "s-1",
			purpose: "main",
			provider: OPENROUTER_FREE_PROVIDER_ID,
			model: "flint:free",
			api: "openai-completions",
			status: "error",
			errorCategory: "429",
			errorMessage: "HTTP 429: Rate limit",
			inputTokens: 0,
			outputTokens: 0,
			cacheReadTokens: 0,
			cacheWriteTokens: 0,
			reasoningTokens: 0,
			totalTokens: 0,
			costTotal: 0,
			durationMs: 300,
		});
		store.append({
			timestamp: "2026-12-31T08:00:02.000Z",
			sessionId: "s-1",
			purpose: "knowledge-gaps:extract",
			provider: OPENROUTER_FREE_PROVIDER_ID,
			model: "flint:free",
			api: "openai-completions",
			status: "ok",
			inputTokens: 800,
			outputTokens: 200,
			cacheReadTokens: 0,
			cacheWriteTokens: 0,
			reasoningTokens: 0,
			totalTokens: 1000,
			costTotal: 0,
			durationMs: 900,
		});

		expect(store.listFiles()).toEqual(["2026-11.jsonl", "2026-12.jsonl"]);
		expect(store.readRecords()).toHaveLength(3);

		const decOnly = store.readRecords({ sinceMs: Date.parse("2026-12-01T00:00:00.000Z") });
		expect(decOnly).toHaveLength(2);

		const summary = aggregateUsageRecords(decOnly);
		expect(summary.total).toMatchObject({
			calls: 2,
			okCalls: 1,
			errorCalls: 1,
			rateLimitCalls: 1,
			totalTokens: 1000,
		});
		expect(summary.byModel[0]).toMatchObject({ key: "openrouter-free/flint:free", calls: 2, rateLimitCalls: 1 });
		expect(summary.errorBreakdown).toEqual({ "429": 1 });

		const report = formatUsageReport(decOnly, "最近 30 天", tempDir);
		expect(report).toContain("openrouter-free/flint:free");
		expect(report).toContain("429: 1");
		expect(report).toContain("knowledge-gaps:extract");

		const recent = formatRecentUsage(decOnly, 5);
		expect(recent).toContain("ERR(429)");
		expect(recent).toContain("knowledge-gaps:extract");
	});
});

describe("Phase 8: end-to-end /usage across main fallback and background extensions", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-usage-e2e-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("records main fallback failures, main successes, and background judge/upgrade calls for /usage", async () => {
		const usageDir = join(tempDir, "usage");
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [
				{ id: "flint-1:free", contextWindow: 128_000, maxTokens: 8192 },
				{ id: "flint-2:free", contextWindow: 128_000, maxTokens: 8192 },
			],
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384, reasoning: true }],
		});
		runtime.registerNativeProvider(freeFaux.provider);
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		const settledResults: unknown[] = [];
		let resolveUpgrade!: () => void;
		const upgradeDone = new Promise<void>((resolve) => {
			resolveUpgrade = resolve;
		});

		const fixedNow = () => new Date("2026-12-31T09:00:00.000Z");
		const extensionsResult = await createTestExtensionsResult(
			[
				createUsageTrackerExtension({ storageDir: usageDir, now: fixedNow }),
				createLlmFallbackExtension({
					configPath: join(tempDir, "missing.json"),
					env: {
						LLM_ROUTING_MODE: "tiered",
						LLM_SIMPLE_MODELS: "openrouter-free/*",
						LLM_STRONG_MODELS: "xixiapi/gpt-6.2-sol",
					},
				}),
				createAsyncUpgradeExtension({
					env: {
						ASYNC_UPGRADE_ENABLED: "true",
						ASYNC_UPGRADE_JUDGE_MODELS: "openrouter-free/*",
						ASYNC_UPGRADE_STRONG_MODEL: "xixiapi/gpt-6.2-sol",
					},
					now: fixedNow,
					onBackgroundSettled: (result) => {
						settledResults.push(result);
						if (settledResults.length >= 2) resolveUpgrade();
					},
				}),
			],
			tempDir,
		);

		freeFaux.setResponses([
			// Main attempt 1 fails with 429 on flint-1:free
			{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "HTTP 429: Too many requests" },
			// Main attempt 2 succeeds on flint-2:free
			fauxAssistantMessage("简单回答：用读写锁就行。"),
			// Background judge on flint-1:free
			fauxAssistantMessage(
				JSON.stringify({ needsUpgrade: true, reason: "缺少写饥饿分析", focusPoints: ["写饥饿"] }),
			),
		]);
		relayFaux.setResponses([fauxAssistantMessage("高并发写多读少场景下，读写锁会导致写线程饥饿，建议分片锁。")]);

		const notifications: string[] = [];
		const { session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader: createTestResourceLoader({ extensionsResult }),
			model: runtime.getModel("xixiapi", "gpt-6.2-sol"),
		});
		onTestFinished(() => session.dispose());
		await session.bindExtensions({ uiContext: makeTestUiContext(notifications) });
		await session.setModel(runtime.getModel("fallback", "auto")!);

		await session.prompt("高并发写多读少场景下应该用读写锁吗？");
		await upgradeDone;
		expect(settledResults.at(-1)).toMatchObject({ status: "upgraded" });

		// Verify JSONL persisted all 4 underlying LLM calls (2 main + 1 judge + 1 upgrade).
		const store = new LlmUsageStore(usageDir);
		const records = store.readRecords();
		expect(records).toHaveLength(4);
		expect(records.map((r) => `${r.purpose}:${r.provider}/${r.model}:${r.status}`)).toEqual([
			"main:openrouter-free/flint-1:free:error",
			"main:openrouter-free/flint-2:free:ok",
			"async-upgrade:judge:openrouter-free/flint-1:free:ok",
			"async-upgrade:upgrade:xixiapi/gpt-6.2-sol:ok",
		]);

		// Execute `/usage all` and `/usage recent 4`
		notifications.length = 0;
		const usageCmd = session.extensionRunner?.getCommand("usage");
		expect(usageCmd).toBeDefined();
		await usageCmd!.handler("all", session.extensionRunner!.createCommandContext());
		await usageCmd!.handler("recent 4", session.extensionRunner!.createCommandContext());

		expect(notifications[0]).toContain("总计: 4 次调用");
		expect(notifications[0]).toContain("429: 1");
		expect(notifications[0]).toContain("xixiapi/gpt-6.2-sol");
		expect(notifications[0]).toContain("async-upgrade:judge");
		expect(notifications[0]).toContain("async-upgrade:upgrade");
		expect(notifications[1]).toContain("最近 4 次底层 LLM 调用");
	});

	it("outputs /usage in print mode without UI and appends durable custom entries in tui/json modes", async () => {
		const usageDir = join(tempDir, "usage");
		const store = new LlmUsageStore(usageDir);
		store.append({
			timestamp: "2026-12-31T08:00:00.000Z",
			sessionId: "s-1",
			purpose: "main",
			provider: "xixiapi",
			model: "gpt-6.2-sol",
			api: "openai-responses",
			status: "ok",
			inputTokens: 120,
			outputTokens: 80,
			cacheReadTokens: 0,
			cacheWriteTokens: 0,
			reasoningTokens: 0,
			totalTokens: 200,
			costTotal: 0.002,
			durationMs: 500,
		});

		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const outputs: string[] = [];
		const fixedNow = () => new Date("2026-12-31T09:00:00.000Z");
		const extensionsResult = await createTestExtensionsResult(
			[
				createUsageTrackerExtension({
					storageDir: usageDir,
					now: fixedNow,
					writeOutput: (chunk) => outputs.push(chunk),
				}),
			],
			tempDir,
		);

		const { session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader: createTestResourceLoader({ extensionsResult }),
		});
		onTestFinished(() => session.dispose());

		// 1. Print mode (no UI): must write output rather than dropping via noOpUIContext.notify.
		await session.bindExtensions({ mode: "print" });
		await session.prompt("/usage all");
		expect(outputs).toHaveLength(1);
		expect(outputs[0]).toContain("总计: 1 次调用");
		expect(outputs[0]).toContain("xixiapi/gpt-6.2-sol");

		// 2. TUI mode: emits a displayable custom message (with message renderer), excluded from LLM context.
		const notifications: string[] = [];
		const messageEndRoles: string[] = [];
		const unsubscribeTui = session.subscribe((event) => {
			if (event.type === "message_end") {
				messageEndRoles.push(event.message.role);
			}
		});
		await session.bindExtensions({ uiContext: makeTestUiContext(notifications), mode: "tui" });
		expect(session.extensionRunner?.getMessageRenderer(USAGE_REPORT_MESSAGE_TYPE)).toBeDefined();
		await session.prompt("/usage all");
		unsubscribeTui();

		expect(messageEndRoles).toEqual(["custom"]);
		const customMessages = session.sessionManager
			.getEntries()
			.filter((entry) => entry.type === "custom_message" && entry.customType === USAGE_REPORT_MESSAGE_TYPE);
		expect(customMessages).toHaveLength(1);
		expect((customMessages[0] as { content?: string }).content).toContain("总计: 1 次调用");
		expect(notifications).toHaveLength(0);

		// Verify `context` hook strips `/usage` display messages before any LLM turn.
		const contextResult = await session.extensionRunner?.emitContext(
			session.sessionManager.buildSessionProjection().messages,
		);
		expect(contextResult).toEqual([]);

		// 3. RPC mode: emits both `message_end` (role="custom") and `notify` for external GUI/RPC clients.
		outputs.length = 0;
		notifications.length = 0;
		const rpcEvents: string[] = [];
		const unsubscribeRpc = session.subscribe((event) => {
			if (event.type === "message_end" && event.message.role === "custom") {
				rpcEvents.push(event.message.customType);
			}
		});
		await session.bindExtensions({ uiContext: makeTestUiContext(notifications), mode: "rpc" });
		await session.prompt("/usage path");
		unsubscribeRpc();
		expect(outputs).toHaveLength(0);
		expect(rpcEvents).toEqual([USAGE_REPORT_MESSAGE_TYPE]);
		expect(notifications).toHaveLength(1);
		expect(notifications[0]).toContain("用量目录:");
	});
});
