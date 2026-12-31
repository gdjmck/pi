import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxProvider, fauxToolCall, InMemoryModelsStore } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from "vitest";
import {
	extractCompletedTurnWithTools,
	isAlreadyStrongModel,
	parseJudgeVerdict,
} from "../../../extensions/async-upgrade/evaluator.ts";
import { createAsyncUpgradeExtension } from "../../../extensions/async-upgrade/index.ts";
import { loadFallbackConfig } from "../../../extensions/llm-fallback/config.ts";
import { createLlmFallbackExtension } from "../../../extensions/llm-fallback/index.ts";
import { FallbackRouter } from "../../../extensions/llm-fallback/router.ts";
import { OPENROUTER_FREE_PROVIDER_ID } from "../../../extensions/openrouter-free/catalog.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { ModelRuntime } from "../src/core/model-runtime.ts";
import { createAgentSession } from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

function makeTestUiContext(statuses: Array<{ key: string; text: string | undefined }>, notifications: string[]) {
	return {
		select: async () => undefined,
		confirm: async () => false,
		input: async () => undefined,
		notify: (message: string) => {
			notifications.push(message);
		},
		onTerminalInput: () => () => {},
		setStatus: (key: string, text: string | undefined) => {
			statuses.push({ key, text });
		},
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

describe("Phase 7: tiered routing + async post-turn GPT-6 upgrade", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-async-upgrade-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("routes simple turns to free pool and high-thinking or #deep turns to strong pool", async () => {
		const loaded = loadFallbackConfig({
			configPath: join(tempDir, "missing.json"),
			env: {
				LLM_ROUTING_MODE: "tiered",
				LLM_SIMPLE_MODELS: "openrouter-free/*",
				LLM_STRONG_MODELS: "xixiapi/gpt-6.2-sol",
			},
		});
		expect(loaded.config.routing?.mode).toBe("tiered");

		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [{ id: "flint:free", contextWindow: 128_000, maxTokens: 8192 }],
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384, reasoning: true }],
		});
		runtime.registerNativeProvider(freeFaux.provider);
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });
		const available = await runtime.getAvailable();

		const router = new FallbackRouter(loaded.config);
		const virtual = { ...available[0], provider: "fallback", id: "auto", api: "pi-virtual" };

		// Default simple prompt -> free pool
		const simple = router.selectForRequest(
			{
				model: virtual,
				thinkingLevel: "low",
				reason: "user",
				messages: [{ role: "user", content: "git 怎么撤销最近一次提交？", timestamp: 1 }],
			},
			available,
		);
		expect(simple.key).toBe("openrouter-free/flint:free");

		// #deep prefix -> strong pool
		const deepPrefix = router.selectForRequest(
			{
				model: virtual,
				thinkingLevel: "low",
				reason: "user",
				messages: [{ role: "user", content: "#deep 帮我分析这个分布式锁死锁原因", timestamp: 2 }],
			},
			available,
		);
		expect(deepPrefix.key).toBe("xixiapi/gpt-6.2-sol");

		// thinkingLevel=high -> strong pool
		const highThinking = router.selectForRequest(
			{
				model: virtual,
				thinkingLevel: "high",
				reason: "user",
				messages: [{ role: "user", content: "设计一个多租户隔离架构", timestamp: 3 }],
			},
			available,
		);
		expect(highThinking.key).toBe("xixiapi/gpt-6.2-sol");
	});

	it("parses judge verdict and identifies already-strong models", () => {
		expect(
			parseJudgeVerdict(
				'```json\n{"needsUpgrade": true, "reason": "遗漏并发边界", "focusPoints": ["CAS重试"]}\n```',
			),
		).toEqual({
			needsUpgrade: true,
			reason: "遗漏并发边界",
			focusPoints: ["CAS重试"],
		});
		expect(isAlreadyStrongModel("xixiapi", "gpt-6.2-sol", [])).toBe(true);
		expect(isAlreadyStrongModel(OPENROUTER_FREE_PROVIDER_ID, "flint:free", [])).toBe(false);
		expect(
			extractCompletedTurnWithTools(
				[{ role: "user", content: "ok", timestamp: 1 }, fauxAssistantMessage("done")],
				6,
			),
		).toBeUndefined();
	});

	it("end-to-end: evaluates after simple model finishes tools, upgrades via GPT-6, and delivers on next turn", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [{ id: "flint:free", contextWindow: 262_144, maxTokens: 16_384 }],
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384, reasoning: true }],
		});
		runtime.registerNativeProvider(freeFaux.provider);
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		const settledQueue: Array<{ status: string; strongModelKey?: string; reason?: string }> = [];
		let resolveBg1!: () => void;
		const bg1Done = new Promise<void>((resolve) => {
			resolveBg1 = resolve;
		});
		let resolveBg2!: () => void;
		const bg2Done = new Promise<void>((resolve) => {
			resolveBg2 = resolve;
		});

		const extensionsResult = await createTestExtensionsResult(
			[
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
					now: () => new Date("2026-12-31T03:25:00.000Z"),
					onBackgroundSettled: (result) => {
						settledQueue.push(result);
						if (settledQueue.length === 1) resolveBg1();
						if (settledQueue.length === 2) resolveBg2();
					},
				}),
				(pi) => {
					pi.registerTool({
						name: "lookup_metric",
						label: "Lookup Metric",
						description: "Read a diagnostic metric",
						parameters: Type.Object({ name: Type.String() }),
						async execute(_id, params) {
							return { content: [{ type: "text", text: `${params.name}=99.4%` }], details: {} };
						},
					});
				},
			],
			tempDir,
		);

		let turn2SawUpgradeInContext = false;
		freeFaux.setResponses([
			// Turn 1 step 1: simple model invokes a tool
			fauxAssistantMessage([fauxToolCall("lookup_metric", { name: "lock_contention" })]),
			// Turn 1 step 2: simple model gives shallow final answer after tool completes
			fauxAssistantMessage("看起来锁竞争有点高，加个缓存试试。"),
			// Background judge (openrouter-free) decides Turn 1 needs GPT-6 upgrade
			fauxAssistantMessage(
				JSON.stringify({
					needsUpgrade: true,
					reason: "初版回答过于笼统，未结合 99.4% 锁竞争指标做根因分析",
					focusPoints: ["拆解高锁竞争根因", "给出无锁/分段锁方案"],
				}),
			),
			// Turn 2: simple model answers user's next question and should see GPT-6's upgrade in context
			(context) => {
				const serialized = context.messages
					.map((m) => (typeof m.content === "string" ? m.content : JSON.stringify(m.content)))
					.join("\n");
				turn2SawUpgradeInContext = serialized.includes("采用分段锁或原子 CAS");
				return fauxAssistantMessage("好的，关于日志采样率，建议先按 10% 采样。");
			},
			// Background judge for Turn 2: satisfied, no upgrade needed
			fauxAssistantMessage(JSON.stringify({ needsUpgrade: false, reason: "回答准确完整", focusPoints: [] })),
		]);

		// GPT-6 produces the tool-free deep upgrade for Turn 1
		relayFaux.setResponses([
			fauxAssistantMessage(
				"99.4% 锁竞争说明热路径存在全局互斥瓶颈，应采用分段锁或原子 CAS 消除临界区，而非盲目加缓存。",
			),
		]);

		const statuses: Array<{ key: string; text: string | undefined }> = [];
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
		await session.bindExtensions({ uiContext: makeTestUiContext(statuses, notifications) });
		await session.setModel(runtime.getModel("fallback", "auto")!);

		// Turn 1: simple model handles tool + answer; background judge triggers GPT-6 upgrade.
		await session.prompt("线上 lock_contention 指标异常，帮我查一下并给优化建议");
		await bg1Done;

		expect(settledQueue[0]).toMatchObject({
			status: "upgraded",
			strongModelKey: "xixiapi/gpt-6.2-sol",
		});
		expect(statuses.some((s) => s.key === "async-upgrade" && s.text?.includes("GPT-6"))).toBe(true);

		// Turn 2: user asks next question -> Turn 1 GPT-6 upgrade is displayed & injected first, then simple model replies.
		await session.prompt("顺便问下日志采样率一般设多少合适？");
		await bg2Done;

		expect(turn2SawUpgradeInContext).toBe(true);
		const upgradeCustomMsg = session.messages.find((m) => m.role === "custom" && m.customType === "async-upgrade");
		expect(upgradeCustomMsg).toBeDefined();
		expect(upgradeCustomMsg && "display" in upgradeCustomMsg ? upgradeCustomMsg.display : false).toBe(true);
		expect(settledQueue[1]).toMatchObject({ status: "satisfied" });
		// Status cleared after delivery
		expect(statuses.at(-1)).toEqual({ key: "async-upgrade", text: undefined });
	});

	it("skips evaluation when a turn was already answered by the strong model (#deep)", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [{ id: "flint:free", contextWindow: 262_144, maxTokens: 16_384 }],
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384, reasoning: true }],
		});
		runtime.registerNativeProvider(freeFaux.provider);
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		const settled: Array<{ status: string; reason?: string }> = [];
		const extensionsResult = await createTestExtensionsResult(
			[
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
						ASYNC_UPGRADE_STRONG_MODEL: "xixiapi/gpt-6.2-sol",
					},
					onBackgroundSettled: (result) => settled.push(result),
				}),
			],
			tempDir,
		);

		relayFaux.setResponses([fauxAssistantMessage("这是 GPT-6 直接给出的深度架构分析。")]);

		const { session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader: createTestResourceLoader({ extensionsResult }),
			model: runtime.getModel("xixiapi", "gpt-6.2-sol"),
		});
		onTestFinished(() => session.dispose());
		await session.setModel(runtime.getModel("fallback", "auto")!);

		await session.prompt("#deep 请帮我设计跨区域多活数据同步方案");
		expect(settled).toEqual([{ status: "skipped", reason: "already answered by strong model" }]);
	});
});
