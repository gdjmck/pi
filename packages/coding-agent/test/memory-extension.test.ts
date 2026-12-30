import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	fauxAssistantMessage,
	fauxProvider,
	fauxToolCall,
	getCurrentSystemPrompt,
	InMemoryModelsStore,
} from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from "vitest";
import { KnowledgeGapMarkdownStore } from "../../../extensions/knowledge-gaps/store.ts";
import { consolidateMemories } from "../../../extensions/memory/consolidator.ts";
import { parseMemoryExtractionResponse } from "../../../extensions/memory/extractor.ts";
import { createMemoryExtension } from "../../../extensions/memory/index.ts";
import { formatRecalledPromptSection, recallRelevantMemories } from "../../../extensions/memory/retriever.ts";
import { PersonalMemoryStore, parseMemoryMarkdown, renderMemoryMarkdown } from "../../../extensions/memory/store.ts";
import { loadMemoryConfig } from "../../../extensions/memory/types.ts";
import { OPENROUTER_FREE_PROVIDER_ID } from "../../../extensions/openrouter-free/catalog.ts";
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

describe("Phase 6: layered Markdown memory store", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-memory-store-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("supports add, dedupe, update, delete, round-trip parsing, and automatic overflow archival", async () => {
		const config = loadMemoryConfig({
			cwd: tempDir,
			storageDir: tempDir,
			maxMemoryEntries: 2,
		});
		const store = new PersonalMemoryStore(config);
		const scaffold = store.scaffoldDefaults();
		expect(scaffold.created).toHaveLength(3);
		expect(existsSync(store.getSoulPath())).toBe(true);

		const t1 = new Date("2026-12-30T10:00:00.000Z");
		const addRes = await store.applyActions(
			[
				{
					action: "add",
					layer: "user",
					category: "技术栈",
					content: "主要使用 TypeScript 和 Go",
					tags: ["ts", "go"],
				},
				{ action: "add", layer: "memory", category: "项目", content: "正在基于 Pi 改造个人助手", tags: ["pi"] },
				{ action: "add", layer: "memory", category: "决策", content: "记忆存储采用纯 Markdown", tags: ["memory"] },
			],
			{ source: "explicit", now: t1 },
		);
		expect(addRes.added).toHaveLength(3);
		const userId = addRes.added[0].id;

		// Update conflict in USER.md (Go -> Rust)
		const t2 = new Date("2026-12-30T11:00:00.000Z");
		const updateRes = await store.applyActions(
			[{ action: "update", id: userId, content: "后端已切换到 Rust，不再使用 Go", tags: ["rust"] }],
			{ source: "auto", now: t2 },
		);
		expect(updateRes.updated).toHaveLength(1);
		expect(store.readUserEntries()[0].content).toContain("Rust");

		// Adding a 3rd entry to MEMORY.md (cap=2) archives the oldest item into episodes/2026-12.md.
		const t3 = new Date("2026-12-30T12:00:00.000Z");
		const overflowRes = await store.applyActions(
			[{ action: "add", layer: "memory", category: "目标", content: "下周完成个人助手上线", tags: ["roadmap"] }],
			{ source: "auto", now: t3 },
		);
		expect(overflowRes.archived).toHaveLength(1);
		expect(store.readMemoryEntries()).toHaveLength(2);
		expect(store.readEpisodeEntries()).toHaveLength(1);

		// Round-trip render/parse fidelity
		const rendered = renderMemoryMarkdown("User Profile", "desc", store.readUserEntries());
		expect(parseMemoryMarkdown(rendered, "user")).toEqual(store.readUserEntries());

		// Delete by id
		const delRes = await store.applyActions([{ action: "delete", id: userId }], { source: "explicit", now: t3 });
		expect(delRes.deletedIds).toEqual([userId]);
		expect(store.readUserEntries()).toHaveLength(0);
	});

	it("recalls relevant episodes and recurring knowledge gaps for bilingual queries", async () => {
		const memoryDir = join(tempDir, "memory");
		const gapsDir = join(tempDir, "gaps");
		const config = loadMemoryConfig({ cwd: tempDir, storageDir: memoryDir, knowledgeGapsDir: gapsDir });
		const store = new PersonalMemoryStore(config);
		await store.applyActions(
			[
				{
					action: "add",
					layer: "episode",
					category: "排错",
					content: "上次在 macOS 上通过配置 Docker bridge 网络解决了容器访问宿主机问题",
					tags: ["docker", "network"],
				},
				{
					action: "add",
					layer: "episode",
					category: "生活",
					content: "周末计划去杭州旅行",
					tags: ["travel"],
				},
			],
			{ source: "auto", now: new Date("2026-12-30T10:00:00.000Z") },
		);

		const gapStore = new KnowledgeGapMarkdownStore(gapsDir);
		await gapStore.upsertGaps(
			[
				{
					topic: "Docker 网络",
					gap: "bridge 与 host 网络模式差异",
					questionSummary: "为什么容器里连不上宿主机 localhost？",
					tags: ["docker", "network"],
					gapType: "排错卡壳",
				},
			],
			{ sessionId: "s1", timestamp: "2026-12-30T09:00:00.000Z" },
		);

		const recalled = recallRelevantMemories({
			query: "Docker 网络桥接模式怎么配？",
			episodes: store.readEpisodeEntries(),
			knowledgeGapsDir: gapsDir,
			maxItems: 5,
		});
		expect(recalled.length).toBe(2);
		expect(recalled.some((r) => r.source === "episode" && r.text.includes("Docker bridge"))).toBe(true);
		expect(recalled.some((r) => r.source === "knowledge-gap" && r.text.includes("bridge 与 host"))).toBe(true);
		expect(recalled.some((r) => r.text.includes("杭州"))).toBe(false);

		const section = formatRecalledPromptSection(recalled);
		expect(section).toContain("<recalled_memory>");
		expect(section).toContain("Docker bridge");
	});
});

describe("Phase 6: extractor, consolidator, and cross-session e2e", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-memory-e2e-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("parses add/update/delete JSON actions and consolidates via GPT-6", async () => {
		const actions = parseMemoryExtractionResponse(
			[
				"```json",
				JSON.stringify({
					actions: [
						{
							action: "add",
							layer: "user",
							category: "风格",
							content: "先给结论再给最小代码示例",
							tags: ["style"],
						},
						{ action: "update", id: "u-11111111", content: "主力语言为 TypeScript 和 Rust" },
						{ action: "delete", id: "m-22222222" },
					],
				}),
				"```",
			].join("\n"),
		);
		expect(actions).toHaveLength(3);
		expect(actions[0]).toMatchObject({ action: "add", layer: "user" });
		expect(actions[1]).toMatchObject({ action: "update", id: "u-11111111" });
		expect(actions[2]).toEqual({ action: "delete", id: "m-22222222" });

		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384 }],
		});
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		relayFaux.setResponses([
			fauxAssistantMessage(
				JSON.stringify({
					user: [
						{ id: "u-1", category: "技术栈", content: "主力语言为 TypeScript 和 Rust", tags: ["ts", "rust"] },
					],
					memory: [{ id: "m-1", category: "项目", content: "基于 Pi 开发个人助理", tags: ["pi"] }],
					archive: [{ category: "已完成", content: "完成 Phase 1~5 开发", tags: ["milestone"] }],
					summary: "合并技术栈冲突并将已完成里程碑归档",
				}),
			),
		]);

		const consolidated = await consolidateMemories({
			userEntries: [
				{
					id: "u-1",
					layer: "user",
					category: "技术栈",
					content: "主力语言为 TypeScript 和 Go",
					tags: ["ts", "go"],
					createdAt: "2026-12-01T00:00:00.000Z",
					updatedAt: "2026-12-01T00:00:00.000Z",
					source: "auto",
				},
			],
			memoryEntries: [
				{
					id: "m-1",
					layer: "memory",
					category: "项目",
					content: "基于 Pi 开发个人助理",
					tags: ["pi"],
					createdAt: "2026-12-20T00:00:00.000Z",
					updatedAt: "2026-12-30T00:00:00.000Z",
					source: "auto",
				},
			],
			model: runtime.getModel("xixiapi", "gpt-6.2-sol")!,
			complete: (model, context, opts) => runtime.completeSimple(model, context, opts),
		});
		expect(consolidated.modelKey).toBe("xixiapi/gpt-6.2-sol");
		expect(consolidated.userEntries[0].content).toBe("主力语言为 TypeScript 和 Rust");
		expect(consolidated.archivedEntries).toHaveLength(1);
	});

	it("carries memory across sessions: explicit remember tool + silent extraction -> injected into a fresh session", async () => {
		const memoryDir = join(tempDir, "memory");
		const gapsDir = join(tempDir, "gaps");
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384 }],
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [
				{ id: "flint-1:free", contextWindow: 262_144, maxTokens: 16_384 },
				{ id: "flint-2:free", contextWindow: 262_144, maxTokens: 16_384 },
			],
		});
		runtime.registerNativeProvider(relayFaux.provider);
		runtime.registerNativeProvider(freeFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		// Pre-create SOUL.md so session 2 verifies SOUL + USER + MEMORY injection together.
		const config = loadMemoryConfig({ cwd: tempDir, storageDir: memoryDir, knowledgeGapsDir: gapsDir });
		new PersonalMemoryStore(config).scaffoldDefaults();
		writeFileSync(join(memoryDir, "SOUL.md"), "# Soul\n- 保持极简直接的工程师口吻。\n", "utf8");

		let resolveBg1!: (res: { status: string; added?: number }) => void;
		const bg1Done = new Promise<{ status: string; added?: number }>((resolve) => {
			resolveBg1 = resolve;
		});

		const ext1 = await createTestExtensionsResult(
			[
				createMemoryExtension({
					storageDir: memoryDir,
					knowledgeGapsDir: gapsDir,
					now: () => new Date("2026-12-31T03:00:00.000Z"),
					onBackgroundSettled: (res) => resolveBg1(res),
				}),
			],
			tempDir,
		);

		// Session 1: model invokes explicit `remember` tool, then responds.
		relayFaux.setResponses([
			fauxAssistantMessage([
				fauxToolCall("remember", {
					layer: "user",
					category: "回答风格",
					content: "回答技术问题先给结论，再给最小代码示例",
					tags: ["style"],
				}),
			]),
			fauxAssistantMessage("已记住你的偏好。"),
		]);
		// Background extraction hits 429 on first :free model, succeeds on second and records active project.
		freeFaux.setResponses([
			{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "HTTP 429: Rate limit" },
			fauxAssistantMessage(
				JSON.stringify({
					actions: [
						{
							action: "add",
							layer: "memory",
							category: "活跃项目",
							content: "正在开发基于 Pi 的个人助理",
							tags: ["pi", "assistant"],
						},
					],
				}),
			),
		]);

		const notifications1: string[] = [];
		const { session: session1 } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader: createTestResourceLoader({ extensionsResult: ext1 }),
			model: runtime.getModel("xixiapi", "gpt-6.2-sol"),
		});
		onTestFinished(() => session1.dispose());
		await session1.bindExtensions({ uiContext: makeTestUiContext(notifications1) });

		await session1.prompt("记住：回答技术问题先给结论再给最小代码示例。另外我现在在基于 Pi 开发个人助理。");
		const bgResult = await bg1Done;
		expect(bgResult).toMatchObject({ status: "updated", added: 1 });
		expect(notifications1).toEqual([]);
		expect(readFileSync(join(memoryDir, "USER.md"), "utf8")).toContain("先给结论，再给最小代码示例");
		expect(readFileSync(join(memoryDir, "MEMORY.md"), "utf8")).toContain("正在开发基于 Pi 的个人助理");

		// Session 2: completely fresh session should automatically receive SOUL + USER + MEMORY in system prompt.
		let capturedSystemPrompt = "";
		relayFaux.setResponses([
			(context) => {
				capturedSystemPrompt = getCurrentSystemPrompt(context.messages) ?? "";
				return fauxAssistantMessage("好的，先给结论...");
			},
		]);
		freeFaux.setResponses([fauxAssistantMessage('{"actions": []}')]);

		let resolveBg2!: () => void;
		const bg2Done = new Promise<void>((resolve) => {
			resolveBg2 = resolve;
		});
		const ext2 = await createTestExtensionsResult(
			[
				createMemoryExtension({
					storageDir: memoryDir,
					knowledgeGapsDir: gapsDir,
					now: () => new Date("2026-12-31T04:00:00.000Z"),
					onBackgroundSettled: () => resolveBg2(),
				}),
			],
			tempDir,
		);

		const { session: session2 } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			modelRuntime: runtime,
			sessionManager: SessionManager.inMemory(tempDir),
			resourceLoader: createTestResourceLoader({ extensionsResult: ext2 }),
			model: runtime.getModel("xixiapi", "gpt-6.2-sol"),
		});
		onTestFinished(() => session2.dispose());

		await session2.prompt("帮我设计一个任务队列");
		await bg2Done;

		expect(capturedSystemPrompt).toContain("<personal_memory>");
		expect(capturedSystemPrompt).toContain("保持极简直接的工程师口吻");
		expect(capturedSystemPrompt).toContain("先给结论，再给最小代码示例");
		expect(capturedSystemPrompt).toContain("正在开发基于 Pi 的个人助理");
	});
});
