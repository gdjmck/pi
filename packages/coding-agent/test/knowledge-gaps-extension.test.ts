import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxProvider, InMemoryModelsStore } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from "vitest";
import { generateGapAnalysisReport, selectAnalystModel } from "../../../extensions/knowledge-gaps/analyzer.ts";
import {
	extractKnowledgeGaps,
	extractLatestTurn,
	parseExtractionResponse,
	resolveExtractorCandidates,
} from "../../../extensions/knowledge-gaps/extractor.ts";
import { createKnowledgeGapsExtension } from "../../../extensions/knowledge-gaps/index.ts";
import {
	KnowledgeGapMarkdownStore,
	parseTopicMarkdown,
	renderTopicMarkdown,
	slugifyTopic,
} from "../../../extensions/knowledge-gaps/store.ts";
import { OPENROUTER_FREE_PROVIDER_ID } from "../../../extensions/openrouter-free/catalog.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { ModelRuntime } from "../src/core/model-runtime.ts";
import { createAgentSession } from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

describe("Phase 5: knowledge-gaps store", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-knowledge-gaps-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("splits gaps by topic into Markdown files, deduplicates by count, and maintains INDEX.md", async () => {
		const store = new KnowledgeGapMarkdownStore(tempDir);

		await store.upsertGaps(
			[
				{
					topic: "TypeScript 泛型",
					gap: "条件类型中的分布式分发规则",
					questionSummary: "为什么 T extends U 在联合类型上会被拆开计算？",
					tags: ["typescript", "type-system"],
					gapType: "概念不清",
				},
				{
					topic: "Docker 网络",
					gap: "bridge 与 host 网络模式差异",
					questionSummary: "容器里为什么连不上宿主机 localhost？",
					tags: ["docker", "network"],
					gapType: "排错卡壳",
				},
			],
			{ sessionId: "sess-1", timestamp: "2026-12-30T10:00:00.000Z" },
		);

		// Repeat the same TypeScript gap in a second session to verify merge + count increment.
		await store.upsertGaps(
			[
				{
					topic: "TypeScript 泛型",
					gap: "条件类型中的分布式分发规则",
					questionSummary: "如何用 [T] extends [U] 关闭联合类型分发？",
					tags: ["typescript", "generics"],
					gapType: "概念不清",
				},
			],
			{ sessionId: "sess-2", timestamp: "2026-12-30T11:00:00.000Z" },
		);

		const docs = store.listTopics();
		expect(docs).toHaveLength(2);

		const tsDoc = docs.find((d) => d.topic === "TypeScript 泛型")!;
		expect(tsDoc.entries).toHaveLength(1);
		expect(tsDoc.entries[0]).toMatchObject({
			gap: "条件类型中的分布式分发规则",
			gapType: "概念不清",
			count: 2,
			firstSeen: "2026-12-30T10:00:00.000Z",
			lastSeen: "2026-12-30T11:00:00.000Z",
			sessionIds: ["sess-1", "sess-2"],
			tags: ["typescript", "type-system", "generics"],
		});
		expect(tsDoc.entries[0].questionSummaries).toEqual([
			"为什么 T extends U 在联合类型上会被拆开计算？",
			"如何用 [T] extends [U] 关闭联合类型分发？",
		]);

		// Round-trip render -> parse keeps full fidelity.
		const reparsed = parseTopicMarkdown(renderTopicMarkdown(tsDoc), tsDoc.filePath);
		expect(reparsed.entries).toEqual(tsDoc.entries);

		const indexContent = readFileSync(join(tempDir, "INDEX.md"), "utf8");
		expect(indexContent).toContain("TypeScript 泛型");
		expect(indexContent).toContain("Docker 网络");
		expect(indexContent).toContain(`${slugifyTopic("TypeScript 泛型")}.md`);
		expect(indexContent).toContain("频次: 2");
	});
});

describe("Phase 5: extractor and GPT-6 analyzer", () => {
	it("parses fenced JSON extraction output and skips non-gap command turns", () => {
		const fenced = [
			"```json",
			JSON.stringify({
				hasGaps: true,
				gaps: [
					{
						topic: "Pi 架构",
						gap: "VirtualModel 路由与重试边界",
						questionSummary: "为什么 401 错误不进入 retry 路由？",
						tags: ["pi", "routing"],
						gapType: "概念不清",
					},
				],
			}),
			"```",
		].join("\n");
		expect(parseExtractionResponse(fenced)).toEqual([
			{
				topic: "Pi 架构",
				gap: "VirtualModel 路由与重试边界",
				questionSummary: "为什么 401 错误不进入 retry 路由？",
				tags: ["pi", "routing"],
				gapType: "概念不清",
			},
		]);

		expect(parseExtractionResponse('{"hasGaps": false, "gaps": []}')).toEqual([]);
		expect(
			extractLatestTurn([
				{ role: "user", content: "hi", timestamp: 1 },
				{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "boom" },
			]),
		).toBeUndefined();
	});

	it("prioritizes openrouter-free models for extraction and GPT-6 relay models for analysis", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const freeFaux = fauxProvider({
			provider: OPENROUTER_FREE_PROVIDER_ID,
			models: [
				{ id: "model-a:free", contextWindow: 128_000, maxTokens: 8192 },
				{ id: "model-b:free", contextWindow: 128_000, maxTokens: 8192 },
			],
		});
		const relayFaux = fauxProvider({
			provider: "xixiapi",
			models: [
				{ id: "gpt-6.2-sol", contextWindow: 128_000, maxTokens: 16_384 },
				{ id: "gpt-6-astra", contextWindow: 128_000, maxTokens: 16_384 },
			],
		});
		runtime.registerNativeProvider(freeFaux.provider);
		runtime.registerNativeProvider(relayFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		const available = await runtime.getAvailable();
		const extractorCandidates = resolveExtractorCandidates(
			available,
			[{ provider: "openrouter-free", model: "*" }],
			4,
		);
		expect(extractorCandidates.map((m) => `${m.provider}/${m.id}`)).toEqual([
			"openrouter-free/model-a:free",
			"openrouter-free/model-b:free",
		]);

		// Simulate 429 on first :free model -> automatic silent failover to second :free model.
		freeFaux.setResponses([
			{ ...fauxAssistantMessage(""), stopReason: "error", errorMessage: "HTTP 429: Rate limit" },
			fauxAssistantMessage(
				JSON.stringify({
					hasGaps: true,
					gaps: [
						{
							topic: "Git 工作流",
							gap: "rebase 与 merge 的历史差异",
							questionSummary: "什么时候该用 rebase 而不是 merge？",
							tags: ["git"],
							gapType: "概念不清",
						},
					],
				}),
			),
		]);

		const extracted = await extractKnowledgeGaps({
			turn: { userText: "什么时候该用 git rebase 而不是 merge？", assistantText: "rebase 会重写提交历史..." },
			existingTopics: [],
			candidates: extractorCandidates,
			complete: (model, context, opts) => runtime.completeSimple(model, context, opts),
			timeoutMs: 10_000,
		});
		expect(extracted.modelKey).toBe("openrouter-free/model-b:free");
		expect(extracted.gaps).toHaveLength(1);
		expect(extracted.gaps[0].topic).toBe("Git 工作流");

		// Analyst selection should prefer xixiapi/gpt-6.2-sol over gpt-6-astra and openrouter-free.
		const analyst = selectAnalystModel(available, []);
		expect(analyst).toMatchObject({ provider: "xixiapi", id: "gpt-6.2-sol" });

		relayFaux.setResponses([fauxAssistantMessage("# 知识盲区深度分析报告\n\n## 核心洞察\n- 建议补齐 Git 原理。")]);
		const report = await generateGapAnalysisReport({
			docs: [
				{
					topic: "Git 工作流",
					slug: "git-工作流",
					filePath: "/tmp/git.md",
					updatedAt: "2026-12-30T10:00:00.000Z",
					entries: [
						{
							id: "rebase-merge",
							topic: "Git 工作流",
							gap: "rebase 与 merge 的历史差异",
							gapType: "概念不清",
							tags: ["git"],
							count: 3,
							firstSeen: "2026-12-28T10:00:00.000Z",
							lastSeen: "2026-12-30T10:00:00.000Z",
							sessionIds: ["s1"],
							questionSummaries: ["什么时候该用 rebase？"],
						},
					],
				},
			],
			model: analyst!,
			complete: (model, context, opts) => runtime.completeSimple(model, context, opts),
		});
		expect(report.modelKey).toBe("xixiapi/gpt-6.2-sol");
		expect(report.markdown).toContain('analystModel: "xixiapi/gpt-6.2-sol"');
		expect(report.markdown).toContain("知识盲区深度分析报告");
	});
});

describe("Phase 5: end-to-end silent background extraction + GPT-6 report", () => {
	let tempDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-knowledge-gaps-e2e-"));
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("silently extracts knowledge gaps in background without polluting transcript and generates GPT-6 report", async () => {
		const storageDir = join(tempDir, "gaps");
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
			models: [{ id: "flint-latest:free", contextWindow: 262_144, maxTokens: 16_384 }],
		});
		runtime.registerNativeProvider(relayFaux.provider);
		runtime.registerNativeProvider(freeFaux.provider);
		await runtime.refresh({ allowNetwork: false });

		let resolveBackground!: (result: { status: string; topics?: string[]; error?: string }) => void;
		const backgroundDone = new Promise<{ status: string; topics?: string[]; error?: string }>((resolve) => {
			resolveBackground = resolve;
		});

		const extensionsResult = await createTestExtensionsResult(
			[
				createKnowledgeGapsExtension({
					storageDir,
					now: () => new Date("2026-12-30T13:30:00.000Z"),
					onBackgroundSettled: (result) => resolveBackground(result),
				}),
			],
			tempDir,
		);

		relayFaux.setResponses([
			fauxAssistantMessage("SSE 是服务端向客户端单向推送事件流的 HTTP 协议。"),
			fauxAssistantMessage(
				"# 阶段性知识盲区分析报告\n\n## P0 优先补齐\n- 网络协议：深入理解 SSE 与 WebSocket 差异。",
			),
		]);
		freeFaux.setResponses([
			fauxAssistantMessage(
				JSON.stringify({
					hasGaps: true,
					gaps: [
						{
							topic: "网络协议",
							gap: "SSE 与 WebSocket 的本质区别",
							questionSummary: "为什么 LLM 流式输出大多用 SSE 而不是 WebSocket？",
							tags: ["http", "sse", "streaming"],
							gapType: "概念不清",
						},
					],
				}),
			),
		]);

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

		await session.prompt("为什么 LLM 流式输出大多用 SSE 而不是 WebSocket？");
		const settled = await backgroundDone;

		// Silent: zero UI notifications during normal Q&A; transcript contains only the main Q&A turn.
		expect(notifications).toEqual([]);
		expect(session.messages.filter((m) => m.role === "assistant")).toHaveLength(1);
		expect(settled).toEqual({ status: "saved", topics: ["网络协议"] });

		// Topic Markdown file + INDEX.md created cleanly.
		const topicFile = join(storageDir, `${slugifyTopic("网络协议")}.md`);
		expect(existsSync(topicFile)).toBe(true);
		expect(existsSync(join(storageDir, "INDEX.md"))).toBe(true);
		expect(readFileSync(topicFile, "utf8")).toContain("SSE 与 WebSocket 的本质区别");

		// Trigger `/gaps report` via extension command -> uses GPT-6 and writes report Markdown.
		const gapsCmd = session.extensionRunner?.getCommand("gaps");
		expect(gapsCmd).toBeDefined();
		await gapsCmd!.handler("report", session.extensionRunner!.createCommandContext());

		const reportsDir = join(storageDir, "reports");
		const reportFiles = readdirSync(reportsDir).filter((name) => name.endsWith(".md"));
		expect(reportFiles).toHaveLength(1);
		const reportContent = readFileSync(join(reportsDir, reportFiles[0]), "utf8");
		expect(reportContent).toContain('analystModel: "xixiapi/gpt-6.2-sol"');
		expect(reportContent).toContain("阶段性知识盲区分析报告");
		expect(notifications.some((msg) => msg.includes("xixiapi/gpt-6.2-sol"))).toBe(true);
	});
});
