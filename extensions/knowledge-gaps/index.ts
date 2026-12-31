import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import { createTrackedCompleter, type UsagePurpose } from "../usage-tracker/types.ts";
import { generateGapAnalysisReport, selectAnalystModel } from "./analyzer.ts";
import {
	extractKnowledgeGaps,
	extractLatestTurn,
	resolveExtractorCandidates,
	type SimpleCompleter,
} from "./extractor.ts";
import { KnowledgeGapMarkdownStore } from "./store.ts";
import { type KnowledgeGapsConfig, loadKnowledgeGapsConfig } from "./types.ts";

export interface KnowledgeGapsExtensionOptions {
	storageDir?: string;
	extractorModels?: FallbackSourceSpec[];
	analystModels?: FallbackSourceSpec[];
	env?: Record<string, string | undefined>;
	now?: () => Date;
	complete?: SimpleCompleter;
	/** Optional callback invoked after each background extraction task settles (useful for tests). */
	onBackgroundSettled?: (result: { status: "saved" | "empty" | "error"; topics?: string[]; error?: string }) => void;
}

function appendSilentLog(storageDir: string, message: string): void {
	try {
		mkdirSync(storageDir, { recursive: true });
		appendFileSync(join(storageDir, ".extractor.log"), `[${new Date().toISOString()}] ${message}\n`, "utf8");
	} catch {
		// Never interrupt the user session for background log write failures.
	}
}

/**
 * Create the personal knowledge-gaps extension:
 * - On `agent_end`, silently runs an independent async LLM extraction (prioritizing `openrouter-free/*`)
 *   without blocking or polluting the main conversation, writing topic-split Markdown files + `INDEX.md`.
 * - Provides `/gaps` (list / topic / report), where `/gaps report` uses a GPT-6 analyst model.
 */
export function createKnowledgeGapsExtension(options: KnowledgeGapsExtensionOptions = {}): ExtensionFactory {
	return function knowledgeGapsExtension(pi: ExtensionAPI): void {
		const now = options.now ?? (() => new Date());
		let config: KnowledgeGapsConfig = loadKnowledgeGapsConfig({
			cwd: process.cwd(),
			env: options.env,
			storageDir: options.storageDir,
			extractorModels: options.extractorModels,
			analystModels: options.analystModels,
		});
		let store = new KnowledgeGapMarkdownStore(config.storageDir);
		const inFlight = new Set<AbortController>();

		const reloadConfigForCwd = (cwd: string): void => {
			const next = loadKnowledgeGapsConfig({
				cwd,
				env: options.env,
				storageDir: options.storageDir,
				extractorModels: options.extractorModels,
				analystModels: options.analystModels,
			});
			config = next;
			if (store.getStorageDir() !== next.storageDir) {
				store = new KnowledgeGapMarkdownStore(next.storageDir);
			}
		};

		const makeCompleter = (ctx: ExtensionContext, purpose: UsagePurpose): SimpleCompleter => {
			const base: SimpleCompleter =
				options.complete ??
				((model, context, streamOptions) => ctx.modelRegistry.streamSimple(model, context, streamOptions).result());
			return createTrackedCompleter(base, {
				events: pi.events,
				purpose,
				sessionId: ctx.sessionManager.getSessionId(),
				now,
			});
		};

		pi.on("session_start", (_event, ctx) => {
			reloadConfigForCwd(ctx.cwd);
		});

		pi.on("agent_end", (event, ctx) => {
			// Use the full session projection so turns that recovered via retry/fallback (`agent.continue()`)
			// still retain the originating user message alongside the final assistant response.
			const projected = ctx.sessionManager.buildSessionProjection().messages;
			const turn = extractLatestTurn(projected.length > 0 ? projected : event.messages);
			if (!turn) return;

			const candidates = resolveExtractorCandidates(
				ctx.modelRegistry.getAvailable(),
				config.extractorModels,
				config.maxExtractionCandidates,
			);
			if (candidates.length === 0) {
				appendSilentLog(store.getStorageDir(), "Skipped extraction: no available extractor models.");
				options.onBackgroundSettled?.({ status: "error", error: "No available extractor models" });
				return;
			}

			const controller = new AbortController();
			inFlight.add(controller);
			const sessionId = ctx.sessionManager.getSessionId();
			const existingTopics = store.listTopics().map((doc) => doc.topic);
			const complete = makeCompleter(ctx, "knowledge-gaps:extract");

			// Fire-and-forget: stay completely silent and never block the main conversation.
			void extractKnowledgeGaps({
				turn,
				existingTopics,
				candidates,
				complete,
				timeoutMs: config.extractionTimeoutMs,
				signal: controller.signal,
			})
				.then(async (extraction) => {
					if (extraction.error) {
						appendSilentLog(store.getStorageDir(), `Extraction failed: ${extraction.error}`);
						options.onBackgroundSettled?.({ status: "error", error: extraction.error });
						return;
					}
					if (extraction.gaps.length === 0) {
						options.onBackgroundSettled?.({ status: "empty" });
						return;
					}
					const saved = await store.upsertGaps(extraction.gaps, {
						sessionId,
						timestamp: now().toISOString(),
					});
					options.onBackgroundSettled?.({ status: "saved", topics: saved.updatedTopics });
				})
				.catch((error: unknown) => {
					const message = error instanceof Error ? error.message : String(error);
					appendSilentLog(store.getStorageDir(), `Unexpected extraction error: ${message}`);
					options.onBackgroundSettled?.({ status: "error", error: message });
				})
				.finally(() => {
					inFlight.delete(controller);
				});
		});

		pi.on("session_shutdown", () => {
			for (const controller of inFlight) {
				controller.abort();
			}
			inFlight.clear();
		});

		pi.registerCommand("gaps", {
			description: "View recorded knowledge gaps or generate a GPT-6 analysis report (list | topic <name> | report)",
			handler: async (args, ctx) => {
				reloadConfigForCwd(ctx.cwd);
				const trimmed = args.trim();
				const [subRaw, ...restParts] = trimmed.split(/\s+/);
				const sub = (subRaw || "list").toLowerCase();
				const rest = restParts.join(" ").trim();

				const docs = store.listTopics();

				if (sub === "report") {
					if (docs.length === 0) {
						ctx.ui.notify(`暂无已记录的知识盲区（目录：${store.getStorageDir()}）。`, "info");
						return;
					}
					const analyst = selectAnalystModel(ctx.modelRegistry.getAvailable(), config.analystModels, ctx.model);
					if (!analyst) {
						ctx.ui.notify("未找到可用的分析模型（请确认 GPT-6 中转站或模型凭证已配置）。", "error");
						return;
					}
					ctx.ui.notify(`正在使用 ${analyst.provider}/${analyst.id} 生成知识盲区深度分析报告...`, "info");
					try {
						const report = await generateGapAnalysisReport({
							docs,
							model: analyst,
							complete: makeCompleter(ctx, "knowledge-gaps:report"),
						});
						const reportPath = store.saveReport(report.markdown, now());
						ctx.ui.notify(`分析报告已生成（模型: ${report.modelKey}）：\n${reportPath}`, "info");
					} catch (error) {
						const message = error instanceof Error ? error.message : String(error);
						ctx.ui.notify(`生成分析报告失败：${message}`, "error");
					}
					return;
				}

				if (sub === "topic") {
					if (!rest) {
						ctx.ui.notify("用法：/gaps topic <主题名称>", "warning");
						return;
					}
					const needle = rest.toLowerCase();
					const matched = docs.find(
						(doc) => doc.topic.toLowerCase().includes(needle) || doc.slug.toLowerCase().includes(needle),
					);
					if (!matched) {
						ctx.ui.notify(`未找到匹配主题“${rest}”的盲区文档。`, "warning");
						return;
					}
					const lines = [`主题: ${matched.topic} (${matched.filePath})`];
					for (const [index, entry] of matched.entries.entries()) {
						lines.push(
							`  ${index + 1}. [${entry.gapType}] ${entry.gap} (频次=${entry.count}, 最近=${entry.lastSeen})`,
						);
					}
					ctx.ui.notify(lines.join("\n"), "info");
					return;
				}

				const totalEntries = docs.reduce((sum, doc) => sum + doc.entries.length, 0);
				const totalCount = docs.reduce((sum, doc) => sum + doc.entries.reduce((s, e) => s + e.count, 0), 0);
				const lines = [
					`知识盲区目录: ${store.getStorageDir()}`,
					`统计: ${docs.length} 个主题 / ${totalEntries} 条盲区 / 累计 ${totalCount} 次`,
				];
				if (docs.length === 0) {
					lines.push("（暂无记录。正常提问后会在后台静默自动抽取。）");
				} else {
					const sorted = [...docs].sort(
						(a, b) => b.entries.reduce((s, e) => s + e.count, 0) - a.entries.reduce((s, e) => s + e.count, 0),
					);
					lines.push("主题清单:");
					for (const doc of sorted) {
						const sum = doc.entries.reduce((acc, e) => acc + e.count, 0);
						lines.push(`  - ${doc.topic}: ${doc.entries.length} 条 / 频次 ${sum}`);
					}
					lines.push("提示: 使用 /gaps topic <主题> 查看详情，/gaps report 用 GPT-6 生成分析报告。");
				}
				ctx.ui.notify(lines.join("\n"), "info");
			},
		});
	};
}

export default createKnowledgeGapsExtension();
