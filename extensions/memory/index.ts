import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { selectAnalystModel } from "../knowledge-gaps/analyzer.ts";
import { extractLatestTurn, resolveExtractorCandidates, type SimpleCompleter } from "../knowledge-gaps/extractor.ts";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import { createTrackedCompleter, type UsagePurpose } from "../usage-tracker/types.ts";
import { consolidateMemories } from "./consolidator.ts";
import { extractMemoryActions } from "./extractor.ts";
import { formatRecalledPromptSection, recallRelevantMemories } from "./retriever.ts";
import { PersonalMemoryStore } from "./store.ts";
import {
	loadMemoryConfig,
	type MemoryAction,
	type MemoryConfig,
	type MemoryLayer,
	normalizeMemoryLayer,
} from "./types.ts";

interface RememberToolDetails {
	ok: boolean;
	id?: string;
	layer?: MemoryLayer;
}

export interface MemoryExtensionOptions {
	storageDir?: string;
	knowledgeGapsDir?: string;
	extractorModels?: FallbackSourceSpec[];
	consolidatorModels?: FallbackSourceSpec[];
	maxMemoryEntries?: number;
	env?: Record<string, string | undefined>;
	now?: () => Date;
	complete?: SimpleCompleter;
	/** Optional callback invoked after each silent background memory extraction settles (useful for tests). */
	onBackgroundSettled?: (result: {
		status: "updated" | "noop" | "error";
		added?: number;
		updated?: number;
		deleted?: number;
		error?: string;
	}) => void;
}

const RememberParams = Type.Object({
	layer: Type.Union([Type.Literal("user"), Type.Literal("memory"), Type.Literal("episode")], {
		description:
			"Memory layer: 'user' for profile/tech stack/preferences, 'memory' for active facts/decisions/projects, 'episode' for archived milestones.",
	}),
	category: Type.String({ description: "Short category label, e.g. '技术栈', '沟通偏好', '活跃项目', '决策'." }),
	content: Type.String({ description: "Concise, self-contained memory statement." }),
	tags: Type.Optional(Type.Array(Type.String(), { description: "Optional search tags." })),
	updateId: Type.Optional(
		Type.String({ description: "Existing memory id (e.g. 'u-12345678') when updating/replacing an old memory." }),
	),
});

const ForgetParams = Type.Object({
	id: Type.Optional(Type.String({ description: "Exact memory id to delete (e.g. 'u-12345678' or 'm-abcdef12')." })),
	keyword: Type.Optional(
		Type.String({ description: "Substring keyword to match and delete when exact id is unknown." }),
	),
});

function appendSilentLog(storageDir: string, message: string): void {
	try {
		mkdirSync(storageDir, { recursive: true });
		appendFileSync(join(storageDir, ".extractor.log"), `[${new Date().toISOString()}] ${message}\n`, "utf8");
	} catch {
		// Background log failures must never disrupt the user session.
	}
}

/**
 * Create the cross-session personal memory extension:
 * - Injects `SOUL.md` + `USER.md` + `MEMORY.md` and on-demand recalled `episodes/` + `knowledge-gaps`
 *   into named prompt sections on `before_agent_start`.
 * - Registers explicit `remember` and `forget` tools for user-directed updates.
 * - Silently extracts long-term profile/memory updates on `agent_end` via `openrouter-free/*`.
 * - Registers `/memory` (`status` | `init` | `forget <id>` | `consolidate` via GPT-6).
 */
export function createMemoryExtension(options: MemoryExtensionOptions = {}): ExtensionFactory {
	return function memoryExtension(pi: ExtensionAPI): void {
		const now = options.now ?? (() => new Date());
		let config: MemoryConfig = loadMemoryConfig({
			cwd: process.cwd(),
			env: options.env,
			storageDir: options.storageDir,
			knowledgeGapsDir: options.knowledgeGapsDir,
			extractorModels: options.extractorModels,
			consolidatorModels: options.consolidatorModels,
			maxMemoryEntries: options.maxMemoryEntries,
		});
		let store = new PersonalMemoryStore(config);
		const inFlight = new Set<AbortController>();

		const reloadConfigForCwd = (cwd: string): void => {
			const next = loadMemoryConfig({
				cwd,
				env: options.env,
				storageDir: options.storageDir,
				knowledgeGapsDir: options.knowledgeGapsDir,
				extractorModels: options.extractorModels,
				consolidatorModels: options.consolidatorModels,
				maxMemoryEntries: options.maxMemoryEntries,
			});
			config = next;
			if (store.getStorageDir() !== next.storageDir) {
				store = new PersonalMemoryStore(next);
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

		pi.on("before_agent_start", (event, ctx) => {
			reloadConfigForCwd(ctx.cwd);

			const permanent = store.buildPermanentPromptSection();
			if (permanent) {
				event.systemPromptOptions.sections.personal_memory = permanent;
			} else {
				delete event.systemPromptOptions.sections.personal_memory;
			}

			if (event.messageType === "user" && event.prompt.trim()) {
				const recalled = recallRelevantMemories({
					query: event.prompt,
					episodes: store.readEpisodeEntries(),
					knowledgeGapsDir: config.knowledgeGapsDir,
					maxItems: config.maxRecalledItems,
				});
				const section = formatRecalledPromptSection(recalled);
				if (section) {
					event.systemPromptOptions.sections.recalled_memory = section;
				} else {
					delete event.systemPromptOptions.sections.recalled_memory;
				}
			}
		});

		pi.registerTool<typeof RememberParams, RememberToolDetails>({
			name: "remember",
			label: "Remember",
			description:
				"Save or update a cross-session personal memory in USER.md, MEMORY.md, or episodes/ when the user asks you to remember a preference, profile fact, decision, or ongoing project.",
			promptSnippet: "remember: Save or update cross-session personal memory (USER.md / MEMORY.md / episodes)",
			promptGuidelines: [
				"When the user explicitly asks you to remember a preference, background fact, or decision, call `remember` immediately. If replacing an existing item shown in `<personal_memory>`, pass its `updateId`.",
			],
			parameters: RememberParams,
			async execute(_toolCallId, params) {
				const layer = normalizeMemoryLayer(params.layer);
				const tags = params.tags ?? [];
				const action: MemoryAction = params.updateId?.trim()
					? {
							action: "update",
							id: params.updateId.trim(),
							layer,
							category: params.category,
							content: params.content,
							tags,
						}
					: {
							action: "add",
							layer,
							category: params.category,
							content: params.content,
							tags,
						};

				const result = await store.applyActions([action], { source: "explicit", now: now() });
				const touched = result.updated[0] ?? result.added[0];
				if (!touched) {
					return {
						content: [
							{
								type: "text",
								text: params.updateId
									? `No memory found with id "${params.updateId}" to update.`
									: "No memory entry was written (content was empty).",
							},
						],
						details: { ok: false },
					};
				}

				const verb = result.updated.length > 0 ? "Updated" : "Saved";
				return {
					content: [
						{
							type: "text",
							text: `${verb} memory [${touched.id}] in ${touched.layer}: (${touched.category}) ${touched.content}`,
						},
					],
					details: { ok: true, id: touched.id, layer: touched.layer },
				};
			},
		});

		pi.registerTool({
			name: "forget",
			label: "Forget",
			description: "Delete a cross-session personal memory entry by exact id or matching keyword.",
			promptSnippet: "forget: Remove an outdated or unwanted cross-session personal memory entry",
			promptGuidelines: [
				"When the user explicitly asks you to forget a stored preference or fact, call `forget` with its id from `<personal_memory>` (or a matching keyword).",
			],
			parameters: ForgetParams,
			async execute(_toolCallId, params) {
				const targetIds: string[] = [];
				if (params.id?.trim()) {
					targetIds.push(params.id.trim());
				} else if (params.keyword?.trim()) {
					const needle = params.keyword.trim().toLowerCase();
					const all = [...store.readUserEntries(), ...store.readMemoryEntries(), ...store.readEpisodeEntries()];
					for (const entry of all) {
						if (
							entry.content.toLowerCase().includes(needle) ||
							entry.category.toLowerCase().includes(needle) ||
							entry.tags.some((t) => t.toLowerCase().includes(needle))
						) {
							targetIds.push(entry.id);
						}
					}
				}

				if (targetIds.length === 0) {
					return {
						content: [{ type: "text", text: "No matching memory entries found to delete." }],
						details: { ok: false, deletedIds: [] },
					};
				}

				const actions: MemoryAction[] = targetIds.map((id) => ({ action: "delete", id }));
				const result = await store.applyActions(actions, { source: "explicit", now: now() });
				return {
					content: [
						{
							type: "text",
							text:
								result.deletedIds.length > 0
									? `Deleted ${result.deletedIds.length} memory entry(ies): ${result.deletedIds.join(", ")}`
									: "No matching memory entries were deleted.",
						},
					],
					details: { ok: result.deletedIds.length > 0, deletedIds: result.deletedIds },
				};
			},
		});

		pi.on("agent_end", (event, ctx) => {
			const projected = ctx.sessionManager.buildSessionProjection().messages;
			const turn = extractLatestTurn(projected.length > 0 ? projected : event.messages);
			if (!turn) return;

			const candidates = resolveExtractorCandidates(
				ctx.modelRegistry.getAvailable(),
				config.extractorModels,
				config.maxExtractionCandidates,
			);
			if (candidates.length === 0) {
				appendSilentLog(store.getStorageDir(), "Skipped memory extraction: no available extractor models.");
				options.onBackgroundSettled?.({ status: "error", error: "No available memory extractor models" });
				return;
			}

			const controller = new AbortController();
			inFlight.add(controller);
			const complete = makeCompleter(ctx, "memory:extract");

			void extractMemoryActions({
				turn,
				userEntries: store.readUserEntries(),
				memoryEntries: store.readMemoryEntries(),
				candidates,
				complete,
				timeoutMs: config.extractionTimeoutMs,
				signal: controller.signal,
			})
				.then(async (extraction) => {
					if (extraction.error) {
						appendSilentLog(store.getStorageDir(), `Memory extraction failed: ${extraction.error}`);
						options.onBackgroundSettled?.({ status: "error", error: extraction.error });
						return;
					}
					if (extraction.actions.length === 0) {
						options.onBackgroundSettled?.({ status: "noop" });
						return;
					}
					const applied = await store.applyActions(extraction.actions, { source: "auto", now: now() });
					options.onBackgroundSettled?.({
						status: "updated",
						added: applied.added.length,
						updated: applied.updated.length,
						deleted: applied.deletedIds.length,
					});
				})
				.catch((error: unknown) => {
					const message = error instanceof Error ? error.message : String(error);
					appendSilentLog(store.getStorageDir(), `Unexpected memory extraction error: ${message}`);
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

		pi.registerCommand("memory", {
			description: "Manage cross-session personal memory (status | init | forget <id> | consolidate)",
			handler: async (args, ctx) => {
				reloadConfigForCwd(ctx.cwd);
				const [subRaw, ...restParts] = args.trim().split(/\s+/);
				const sub = (subRaw || "status").toLowerCase();
				const rest = restParts.join(" ").trim();

				if (sub === "init") {
					const { created } = store.scaffoldDefaults();
					ctx.ui.notify(
						created.length > 0
							? `Initialized memory files:\n${created.join("\n")}`
							: `Memory files already exist in ${store.getStorageDir()}.`,
						"info",
					);
					return;
				}

				if (sub === "forget") {
					if (!rest) {
						ctx.ui.notify("用法：/memory forget <id>", "warning");
						return;
					}
					const result = await store.applyActions([{ action: "delete", id: rest }], {
						source: "explicit",
						now: now(),
					});
					ctx.ui.notify(
						result.deletedIds.length > 0
							? `已删除记忆条目：${result.deletedIds.join(", ")}`
							: `未找到 ID 为 ${rest} 的记忆条目。`,
						result.deletedIds.length > 0 ? "info" : "warning",
					);
					return;
				}

				if (sub === "consolidate") {
					const userEntries = store.readUserEntries();
					const memoryEntries = store.readMemoryEntries();
					if (userEntries.length + memoryEntries.length === 0) {
						ctx.ui.notify(`暂无可整理的记忆条目（目录：${store.getStorageDir()}）。`, "info");
						return;
					}
					const model = selectAnalystModel(ctx.modelRegistry.getAvailable(), config.consolidatorModels, ctx.model);
					if (!model) {
						ctx.ui.notify("未找到可用的整理模型（请确认 GPT-6 中转站或模型凭证已配置）。", "error");
						return;
					}
					ctx.ui.notify(`正在使用 ${model.provider}/${model.id} 整理去重个人记忆...`, "info");
					try {
						const outcome = await consolidateMemories({
							userEntries,
							memoryEntries,
							model,
							complete: makeCompleter(ctx, "memory:consolidate"),
							now: now(),
						});
						await store.replaceConsolidated({
							userEntries: outcome.userEntries,
							memoryEntries: outcome.memoryEntries,
							archivedEntries: outcome.archivedEntries,
							now: now(),
						});
						ctx.ui.notify(
							`记忆整理完成（模型: ${outcome.modelKey}）：USER=${outcome.userEntries.length}, MEMORY=${outcome.memoryEntries.length}, 归档=${outcome.archivedEntries.length}\n摘要: ${outcome.summary}`,
							"info",
						);
					} catch (error) {
						ctx.ui.notify(`记忆整理失败：${error instanceof Error ? error.message : String(error)}`, "error");
					}
					return;
				}

				const soul = store.readSoul();
				const userEntries = store.readUserEntries();
				const memoryEntries = store.readMemoryEntries();
				const episodes = store.readEpisodeEntries();

				const lines = [
					`个人记忆目录: ${store.getStorageDir()}`,
					`SOUL.md: ${soul ? `已加载 (${soul.length} chars)` : "未创建 (可运行 /memory init 初始化)"}`,
					`USER.md: ${userEntries.length} 条 | MEMORY.md: ${memoryEntries.length}/${config.maxMemoryEntries} 条 | episodes/: ${episodes.length} 条`,
				];
				if (userEntries.length > 0) {
					lines.push("USER.md:");
					for (const entry of userEntries.slice(0, 10)) {
						lines.push(`  - [${entry.id}] (${entry.category}) ${entry.content}`);
					}
				}
				if (memoryEntries.length > 0) {
					lines.push("MEMORY.md:");
					for (const entry of memoryEntries.slice(0, 10)) {
						lines.push(`  - [${entry.id}] (${entry.category}) ${entry.content}`);
					}
				}
				lines.push("命令: /memory init | /memory forget <id> | /memory consolidate");
				ctx.ui.notify(lines.join("\n"), "info");
			},
		});
	};
}

export default createMemoryExtension();
