import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { selectAnalystModel } from "../knowledge-gaps/analyzer.ts";
import { resolveExtractorCandidates, type SimpleCompleter } from "../knowledge-gaps/extractor.ts";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import { createTrackedCompleter, type UsagePurpose } from "../usage-tracker/types.ts";
import {
	evaluateTurnQuality,
	extractCompletedTurnWithTools,
	generateStrongUpgrade,
	isAlreadyStrongModel,
} from "./evaluator.ts";
import { type AsyncUpgradeConfig, loadAsyncUpgradeConfig, type PendingUpgrade } from "./types.ts";

export interface AsyncUpgradeExtensionOptions {
	enabled?: boolean;
	judgeModels?: FallbackSourceSpec[];
	strongModels?: FallbackSourceSpec[];
	env?: Record<string, string | undefined>;
	minUserChars?: number;
	now?: () => Date;
	complete?: SimpleCompleter;
	/** Optional callback invoked when a background judge/upgrade pipeline finishes (useful for tests). */
	onBackgroundSettled?: (result: {
		status: "upgraded" | "satisfied" | "skipped" | "error";
		reason?: string;
		strongModelKey?: string;
		error?: string;
	}) => void;
}

const STATUS_KEY = "async-upgrade";
const CUSTOM_MESSAGE_TYPE = "async-upgrade";

function summarizeQuestion(text: string, maxLen = 80): string {
	const single = text.replace(/\s+/g, " ").trim();
	return single.length > maxLen ? `${single.slice(0, maxLen)}...` : single;
}

/** Format a pending GPT-6 upgrade into a clear message shown before the next turn's simple reply. */
export function formatPendingUpgradeMessage(upgrade: PendingUpgrade): string {
	return [
		`【上一轮深度补充 | ${upgrade.strongModelKey}】`,
		`针对上一轮提问「${upgrade.questionSummary}」（原回答模型: ${upgrade.weakModelKey}；升级原因: ${upgrade.reason || "需要更深入分析"}）：`,
		"",
		upgrade.content,
		"",
		"---",
		"（以上为上一轮的深度补充；接下来继续回答你本轮的新问题。）",
	].join("\n");
}

/**
 * Create the async post-turn quality evaluation & GPT-6 upgrade extension:
 * - Runs after a non-strong model completes its full turn (including all tool calls) on `agent_end`.
 * - Asynchronously judges answer quality via `openrouter-free/*`; if unsatisfactory, invokes a
 *   tool-free GPT-6 model to generate an upgrade supplement stored in `pendingUpgrade`.
 * - Delivers `pendingUpgrade` verbatim at the start of the user's next turn (`before_agent_start`)
 *   so the user sees the upgrade first and the simple model continues with that enriched context.
 * - Exposes `/upgrade [status | clear]` to view immediately without sending another prompt.
 */
export function createAsyncUpgradeExtension(options: AsyncUpgradeExtensionOptions = {}): ExtensionFactory {
	return function asyncUpgradeExtension(pi: ExtensionAPI): void {
		const now = options.now ?? (() => new Date());
		let config: AsyncUpgradeConfig = loadAsyncUpgradeConfig({
			env: options.env,
			enabled: options.enabled,
			judgeModels: options.judgeModels,
			strongModels: options.strongModels,
			minUserChars: options.minUserChars,
		});
		let pendingUpgrade: PendingUpgrade | undefined;
		const inFlight = new Set<AbortController>();

		const reloadConfig = (): void => {
			config = loadAsyncUpgradeConfig({
				env: options.env,
				enabled: options.enabled,
				judgeModels: options.judgeModels,
				strongModels: options.strongModels,
				minUserChars: options.minUserChars,
			});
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

		pi.on("session_start", () => {
			reloadConfig();
		});

		pi.on("before_agent_start", (event, ctx) => {
			if (event.messageType !== "user" || !pendingUpgrade) return;
			const toDeliver = pendingUpgrade;
			pendingUpgrade = undefined;
			ctx.ui.setStatus(STATUS_KEY, undefined);
			return {
				message: {
					customType: CUSTOM_MESSAGE_TYPE,
					content: formatPendingUpgradeMessage(toDeliver),
					display: true,
					details: {
						weakModelKey: toDeliver.weakModelKey,
						strongModelKey: toDeliver.strongModelKey,
						reason: toDeliver.reason,
						createdAt: toDeliver.createdAt,
					},
				},
			};
		});

		pi.on("agent_end", (event, ctx) => {
			reloadConfig();
			if (!config.enabled) {
				options.onBackgroundSettled?.({ status: "skipped", reason: "disabled" });
				return;
			}

			const projected = ctx.sessionManager.buildSessionProjection().messages;
			const turn = extractCompletedTurnWithTools(
				projected.length > 0 ? projected : event.messages,
				config.minUserChars,
			);
			if (!turn) {
				options.onBackgroundSettled?.({ status: "skipped", reason: "no eligible turn" });
				return;
			}

			if (isAlreadyStrongModel(turn.modelProvider, turn.modelId, config.strongModels)) {
				options.onBackgroundSettled?.({ status: "skipped", reason: "already answered by strong model" });
				return;
			}

			const available = ctx.modelRegistry.getAvailable();
			const strongModel = selectAnalystModel(available, config.strongModels);
			if (!strongModel || (strongModel.provider === turn.modelProvider && strongModel.id === turn.modelId)) {
				options.onBackgroundSettled?.({ status: "skipped", reason: "no distinct strong model available" });
				return;
			}

			const judgeCandidates = resolveExtractorCandidates(available, config.judgeModels, config.maxJudgeCandidates);
			if (judgeCandidates.length === 0) {
				options.onBackgroundSettled?.({ status: "error", error: "No available judge models" });
				return;
			}

			const controller = new AbortController();
			inFlight.add(controller);
			const judgeComplete = makeCompleter(ctx, "async-upgrade:judge");
			const upgradeComplete = makeCompleter(ctx, "async-upgrade:upgrade");

			void (async () => {
				try {
					const judged = await evaluateTurnQuality({
						turn,
						candidates: judgeCandidates,
						complete: judgeComplete,
						timeoutMs: config.judgeTimeoutMs,
						signal: controller.signal,
					});
					if (judged.error) {
						options.onBackgroundSettled?.({ status: "error", error: judged.error });
						return;
					}
					if (!judged.verdict.needsUpgrade) {
						options.onBackgroundSettled?.({ status: "satisfied", reason: judged.verdict.reason });
						return;
					}

					const upgraded = await generateStrongUpgrade({
						turn,
						verdict: judged.verdict,
						strongModel,
						complete: upgradeComplete,
						timeoutMs: config.upgradeTimeoutMs,
						signal: controller.signal,
					});
					if (controller.signal.aborted) return;

					pendingUpgrade = {
						questionSummary: summarizeQuestion(turn.userText),
						weakModelKey: `${turn.modelProvider}/${turn.modelId}`,
						strongModelKey: upgraded.strongModelKey,
						reason: judged.verdict.reason,
						content: upgraded.content,
						createdAt: now().toISOString(),
					};
					ctx.ui.setStatus(STATUS_KEY, `GPT-6 深度补充就绪 (/upgrade 或下次提问自动展示)`);
					options.onBackgroundSettled?.({
						status: "upgraded",
						reason: judged.verdict.reason,
						strongModelKey: upgraded.strongModelKey,
					});
				} catch (error) {
					const message = error instanceof Error ? error.message : String(error);
					options.onBackgroundSettled?.({ status: "error", error: message });
				} finally {
					inFlight.delete(controller);
				}
			})();
		});

		pi.on("session_shutdown", () => {
			for (const controller of inFlight) {
				controller.abort();
			}
			inFlight.clear();
		});

		pi.registerCommand("upgrade", {
			description: "Display pending GPT-6 upgrade answer from previous turn (show | status | clear)",
			handler: async (args, ctx) => {
				const sub = args.trim().toLowerCase();
				if (sub === "clear") {
					pendingUpgrade = undefined;
					ctx.ui.setStatus(STATUS_KEY, undefined);
					ctx.ui.notify("已清空待展示的 GPT-6 深度补充。", "info");
					return;
				}
				if (sub === "status") {
					const lines = [
						`Async upgrade enabled: ${config.enabled}`,
						`In-flight jobs: ${inFlight.size}`,
						pendingUpgrade
							? `Pending upgrade ready: ${pendingUpgrade.strongModelKey} (for "${pendingUpgrade.questionSummary}", reason: ${pendingUpgrade.reason})`
							: "Pending upgrade: none",
					];
					ctx.ui.notify(lines.join("\n"), "info");
					return;
				}

				if (!pendingUpgrade) {
					ctx.ui.notify(
						inFlight.size > 0
							? "后台正在评判/生成 GPT-6 深度补充，请稍候再试 /upgrade。"
							: "当前没有待展示的上一轮 GPT-6 深度补充。",
						"info",
					);
					return;
				}

				const toDeliver = pendingUpgrade;
				pendingUpgrade = undefined;
				ctx.ui.setStatus(STATUS_KEY, undefined);
				pi.sendMessage(
					{
						customType: CUSTOM_MESSAGE_TYPE,
						content: formatPendingUpgradeMessage(toDeliver),
						display: true,
						details: {
							weakModelKey: toDeliver.weakModelKey,
							strongModelKey: toDeliver.strongModelKey,
							reason: toDeliver.reason,
							createdAt: toDeliver.createdAt,
						},
					},
					{ triggerTurn: false },
				);
			},
		});
	};
}

export default createAsyncUpgradeExtension();
