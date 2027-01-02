import type { ExtensionAPI, ExtensionCommandContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { Box, Text } from "@earendil-works/pi-tui";
import { formatRecentUsage, formatUsageReport, LlmUsageStore, parseUsageRecord } from "./store.ts";
import {
	buildUsageRecordFromMessage,
	LLM_USAGE_EVENT_CHANNEL,
	loadUsageTrackerConfig,
	type UsageTrackerConfig,
} from "./types.ts";

export const USAGE_REPORT_MESSAGE_TYPE = "usage-report";

export interface UsageTrackerExtensionOptions {
	storageDir?: string;
	env?: Record<string, string | undefined>;
	now?: () => Date;
	writeOutput?: (text: string) => void;
}

const DAY_MS = 24 * 60 * 60 * 1000;

function startOfLocalDayMs(now: Date): number {
	return new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
}

function resolveRange(
	arg: string,
	now: Date,
): { kind: "summary"; label: string; sinceMs?: number } | { kind: "recent"; limit: number } | { kind: "path" } {
	const parts = arg.trim().split(/\s+/).filter(Boolean);
	const sub = (parts[0] || "today").toLowerCase();

	if (sub === "path") return { kind: "path" };
	if (sub === "recent") {
		const rawCount = parts[1] ? Number.parseInt(parts[1], 10) : 10;
		const limit = Number.isFinite(rawCount) && rawCount > 0 ? Math.min(rawCount, 50) : 10;
		return { kind: "recent", limit };
	}
	if (sub === "all") return { kind: "summary", label: "全部历史" };
	if (sub === "7d" || sub === "week") {
		return { kind: "summary", label: "最近 7 天", sinceMs: now.getTime() - 7 * DAY_MS };
	}
	if (sub === "30d" || sub === "month") {
		return { kind: "summary", label: "最近 30 天", sinceMs: now.getTime() - 30 * DAY_MS };
	}
	return { kind: "summary", label: "今日", sinceMs: startOfLocalDayMs(now) };
}

/**
 * Create the cross-session LLM usage tracker extension:
 * - Captures every main-conversation physical `AssistantMessage` on `message_end` (including failed
 *   fallback attempts) and every background extension call emitted on `llm-usage:record`.
 * - Appends lightweight metadata-only JSONL records to `<agentDir>/usage/YYYY-MM.jsonl`.
 * - Registers `/usage [today | 7d | 30d | all | recent [N] | path]` for CLI inspection.
 */
export function createUsageTrackerExtension(options: UsageTrackerExtensionOptions = {}): ExtensionFactory {
	return function usageTrackerExtension(pi: ExtensionAPI): void {
		const now = options.now ?? (() => new Date());
		const writeOutput =
			options.writeOutput ??
			((text: string) => {
				process.stdout.write(text);
			});
		let config: UsageTrackerConfig = loadUsageTrackerConfig({
			cwd: process.cwd(),
			env: options.env,
			storageDir: options.storageDir,
		});
		let store = new LlmUsageStore(config.storageDir);

		const reloadConfigForCwd = (cwd: string): void => {
			const next = loadUsageTrackerConfig({
				cwd,
				env: options.env,
				storageDir: options.storageDir,
			});
			config = next;
			if (store.getStorageDir() !== next.storageDir) {
				store = new LlmUsageStore(next.storageDir);
			}
		};

		const emitReport = (text: string, ctx: ExtensionCommandContext): void => {
			switch (ctx.mode) {
				case "tui":
				case "json":
					pi.sendMessage(
						{ customType: USAGE_REPORT_MESSAGE_TYPE, content: text, display: true },
						{ triggerTurn: false },
					);
					return;
				case "rpc":
					pi.sendMessage(
						{ customType: USAGE_REPORT_MESSAGE_TYPE, content: text, display: true },
						{ triggerTurn: false },
					);
					ctx.ui.notify(text, "info");
					return;
				case "print":
					if (ctx.hasUI) {
						ctx.ui.notify(text, "info");
					} else {
						writeOutput(`${text}\n`);
					}
					return;
			}
		};

		pi.registerMessageRenderer(USAGE_REPORT_MESSAGE_TYPE, (message, { outputPad }, theme) => {
			const text =
				typeof message.content === "string"
					? message.content
					: message.content
							.filter((part): part is { type: "text"; text: string } => part.type === "text")
							.map((part) => part.text)
							.join("\n");
			if (!text) return undefined;
			const box = new Box(outputPad, 1, (line) => theme.bg("customMessageBg", line));
			box.addChild(new Text(text, 0, 0));
			return box;
		});

		// Exclude `/usage` display messages from LLM prompt context so they never consume tokens.
		pi.on("context", (event) => {
			const filtered = event.messages.filter(
				(message) => !(message.role === "custom" && message.customType === USAGE_REPORT_MESSAGE_TYPE),
			);
			return filtered.length === event.messages.length ? undefined : { messages: filtered };
		});

		pi.on("session_start", (_event, ctx) => {
			reloadConfigForCwd(ctx.cwd);
		});

		// Main conversation calls (including failed attempts before fallback switches models).
		pi.on("message_end", (event, ctx) => {
			const message = event.message;
			if (message.role !== "assistant" || message.api === "pi-virtual") return;
			const record = buildUsageRecordFromMessage(message, {
				purpose: "main",
				sessionId: ctx.sessionManager.getSessionId(),
				timestamp: now().toISOString(),
			});
			store.append(record);
		});

		// Background extension LLM calls emitted via Pi's shared EventBus.
		pi.events.on(LLM_USAGE_EVENT_CHANNEL, (payload) => {
			const record = parseUsageRecord(payload);
			if (record) store.append(record);
		});

		pi.registerCommand("usage", {
			description:
				"Show underlying LLM usage stats by model and purpose (today | 7d | 30d | all | recent [N] | path)",
			handler: async (args, ctx) => {
				reloadConfigForCwd(ctx.cwd);
				const resolved = resolveRange(args, now());

				if (resolved.kind === "path") {
					const files = store.listFiles();
					emitReport(
						`用量目录: ${store.getStorageDir()}\n日志文件 (${files.length}): ${files.length > 0 ? files.join(", ") : "(暂无)"}`,
						ctx,
					);
					return;
				}

				if (resolved.kind === "recent") {
					const records = store.readRecords();
					emitReport(formatRecentUsage(records, resolved.limit), ctx);
					return;
				}

				const records = store.readRecords({ sinceMs: resolved.sinceMs });
				emitReport(formatUsageReport(records, resolved.label, store.getStorageDir()), ctx);
			},
		});
	};
}

export default createUsageTrackerExtension();
