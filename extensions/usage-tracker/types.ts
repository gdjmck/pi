import { homedir } from "node:os";
import { join, resolve } from "node:path";
import type { Api, AssistantMessage, Context, Model, SimpleStreamOptions } from "@earendil-works/pi-ai";
import { type EventBus, getAgentDir } from "@earendil-works/pi-coding-agent";
import type { SimpleCompleter } from "../knowledge-gaps/extractor.ts";

export const LLM_USAGE_EVENT_CHANNEL = "llm-usage:record";

export type UsagePurpose =
	| "main"
	| "knowledge-gaps:extract"
	| "knowledge-gaps:report"
	| "memory:extract"
	| "memory:consolidate"
	| "async-upgrade:judge"
	| "async-upgrade:upgrade"
	| "other";

export type UsageStatus = "ok" | "error" | "aborted";

export type UsageErrorCategory = "429" | "auth" | "not_found" | "5xx" | "timeout" | "other";

export interface LlmUsageRecord {
	timestamp: string;
	sessionId: string;
	purpose: UsagePurpose;
	provider: string;
	model: string;
	api: string;
	status: UsageStatus;
	errorCategory?: UsageErrorCategory;
	errorMessage?: string;
	inputTokens: number;
	outputTokens: number;
	cacheReadTokens: number;
	cacheWriteTokens: number;
	reasoningTokens: number;
	totalTokens: number;
	costTotal: number;
	durationMs?: number;
}

export interface UsageTrackerConfig {
	storageDir: string;
}

function expandTilde(pathValue: string): string {
	if (pathValue === "~") return homedir();
	if (pathValue.startsWith("~/")) return join(homedir(), pathValue.slice(2));
	return pathValue;
}

/** Resolve usage tracker storage configuration from environment variables and defaults. */
export function loadUsageTrackerConfig(options?: {
	cwd?: string;
	env?: Record<string, string | undefined>;
	storageDir?: string;
}): UsageTrackerConfig {
	const env = options?.env ?? process.env;
	const cwd = options?.cwd ?? process.cwd();
	const rawDir = options?.storageDir ?? env.LLM_USAGE_DIR?.trim();
	const storageDir = rawDir ? resolve(cwd, expandTilde(rawDir)) : join(getAgentDir(), "usage");
	return { storageDir };
}

/** Classify a provider/runtime error message into a compact category for aggregation. */
export function classifyUsageError(errorMessage: string | undefined): UsageErrorCategory {
	if (!errorMessage) return "other";
	const text = errorMessage.toLowerCase();
	if (/\b429\b|rate.?limit|too many requests|throttl/.test(text)) return "429";
	if (/\b401\b|\b402\b|\b403\b|invalid[_\\s-]?api[_\\s-]?key|unauthorized|forbidden|quota|billing/.test(text)) {
		return "auth";
	}
	if (/\b404\b|not.?found|does not exist|not supported/.test(text)) return "not_found";
	if (/\b5\d\d\b|overloaded|server_busy|internal server|bad gateway|service unavailable/.test(text)) return "5xx";
	if (/timeout|timed out|abort|etimedout|econnreset|fetch failed/.test(text)) return "timeout";
	return "other";
}

function shortenError(message: string | undefined, maxLen = 120): string | undefined {
	if (!message) return undefined;
	const single = message.replace(/\s+/g, " ").trim();
	if (!single) return undefined;
	return single.length > maxLen ? `${single.slice(0, maxLen)}...` : single;
}

/** Convert an `AssistantMessage` into a persisted `LlmUsageRecord` (without prompt/response body). */
export function buildUsageRecordFromMessage(
	message: AssistantMessage,
	meta: {
		purpose: UsagePurpose;
		sessionId: string;
		durationMs?: number;
		timestamp?: string;
	},
): LlmUsageRecord {
	const status: UsageStatus =
		message.stopReason === "error" ? "error" : message.stopReason === "aborted" ? "aborted" : "ok";
	const usage = message.usage;
	const inputTokens = usage.input ?? 0;
	const outputTokens = usage.output ?? 0;
	const cacheReadTokens = usage.cacheRead ?? 0;
	const cacheWriteTokens = usage.cacheWrite ?? 0;
	const reasoningTokens = usage.reasoning ?? 0;
	const totalTokens = usage.totalTokens || inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens;
	const costTotal = usage.cost?.total ?? 0;

	return {
		timestamp: meta.timestamp ?? new Date(message.timestamp || Date.now()).toISOString(),
		sessionId: meta.sessionId,
		purpose: meta.purpose,
		provider: message.provider,
		model: message.model,
		api: message.api,
		status,
		errorCategory: status === "error" ? classifyUsageError(message.errorMessage) : undefined,
		errorMessage: status === "error" ? shortenError(message.errorMessage) : undefined,
		inputTokens,
		outputTokens,
		cacheReadTokens,
		cacheWriteTokens,
		reasoningTokens,
		totalTokens,
		costTotal,
		durationMs: message.durationMs ?? meta.durationMs,
	};
}

/**
 * Wrap a background `SimpleCompleter` so every physical LLM call (success, error, or thrown
 * exception) emits an `LlmUsageRecord` onto Pi's shared `EventBus`.
 */
export function createTrackedCompleter(
	base: SimpleCompleter,
	meta: {
		events: EventBus;
		purpose: UsagePurpose;
		sessionId: string;
		now?: () => Date;
	},
): SimpleCompleter {
	return async (model: Model<Api>, context: Context, options?: SimpleStreamOptions): Promise<AssistantMessage> => {
		const startedAt = Date.now();
		try {
			const response = await base(model, context, options);
			if (response.api !== "pi-virtual") {
				const record = buildUsageRecordFromMessage(response, {
					purpose: meta.purpose,
					sessionId: meta.sessionId,
					durationMs: Date.now() - startedAt,
					timestamp: (meta.now?.() ?? new Date()).toISOString(),
				});
				meta.events.emit(LLM_USAGE_EVENT_CHANNEL, record);
			}
			return response;
		} catch (error) {
			if (model.api !== "pi-virtual") {
				const messageText = error instanceof Error ? error.message : String(error);
				const record: LlmUsageRecord = {
					timestamp: (meta.now?.() ?? new Date()).toISOString(),
					sessionId: meta.sessionId,
					purpose: meta.purpose,
					provider: model.provider,
					model: model.id,
					api: model.api,
					status: "error",
					errorCategory: classifyUsageError(messageText),
					errorMessage: shortenError(messageText),
					inputTokens: 0,
					outputTokens: 0,
					cacheReadTokens: 0,
					cacheWriteTokens: 0,
					reasoningTokens: 0,
					totalTokens: 0,
					costTotal: 0,
					durationMs: Date.now() - startedAt,
				};
				meta.events.emit(LLM_USAGE_EVENT_CHANNEL, record);
			}
			throw error;
		}
	};
}
