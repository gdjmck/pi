import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, Context, Model, SimpleStreamOptions } from "@earendil-works/pi-ai";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import { type ExtractedGap, GAP_TYPES, normalizeGapType } from "./types.ts";

export interface CompletedTurn {
	userText: string;
	assistantText: string;
}

export type SimpleCompleter = (
	model: Model<Api>,
	context: Context,
	options?: SimpleStreamOptions,
) => Promise<AssistantMessage>;

const MAX_USER_TEXT_CHARS = 3_000;
const MAX_ASSISTANT_TEXT_CHARS = 4_000;

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractAssistantText(content: AssistantMessage["content"]): string {
	const parts: string[] = [];
	for (const block of content) {
		if (block.type === "text") parts.push(block.text);
	}
	return parts.join("\n").trim();
}

function extractUserText(content: string | readonly { type: string; text?: string }[]): string {
	if (typeof content === "string") return content.trim();
	const parts: string[] = [];
	for (const block of content) {
		if (block.type === "text" && block.text) parts.push(block.text);
	}
	return parts.join("\n").trim();
}

function truncateText(text: string, maxChars: number): string {
	return text.length > maxChars ? `${text.slice(0, maxChars)}\n...[truncated]` : text;
}

/**
 * Extract the latest completed user prompt and final successful assistant answer from `messages`.
 * Returns `undefined` when the turn ended in error/abort or has no user question text.
 */
export function extractLatestTurn(messages: readonly AgentMessage[]): CompletedTurn | undefined {
	let lastAssistantIndex = -1;
	let lastAssistant: AssistantMessage | undefined;

	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (message.role === "assistant") {
			lastAssistantIndex = i;
			lastAssistant = message;
			break;
		}
	}
	if (!lastAssistant || lastAssistant.stopReason === "error" || lastAssistant.stopReason === "aborted") {
		return undefined;
	}

	let lastUserText = "";
	for (let i = lastAssistantIndex - 1; i >= 0; i--) {
		const message = messages[i];
		if (message.role === "user") {
			lastUserText = extractUserText(message.content);
			break;
		}
	}
	if (!lastUserText) return undefined;

	const assistantText = extractAssistantText(lastAssistant.content);
	return {
		userText: truncateText(lastUserText, MAX_USER_TEXT_CHARS),
		assistantText: truncateText(assistantText, MAX_ASSISTANT_TEXT_CHARS),
	};
}

/** Expand configured extractor specs (default `openrouter-free/*`) into concrete physical models. */
export function resolveExtractorCandidates(
	availableModels: readonly Model<Api>[],
	specs: readonly FallbackSourceSpec[],
	maxCandidates: number,
): Model<Api>[] {
	const physical = availableModels.filter((model) => model.api !== "pi-virtual");
	const byProvider = new Map<string, Model<Api>[]>();
	const byKey = new Map<string, Model<Api>>();
	for (const model of physical) {
		byKey.set(`${model.provider}/${model.id}`, model);
		const list = byProvider.get(model.provider);
		if (list) list.push(model);
		else byProvider.set(model.provider, [model]);
	}

	const selected: Model<Api>[] = [];
	const seen = new Set<string>();
	for (const spec of specs) {
		if (spec.model === "*") {
			for (const model of byProvider.get(spec.provider) ?? []) {
				const key = `${model.provider}/${model.id}`;
				if (seen.has(key)) continue;
				seen.add(key);
				selected.push(model);
				if (selected.length >= maxCandidates) return selected;
			}
			continue;
		}
		const key = `${spec.provider}/${spec.model}`;
		if (seen.has(key)) continue;
		const model = byKey.get(key);
		if (!model) continue;
		seen.add(key);
		selected.push(model);
		if (selected.length >= maxCandidates) return selected;
	}
	return selected;
}

/** Build the extraction prompt sent to the background model. */
export function buildExtractionContext(turn: CompletedTurn, existingTopics: readonly string[]): Context {
	const topicHint =
		existingTopics.length > 0
			? `已有主题列表（若语义相近请优先复用已有主题名，避免碎片化）：${existingTopics.slice(0, 40).join("、")}`
			: "当前尚无已有主题，请用简洁清晰的名词短语命名主题（如“TypeScript 泛型”、“Docker 网络”）。";

	const systemPrompt = [
		"你是个人知识盲区分析抽取器。你的唯一任务是分析一轮用户提问与助手回答，判断其中是否暴露了“用户不懂的知识点、概念困惑、操作盲区、排错卡点或业务规则疑问”。",
		"",
		"严格规则：",
		'1. 如果用户只是下达纯执行指令（例如“帮我格式化代码”、“运行测试”、“翻译这段话”、“把 A 改成 B”），没有暴露知识盲区，必须返回 {"hasGaps": false, "gaps": []}。',
		"2. 仅提取真正有复盘价值的盲区，单轮最多提取 3 条，避免空泛或重复。",
		`3. gapType 只能是以下 4 个值之一：${GAP_TYPES.join(" | ")}。`,
		`4. ${topicHint}`,
		"5. 只输出纯 JSON 对象，不要输出任何额外说明或 Markdown 以外的文字。",
		"",
		"JSON 输出格式：",
		'{"hasGaps": true, "gaps": [{"topic": "主题名", "gap": "具体不懂的知识点（简洁标题）", "questionSummary": "用户原始提问的核心摘要（一句话）", "tags": ["标签1", "标签2"], "gapType": "概念不清"}]}',
	].join("\n");

	const userPrompt = [
		"请分析以下这轮对话，抽取用户的知识盲区：",
		"",
		"【用户提问】",
		turn.userText,
		"",
		"【助手回答】",
		turn.assistantText || "(无文本回复)",
	].join("\n");

	return {
		systemPrompt,
		messages: [{ role: "user", content: userPrompt, timestamp: Date.now() }],
	};
}

/** Parse and validate JSON output from the background extraction model. */
export function parseExtractionResponse(rawText: string): ExtractedGap[] {
	const trimmed = rawText.trim();
	if (!trimmed) return [];

	// Strip optional ```json ... ``` wrapper and isolate the outermost JSON object.
	const unfenced = trimmed
		.replace(/^```(?:json)?\s*/i, "")
		.replace(/\s*```$/i, "")
		.trim();
	const firstBrace = unfenced.indexOf("{");
	const lastBrace = unfenced.lastIndexOf("}");
	if (firstBrace < 0 || lastBrace <= firstBrace) return [];

	let parsed: unknown;
	try {
		parsed = JSON.parse(unfenced.slice(firstBrace, lastBrace + 1));
	} catch {
		return [];
	}

	if (!isRecord(parsed)) return [];
	if (parsed.hasGaps === false || !Array.isArray(parsed.gaps)) return [];

	const results: ExtractedGap[] = [];
	for (const item of parsed.gaps) {
		if (!isRecord(item)) continue;
		const topic = typeof item.topic === "string" ? item.topic.trim() : "";
		const gap = typeof item.gap === "string" ? item.gap.trim() : "";
		if (!topic || !gap) continue;
		const questionSummary =
			typeof item.questionSummary === "string" && item.questionSummary.trim() ? item.questionSummary.trim() : gap;
		const tags = Array.isArray(item.tags)
			? item.tags
					.filter((t): t is string => typeof t === "string")
					.map((t) => t.trim())
					.filter(Boolean)
					.slice(0, 6)
			: [];
		results.push({
			topic,
			gap,
			questionSummary,
			tags,
			gapType: normalizeGapType(item.gapType),
		});
		if (results.length >= 3) break;
	}

	return results;
}

/**
 * Run silent background extraction across ordered extractor candidates (prioritizing `openrouter-free/*`),
 * falling over to the next candidate on rate limits or transient provider errors.
 */
export async function extractKnowledgeGaps(options: {
	turn: CompletedTurn;
	existingTopics: readonly string[];
	candidates: readonly Model<Api>[];
	complete: SimpleCompleter;
	timeoutMs: number;
	signal?: AbortSignal;
}): Promise<{ modelKey?: string; gaps: ExtractedGap[]; error?: string }> {
	if (options.candidates.length === 0) {
		return { gaps: [], error: "No available extractor models" };
	}

	const context = buildExtractionContext(options.turn, options.existingTopics);
	let lastError: string | undefined;

	for (const candidate of options.candidates) {
		if (options.signal?.aborted) {
			return { gaps: [], error: "Aborted" };
		}
		const timeoutSignal = AbortSignal.timeout(options.timeoutMs);
		const combinedSignal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;

		try {
			const response = await options.complete(candidate, context, {
				signal: combinedSignal,
				maxTokens: 1024,
				temperature: 0,
			});
			if (response.stopReason === "error" || response.stopReason === "aborted") {
				lastError = response.errorMessage || `stopReason=${response.stopReason}`;
				continue;
			}
			const text = extractAssistantText(response.content);
			return {
				modelKey: `${candidate.provider}/${candidate.id}`,
				gaps: parseExtractionResponse(text),
			};
		} catch (error) {
			lastError = error instanceof Error ? error.message : String(error);
		}
	}

	return { gaps: [], error: lastError ?? "All extractor candidates failed" };
}
