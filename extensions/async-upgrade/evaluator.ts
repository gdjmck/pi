import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, Context, Model } from "@earendil-works/pi-ai";
import type { SimpleCompleter } from "../knowledge-gaps/extractor.ts";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import type { UpgradeVerdict } from "./types.ts";

export interface CompletedTurnWithTools {
	userText: string;
	assistantText: string;
	toolSummaries: string[];
	modelProvider: string;
	modelId: string;
}

const MAX_USER_CHARS = 3_000;
const MAX_ASSISTANT_CHARS = 4_000;
const MAX_TOOL_SNIPPET_CHARS = 240;
const MAX_TOOL_SUMMARIES = 10;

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

function truncate(text: string, maxChars: number): string {
	return text.length > maxChars ? `${text.slice(0, maxChars)}\n...[truncated]` : text;
}

/**
 * Extract the latest completed turn (user prompt, executed tool summaries, final assistant answer,
 * and answering physical model). Returns `undefined` when the turn failed, aborted, or is trivial.
 */
export function extractCompletedTurnWithTools(
	messages: readonly AgentMessage[],
	minUserChars: number,
): CompletedTurnWithTools | undefined {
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

	let lastUserIndex = -1;
	let userText = "";
	for (let i = lastAssistantIndex - 1; i >= 0; i--) {
		const message = messages[i];
		if (message.role === "user") {
			lastUserIndex = i;
			userText = extractUserText(message.content);
			break;
		}
	}
	if (lastUserIndex < 0 || userText.length < minUserChars) return undefined;

	const toolSummaries: string[] = [];
	for (let i = lastUserIndex + 1; i < lastAssistantIndex; i++) {
		const message = messages[i];
		if (message.role !== "toolResult") continue;
		const textParts: string[] = [];
		for (const block of message.content) {
			if (block.type === "text") textParts.push(block.text);
		}
		const snippet = textParts.join(" ").replace(/\s+/g, " ").trim();
		const clipped =
			snippet.length > MAX_TOOL_SNIPPET_CHARS ? `${snippet.slice(0, MAX_TOOL_SNIPPET_CHARS)}...` : snippet;
		toolSummaries.push(
			`- tool=${message.toolName} status=${message.isError ? "error" : "ok"}: ${clipped || "(empty)"}`,
		);
		if (toolSummaries.length >= MAX_TOOL_SUMMARIES) break;
	}

	return {
		userText: truncate(userText, MAX_USER_CHARS),
		assistantText: truncate(extractAssistantText(lastAssistant.content), MAX_ASSISTANT_CHARS),
		toolSummaries,
		modelProvider: lastAssistant.provider,
		modelId: lastAssistant.model,
	};
}

/** Whether a completed turn was already answered by a strong model (so it must not be re-upgraded). */
export function isAlreadyStrongModel(
	provider: string,
	modelId: string,
	strongSpecs: readonly FallbackSourceSpec[],
): boolean {
	if (strongSpecs.length > 0) {
		return strongSpecs.some((spec) => spec.provider === provider && (spec.model === "*" || spec.model === modelId));
	}
	return provider !== "openrouter-free" && /gpt-6/i.test(modelId);
}

/** Parse and validate the judge model's JSON verdict. */
export function parseJudgeVerdict(rawText: string): UpgradeVerdict {
	const trimmed = rawText.trim();
	if (!trimmed) return { needsUpgrade: false, reason: "empty judge output", focusPoints: [] };

	const unfenced = trimmed
		.replace(/^```(?:json)?\s*/i, "")
		.replace(/\s*```$/i, "")
		.trim();
	const firstBrace = unfenced.indexOf("{");
	const lastBrace = unfenced.lastIndexOf("}");
	if (firstBrace < 0 || lastBrace <= firstBrace) {
		return { needsUpgrade: false, reason: "non-JSON judge output", focusPoints: [] };
	}

	let parsed: unknown;
	try {
		parsed = JSON.parse(unfenced.slice(firstBrace, lastBrace + 1));
	} catch {
		return { needsUpgrade: false, reason: "invalid JSON judge output", focusPoints: [] };
	}
	if (!isRecord(parsed)) return { needsUpgrade: false, reason: "invalid verdict object", focusPoints: [] };

	const needsUpgrade = parsed.needsUpgrade === true;
	const reason = typeof parsed.reason === "string" && parsed.reason.trim() ? parsed.reason.trim() : "";
	const focusPoints = Array.isArray(parsed.focusPoints)
		? parsed.focusPoints
				.filter((item): item is string => typeof item === "string")
				.map((item) => item.trim())
				.filter(Boolean)
				.slice(0, 5)
		: [];

	return { needsUpgrade, reason, focusPoints };
}

/**
 * Evaluate whether the simple model's completed turn is satisfactory or requires a high-IQ GPT-6
 * upgrade supplement, using ordered judge candidates (default `openrouter-free/*`).
 */
export async function evaluateTurnQuality(options: {
	turn: CompletedTurnWithTools;
	candidates: readonly Model<Api>[];
	complete: SimpleCompleter;
	timeoutMs: number;
	signal?: AbortSignal;
}): Promise<{ judgeModelKey?: string; verdict: UpgradeVerdict; error?: string }> {
	if (options.candidates.length === 0) {
		return {
			verdict: { needsUpgrade: false, reason: "no judge models", focusPoints: [] },
			error: "No available judge models",
		};
	}

	const toolBlock =
		options.turn.toolSummaries.length > 0
			? `\n\n【本轮已执行的工具调用摘要】\n${options.turn.toolSummaries.join("\n")}`
			: "";

	const context: Context = {
		systemPrompt: [
			"你是个人助理的回答质量评审器。请评估一个轻量/免费模型刚完成的回答是否令人满意，还是因为问题难度较高、遗漏关键边界、存在错误或深度明显不足，需要调用高智商强模型（GPT-6）补充重答。",
			"",
			"判定原则（宁缺毋滥，避免过度升级）：",
			"- 简单问答、常规指令、已经准确且清晰的回答 -> needsUpgrade: false。",
			"- 涉及复杂架构权衡、深层排错、并发/安全/性能隐患，或简单模型明显答错、答偏、敷衍、遗漏关键步骤 -> needsUpgrade: true。",
			"- 只输出纯 JSON 对象：",
			'{"needsUpgrade": false, "reason": "简短判定理由", "focusPoints": ["若需升级，列出强模型应重点纠正或深化的点"]}',
		].join("\n"),
		messages: [
			{
				role: "user",
				content: [
					"【用户提问】",
					options.turn.userText,
					toolBlock,
					"",
					`【简单模型 (${options.turn.modelProvider}/${options.turn.modelId}) 的回答】`,
					options.turn.assistantText || "(空回复)",
				].join("\n"),
				timestamp: Date.now(),
			},
		],
	};

	let lastError: string | undefined;
	for (const candidate of options.candidates) {
		if (options.signal?.aborted) {
			return { verdict: { needsUpgrade: false, reason: "aborted", focusPoints: [] }, error: "Aborted" };
		}
		const timeoutSignal = AbortSignal.timeout(options.timeoutMs);
		const combinedSignal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;

		try {
			const response = await options.complete(candidate, context, {
				signal: combinedSignal,
				maxTokens: 512,
				temperature: 0,
			});
			if (response.stopReason === "error" || response.stopReason === "aborted") {
				lastError = response.errorMessage || `stopReason=${response.stopReason}`;
				continue;
			}
			const text = extractAssistantText(response.content);
			return {
				judgeModelKey: `${candidate.provider}/${candidate.id}`,
				verdict: parseJudgeVerdict(text),
			};
		} catch (error) {
			lastError = error instanceof Error ? error.message : String(error);
		}
	}

	return {
		verdict: { needsUpgrade: false, reason: "judge failed", focusPoints: [] },
		error: lastError ?? "All judge candidates failed",
	};
}

/**
 * Call the high-IQ model (GPT-6) in tool-free read-only mode to produce a deep upgrade/correction
 * for the previous turn without causing side effects on disk.
 */
export async function generateStrongUpgrade(options: {
	turn: CompletedTurnWithTools;
	verdict: UpgradeVerdict;
	strongModel: Model<Api>;
	complete: SimpleCompleter;
	timeoutMs: number;
	signal?: AbortSignal;
}): Promise<{ strongModelKey: string; content: string }> {
	const toolBlock =
		options.turn.toolSummaries.length > 0
			? `\n\n【上一轮已执行的工具结果（只读参考，请勿假设你可以直接改文件）】\n${options.turn.toolSummaries.join("\n")}`
			: "";
	const focusBlock =
		options.verdict.focusPoints.length > 0
			? `\n\n【评审指出的改进重点】\n${options.verdict.focusPoints.map((p) => `- ${p}`).join("\n")}`
			: "";

	const context: Context = {
		systemPrompt: [
			"你是个人助理的高级思考引擎（GPT-6）。上一轮轻量模型已给出初步答复，但评审认为仍有明显不足或需要更深度的分析。",
			"请基于用户原问题、已执行的工具结果与轻量模型的初版回答，输出一份简洁、高密度、直接可落地的深度补充与纠偏。",
			"要求：",
			"1. 直接给出更准确的结论、关键遗漏点或纠偏方案，不要重复初版已经说对的废话。",
			"2. 如果上一轮的工具改动存在风险或错误，明确指出并给出修正建议（你当前为只读模式，不直接修改文件）。",
			"3. 使用直接清晰的技术中文，不使用表情符号。",
		].join("\n"),
		messages: [
			{
				role: "user",
				content: [
					"【上一轮用户提问】",
					options.turn.userText,
					toolBlock,
					"",
					`【轻量模型 (${options.turn.modelProvider}/${options.turn.modelId}) 的初版回答】`,
					options.turn.assistantText || "(空回复)",
					focusBlock,
				].join("\n"),
				timestamp: Date.now(),
			},
		],
	};

	const timeoutSignal = AbortSignal.timeout(options.timeoutMs);
	const combinedSignal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
	const response = await options.complete(options.strongModel, context, {
		signal: combinedSignal,
		maxTokens: 2048,
	});
	if (response.stopReason === "error" || response.stopReason === "aborted") {
		throw new Error(response.errorMessage || `Strong upgrade failed (${response.stopReason})`);
	}

	const content = extractAssistantText(response.content);
	if (!content) throw new Error("Strong model returned empty upgrade content");

	return {
		strongModelKey: `${options.strongModel.provider}/${options.strongModel.id}`,
		content,
	};
}
