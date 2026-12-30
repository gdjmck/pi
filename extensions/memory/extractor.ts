import type { Api, AssistantMessage, Context, Model } from "@earendil-works/pi-ai";
import type { CompletedTurn, SimpleCompleter } from "../knowledge-gaps/extractor.ts";
import { type MemoryAction, type MemoryEntry, normalizeMemoryLayer } from "./types.ts";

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

function formatExistingForPrompt(entries: readonly MemoryEntry[], limit: number): string {
	if (entries.length === 0) return "(暂无)";
	return entries
		.slice(0, limit)
		.map((entry) => `- [${entry.id}] (${entry.category}) ${entry.content}`)
		.join("\n");
}

/** Build the silent background memory-extraction prompt with existing memory context for updates. */
export function buildMemoryExtractionContext(options: {
	turn: CompletedTurn;
	userEntries: readonly MemoryEntry[];
	memoryEntries: readonly MemoryEntry[];
}): Context {
	const systemPrompt = [
		"你是个人助理的跨会话长期记忆抽取器。分析一轮对话，只提取值得跨会话长期保留的高价值个人信息。",
		"",
		"应该记住（输出 action）：",
		'- layer="user"：用户身份、技术栈、常用语言/工具、沟通与回答风格偏好、固定工作习惯。',
		'- layer="memory"：长期有效事实、明确技术/业务决策、持续推进中的项目与约束。',
		'- layer="episode"：重要里程碑或已完成事件（无需常驻，仅归档备查）。',
		"",
		'严格忽略（返回 {"actions": []}）：',
		"- 一次性代码修改、临时调试报错、通用技术概念科普问答（这些由 knowledge-gaps 负责，不要混进 memory）。",
		"- 已经存在于下方已有记忆且内容未变化的信息。",
		"",
		"冲突更新规则：",
		'- 若用户的新陈述推翻或修正了下方已有条目（例如换了技术栈/改了偏好），必须输出 action="update" 并指定对应已有 id，不要重复 add。',
		"- 单轮最多输出 3 条动作。只输出纯 JSON，不要附加说明。",
		"",
		"JSON 输出格式：",
		'{"actions": [{"action": "add", "layer": "user", "category": "技术栈", "content": "...", "tags": ["ts"]}, {"action": "update", "id": "u-12345678", "content": "..."}]}',
	].join("\n");

	const userPrompt = [
		"【已有 USER.md 条目】",
		formatExistingForPrompt(options.userEntries, 30),
		"",
		"【已有 MEMORY.md 条目】",
		formatExistingForPrompt(options.memoryEntries, 40),
		"",
		"【本轮用户提问】",
		options.turn.userText,
		"",
		"【本轮助手回答】",
		options.turn.assistantText || "(无文本回复)",
	].join("\n");

	return {
		systemPrompt,
		messages: [{ role: "user", content: userPrompt, timestamp: Date.now() }],
	};
}

/** Parse and validate JSON actions returned by the memory extraction model. */
export function parseMemoryExtractionResponse(rawText: string): MemoryAction[] {
	const trimmed = rawText.trim();
	if (!trimmed) return [];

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

	if (!isRecord(parsed) || !Array.isArray(parsed.actions)) return [];

	const actions: MemoryAction[] = [];
	for (const raw of parsed.actions) {
		if (!isRecord(raw) || typeof raw.action !== "string") continue;
		const kind = raw.action.trim().toLowerCase();
		const tags = Array.isArray(raw.tags)
			? raw.tags
					.filter((item): item is string => typeof item === "string")
					.map((item) => item.trim())
					.filter(Boolean)
					.slice(0, 6)
			: [];

		if (kind === "add") {
			const content = typeof raw.content === "string" ? raw.content.trim() : "";
			if (!content) continue;
			const category = typeof raw.category === "string" && raw.category.trim() ? raw.category.trim() : "通用";
			actions.push({
				action: "add",
				layer: normalizeMemoryLayer(raw.layer),
				category,
				content,
				tags,
			});
		} else if (kind === "update") {
			const id = typeof raw.id === "string" ? raw.id.trim() : "";
			const content = typeof raw.content === "string" ? raw.content.trim() : "";
			if (!id || !content) continue;
			actions.push({
				action: "update",
				id,
				layer: raw.layer !== undefined ? normalizeMemoryLayer(raw.layer) : undefined,
				category: typeof raw.category === "string" && raw.category.trim() ? raw.category.trim() : undefined,
				content,
				tags: tags.length > 0 ? tags : undefined,
			});
		} else if (kind === "delete") {
			const id = typeof raw.id === "string" ? raw.id.trim() : "";
			if (!id) continue;
			actions.push({ action: "delete", id });
		}

		if (actions.length >= 3) break;
	}

	return actions;
}

/** Run silent background memory extraction across ordered candidates (prioritizing `openrouter-free/*`). */
export async function extractMemoryActions(options: {
	turn: CompletedTurn;
	userEntries: readonly MemoryEntry[];
	memoryEntries: readonly MemoryEntry[];
	candidates: readonly Model<Api>[];
	complete: SimpleCompleter;
	timeoutMs: number;
	signal?: AbortSignal;
}): Promise<{ modelKey?: string; actions: MemoryAction[]; error?: string }> {
	if (options.candidates.length === 0) {
		return { actions: [], error: "No available memory extractor models" };
	}

	const context = buildMemoryExtractionContext({
		turn: options.turn,
		userEntries: options.userEntries,
		memoryEntries: options.memoryEntries,
	});
	let lastError: string | undefined;

	for (const candidate of options.candidates) {
		if (options.signal?.aborted) {
			return { actions: [], error: "Aborted" };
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
				actions: parseMemoryExtractionResponse(text),
			};
		} catch (error) {
			lastError = error instanceof Error ? error.message : String(error);
		}
	}

	return { actions: [], error: lastError ?? "All memory extractor candidates failed" };
}
