import type { Api, AssistantMessage, Context, Model } from "@earendil-works/pi-ai";
import type { SimpleCompleter } from "../knowledge-gaps/extractor.ts";
import { generateMemoryId } from "./store.ts";
import type { MemoryEntry, MemoryLayer } from "./types.ts";

const CONSOLIDATE_TIMEOUT_MS = 90_000;

export interface ConsolidationOutcome {
	modelKey: string;
	userEntries: MemoryEntry[];
	memoryEntries: MemoryEntry[];
	archivedEntries: MemoryEntry[];
	summary: string;
}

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

function parseEntryList(
	rawList: unknown,
	layer: MemoryLayer,
	existingById: ReadonlyMap<string, MemoryEntry>,
	nowIso: string,
): MemoryEntry[] {
	if (!Array.isArray(rawList)) return [];
	const result: MemoryEntry[] = [];
	const seenIds = new Set<string>();

	for (const item of rawList) {
		if (!isRecord(item) || typeof item.content !== "string") continue;
		const content = item.content.trim();
		if (!content) continue;
		const category = typeof item.category === "string" && item.category.trim() ? item.category.trim() : "通用";
		const tags = Array.isArray(item.tags)
			? item.tags
					.filter((t): t is string => typeof t === "string")
					.map((t) => t.trim())
					.filter(Boolean)
					.slice(0, 8)
			: [];
		const requestedId = typeof item.id === "string" ? item.id.trim() : "";
		const existing = requestedId ? existingById.get(requestedId) : undefined;
		let id = existing ? existing.id : generateMemoryId(layer, content);
		if (seenIds.has(id)) id = generateMemoryId(layer, content, `${nowIso}:${result.length}`);
		seenIds.add(id);

		result.push({
			id,
			layer,
			category,
			content,
			tags,
			createdAt: existing?.createdAt ?? nowIso,
			updatedAt: nowIso,
			source: "consolidated",
		});
	}

	return result;
}

/**
 * Use a GPT-6 analyst model to deduplicate, resolve contradictions, and archive stale items
 * from `USER.md` and `MEMORY.md` into `episodes/`.
 */
export async function consolidateMemories(options: {
	userEntries: readonly MemoryEntry[];
	memoryEntries: readonly MemoryEntry[];
	model: Model<Api>;
	complete: SimpleCompleter;
	now?: Date;
	signal?: AbortSignal;
}): Promise<ConsolidationOutcome> {
	const nowIso = (options.now ?? new Date()).toISOString();
	const existingById = new Map<string, MemoryEntry>();
	for (const entry of [...options.userEntries, ...options.memoryEntries]) {
		existingById.set(entry.id, entry);
	}

	const formatList = (entries: readonly MemoryEntry[]): string =>
		entries.length === 0
			? "(空)"
			: entries
					.map(
						(entry) =>
							`- id=${entry.id} | category=${entry.category} | updated=${entry.updatedAt} | tags=[${entry.tags.join(",")}] | content=${entry.content}`,
					)
					.join("\n");

	const context: Context = {
		systemPrompt: [
			"你是个人助理的记忆整理专家。请对用户的 USER.md（个人画像与偏好）和 MEMORY.md（活跃事实与项目）做去重、冲突消解与精简归档。",
			"规则：",
			"1. 语义重复或高度重叠的条目合并为 1 条简洁表述，尽量保留原 id。",
			"2. 新旧冲突的条目以 updated 更新的为准，淘汰旧陈述。",
			"3. 已完成、过时或过于细碎的阶段性事项，从 memory 移入 archive（归档到 episodes）。",
			"4. 不要丢失仍有价值的长期偏好、身份和活跃项目。",
			"5. 只输出纯 JSON 对象，格式如下：",
			'{"user": [{"id": "可选原id", "category": "分类", "content": "精简内容", "tags": ["标签"]}], "memory": [...], "archive": [...], "summary": "一句话总结本次整理变更"}',
		].join("\n"),
		messages: [
			{
				role: "user",
				content: [
					"【当前 USER.md】",
					formatList(options.userEntries),
					"",
					"【当前 MEMORY.md】",
					formatList(options.memoryEntries),
				].join("\n"),
				timestamp: Date.now(),
			},
		],
	};

	const timeoutSignal = AbortSignal.timeout(CONSOLIDATE_TIMEOUT_MS);
	const combinedSignal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
	const response = await options.complete(options.model, context, {
		signal: combinedSignal,
		maxTokens: 4096,
		temperature: 0,
	});
	if (response.stopReason === "error" || response.stopReason === "aborted") {
		throw new Error(response.errorMessage || `Memory consolidation failed (${response.stopReason})`);
	}

	const rawText = extractAssistantText(response.content);
	const unfenced = rawText
		.replace(/^```(?:json)?\s*/i, "")
		.replace(/\s*```$/i, "")
		.trim();
	const firstBrace = unfenced.indexOf("{");
	const lastBrace = unfenced.lastIndexOf("}");
	if (firstBrace < 0 || lastBrace <= firstBrace) {
		throw new Error("Consolidator returned non-JSON output");
	}

	let parsed: unknown;
	try {
		parsed = JSON.parse(unfenced.slice(firstBrace, lastBrace + 1));
	} catch (error) {
		throw new Error(`Invalid JSON from consolidator: ${error instanceof Error ? error.message : String(error)}`);
	}
	if (!isRecord(parsed)) throw new Error("Consolidator payload must be a JSON object");

	const userEntries = parseEntryList(parsed.user, "user", existingById, nowIso);
	const memoryEntries = parseEntryList(parsed.memory, "memory", existingById, nowIso);
	const archivedEntries = parseEntryList(parsed.archive, "episode", existingById, nowIso);
	const summary = typeof parsed.summary === "string" && parsed.summary.trim() ? parsed.summary.trim() : "整理完成";

	// Guard against accidental full wipe when inputs were non-empty.
	if (
		options.userEntries.length + options.memoryEntries.length > 0 &&
		userEntries.length + memoryEntries.length + archivedEntries.length === 0
	) {
		throw new Error("Consolidator returned zero entries for non-empty memory; aborting overwrite.");
	}

	return {
		modelKey: `${options.model.provider}/${options.model.id}`,
		userEntries,
		memoryEntries,
		archivedEntries,
		summary,
	};
}
