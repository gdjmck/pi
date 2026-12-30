import { listTopicDocuments } from "../knowledge-gaps/store.ts";
import type { MemoryEntry } from "./types.ts";

export interface RecalledSnippet {
	source: "episode" | "knowledge-gap";
	id: string;
	label: string;
	text: string;
	score: number;
}

const STOP_WORDS = new Set([
	"the",
	"and",
	"for",
	"that",
	"this",
	"with",
	"from",
	"have",
	"what",
	"how",
	"why",
	"when",
	"where",
	"can",
	"you",
	"帮我",
	"请问",
	"一下",
	"什么",
	"怎么",
	"为什么",
	"如何",
	"可以",
	"一个",
	"这个",
	"那个",
	"现在",
	"需要",
]);

/**
 * Extract bilingual search tokens (English words + CJK chunks and 2-grams) for lightweight,
 * dependency-free keyword matching across episodes and knowledge gaps.
 */
export function tokenizeQuery(text: string): Set<string> {
	const tokens = new Set<string>();
	const lower = text.toLowerCase();

	for (const match of lower.matchAll(/[a-z0-9][a-z0-9._-]{1,}/g)) {
		const word = match[0];
		if (!STOP_WORDS.has(word)) tokens.add(word);
	}

	for (const match of lower.matchAll(/[\u4e00-\u9fff]{2,}/g)) {
		const chunk = match[0];
		if (chunk.length <= 6 && !STOP_WORDS.has(chunk)) tokens.add(chunk);
		for (let i = 0; i < chunk.length - 1; i++) {
			const bigram = chunk.slice(i, i + 2);
			if (!STOP_WORDS.has(bigram)) tokens.add(bigram);
		}
	}

	return tokens;
}

function scoreOverlap(queryTokens: ReadonlySet<string>, targetText: string, tagText: string): number {
	if (queryTokens.size === 0) return 0;
	const targetTokens = tokenizeQuery(targetText);
	const tagTokens = tokenizeQuery(tagText);

	let score = 0;
	for (const token of queryTokens) {
		if (tagTokens.has(token)) score += 3;
		else if (targetTokens.has(token)) score += 1;
	}
	return score;
}

/**
 * Retrieve the top-K most relevant episodic memories and recurring knowledge gaps for `query`.
 * Returns `[]` when the query has no meaningful overlap with stored archives.
 */
export function recallRelevantMemories(options: {
	query: string;
	episodes: readonly MemoryEntry[];
	knowledgeGapsDir?: string;
	maxItems: number;
}): RecalledSnippet[] {
	const queryTokens = tokenizeQuery(options.query);
	if (queryTokens.size === 0 || options.maxItems <= 0) return [];

	const candidates: RecalledSnippet[] = [];

	for (const entry of options.episodes) {
		const score = scoreOverlap(queryTokens, `${entry.category} ${entry.content}`, entry.tags.join(" "));
		if (score <= 0) continue;
		candidates.push({
			source: "episode",
			id: entry.id,
			label: `归档记忆 / ${entry.category}`,
			text: entry.content,
			score,
		});
	}

	if (options.knowledgeGapsDir) {
		for (const doc of listTopicDocuments(options.knowledgeGapsDir)) {
			for (const gap of doc.entries) {
				const overlap = scoreOverlap(
					queryTokens,
					`${doc.topic} ${gap.gap} ${gap.questionSummaries.join(" ")}`,
					`${doc.topic} ${gap.tags.join(" ")}`,
				);
				if (overlap <= 0) continue;
				// Slight boost for recurring gaps so the assistant explains them more clearly.
				const frequencyBoost = Math.min(gap.count, 5) * 0.5;
				candidates.push({
					source: "knowledge-gap",
					id: gap.id,
					label: `历史知识盲区(${gap.gapType}, 频次${gap.count}) / ${doc.topic}`,
					text: gap.gap,
					score: overlap + frequencyBoost,
				});
			}
		}
	}

	return candidates.sort((a, b) => b.score - a.score).slice(0, options.maxItems);
}

/** Format recalled snippets into a compact named `<recalled_memory>` prompt section. */
export function formatRecalledPromptSection(snippets: readonly RecalledSnippet[]): string | undefined {
	if (snippets.length === 0) return undefined;
	const lines = snippets.map((item) => `- [${item.label}] ${item.text}`);
	return [
		"<recalled_memory>",
		"以下是与本轮提问相关的历史归档记忆与过往知识盲区（若命中历史盲区，请结合具体例子讲透，避免只给抽象术语）：",
		...lines,
		"</recalled_memory>",
	].join("\n");
}
