import type { Api, AssistantMessage, Context, Model } from "@earendil-works/pi-ai";
import type { FallbackSourceSpec } from "../llm-fallback/config.ts";
import type { SimpleCompleter } from "./extractor.ts";
import type { TopicDocument } from "./types.ts";

const GPT6_PREFERRED_ORDER = [
	"gpt-6.2-sol",
	"gpt-6-sol",
	"gpt-6.1-sol",
	"gpt-6.3-astra",
	"gpt-6.2-astra",
	"gpt-6-astra",
];
const MAX_DIGEST_CHARS = 28_000;
const REPORT_TIMEOUT_MS = 90_000;

function extractAssistantText(content: AssistantMessage["content"]): string {
	const parts: string[] = [];
	for (const block of content) {
		if (block.type === "text") parts.push(block.text);
	}
	return parts.join("\n").trim();
}

/**
 * Pick the model for `/gaps report`:
 * 1. Explicit `KNOWLEDGE_GAPS_ANALYST_MODEL` spec(s)
 * 2. Any available physical GPT-6 model (preferring non-openrouter-free relay models like `xixiapi/gpt-6.2-sol`)
 * 3. Current physical model or first available physical model
 */
export function selectAnalystModel(
	availableModels: readonly Model<Api>[],
	configuredSpecs: readonly FallbackSourceSpec[],
	currentModel?: Model<Api>,
): Model<Api> | undefined {
	const physical = availableModels.filter((model) => model.api !== "pi-virtual");
	if (physical.length === 0) return undefined;

	// 1. Explicit configured analyst model(s)
	for (const spec of configuredSpecs) {
		const exact = physical.find(
			(model) => model.provider === spec.provider && (spec.model === "*" || model.id === spec.model),
		);
		if (exact) return exact;
	}

	// 2. GPT-6 family (prefer custom relay providers over openrouter-free)
	const gpt6Models = physical.filter((model) => /gpt-6/i.test(model.id));
	if (gpt6Models.length > 0) {
		const rankModel = (model: Model<Api>): number => {
			const providerPenalty = model.provider === "openrouter-free" ? 100 : 0;
			const exactIndex = GPT6_PREFERRED_ORDER.indexOf(model.id.toLowerCase());
			const modelRank = exactIndex >= 0 ? exactIndex : 50;
			return providerPenalty + modelRank;
		};
		return [...gpt6Models].sort((a, b) => rankModel(a) - rankModel(b))[0];
	}

	// 3. Fallback to current physical model or first available physical model
	if (currentModel && currentModel.api !== "pi-virtual") {
		const matched = physical.find((m) => m.provider === currentModel.provider && m.id === currentModel.id);
		if (matched) return matched;
	}
	return physical[0];
}

/** Build a structured digest of all recorded topic documents for GPT-6 deep analysis. */
export function buildAnalysisDigest(docs: readonly TopicDocument[]): string {
	const sortedDocs = [...docs].sort((a, b) => {
		const totalA = a.entries.reduce((sum, e) => sum + e.count, 0);
		const totalB = b.entries.reduce((sum, e) => sum + e.count, 0);
		return totalB - totalA;
	});

	const sections: string[] = [];
	let currentChars = 0;

	for (const doc of sortedDocs) {
		const lines = [`## 主题: ${doc.topic} (最近更新: ${doc.updatedAt || "未知"})`];
		for (const entry of doc.entries) {
			lines.push(
				`- [${entry.gapType}] ${entry.gap} | 频次=${entry.count} | 标签=${entry.tags.join(",") || "无"} | 最近=${entry.lastSeen}`,
			);
			for (const summary of entry.questionSummaries.slice(-3)) {
				lines.push(`  * 提问摘要: ${summary}`);
			}
		}
		const block = lines.join("\n");
		if (currentChars + block.length > MAX_DIGEST_CHARS && sections.length > 0) {
			sections.push("\n...（其余低频主题已截断以控制上下文长度）");
			break;
		}
		sections.push(block);
		currentChars += block.length;
	}

	return sections.join("\n\n");
}

/** Generate a comprehensive Markdown analysis report across all recorded knowledge gaps using GPT-6. */
export async function generateGapAnalysisReport(options: {
	docs: readonly TopicDocument[];
	model: Model<Api>;
	complete: SimpleCompleter;
	signal?: AbortSignal;
}): Promise<{ modelKey: string; markdown: string }> {
	const totalEntries = options.docs.reduce((sum, doc) => sum + doc.entries.length, 0);
	const totalOccurrences = options.docs.reduce(
		(sum, doc) => sum + doc.entries.reduce((entrySum, entry) => entrySum + entry.count, 0),
		0,
	);
	const digest = buildAnalysisDigest(options.docs);

	const context: Context = {
		systemPrompt: [
			"你是一位面向个人用户的知识体系与业务分析专家。",
			"请基于用户长期沉淀的个人知识盲区数据，输出一份结构清晰、具体可执行的 Markdown 深度分析报告。",
			"要求：",
			"1. 给出总览统计与核心洞察（不要复述原始列表，要提炼规律）。",
			"2. 按高频盲区 TOP 排行与跨主题薄弱环节做聚类归因。",
			"3. 分析困惑类型分布（概念不清 / 操作不会 / 排错卡壳 / 业务规则疑问）背后的根因。",
			"4. 给出按优先级排序的具体补齐路径与可执行学习/沉淀动作（P0 / P1 / P2）。",
			"5. 使用简洁直接的技术中文，不使用表情符号。",
		].join("\n"),
		messages: [
			{
				role: "user",
				content: [
					`统计概览：共 ${options.docs.length} 个主题、${totalEntries} 条去重盲区、累计出现 ${totalOccurrences} 次。`,
					"",
					"以下是按主题整理的盲区数据：",
					"",
					digest,
				].join("\n"),
				timestamp: Date.now(),
			},
		],
	};

	const timeoutSignal = AbortSignal.timeout(REPORT_TIMEOUT_MS);
	const combinedSignal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
	const response = await options.complete(options.model, context, {
		signal: combinedSignal,
		maxTokens: 4096,
	});
	if (response.stopReason === "error" || response.stopReason === "aborted") {
		throw new Error(response.errorMessage || `Report generation failed (${response.stopReason})`);
	}

	const body = extractAssistantText(response.content);
	if (!body) throw new Error("Analyst model returned an empty report");

	const modelKey = `${options.model.provider}/${options.model.id}`;
	const header = [
		"---",
		`generatedAt: ${JSON.stringify(new Date().toISOString())}`,
		`analystModel: ${JSON.stringify(modelKey)}`,
		`topics: ${options.docs.length}`,
		`entries: ${totalEntries}`,
		`totalOccurrences: ${totalOccurrences}`,
		"---",
		"",
	].join("\n");

	return { modelKey, markdown: `${header}${body}\n` };
}
