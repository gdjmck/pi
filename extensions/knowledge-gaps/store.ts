import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import {
	type ExtractedGap,
	type GapType,
	type KnowledgeGapEntry,
	normalizeGapType,
	type TopicDocument,
} from "./types.ts";

const INDEX_FILENAME = "INDEX.md";
const MAX_QUESTION_SUMMARIES = 10;
const MAX_SESSION_IDS = 20;

/** Convert a topic title into a clean, cross-platform filename slug (keeps Unicode/CJK). */
export function slugifyTopic(topic: string): string {
	const cleaned = topic
		.trim()
		.toLowerCase()
		.replace(/[\\/:*?"<>|]+/g, "-")
		.replace(/\s+/g, "-")
		.replace(/-+/g, "-")
		.replace(/^-|-$/g, "");
	if (cleaned && cleaned !== "index") return cleaned.slice(0, 80);
	const digest = createHash("sha256").update(topic.trim()).digest("hex").slice(0, 10);
	return `topic-${digest}`;
}

/** Stable normalized identifier used to deduplicate similar gaps within a topic. */
export function buildGapId(gap: string): string {
	const normalized = gap
		.trim()
		.toLowerCase()
		.replace(/[\s\-_.,，。！？!?：:；;()（）[\]【】"'`]+/g, "-")
		.replace(/^-|-$/g, "");
	if (normalized.length > 0 && normalized.length <= 64) return normalized;
	const digest = createHash("sha256").update(gap.trim().toLowerCase()).digest("hex").slice(0, 12);
	return `${normalized.slice(0, 48)}-${digest}`.replace(/^-/, "");
}

function escapeYamlString(value: string): string {
	return JSON.stringify(value);
}

function parseBacktickList(raw: string): string[] {
	const items: string[] = [];
	const regex = /`([^`]+)`/g;
	for (const match of raw.matchAll(regex)) {
		const value = match[1].trim();
		if (value) items.push(value);
	}
	if (items.length > 0) return items;
	return raw
		.split(",")
		.map((part) => part.trim())
		.filter(Boolean);
}

function dedupeAppend(existing: readonly string[], addition: string, maxItems: number): string[] {
	const trimmed = addition.trim();
	if (!trimmed) return [...existing];
	const next = existing.includes(trimmed) ? [...existing] : [...existing, trimmed];
	return next.length > maxItems ? next.slice(next.length - maxItems) : next;
}

function mergeTags(existing: readonly string[], additions: readonly string[]): string[] {
	const seen = new Set<string>();
	const merged: string[] = [];
	for (const tag of [...existing, ...additions]) {
		const normalized = tag.trim();
		if (!normalized) continue;
		const key = normalized.toLowerCase();
		if (seen.has(key)) continue;
		seen.add(key);
		merged.push(normalized);
	}
	return merged;
}

/** Parse a topic Markdown document back into structured `TopicDocument` data. */
export function parseTopicMarkdown(content: string, filePath: string): TopicDocument {
	const lines = content.split(/\r?\n/);
	let topic = basename(filePath, ".md");
	let updatedAt = "";
	let cursor = 0;

	if (lines[0]?.trim() === "---") {
		cursor = 1;
		while (cursor < lines.length && lines[cursor].trim() !== "---") {
			const line = lines[cursor];
			const topicMatch = /^topic:\s*(.+)$/.exec(line);
			if (topicMatch) {
				try {
					const parsed: unknown = JSON.parse(topicMatch[1].trim());
					if (typeof parsed === "string" && parsed.trim()) topic = parsed.trim();
				} catch {
					topic = topicMatch[1].trim().replace(/^["']|["']$/g, "");
				}
			}
			const updatedMatch = /^updatedAt:\s*(.+)$/.exec(line);
			if (updatedMatch) {
				updatedAt = updatedMatch[1].trim().replace(/^["']|["']$/g, "");
			}
			cursor++;
		}
		if (cursor < lines.length && lines[cursor].trim() === "---") cursor++;
	}

	const entries: KnowledgeGapEntry[] = [];
	let current: KnowledgeGapEntry | undefined;
	let inSummaries = false;

	for (; cursor < lines.length; cursor++) {
		const line = lines[cursor];
		const headingMatch = /^###\s+\d+\.\s+(.+)$/.exec(line.trim());
		if (headingMatch) {
			if (current) entries.push(current);
			const gapTitle = headingMatch[1].trim();
			current = {
				id: buildGapId(gapTitle),
				topic,
				gap: gapTitle,
				gapType: "概念不清",
				tags: [],
				count: 1,
				firstSeen: updatedAt || new Date().toISOString(),
				lastSeen: updatedAt || new Date().toISOString(),
				sessionIds: [],
				questionSummaries: [],
			};
			inSummaries = false;
			continue;
		}
		if (!current) continue;

		if (inSummaries) {
			const summaryMatch = /^\s+-\s+(.+)$/.exec(line);
			if (summaryMatch) {
				current.questionSummaries.push(summaryMatch[1].trim());
				continue;
			}
			if (line.trim() !== "") inSummaries = false;
		}

		const fieldMatch = /^-\s+\*\*(.+?)\*\*:\s*(.*)$/.exec(line.trim());
		if (!fieldMatch) continue;
		const label = fieldMatch[1].trim();
		const value = fieldMatch[2].trim();

		switch (label) {
			case "gapId":
				current.id = value.replace(/^`|`$/g, "").trim() || current.id;
				break;
			case "困惑类型":
				current.gapType = normalizeGapType(value);
				break;
			case "出现频次": {
				const parsed = Number.parseInt(value, 10);
				if (Number.isFinite(parsed) && parsed > 0) current.count = parsed;
				break;
			}
			case "标签":
				current.tags = parseBacktickList(value);
				break;
			case "首次记录":
				if (value) current.firstSeen = value;
				break;
			case "最近记录":
				if (value) current.lastSeen = value;
				break;
			case "会话ID":
				current.sessionIds = parseBacktickList(value);
				break;
			case "提问摘要":
				inSummaries = true;
				break;
		}
	}

	if (current) entries.push(current);

	return {
		topic,
		slug: basename(filePath, ".md"),
		filePath,
		updatedAt,
		entries,
	};
}

/** Render a `TopicDocument` into clean, Obsidian-friendly, round-trip parseable Markdown. */
export function renderTopicMarkdown(doc: TopicDocument): string {
	const sortedEntries = [...doc.entries].sort((a, b) => {
		if (b.count !== a.count) return b.count - a.count;
		return b.lastSeen.localeCompare(a.lastSeen);
	});
	const totalCount = sortedEntries.reduce((sum, entry) => sum + entry.count, 0);
	const allTags = mergeTags(
		[],
		sortedEntries.flatMap((entry) => entry.tags),
	);

	const lines: string[] = [
		"---",
		`topic: ${escapeYamlString(doc.topic)}`,
		`updatedAt: ${escapeYamlString(doc.updatedAt)}`,
		`entryCount: ${sortedEntries.length}`,
		`totalCount: ${totalCount}`,
		`tags: [${allTags.map((tag) => escapeYamlString(tag)).join(", ")}]`,
		"---",
		"",
		`# ${doc.topic}`,
		"",
		"## 盲区记录",
		"",
	];

	for (const [index, entry] of sortedEntries.entries()) {
		lines.push(`### ${index + 1}. ${entry.gap}`);
		lines.push(`- **gapId**: \`${entry.id}\``);
		lines.push(`- **困惑类型**: ${entry.gapType}`);
		lines.push(`- **出现频次**: ${entry.count}`);
		lines.push(`- **标签**: ${entry.tags.length > 0 ? entry.tags.map((t) => `\`${t}\``).join(", ") : "(无)"}`);
		lines.push(`- **首次记录**: ${entry.firstSeen}`);
		lines.push(`- **最近记录**: ${entry.lastSeen}`);
		lines.push(
			`- **会话ID**: ${entry.sessionIds.length > 0 ? entry.sessionIds.map((s) => `\`${s}\``).join(", ") : "(无)"}`,
		);
		lines.push("- **提问摘要**:");
		for (const summary of entry.questionSummaries) {
			lines.push(`  - ${summary.replace(/\r?\n+/g, " ").trim()}`);
		}
		lines.push("");
	}

	return `${lines.join("\n").trimEnd()}\n`;
}

function dominantGapType(entries: readonly KnowledgeGapEntry[]): GapType | "-" {
	const counts = new Map<GapType, number>();
	for (const entry of entries) {
		counts.set(entry.gapType, (counts.get(entry.gapType) ?? 0) + entry.count);
	}
	let best: GapType | "-" = "-";
	let bestCount = 0;
	for (const [type, count] of counts.entries()) {
		if (count > bestCount) {
			best = type;
			bestCount = count;
		}
	}
	return best;
}

/** Render the aggregate `INDEX.md` overview across all topic Markdown files. */
export function renderIndexMarkdown(docs: readonly TopicDocument[], updatedAt: string): string {
	const sortedDocs = [...docs].sort((a, b) => {
		const totalA = a.entries.reduce((sum, e) => sum + e.count, 0);
		const totalB = b.entries.reduce((sum, e) => sum + e.count, 0);
		if (totalB !== totalA) return totalB - totalA;
		return b.updatedAt.localeCompare(a.updatedAt);
	});

	const totalEntries = sortedDocs.reduce((sum, doc) => sum + doc.entries.length, 0);
	const totalOccurrences = sortedDocs.reduce((sum, doc) => sum + doc.entries.reduce((s, e) => s + e.count, 0), 0);

	const lines: string[] = [
		"# 个人知识盲区总索引",
		"",
		`- **更新时间**: ${updatedAt}`,
		`- **主题总数**: ${sortedDocs.length}`,
		`- **盲区条目数**: ${totalEntries}`,
		`- **累计出现频次**: ${totalOccurrences}`,
		"",
		"## 按主题汇总",
		"",
		"| 主题 | 盲区条目 | 累计频次 | 主要困惑类型 | 最近更新 | 文档 |",
		"|---|---:|---:|---|---|---|",
	];

	if (sortedDocs.length === 0) {
		lines.push("| (暂无记录) | 0 | 0 | - | - | - |");
	} else {
		for (const doc of sortedDocs) {
			const total = doc.entries.reduce((sum, e) => sum + e.count, 0);
			const fileName = basename(doc.filePath);
			lines.push(
				`| ${doc.topic.replace(/\|/g, "\\|")} | ${doc.entries.length} | ${total} | ${dominantGapType(doc.entries)} | ${doc.updatedAt || "-"} | [${fileName}](./${fileName}) |`,
			);
		}
	}

	const topEntries = sortedDocs
		.flatMap((doc) => doc.entries)
		.sort((a, b) => (b.count !== a.count ? b.count - a.count : b.lastSeen.localeCompare(a.lastSeen)))
		.slice(0, 10);

	lines.push("", "## 高频盲区 Top 10", "");
	if (topEntries.length === 0) {
		lines.push("（暂无记录）");
	} else {
		for (const [index, entry] of topEntries.entries()) {
			lines.push(`${index + 1}. **[${entry.topic}]** ${entry.gap}（${entry.gapType}，频次: ${entry.count}）`);
		}
	}

	return `${lines.join("\n")}\n`;
}

/** Read all topic Markdown documents from `storageDir` (excluding `INDEX.md` and subdirectories). */
export function listTopicDocuments(storageDir: string): TopicDocument[] {
	if (!existsSync(storageDir)) return [];
	const docs: TopicDocument[] = [];
	for (const entry of readdirSync(storageDir, { withFileTypes: true })) {
		if (!entry.isFile()) continue;
		if (!entry.name.endsWith(".md") || entry.name === INDEX_FILENAME) continue;
		const filePath = join(storageDir, entry.name);
		try {
			docs.push(parseTopicMarkdown(readFileSync(filePath, "utf8"), filePath));
		} catch {
			// Skip unreadable files rather than failing the whole store.
		}
	}
	return docs;
}

/**
 * Serialized Markdown store that groups knowledge gaps by topic, deduplicates repeated gaps
 * within each topic by incrementing `count`, and keeps `INDEX.md` synchronized.
 */
export class KnowledgeGapMarkdownStore {
	private readonly storageDir: string;
	private writeChain: Promise<void> = Promise.resolve();

	constructor(storageDir: string) {
		this.storageDir = storageDir;
	}

	getStorageDir(): string {
		return this.storageDir;
	}

	listTopics(): TopicDocument[] {
		return listTopicDocuments(this.storageDir);
	}

	/** Append or merge extracted gaps into their corresponding topic Markdown files and update `INDEX.md`. */
	async upsertGaps(
		gaps: readonly ExtractedGap[],
		metadata: { sessionId: string; timestamp?: string },
	): Promise<{ updatedTopics: string[]; totalWritten: number }> {
		if (gaps.length === 0) return { updatedTopics: [], totalWritten: 0 };

		let result: { updatedTopics: string[]; totalWritten: number } = { updatedTopics: [], totalWritten: 0 };
		const next = this.writeChain.then(() => {
			result = this.upsertGapsSync(gaps, metadata);
		});
		this.writeChain = next.catch(() => {});
		await next;
		return result;
	}

	private upsertGapsSync(
		gaps: readonly ExtractedGap[],
		metadata: { sessionId: string; timestamp?: string },
	): { updatedTopics: string[]; totalWritten: number } {
		mkdirSync(this.storageDir, { recursive: true });
		const timestamp = metadata.timestamp ?? new Date().toISOString();

		const existingDocs = listTopicDocuments(this.storageDir);
		const docsByNormalizedTopic = new Map<string, TopicDocument>();
		for (const doc of existingDocs) {
			docsByNormalizedTopic.set(doc.topic.trim().toLowerCase(), doc);
		}

		const touchedSlugs = new Set<string>();
		let totalWritten = 0;

		for (const item of gaps) {
			const topic = item.topic.trim();
			const gapTitle = item.gap.trim();
			if (!topic || !gapTitle) continue;

			const topicKey = topic.toLowerCase();
			let doc = docsByNormalizedTopic.get(topicKey);
			if (!doc) {
				const slug = slugifyTopic(topic);
				doc = {
					topic,
					slug,
					filePath: join(this.storageDir, `${slug}.md`),
					updatedAt: timestamp,
					entries: [],
				};
				docsByNormalizedTopic.set(topicKey, doc);
			}

			const gapId = buildGapId(gapTitle);
			const existingEntry = doc.entries.find(
				(entry) => entry.id === gapId || entry.gap.trim().toLowerCase() === gapTitle.toLowerCase(),
			);

			if (existingEntry) {
				existingEntry.count += 1;
				existingEntry.lastSeen = timestamp;
				existingEntry.gapType = item.gapType;
				existingEntry.tags = mergeTags(existingEntry.tags, item.tags);
				existingEntry.sessionIds = dedupeAppend(existingEntry.sessionIds, metadata.sessionId, MAX_SESSION_IDS);
				existingEntry.questionSummaries = dedupeAppend(
					existingEntry.questionSummaries,
					item.questionSummary,
					MAX_QUESTION_SUMMARIES,
				);
			} else {
				doc.entries.push({
					id: gapId,
					topic: doc.topic,
					gap: gapTitle,
					gapType: item.gapType,
					tags: mergeTags([], item.tags),
					count: 1,
					firstSeen: timestamp,
					lastSeen: timestamp,
					sessionIds: metadata.sessionId ? [metadata.sessionId] : [],
					questionSummaries: item.questionSummary.trim() ? [item.questionSummary.trim()] : [],
				});
			}

			doc.updatedAt = timestamp;
			touchedSlugs.add(doc.slug);
			totalWritten++;
		}

		const allDocs = Array.from(docsByNormalizedTopic.values());
		const updatedTopics: string[] = [];
		for (const doc of allDocs) {
			if (!touchedSlugs.has(doc.slug)) continue;
			writeFileSync(doc.filePath, renderTopicMarkdown(doc), "utf8");
			updatedTopics.push(doc.topic);
		}

		if (updatedTopics.length > 0) {
			writeFileSync(join(this.storageDir, INDEX_FILENAME), renderIndexMarkdown(allDocs, timestamp), "utf8");
		}

		return { updatedTopics, totalWritten };
	}

	/** Save a generated GPT-6 analysis report under `<storageDir>/reports/`. */
	saveReport(reportMarkdown: string, timestamp: Date = new Date()): string {
		const reportsDir = join(this.storageDir, "reports");
		mkdirSync(reportsDir, { recursive: true });
		const pad = (n: number) => String(n).padStart(2, "0");
		const stamp = [
			timestamp.getFullYear(),
			pad(timestamp.getMonth() + 1),
			pad(timestamp.getDate()),
			"-",
			pad(timestamp.getHours()),
			pad(timestamp.getMinutes()),
			pad(timestamp.getSeconds()),
		].join("");
		const reportPath = join(reportsDir, `report-${stamp}.md`);
		writeFileSync(reportPath, `${reportMarkdown.trimEnd()}\n`, "utf8");
		return reportPath;
	}
}
