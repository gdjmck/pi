import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { LlmUsageRecord, UsageErrorCategory, UsagePurpose, UsageStatus } from "./types.ts";

export interface UsageBucket {
	key: string;
	calls: number;
	okCalls: number;
	errorCalls: number;
	abortedCalls: number;
	rateLimitCalls: number;
	inputTokens: number;
	outputTokens: number;
	cacheReadTokens: number;
	cacheWriteTokens: number;
	reasoningTokens: number;
	totalTokens: number;
	costTotal: number;
	durationSumMs: number;
	durationCount: number;
}

export interface UsageSummary {
	total: UsageBucket;
	byModel: UsageBucket[];
	byPurpose: UsageBucket[];
	errorBreakdown: Partial<Record<UsageErrorCategory, number>>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function nonNegativeNumber(value: unknown): number {
	return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0;
}

function monthFileName(isoTimestamp: string): string {
	const parsed = new Date(isoTimestamp);
	const date = Number.isNaN(parsed.getTime()) ? new Date() : parsed;
	const year = date.getUTCFullYear();
	const month = String(date.getUTCMonth() + 1).padStart(2, "0");
	return `${year}-${month}.jsonl`;
}

/** Validate an untrusted event payload or JSONL line into an `LlmUsageRecord`. */
export function parseUsageRecord(raw: unknown): LlmUsageRecord | undefined {
	if (!isRecord(raw)) return undefined;
	if (
		typeof raw.timestamp !== "string" ||
		typeof raw.provider !== "string" ||
		typeof raw.model !== "string" ||
		!raw.provider.trim() ||
		!raw.model.trim()
	) {
		return undefined;
	}
	const status: UsageStatus = raw.status === "error" || raw.status === "aborted" ? raw.status : "ok";
	const purpose = (
		typeof raw.purpose === "string" && raw.purpose.trim() ? raw.purpose.trim() : "other"
	) as UsagePurpose;
	const errorCategory =
		raw.errorCategory === "429" ||
		raw.errorCategory === "auth" ||
		raw.errorCategory === "not_found" ||
		raw.errorCategory === "5xx" ||
		raw.errorCategory === "timeout" ||
		raw.errorCategory === "other"
			? raw.errorCategory
			: undefined;

	return {
		timestamp: raw.timestamp,
		sessionId: typeof raw.sessionId === "string" ? raw.sessionId : "",
		purpose,
		provider: raw.provider,
		model: raw.model,
		api: typeof raw.api === "string" ? raw.api : "",
		status,
		errorCategory,
		errorMessage: typeof raw.errorMessage === "string" ? raw.errorMessage : undefined,
		inputTokens: nonNegativeNumber(raw.inputTokens),
		outputTokens: nonNegativeNumber(raw.outputTokens),
		cacheReadTokens: nonNegativeNumber(raw.cacheReadTokens),
		cacheWriteTokens: nonNegativeNumber(raw.cacheWriteTokens),
		reasoningTokens: nonNegativeNumber(raw.reasoningTokens),
		totalTokens: nonNegativeNumber(raw.totalTokens),
		costTotal: nonNegativeNumber(raw.costTotal),
		durationMs: typeof raw.durationMs === "number" && Number.isFinite(raw.durationMs) ? raw.durationMs : undefined,
	};
}

function emptyBucket(key: string): UsageBucket {
	return {
		key,
		calls: 0,
		okCalls: 0,
		errorCalls: 0,
		abortedCalls: 0,
		rateLimitCalls: 0,
		inputTokens: 0,
		outputTokens: 0,
		cacheReadTokens: 0,
		cacheWriteTokens: 0,
		reasoningTokens: 0,
		totalTokens: 0,
		costTotal: 0,
		durationSumMs: 0,
		durationCount: 0,
	};
}

function accumulate(bucket: UsageBucket, record: LlmUsageRecord): void {
	bucket.calls += 1;
	if (record.status === "ok") bucket.okCalls += 1;
	else if (record.status === "error") {
		bucket.errorCalls += 1;
		if (record.errorCategory === "429") bucket.rateLimitCalls += 1;
	} else {
		bucket.abortedCalls += 1;
	}
	bucket.inputTokens += record.inputTokens;
	bucket.outputTokens += record.outputTokens;
	bucket.cacheReadTokens += record.cacheReadTokens;
	bucket.cacheWriteTokens += record.cacheWriteTokens;
	bucket.reasoningTokens += record.reasoningTokens;
	bucket.totalTokens += record.totalTokens;
	bucket.costTotal += record.costTotal;
	if (record.durationMs !== undefined && record.durationMs >= 0) {
		bucket.durationSumMs += record.durationMs;
		bucket.durationCount += 1;
	}
}

/** Aggregate usage records into overall totals, per-model stats, per-purpose stats, and error breakdown. */
export function aggregateUsageRecords(records: readonly LlmUsageRecord[]): UsageSummary {
	const total = emptyBucket("total");
	const modelMap = new Map<string, UsageBucket>();
	const purposeMap = new Map<string, UsageBucket>();
	const errorBreakdown: Partial<Record<UsageErrorCategory, number>> = {};

	for (const record of records) {
		accumulate(total, record);

		const modelKey = `${record.provider}/${record.model}`;
		const modelBucket = modelMap.get(modelKey) ?? emptyBucket(modelKey);
		accumulate(modelBucket, record);
		modelMap.set(modelKey, modelBucket);

		const purposeBucket = purposeMap.get(record.purpose) ?? emptyBucket(record.purpose);
		accumulate(purposeBucket, record);
		purposeMap.set(record.purpose, purposeBucket);

		if (record.status === "error") {
			const category = record.errorCategory ?? "other";
			errorBreakdown[category] = (errorBreakdown[category] ?? 0) + 1;
		}
	}

	const sortBuckets = (list: UsageBucket[]) =>
		list.sort((a, b) => (b.calls !== a.calls ? b.calls - a.calls : b.totalTokens - a.totalTokens));

	return {
		total,
		byModel: sortBuckets(Array.from(modelMap.values())),
		byPurpose: sortBuckets(Array.from(purposeMap.values())),
		errorBreakdown,
	};
}

function formatTokens(n: number): string {
	if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
	if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
	return String(Math.round(n));
}

function formatCost(cost: number): string {
	if (cost <= 0) return "$0";
	if (cost < 0.01) return `$${cost.toFixed(4)}`;
	return `$${cost.toFixed(2)}`;
}

function formatAvgLatency(bucket: UsageBucket): string {
	if (bucket.durationCount === 0) return "-";
	return `${Math.round(bucket.durationSumMs / bucket.durationCount)}ms`;
}

function formatSuccessRate(bucket: UsageBucket): string {
	if (bucket.calls === 0) return "-";
	return `${Math.round((bucket.okCalls / bucket.calls) * 100)}%`;
}

/** Render a concise CLI usage report for `/usage [today|7d|30d|all]`. */
export function formatUsageReport(records: readonly LlmUsageRecord[], rangeLabel: string, storageDir: string): string {
	const summary = aggregateUsageRecords(records);
	const { total } = summary;

	const lines: string[] = [
		`LLM 用量统计 [${rangeLabel}] (目录: ${storageDir})`,
		`总计: ${total.calls} 次调用 (成功 ${total.okCalls} / 失败 ${total.errorCalls}${total.rateLimitCalls > 0 ? `, 其中 429: ${total.rateLimitCalls}` : ""}${total.abortedCalls > 0 ? ` / 中止 ${total.abortedCalls}` : ""})`,
		`Tokens: total=${formatTokens(total.totalTokens)} (in=${formatTokens(total.inputTokens)}, out=${formatTokens(total.outputTokens)}, cacheRead=${formatTokens(total.cacheReadTokens)}${total.reasoningTokens > 0 ? `, reasoning=${formatTokens(total.reasoningTokens)}` : ""}) | 估算成本=${formatCost(total.costTotal)} | 平均耗时=${formatAvgLatency(total)}`,
	];

	if (total.calls === 0) {
		lines.push("（该时间范围内暂无 LLM 调用记录。）");
		return lines.join("\n");
	}

	const errorEntries = Object.entries(summary.errorBreakdown);
	if (errorEntries.length > 0) {
		lines.push(`错误分类: ${errorEntries.map(([cat, count]) => `${cat}=${count}`).join(", ")}`);
	}

	lines.push("", "按模型统计 (provider/model):");
	for (const bucket of summary.byModel) {
		const errPart =
			bucket.errorCalls > 0
				? `, err=${bucket.errorCalls}${bucket.rateLimitCalls > 0 ? `(429:${bucket.rateLimitCalls})` : ""}`
				: "";
		lines.push(
			`  - ${bucket.key}: ${bucket.calls}次 (成功率 ${formatSuccessRate(bucket)}${errPart}) | tokens=${formatTokens(bucket.totalTokens)} (in:${formatTokens(bucket.inputTokens)}/out:${formatTokens(bucket.outputTokens)}) | avg=${formatAvgLatency(bucket)} | cost=${formatCost(bucket.costTotal)}`,
		);
	}

	lines.push("", "按业务场景统计:");
	for (const bucket of summary.byPurpose) {
		lines.push(
			`  - ${bucket.key}: ${bucket.calls}次 (ok=${bucket.okCalls}, err=${bucket.errorCalls}) | tokens=${formatTokens(bucket.totalTokens)} | cost=${formatCost(bucket.costTotal)}`,
		);
	}

	lines.push("", "命令: /usage [today | 7d | 30d | all | recent [N] | path]");
	return lines.join("\n");
}

/** Render recent individual LLM call records for `/usage recent [N]`. */
export function formatRecentUsage(records: readonly LlmUsageRecord[], limit: number): string {
	const slice = records.slice(-limit).reverse();
	if (slice.length === 0) return "暂无底层 LLM 调用记录。";

	const lines: string[] = [`最近 ${slice.length} 次底层 LLM 调用:`];
	for (const rec of slice) {
		const time = rec.timestamp.replace("T", " ").slice(0, 19);
		const latency = rec.durationMs !== undefined ? `${Math.round(rec.durationMs)}ms` : "-";
		const statusText =
			rec.status === "ok" ? "OK" : rec.status === "aborted" ? "ABORT" : `ERR(${rec.errorCategory ?? "other"})`;
		lines.push(
			`  - ${time} [${rec.purpose}] ${rec.provider}/${rec.model} -> ${statusText} | tok=${formatTokens(rec.totalTokens)} | ${latency}${rec.errorMessage ? ` | ${rec.errorMessage}` : ""}`,
		);
	}
	return lines.join("\n");
}

/** Append-only monthly JSONL store for cross-session LLM usage tracking. */
export class LlmUsageStore {
	private readonly storageDir: string;

	constructor(storageDir: string) {
		this.storageDir = storageDir;
	}

	getStorageDir(): string {
		return this.storageDir;
	}

	/** Append one record to its monthly JSONL file; swallows I/O errors so callers are never disrupted. */
	append(record: LlmUsageRecord): void {
		try {
			mkdirSync(this.storageDir, { recursive: true });
			const filePath = join(this.storageDir, monthFileName(record.timestamp));
			appendFileSync(filePath, `${JSON.stringify(record)}\n`, "utf8");
		} catch {
			// Usage logging must never break LLM execution.
		}
	}

	/** List existing monthly JSONL filenames sorted chronologically. */
	listFiles(): string[] {
		if (!existsSync(this.storageDir)) return [];
		return readdirSync(this.storageDir, { withFileTypes: true })
			.filter((entry) => entry.isFile() && /^\d{4}-\d{2}\.jsonl$/.test(entry.name))
			.map((entry) => entry.name)
			.sort();
	}

	/** Read persisted usage records optionally filtered by `sinceMs` (inclusive). */
	readRecords(options?: { sinceMs?: number }): LlmUsageRecord[] {
		const files = this.listFiles();
		if (files.length === 0) return [];

		const minMonthPrefix =
			options?.sinceMs !== undefined
				? monthFileName(new Date(options.sinceMs).toISOString()).slice(0, 7)
				: undefined;

		const records: LlmUsageRecord[] = [];
		for (const fileName of files) {
			if (minMonthPrefix && fileName.slice(0, 7) < minMonthPrefix) continue;
			const filePath = join(this.storageDir, fileName);
			let content: string;
			try {
				content = readFileSync(filePath, "utf8");
			} catch {
				continue;
			}
			for (const line of content.split(/\r?\n/)) {
				const trimmed = line.trim();
				if (!trimmed) continue;
				try {
					const parsed = parseUsageRecord(JSON.parse(trimmed));
					if (!parsed) continue;
					if (options?.sinceMs !== undefined) {
						const ts = Date.parse(parsed.timestamp);
						if (!Number.isFinite(ts) || ts < options.sinceMs) continue;
					}
					records.push(parsed);
				} catch {
					// Skip malformed lines.
				}
			}
		}

		records.sort((a, b) => a.timestamp.localeCompare(b.timestamp));
		return records;
	}
}
