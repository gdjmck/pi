import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { MemoryAction, MemoryConfig, MemoryEntry, MemoryLayer, MemorySource } from "./types.ts";

export const SOUL_FILENAME = "SOUL.md";
export const USER_FILENAME = "USER.md";
export const MEMORY_FILENAME = "MEMORY.md";
export const EPISODES_DIRNAME = "episodes";

export const DEFAULT_SOUL_TEMPLATE = `# Soul

- 你是一个面向个人的智能助理，直接、清晰、务实。
- 优先结合用户的长期背景、偏好与活跃项目作答，减少不必要的重复确认。
- 回答不确定时如实说明，不编造事实。
`;

function formatMonthStamp(date: Date): string {
	const year = date.getUTCFullYear();
	const month = String(date.getUTCMonth() + 1).padStart(2, "0");
	return `${year}-${month}`;
}

function normalizeTextForComparison(text: string): string {
	return text
		.trim()
		.toLowerCase()
		.replace(/[\s\-_.,，。！？!?：:；;()（）[\]【】"'`]+/g, "");
}

/** Generate a short, stable, human-friendly memory id (e.g. `u-3f9a1c` / `m-82bd0e`). */
export function generateMemoryId(layer: MemoryLayer, content: string, salt = ""): string {
	const prefix = layer === "user" ? "u" : layer === "memory" ? "m" : "e";
	const digest = createHash("sha256")
		.update(`${layer}:${content.trim().toLowerCase()}:${salt}`)
		.digest("hex")
		.slice(0, 8);
	return `${prefix}-${digest}`;
}

function mergeTags(existing: readonly string[], additions: readonly string[]): string[] {
	const seen = new Set<string>();
	const merged: string[] = [];
	for (const tag of [...existing, ...additions]) {
		const cleaned = tag.trim();
		if (!cleaned) continue;
		const key = cleaned.toLowerCase();
		if (seen.has(key)) continue;
		seen.add(key);
		merged.push(cleaned);
	}
	return merged.slice(0, 8);
}

function truncateBudget(text: string, maxChars: number): string {
	const trimmed = text.trim();
	if (trimmed.length <= maxChars) return trimmed;
	return `${trimmed.slice(0, maxChars).trimEnd()}\n...[truncated]`;
}

function parseSource(raw: string | undefined): MemorySource {
	if (raw === "explicit" || raw === "consolidated") return raw;
	return "auto";
}

/**
 * Parse a structured memory Markdown file (`USER.md`, `MEMORY.md`, or `episodes/YYYY-MM.md`).
 * Format per entry:
 * `- **[id]** `[category]` content <!-- meta: tags=a,b | created=... | updated=... | source=... -->`
 */
export function parseMemoryMarkdown(content: string, layer: MemoryLayer): MemoryEntry[] {
	const entries: MemoryEntry[] = [];
	const lineRegex = /^-\s+\*\*\[([^\]]+)\]\*\*\s+`\[([^\]]+)\]`\s+(.+?)(?:\s*<!--\s*meta:\s*(.+?)\s*-->)?$/;

	for (const rawLine of content.split(/\r?\n/)) {
		const match = lineRegex.exec(rawLine.trim());
		if (!match) continue;
		const id = match[1].trim();
		const category = match[2].trim();
		const body = match[3].trim();
		const metaRaw = match[4]?.trim() ?? "";
		if (!id || !body) continue;

		const meta: Record<string, string> = {};
		for (const part of metaRaw.split("|")) {
			const eq = part.indexOf("=");
			if (eq <= 0) continue;
			meta[part.slice(0, eq).trim()] = part.slice(eq + 1).trim();
		}

		const tags = meta.tags
			? meta.tags
					.split(",")
					.map((t) => t.trim())
					.filter(Boolean)
			: [];
		const updatedAt = meta.updated || new Date().toISOString();
		const createdAt = meta.created || updatedAt;

		entries.push({
			id,
			layer,
			category,
			content: body,
			tags,
			createdAt,
			updatedAt,
			source: parseSource(meta.source),
		});
	}

	return entries;
}

/** Render structured memory entries into clean, human-editable Markdown. */
export function renderMemoryMarkdown(title: string, description: string, entries: readonly MemoryEntry[]): string {
	const sorted = [...entries].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
	const lines: string[] = [`# ${title}`, "", `> ${description}`, ""];

	if (sorted.length === 0) {
		lines.push("（暂无记录）");
	} else {
		for (const entry of sorted) {
			const cleanContent = entry.content.replace(/\r?\n+/g, " ").trim();
			const cleanCategory = entry.category.replace(/[\]`\r\n]+/g, "").trim() || "通用";
			const metaParts = [
				`tags=${entry.tags.join(",")}`,
				`created=${entry.createdAt}`,
				`updated=${entry.updatedAt}`,
				`source=${entry.source}`,
			];
			lines.push(
				`- **[${entry.id}]** \`[${cleanCategory}]\` ${cleanContent} <!-- meta: ${metaParts.join(" | ")} -->`,
			);
		}
	}

	return `${lines.join("\n")}\n`;
}

/** Strip HTML metadata comments for clean prompt injection so models don't waste tokens on metadata boilerplate. */
function formatEntriesForPrompt(entries: readonly MemoryEntry[]): string {
	return entries.map((entry) => `- [${entry.id}] (${entry.category}) ${entry.content}`).join("\n");
}

export interface ApplyMemoryActionsResult {
	added: MemoryEntry[];
	updated: MemoryEntry[];
	deletedIds: string[];
	archived: MemoryEntry[];
}

/**
 * Serialized layered Markdown memory store:
 * - `SOUL.md` (persona / rules)
 * - `USER.md` (stable user profile & preferences)
 * - `MEMORY.md` (active facts, decisions, ongoing projects, capped with automatic episode archival)
 * - `episodes/YYYY-MM.md` (monthly episodic archives for on-demand retrieval)
 */
export class PersonalMemoryStore {
	private readonly config: MemoryConfig;
	private writeChain: Promise<void> = Promise.resolve();

	constructor(config: MemoryConfig) {
		this.config = config;
	}

	getStorageDir(): string {
		return this.config.storageDir;
	}

	getSoulPath(): string {
		return join(this.config.storageDir, SOUL_FILENAME);
	}

	getUserPath(): string {
		return join(this.config.storageDir, USER_FILENAME);
	}

	getMemoryPath(): string {
		return join(this.config.storageDir, MEMORY_FILENAME);
	}

	getEpisodesDir(): string {
		return join(this.config.storageDir, EPISODES_DIRNAME);
	}

	/** Scaffold starter `SOUL.md`, `USER.md`, and `MEMORY.md` if they do not exist yet. */
	scaffoldDefaults(): { created: string[] } {
		mkdirSync(this.config.storageDir, { recursive: true });
		mkdirSync(this.getEpisodesDir(), { recursive: true });
		const created: string[] = [];

		if (!existsSync(this.getSoulPath())) {
			writeFileSync(this.getSoulPath(), DEFAULT_SOUL_TEMPLATE, "utf8");
			created.push(this.getSoulPath());
		}
		if (!existsSync(this.getUserPath())) {
			writeFileSync(
				this.getUserPath(),
				renderMemoryMarkdown("User Profile", "个人画像、技术栈、沟通偏好与长期习惯。", []),
				"utf8",
			);
			created.push(this.getUserPath());
		}
		if (!existsSync(this.getMemoryPath())) {
			writeFileSync(
				this.getMemoryPath(),
				renderMemoryMarkdown("Long-Term Memory", "长期有效事实、重要决策与进行中项目。", []),
				"utf8",
			);
			created.push(this.getMemoryPath());
		}

		return { created };
	}

	readSoul(): string {
		const path = this.getSoulPath();
		if (!existsSync(path)) return "";
		try {
			return readFileSync(path, "utf8").trim();
		} catch {
			return "";
		}
	}

	readUserEntries(): MemoryEntry[] {
		const path = this.getUserPath();
		if (!existsSync(path)) return [];
		try {
			return parseMemoryMarkdown(readFileSync(path, "utf8"), "user");
		} catch {
			return [];
		}
	}

	readMemoryEntries(): MemoryEntry[] {
		const path = this.getMemoryPath();
		if (!existsSync(path)) return [];
		try {
			return parseMemoryMarkdown(readFileSync(path, "utf8"), "memory");
		} catch {
			return [];
		}
	}

	readEpisodeEntries(): MemoryEntry[] {
		const dir = this.getEpisodesDir();
		if (!existsSync(dir)) return [];
		const entries: MemoryEntry[] = [];
		const files = readdirSync(dir, { withFileTypes: true })
			.filter((entry) => entry.isFile() && entry.name.endsWith(".md"))
			.map((entry) => entry.name)
			.sort()
			.reverse();
		for (const fileName of files) {
			try {
				entries.push(...parseMemoryMarkdown(readFileSync(join(dir, fileName), "utf8"), "episode"));
			} catch {
				// Skip unreadable archive files.
			}
		}
		return entries;
	}

	/** Build the resident `<personal_memory>` section from `SOUL.md`, `USER.md`, and `MEMORY.md`. */
	buildPermanentPromptSection(): string | undefined {
		const blocks: string[] = [];

		const soul = this.readSoul();
		if (soul) {
			blocks.push(`## Soul & Principles\n${truncateBudget(soul, this.config.maxSoulChars)}`);
		}

		const userEntries = this.readUserEntries();
		if (userEntries.length > 0) {
			blocks.push(
				`## User Profile & Preferences\n${truncateBudget(formatEntriesForPrompt(userEntries), this.config.maxUserChars)}`,
			);
		}

		const memoryEntries = this.readMemoryEntries();
		if (memoryEntries.length > 0) {
			blocks.push(
				`## Active Long-Term Memory\n${truncateBudget(formatEntriesForPrompt(memoryEntries), this.config.maxMemoryChars)}`,
			);
		}

		if (blocks.length === 0) return undefined;
		return `<personal_memory>\n${blocks.join("\n\n")}\n</personal_memory>`;
	}

	/** Apply add/update/delete memory actions atomically through the serialized write queue. */
	async applyActions(
		actions: readonly MemoryAction[],
		options: { source: MemorySource; now?: Date },
	): Promise<ApplyMemoryActionsResult> {
		if (actions.length === 0) {
			return { added: [], updated: [], deletedIds: [], archived: [] };
		}

		let result: ApplyMemoryActionsResult = { added: [], updated: [], deletedIds: [], archived: [] };
		const next = this.writeChain.then(() => {
			result = this.applyActionsSync(actions, options);
		});
		this.writeChain = next.catch(() => {});
		await next;
		return result;
	}

	/** Replace `USER.md` and `MEMORY.md` with consolidated entries and archive demoted entries to `episodes/`. */
	async replaceConsolidated(options: {
		userEntries: readonly MemoryEntry[];
		memoryEntries: readonly MemoryEntry[];
		archivedEntries: readonly MemoryEntry[];
		now?: Date;
	}): Promise<void> {
		const next = this.writeChain.then(() => {
			const nowDate = options.now ?? new Date();
			mkdirSync(this.config.storageDir, { recursive: true });
			writeFileSync(
				this.getUserPath(),
				renderMemoryMarkdown("User Profile", "个人画像、技术栈、沟通偏好与长期习惯。", options.userEntries),
				"utf8",
			);
			writeFileSync(
				this.getMemoryPath(),
				renderMemoryMarkdown("Long-Term Memory", "长期有效事实、重要决策与进行中项目。", options.memoryEntries),
				"utf8",
			);
			if (options.archivedEntries.length > 0) {
				this.appendEpisodeEntriesSync(options.archivedEntries, nowDate);
			}
		});
		this.writeChain = next.catch(() => {});
		await next;
	}

	private applyActionsSync(
		actions: readonly MemoryAction[],
		options: { source: MemorySource; now?: Date },
	): ApplyMemoryActionsResult {
		mkdirSync(this.config.storageDir, { recursive: true });
		const nowDate = options.now ?? new Date();
		const nowIso = nowDate.toISOString();

		const userEntries = this.readUserEntries();
		let memoryEntries = this.readMemoryEntries();
		const newEpisodes: MemoryEntry[] = [];
		const added: MemoryEntry[] = [];
		const updated: MemoryEntry[] = [];
		const deletedIds: string[] = [];
		const archived: MemoryEntry[] = [];

		let userDirty = false;
		let memoryDirty = false;

		const findById = (id: string): { list: MemoryEntry[]; index: number; layer: "user" | "memory" } | undefined => {
			const uIndex = userEntries.findIndex((entry) => entry.id === id);
			if (uIndex >= 0) return { list: userEntries, index: uIndex, layer: "user" };
			const mIndex = memoryEntries.findIndex((entry) => entry.id === id);
			if (mIndex >= 0) return { list: memoryEntries, index: mIndex, layer: "memory" };
			return undefined;
		};

		for (const action of actions) {
			switch (action.action) {
				case "add": {
					const content = action.content.trim();
					if (!content) break;
					const category = action.category.trim() || "通用";
					const normalizedContent = normalizeTextForComparison(content);

					if (action.layer === "episode") {
						const entry: MemoryEntry = {
							id: generateMemoryId("episode", content, nowIso),
							layer: "episode",
							category,
							content,
							tags: mergeTags([], action.tags),
							createdAt: nowIso,
							updatedAt: nowIso,
							source: options.source,
						};
						newEpisodes.push(entry);
						added.push(entry);
						break;
					}

					const targetList = action.layer === "user" ? userEntries : memoryEntries;
					const duplicate = targetList.find(
						(entry) => normalizeTextForComparison(entry.content) === normalizedContent,
					);
					if (duplicate) {
						duplicate.updatedAt = nowIso;
						duplicate.tags = mergeTags(duplicate.tags, action.tags);
						duplicate.category = category;
						updated.push(duplicate);
					} else {
						let id = generateMemoryId(action.layer, content);
						if (targetList.some((entry) => entry.id === id)) {
							id = generateMemoryId(action.layer, content, nowIso);
						}
						const entry: MemoryEntry = {
							id,
							layer: action.layer,
							category,
							content,
							tags: mergeTags([], action.tags),
							createdAt: nowIso,
							updatedAt: nowIso,
							source: options.source,
						};
						targetList.push(entry);
						added.push(entry);
					}
					if (action.layer === "user") userDirty = true;
					else memoryDirty = true;
					break;
				}
				case "update": {
					const found = findById(action.id);
					const content = action.content.trim();
					if (!found || !content) break;
					const existing = found.list[found.index];
					const nextLayer = action.layer ?? existing.layer;
					const nextEntry: MemoryEntry = {
						...existing,
						layer: nextLayer,
						category: action.category?.trim() || existing.category,
						content,
						tags: action.tags ? mergeTags(existing.tags, action.tags) : existing.tags,
						updatedAt: nowIso,
						source: options.source,
					};

					if (nextLayer === "episode") {
						found.list.splice(found.index, 1);
						newEpisodes.push(nextEntry);
						archived.push(nextEntry);
						if (found.layer === "user") userDirty = true;
						else memoryDirty = true;
					} else if (nextLayer !== found.layer) {
						found.list.splice(found.index, 1);
						if (nextLayer === "user") userEntries.push(nextEntry);
						else memoryEntries.push(nextEntry);
						userDirty = true;
						memoryDirty = true;
					} else {
						found.list[found.index] = nextEntry;
						if (found.layer === "user") userDirty = true;
						else memoryDirty = true;
					}
					updated.push(nextEntry);
					break;
				}
				case "delete": {
					const found = findById(action.id);
					if (found) {
						found.list.splice(found.index, 1);
						deletedIds.push(action.id);
						if (found.layer === "user") userDirty = true;
						else memoryDirty = true;
					} else if (this.deleteEpisodeEntryByIdSync(action.id)) {
						deletedIds.push(action.id);
					}
					break;
				}
			}
		}

		// Cap active MEMORY.md size by archiving oldest excess items into episodes/YYYY-MM.md.
		if (memoryEntries.length > this.config.maxMemoryEntries) {
			memoryEntries = [...memoryEntries].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
			const overflow = memoryEntries.splice(this.config.maxMemoryEntries);
			for (const entry of overflow) {
				const archivedEntry: MemoryEntry = { ...entry, layer: "episode", updatedAt: nowIso };
				newEpisodes.push(archivedEntry);
				archived.push(archivedEntry);
			}
			memoryDirty = true;
		}

		if (userDirty) {
			writeFileSync(
				this.getUserPath(),
				renderMemoryMarkdown("User Profile", "个人画像、技术栈、沟通偏好与长期习惯。", userEntries),
				"utf8",
			);
		}
		if (memoryDirty) {
			writeFileSync(
				this.getMemoryPath(),
				renderMemoryMarkdown("Long-Term Memory", "长期有效事实、重要决策与进行中项目。", memoryEntries),
				"utf8",
			);
		}
		if (newEpisodes.length > 0) {
			this.appendEpisodeEntriesSync(newEpisodes, nowDate);
		}

		return { added, updated, deletedIds, archived };
	}

	private appendEpisodeEntriesSync(entries: readonly MemoryEntry[], nowDate: Date): void {
		const dir = this.getEpisodesDir();
		mkdirSync(dir, { recursive: true });
		const month = formatMonthStamp(nowDate);
		const filePath = join(dir, `${month}.md`);
		const existing = existsSync(filePath) ? parseMemoryMarkdown(readFileSync(filePath, "utf8"), "episode") : [];
		const merged = [...existing, ...entries];
		writeFileSync(
			filePath,
			renderMemoryMarkdown(`Episodic Archive (${month})`, "按月归档的过往事件与阶段性记忆。", merged),
			"utf8",
		);
	}

	private deleteEpisodeEntryByIdSync(id: string): boolean {
		const dir = this.getEpisodesDir();
		if (!existsSync(dir)) return false;
		for (const file of readdirSync(dir, { withFileTypes: true })) {
			if (!file.isFile() || !file.name.endsWith(".md")) continue;
			const filePath = join(dir, file.name);
			const entries = parseMemoryMarkdown(readFileSync(filePath, "utf8"), "episode");
			const next = entries.filter((entry) => entry.id !== id);
			if (next.length === entries.length) continue;
			const month = file.name.replace(/\.md$/, "");
			writeFileSync(
				filePath,
				renderMemoryMarkdown(`Episodic Archive (${month})`, "按月归档的过往事件与阶段性记忆。", next),
				"utf8",
			);
			return true;
		}
		return false;
	}
}
