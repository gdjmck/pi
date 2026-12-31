import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import asyncUpgradeExtension from "./async-upgrade/index.ts";
import envModelsExtension from "./env-models/index.ts";
import knowledgeGapsExtension from "./knowledge-gaps/index.ts";
import llmFallbackExtension from "./llm-fallback/index.ts";
import memoryExtension from "./memory/index.ts";
import openrouterFreeExtension from "./openrouter-free/index.ts";
import usageTrackerExtension from "./usage-tracker/index.ts";

/**
 * Combined entry point loading all custom extensions in dependency order:
 * 1. env-models: load `.env` cascade and register `RELAY_N_*` custom relays
 * 2. usage-tracker: record main + background LLM usage to monthly JSONL and expose `/usage`
 * 3. openrouter-free: hourly dynamic sync of `:free` tool-capable OpenRouter models
 * 4. llm-fallback: `fallback/auto` virtual model routing (ordered or tiered simple/strong pools)
 * 5. knowledge-gaps: silent async knowledge-gap extraction (openrouter-free) + GPT-6 report
 * 6. memory: cross-session SOUL/USER/MEMORY/episodes Markdown store, remember/forget tools, and GPT-6 consolidation
 * 7. async-upgrade: post-turn quality judge (openrouter-free) + tool-free GPT-6 upgrade delivered on next turn
 */
export default function customModelsBundle(pi: ExtensionAPI): void {
	envModelsExtension(pi);
	usageTrackerExtension(pi);
	openrouterFreeExtension(pi);
	llmFallbackExtension(pi);
	knowledgeGapsExtension(pi);
	memoryExtension(pi);
	asyncUpgradeExtension(pi);
}
