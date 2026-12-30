import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import envModelsExtension from "./env-models/index.ts";
import knowledgeGapsExtension from "./knowledge-gaps/index.ts";
import llmFallbackExtension from "./llm-fallback/index.ts";
import memoryExtension from "./memory/index.ts";
import openrouterFreeExtension from "./openrouter-free/index.ts";

/**
 * Combined entry point loading all custom extensions in dependency order:
 * 1. env-models: load `<cwd>/.env` and register `RELAY_N_*` custom relays
 * 2. openrouter-free: hourly dynamic sync of `:free` tool-capable OpenRouter models
 * 3. llm-fallback: `fallback/auto` virtual model routing across relays and OpenRouter `:free`
 * 4. knowledge-gaps: silent async knowledge-gap extraction (openrouter-free) + GPT-6 report
 * 5. memory: cross-session SOUL/USER/MEMORY/episodes Markdown store, remember/forget tools, and GPT-6 consolidation
 */
export default function customModelsBundle(pi: ExtensionAPI): void {
	envModelsExtension(pi);
	openrouterFreeExtension(pi);
	llmFallbackExtension(pi);
	knowledgeGapsExtension(pi);
	memoryExtension(pi);
}
