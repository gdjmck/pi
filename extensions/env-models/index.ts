import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
	buildRelayProviderConfig,
	discoverEnvRelays,
	type EnvRelayConfig,
	type LoadedDotEnv,
	loadDotEnvCascade,
	maskSecret,
} from "./env-config.ts";

/**
 * Loads `.env` in priority order (`<cwd>/.env` -> `<agentDir>/.env` -> `<repoRoot>/.env`) without
 * overriding external env vars, applies optional `OPENROUTER_BASE_URL` overrides, and registers
 * `RELAY_<N>_*` custom relays.
 */
export default function envModelsExtension(pi: ExtensionAPI): void {
	let lastLoaded: LoadedDotEnv[] = [];
	let activeRelays: EnvRelayConfig[] = [];
	const registeredRelayIds = new Set<string>();

	const applyFromCwd = (cwd: string): void => {
		lastLoaded = loadDotEnvCascade({ cwd });

		const openrouterBaseUrl = process.env.OPENROUTER_BASE_URL?.trim();
		if (openrouterBaseUrl) {
			pi.registerProvider("openrouter", {
				baseUrl: openrouterBaseUrl.replace(/\/+$/, ""),
			});
		}

		const nextRelays = discoverEnvRelays(process.env);
		const nextIds = new Set(nextRelays.map((relay) => relay.id));
		for (const previousId of registeredRelayIds) {
			if (!nextIds.has(previousId)) {
				pi.unregisterProvider(previousId);
				registeredRelayIds.delete(previousId);
			}
		}
		for (const relay of nextRelays) {
			pi.registerProvider(relay.id, buildRelayProviderConfig(relay));
			registeredRelayIds.add(relay.id);
		}
		activeRelays = nextRelays;
	};

	// Load eagerly during extension startup so keys and relays exist before startup model selection.
	applyFromCwd(process.cwd());

	pi.on("session_start", (_event, ctx) => {
		if (ctx.cwd && ctx.cwd !== process.cwd()) {
			applyFromCwd(ctx.cwd);
		}
	});

	pi.registerCommand("env-models", {
		description: "Show or reload .env model configuration and custom relays",
		handler: async (args, ctx) => {
			const command = args.trim().toLowerCase();
			if (command === "reload") {
				applyFromCwd(ctx.cwd);
				await ctx.modelRegistry.refresh({ allowNetwork: false });
			}

			const foundFiles = lastLoaded.filter((item) => item.found);
			const dotenvSummary =
				foundFiles.length > 0
					? foundFiles.map((item) => `${item.path} (${item.loadedKeys.length} key(s))`).join(" -> ")
					: "(none found)";
			const lines = [
				`Dotenv: ${dotenvSummary}`,
				`OpenRouter key: ${maskSecret(process.env.OPENROUTER_API_KEY)}`,
				`OpenRouter baseUrl: ${process.env.OPENROUTER_BASE_URL?.trim() || "https://openrouter.ai/api/v1 (default)"}`,
			];
			if (activeRelays.length === 0) {
				lines.push("Relays: none active from .env (configure RELAY_1_* in .env or add providers in models.json)");
			} else {
				lines.push(`Relays (${activeRelays.length}):`);
				for (const relay of activeRelays) {
					lines.push(
						`  - ${relay.id} [${relay.api}] ${relay.baseUrl} (key=${maskSecret(relay.apiKey)}, models=${relay.models.join(", ")})`,
					);
				}
			}
			ctx.ui.notify(lines.join("\n"), "info");
		},
	});
}
