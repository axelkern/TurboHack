/**
 * Purpose: Vite bundler configuration for TurboHack with ES module worker support
 * and native COOP/COEP headers during local development and preview.
 * Public API: default Vite UserConfig export.
 * Usage: `vite` / `vite build` / `vite preview`.
 */
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig } from 'vite';

interface BuildMetadata {
  readonly version: string;
  readonly buildNumber: number;
  readonly gitSha: string;
  readonly dirty: boolean;
  readonly buildTimeIso: string;
}

function readGitOutput(args: readonly string[], cwd: string): string | null {
  try {
    return execFileSync('git', [...args], {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
  } catch {
    return null;
  }
}

/**
 * Resolves package version, git commit count/SHA, dirty status, and UTC build timestamp.
 * Note: CI workflows (e.g. actions/checkout) should use `fetch-depth: 0` so commit count is full.
 */
function resolveBuildMetadata(): BuildMetadata {
  const rootDir = import.meta.dirname;
  let version = '0.0.0';
  try {
    const pkgText = readFileSync(resolve(rootDir, 'package.json'), 'utf8');
    const pkg = JSON.parse(pkgText) as { version?: unknown };
    if (typeof pkg.version === 'string' && pkg.version.trim().length > 0) {
      version = pkg.version.trim();
    }
  } catch {
    // Fall back to default version when package.json cannot be read.
  }

  const countText = readGitOutput(['rev-list', '--count', 'HEAD'], rootDir);
  const parsedCount = countText !== null ? Number.parseInt(countText, 10) : 0;
  const buildNumber = Number.isFinite(parsedCount) && parsedCount > 0 ? parsedCount : 0;
  const gitSha = readGitOutput(['rev-parse', '--short', 'HEAD'], rootDir) ?? 'unknown';
  const statusText = readGitOutput(['status', '--porcelain'], rootDir);
  const dirty = statusText !== null && statusText.length > 0;

  return {
    version,
    buildNumber,
    gitSha: gitSha.length > 0 ? gitSha : 'unknown',
    dirty,
    buildTimeIso: new Date().toISOString(),
  };
}

const buildMeta = resolveBuildMetadata();

const COOP_COEP_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
} as const;

export default defineConfig({
  base: './',
  define: {
    __APP_VERSION__: JSON.stringify(buildMeta.version),
    __APP_BUILD_NUMBER__: JSON.stringify(buildMeta.buildNumber),
    __APP_GIT_SHA__: JSON.stringify(buildMeta.gitSha),
    __APP_GIT_DIRTY__: JSON.stringify(buildMeta.dirty),
    __APP_BUILD_TIME__: JSON.stringify(buildMeta.buildTimeIso),
  },
  worker: {
    format: 'es',
  },
  server: {
    headers: COOP_COEP_HEADERS,
  },
  preview: {
    headers: COOP_COEP_HEADERS,
  },
  build: {
    target: 'es2022',
  },
});
