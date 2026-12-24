/**
 * Purpose: Exposes build version metadata injected by Vite at bundle time and formats it
 * consistently for the Settings modal and Detailed Status HUD.
 * Public API: BuildInfo, getBuildInfo(), formatBuildTimeUtc(), formatShortBuildVersion(), formatFullBuildVersion().
 * Usage: const label = formatFullBuildVersion(getBuildInfo());
 */

declare const __APP_VERSION__: string | undefined;
declare const __APP_BUILD_NUMBER__: number | undefined;
declare const __APP_GIT_SHA__: string | undefined;
declare const __APP_GIT_DIRTY__: boolean | undefined;
declare const __APP_BUILD_TIME__: string | undefined;

/** Immutable build metadata embedded at compile time. */
export interface BuildInfo {
  readonly version: string;
  readonly buildNumber: number;
  readonly gitSha: string;
  readonly dirty: boolean;
  readonly buildTimeIso: string;
}

/**
 * Returns the build metadata injected by Vite, or safe development fallbacks when running
 * directly outside Vite (for example via tsx).
 */
export function getBuildInfo(): BuildInfo {
  const version = typeof __APP_VERSION__ === 'string' ? __APP_VERSION__ : '0.0.0-dev';
  const buildNumber =
    typeof __APP_BUILD_NUMBER__ === 'number' && Number.isFinite(__APP_BUILD_NUMBER__)
      ? __APP_BUILD_NUMBER__
      : 0;
  const gitSha = typeof __APP_GIT_SHA__ === 'string' ? __APP_GIT_SHA__ : 'unknown';
  const dirty = typeof __APP_GIT_DIRTY__ === 'boolean' ? __APP_GIT_DIRTY__ : false;
  const buildTimeIso = typeof __APP_BUILD_TIME__ === 'string' ? __APP_BUILD_TIME__ : '';

  return {
    version,
    buildNumber,
    gitSha,
    dirty,
    buildTimeIso,
  };
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

/**
 * Formats an ISO-8601 timestamp into `'YYYY-MM-DD HH:MM:SS UTC'`, or `''` if empty/invalid.
 */
export function formatBuildTimeUtc(isoTimestamp: string): string {
  if (isoTimestamp.trim().length === 0) {
    return '';
  }
  const date = new Date(isoTimestamp);
  if (Number.isNaN(date.getTime())) {
    return '';
  }
  const yyyy = date.getUTCFullYear();
  const mm = pad2(date.getUTCMonth() + 1);
  const dd = pad2(date.getUTCDate());
  const hh = pad2(date.getUTCHours());
  const min = pad2(date.getUTCMinutes());
  const ss = pad2(date.getUTCSeconds());
  return `${yyyy}-${mm}-${dd} ${hh}:${min}:${ss} UTC`;
}

/**
 * Formats a compact build string such as `'v0.1.0+13 (bda5f7d)'`.
 */
export function formatShortBuildVersion(info: BuildInfo): string {
  const buildSuffix = info.buildNumber > 0 ? `+${info.buildNumber}` : '';
  const sha = `${info.gitSha}${info.dirty ? '-dirty' : ''}`;
  return `v${info.version}${buildSuffix} (${sha})`;
}

/**
 * Formats the full build string including the UTC build timestamp when available.
 */
export function formatFullBuildVersion(info: BuildInfo): string {
  const base = formatShortBuildVersion(info);
  const utc = formatBuildTimeUtc(info.buildTimeIso);
  return utc.length > 0 ? `${base} · ${utc}` : base;
}
