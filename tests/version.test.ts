/**
 * Purpose: Unit tests for build version metadata resolution and formatting helpers.
 * Public API: Vitest suite covering getBuildInfo(), formatBuildTimeUtc(), formatShortBuildVersion(), and formatFullBuildVersion().
 * Usage: `npm test -- tests/version.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  formatBuildTimeUtc,
  formatFullBuildVersion,
  formatShortBuildVersion,
  getBuildInfo,
} from '../src/version.js';

describe('version metadata helpers', () => {
  it('exposes injected build metadata via getBuildInfo()', () => {
    const info = getBuildInfo();
    expect(info.version.length).toBeGreaterThan(0);
    expect(Number.isInteger(info.buildNumber)).toBe(true);
    expect(info.buildNumber).toBeGreaterThanOrEqual(0);
    expect(info.gitSha.length).toBeGreaterThan(0);
    expect(typeof info.dirty).toBe('boolean');
    if (info.buildTimeIso.length > 0) {
      expect(Number.isNaN(Date.parse(info.buildTimeIso))).toBe(false);
    }
  });

  it('formats valid UTC ISO timestamps and rejects empty or invalid values', () => {
    expect(formatBuildTimeUtc('2026-12-15T18:25:04.123Z')).toBe('2026-12-15 18:25:04 UTC');
    expect(formatBuildTimeUtc('')).toBe('');
    expect(formatBuildTimeUtc('   ')).toBe('');
    expect(formatBuildTimeUtc('not-a-date')).toBe('');
  });

  it('formats short build strings for clean, dirty, and zero-build fallbacks', () => {
    expect(
      formatShortBuildVersion({
        version: '0.1.0',
        buildNumber: 13,
        gitSha: 'abc1234',
        dirty: false,
        buildTimeIso: '2026-12-15T18:25:04.000Z',
      }),
    ).toBe('v0.1.0+13 (abc1234)');

    expect(
      formatShortBuildVersion({
        version: '0.1.0',
        buildNumber: 13,
        gitSha: 'abc1234',
        dirty: true,
        buildTimeIso: '2026-12-15T18:25:04.000Z',
      }),
    ).toBe('v0.1.0+13 (abc1234-dirty)');

    expect(
      formatShortBuildVersion({
        version: '0.1.0',
        buildNumber: 0,
        gitSha: 'unknown',
        dirty: false,
        buildTimeIso: '',
      }),
    ).toBe('v0.1.0 (unknown)');
  });

  it('formats full build strings with or without a valid build timestamp', () => {
    expect(
      formatFullBuildVersion({
        version: '0.1.0',
        buildNumber: 13,
        gitSha: 'abc1234',
        dirty: false,
        buildTimeIso: '2026-12-15T18:25:04.123Z',
      }),
    ).toBe('v0.1.0+13 (abc1234) · 2026-12-15 18:25:04 UTC');

    expect(
      formatFullBuildVersion({
        version: '0.1.0',
        buildNumber: 13,
        gitSha: 'abc1234',
        dirty: false,
        buildTimeIso: '',
      }),
    ).toBe('v0.1.0+13 (abc1234)');
  });
});
