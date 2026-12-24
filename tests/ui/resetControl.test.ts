/**
 * Purpose: Unit tests for pure split-Reset UI helpers (`src/ui/resetControl.ts`), verifying
 * metadata lookup, viewport-clamped anchor fallback positioning, and roving keyboard navigation.
 * Public API: Vitest suite covering resetControl.ts.
 * Usage: `npm test -- tests/ui/resetControl.test.ts`.
 */

import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ResetRamMode, type ResetRamModeValue } from '../../src/engine/memory/memoryLayout.js';
import {
  RESET_MODE_OPTIONS,
  computeResetMenuCoords,
  getResetModeMeta,
  nextResetMenuIndex,
  parseResetModeAttr,
} from '../../src/ui/resetControl.js';

describe('resetControl', () => {
  it('exposes metadata for all three reset modes in Clear, Keep, Random order', () => {
    expect(RESET_MODE_OPTIONS.map((opt) => opt.mode)).toEqual([
      ResetRamMode.CLEAR,
      ResetRamMode.KEEP,
      ResetRamMode.RANDOM,
    ]);
    expect(getResetModeMeta(ResetRamMode.CLEAR).buttonLabel).toBe('Reset (Clear)');
    expect(getResetModeMeta(ResetRamMode.KEEP).buttonLabel).toBe('Reset (Keep)');
    expect(getResetModeMeta(ResetRamMode.RANDOM).buttonLabel).toBe('Reset (Random)');
    expect(getResetModeMeta(99 as ResetRamModeValue).mode).toBe(ResetRamMode.CLEAR);
  });

  it('positions dropdown below anchor when space permits and flips/clamps near viewport edges', () => {
    const standard = computeResetMenuCoords(
      { left: 100, right: 240, top: 20, bottom: 48 },
      { width: 260, height: 150 },
      { width: 1280, height: 720 },
      4,
    );
    expect(standard).toEqual({ left: 100, top: 52 });

    const nearBottomRight = computeResetMenuCoords(
      { left: 1120, right: 1260, top: 680, bottom: 708 },
      { width: 260, height: 150 },
      { width: 1280, height: 720 },
      4,
    );
    expect(nearBottomRight).toEqual({ left: 1000, top: 526 });

    const cramped = computeResetMenuCoords(
      { left: 10, right: 80, top: 10, bottom: 38 },
      { width: 260, height: 150 },
      { width: 220, height: 120 },
      4,
    );
    expect(cramped).toEqual({ left: 4, top: 4 });
  });

  it('wraps roving focus indices cleanly for ArrowDown, ArrowUp, Home, and End', () => {
    expect(nextResetMenuIndex(0, 'ArrowDown', 3)).toBe(1);
    expect(nextResetMenuIndex(2, 'ArrowDown', 3)).toBe(0);
    expect(nextResetMenuIndex(0, 'ArrowUp', 3)).toBe(2);
    expect(nextResetMenuIndex(2, 'ArrowUp', 3)).toBe(1);
    expect(nextResetMenuIndex(1, 'Home', 3)).toBe(0);
    expect(nextResetMenuIndex(1, 'End', 3)).toBe(2);
    expect(nextResetMenuIndex(-1, 'ArrowDown', 3)).toBe(1);
    expect(nextResetMenuIndex(0, 'Enter', 3)).toBeNull();
    expect(nextResetMenuIndex(0, 'ArrowDown', 0)).toBeNull();
  });

  it('parses data-reset-mode attributes and keeps HTML/app.ts bindings in sync', () => {
    expect(parseResetModeAttr('0')).toBe(ResetRamMode.KEEP);
    expect(parseResetModeAttr('1')).toBe(ResetRamMode.CLEAR);
    expect(parseResetModeAttr('2')).toBe(ResetRamMode.RANDOM);
    expect(parseResetModeAttr('')).toBeNull();
    expect(parseResetModeAttr(undefined)).toBeNull();
    expect(parseResetModeAttr('99')).toBeNull();
    expect(parseResetModeAttr('abc')).toBeNull();

    const html = readFileSync(new URL('../../index.html', import.meta.url), 'utf8');
    const htmlModes = Array.from(html.matchAll(/data-reset-mode="([^"]*)"/g)).map((m) =>
      parseResetModeAttr(m[1]),
    );
    expect(htmlModes).toEqual([ResetRamMode.CLEAR, ResetRamMode.KEEP, ResetRamMode.RANDOM]);

    const appSource = readFileSync(new URL('../../src/ui/app.ts', import.meta.url), 'utf8');
    expect(appSource).toContain('dataset.resetMode');
    expect(appSource).not.toContain('dataset.resetRamMode');
  });
});
