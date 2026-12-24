/**
 * Purpose: Unit tests for pure chart scaling and hover crosshair index helpers in statsCharts.ts.
 */

import { describe, expect, it } from 'vitest';
import { computeNiceCeiling, findHoveredHistoryIndex } from '../../src/ui/statsCharts.js';

describe('statsCharts helpers', () => {
  it('computes crisp rounded axis ceilings with headroom across scales', () => {
    expect(computeNiceCeiling(0, 2)).toBe(2);
    expect(computeNiceCeiling(1.5, 1)).toBe(2);
    expect(computeNiceCeiling(2.1, 1)).toBe(2.5);
    expect(computeNiceCeiling(4.0, 1)).toBe(5);
    expect(computeNiceCeiling(8.5, 1)).toBe(10);
    expect(computeNiceCeiling(1_200_000_000, 1_000_000)).toBe(2_000_000_000);
    expect(computeNiceCeiling(3_100_000_000, 1_000_000)).toBe(5_000_000_000);
  });

  it('maps pointer X coordinates accurately onto right-aligned history rings', () => {
    // Empty history always returns null.
    expect(findHoveredHistoryIndex(100, 40, 200, 0, 60)).toBeNull();

    // Full 60-point ring maps left edge -> 0 and right edge -> 59.
    expect(findHoveredHistoryIndex(40, 40, 590, 60, 60)).toBe(0);
    expect(findHoveredHistoryIndex(630, 40, 590, 60, 60)).toBe(59);
    expect(findHoveredHistoryIndex(340, 40, 590, 60, 60)).toBe(30);

    // Partial ring (10 points at slots 50..59): left area returns null, right edge returns 9.
    expect(findHoveredHistoryIndex(40, 40, 590, 10, 60)).toBeNull();
    expect(findHoveredHistoryIndex(540, 40, 590, 10, 60)).toBe(0);
    expect(findHoveredHistoryIndex(630, 40, 590, 10, 60)).toBe(9);
  });
});
