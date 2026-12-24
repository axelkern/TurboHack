/**
 * Purpose: Unit tests for HostClockProbe verifying lazy WebAssembly compilation, positive
 * realistic clock estimation, mul+xor sanity cross-check ratio, median sampling, and reset.
 */

import { describe, expect, it } from 'vitest';
import { HostClockProbe } from '../../src/engine/runtime/hostClockProbe.js';

describe('HostClockProbe', () => {
  it('compiles the WASM probe and reports a realistic host clock with cross-check ratio', () => {
    const probe = new HostClockProbe();
    expect(probe.isAvailable()).toBe(true);

    const s1 = probe.sample(true);
    expect(s1).not.toBeNull();
    if (s1 === null) return;

    expect(s1.estHostHz).toBeGreaterThan(100_000_000);
    expect(s1.estHostHz).toBeLessThan(20_000_000_000);
    expect(s1.rawHz).toBe(s1.estHostHz); // First sample seeds EMA directly.
    expect(s1.crossCheckRatio).toBeGreaterThan(0);
    expect(Number.isFinite(s1.crossCheckRatio)).toBe(true);
    expect(typeof s1.lowConfidence).toBe('boolean');

    // Second smoothed sample remains valid and finite.
    const s2 = probe.sample(true);
    expect(s2).not.toBeNull();
    if (s2 !== null) {
      expect(s2.estHostHz).toBeGreaterThan(100_000_000);
      expect(s2.estHostHz).toBeLessThan(20_000_000_000);
    }

    // Reset clears EMA seed so the next smoothed sample equals its rawHz.
    probe.reset();
    const s3 = probe.sample(true);
    expect(s3).not.toBeNull();
    if (s3 !== null) {
      expect(s3.estHostHz).toBe(s3.rawHz);
    }
  });

  it('returns a valid median sample from sampleMedian()', () => {
    const probe = new HostClockProbe();
    const med = probe.sampleMedian(3);
    expect(med).not.toBeNull();
    if (med === null) return;
    expect(med.estHostHz).toBeGreaterThan(100_000_000);
    expect(med.estHostHz).toBeLessThan(20_000_000_000);
    expect(med.rawHz).toBe(med.estHostHz);
  });

  it('anchors EMA directly with fresh cross-check on sampleDeep()', () => {
    const probe = new HostClockProbe();
    const initial = probe.sample(true);
    expect(initial).not.toBeNull();

    const deep = probe.sampleDeep();
    expect(deep).not.toBeNull();
    if (deep === null) return;
    expect(deep.estHostHz).toBeGreaterThan(100_000_000);
    expect(deep.estHostHz).toBeLessThan(20_000_000_000);
    expect(deep.estHostHz).toBe(deep.rawHz);
    expect(deep.crossCheckRatio).toBeGreaterThan(0);
    expect(Number.isFinite(deep.crossCheckRatio)).toBe(true);
    expect(typeof deep.lowConfidence).toBe('boolean');
  });
});
