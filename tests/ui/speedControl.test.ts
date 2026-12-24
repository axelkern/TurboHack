/**
 * Purpose: Unit tests for curated speed preset stops, weighted slider mapping, +/- detents,
 * 1 Hz..10 GHz clamping, and full-precision numeric formatting.
 * Public API: Vitest suite covering src/ui/speedControl.ts.
 * Usage: `npm test -- tests/ui/speedControl.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  clampSpeedMhz,
  formatMhzInput,
  MAX_INPUT_MHZ,
  MAX_SLIDER_MHZ,
  MAX_TARGET_HZ,
  mhzToSliderPos,
  mhzToTargetHz,
  MIN_SPEED_MHZ,
  SLIDER_STEPS,
  sliderPosToMhz,
  SPEED_PRESETS_MHZ,
  stepSpeedMhz,
} from '../../src/ui/speedControl.js';

describe('speedControl', () => {
  it('maps curated slider endpoints cleanly between 0.001 MHz and 5,000 MHz with <20% below 1 MHz', () => {
    expect(SPEED_PRESETS_MHZ.length).toBe(43);
    expect(sliderPosToMhz(0)).toBe(0.001);
    expect(sliderPosToMhz(SLIDER_STEPS)).toBe(MAX_SLIDER_MHZ);
    expect(mhzToSliderPos(0.001)).toBe(0);
    expect(mhzToSliderPos(MAX_SLIDER_MHZ)).toBe(SLIDER_STEPS);

    const oneMhzIndex = mhzToSliderPos(1);
    expect(sliderPosToMhz(oneMhzIndex)).toBe(1);
    expect(oneMhzIndex / SLIDER_STEPS).toBeLessThan(0.22);
  });

  it('keeps curated slider stops strictly monotonic and round-trips cleanly', () => {
    let prev = 0;
    for (let i = 0; i <= SLIDER_STEPS; i++) {
      const mhz = sliderPosToMhz(i);
      expect(mhz).toBeGreaterThan(prev);
      expect(mhzToSliderPos(mhz)).toBe(i);
      prev = mhz;
    }

    for (const mhz of [0.001, 0.01, 0.1, 1, 2, 10, 50, 250, 1000, 4000, 5000]) {
      expect(sliderPosToMhz(mhzToSliderPos(mhz))).toBe(mhz);
    }
  });

  it('steps up and down cleanly onto adjacent presets, from fractional entries, and up to 10 GHz', () => {
    expect(stepSpeedMhz(1.234567, 1)).toBe(1.5);
    expect(stepSpeedMhz(1.234567, -1)).toBe(1);
    expect(stepSpeedMhz(2, 1)).toBe(2.5);
    expect(stepSpeedMhz(2, -1)).toBe(1.5);
    expect(stepSpeedMhz(5000, 1)).toBe(6000);
    expect(stepSpeedMhz(6000, 1)).toBe(7000);
    expect(stepSpeedMhz(10_000, 1)).toBe(10_000);
    expect(stepSpeedMhz(6000, -1)).toBe(5000);
    expect(stepSpeedMhz(5000, -1)).toBe(4000);
    expect(stepSpeedMhz(0.001, -1)).toBe(0.001);
  });

  it('preserves exact manual precision down to 1 Hz (0.000001 MHz) and supports up to 10 GHz', () => {
    expect(mhzToTargetHz(0.000001)).toBe(1);
    expect(mhzToTargetHz(1.234567)).toBe(1_234_567);
    expect(mhzToTargetHz(10_000)).toBe(MAX_TARGET_HZ);
    expect(mhzToTargetHz(25_000)).toBe(MAX_INPUT_MHZ * 1_000_000);
    expect(clampSpeedMhz(Number.NaN)).toBe(MIN_SPEED_MHZ);

    expect(formatMhzInput(0.000001)).toBe('0.000001');
    expect(formatMhzInput(1.234567)).toBe('1.234567');
    expect(formatMhzInput(2)).toBe('2');
    expect(formatMhzInput(10_000)).toBe('10000');
  });
});
