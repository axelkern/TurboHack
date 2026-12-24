/**
 * Purpose: Unit tests for display presets, preset matching, and linear-light sRGB color
 * resolution with soft-knee phosphor overdrive bloom.
 * Public API: Vitest suite covering src/engine/display/screenRenderer.ts pure color helpers.
 * Usage: `npm test -- tests/engine/screenRenderer.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  AMBER_CRT_STYLE,
  CIE_P1_EMERALD_STYLE,
  CRT_P31_STYLE,
  DARK_MONO_STYLE,
  DEFAULT_DISPLAY_STYLE,
  DISPLAY_PRESETS,
  SIRIUS_1_P39_STYLE,
  computeCanvasOverlayMetrics,
  computeCanvasOverlayRect,
  getDisplayPreset,
  matchDisplayPresetId,
  resolveDisplayColors,
} from '../../src/engine/display/screenRenderer.js';

describe('screenRenderer colors', () => {
  it('resolves default black-on-white identity, swap, and symmetric contrast dimming', () => {
    const def = resolveDisplayColors(DEFAULT_DISPLAY_STYLE);
    expect(def.fg).toEqual({ r: 0, g: 0, b: 0 });
    expect(def.bg).toEqual({ r: 1, g: 1, b: 1 });

    const swapped = resolveDisplayColors({ ...DEFAULT_DISPLAY_STYLE, swapColors: true });
    expect(swapped.fg).toEqual({ r: 1, g: 1, b: 1 });
    expect(swapped.bg).toEqual({ r: 0, g: 0, b: 0 });

    const dimmed = resolveDisplayColors({ ...DEFAULT_DISPLAY_STYLE, contrast: 50 });
    expect(dimmed.bg).toEqual({ r: 1, g: 1, b: 1 });
    expect(Math.round(dimmed.fg.r * 255)).toBe(128);
    expect(Math.round(dimmed.fg.g * 255)).toBe(128);
    expect(Math.round(dimmed.fg.b * 255)).toBe(128);
  });

  it('applies CIE P1/P39 Emerald, CRT P31, Dark Mono, and Amber P3 presets accurately', () => {
    const cieP1 = resolveDisplayColors(CIE_P1_EMERALD_STYLE);
    expect(cieP1.fg.r).toBeLessThan(0.05);
    expect(cieP1.fg.g).toBeGreaterThan(0.8);
    expect(cieP1.fg.b).toBeGreaterThan(0.4);
    expect(cieP1.bg.g).toBeGreaterThan(cieP1.bg.r);

    const p31 = resolveDisplayColors(CRT_P31_STYLE);
    expect(p31.fg.g).toBeGreaterThan(0.8);
    expect(p31.fg.b).toBeGreaterThan(p31.fg.r);
    expect(p31.bg.g).toBeGreaterThan(p31.bg.r);

    const dark = resolveDisplayColors(DARK_MONO_STYLE);
    expect(dark.fg.r).toBeGreaterThan(0.85);
    expect(dark.bg.r).toBeLessThan(0.1);

    const amber = resolveDisplayColors(AMBER_CRT_STYLE);
    expect(amber.fg.r).toBeGreaterThan(0.8);
    expect(amber.fg.g).toBeGreaterThan(0.5);
    expect(amber.fg.b).toBeLessThan(0.05);
  });

  it('resolves Sirius 1 / Victor 9000 P39 dark glass, contrast steps, and overdrive raster glow', () => {
    const boot = resolveDisplayColors(SIRIUS_1_P39_STYLE);
    expect(Math.round(boot.bg.r * 255)).toBe(5);
    expect(Math.round(boot.bg.g * 255)).toBe(11);
    expect(Math.round(boot.bg.b * 255)).toBe(6);
    expect(Math.round(boot.fg.r * 255)).toBe(43);
    expect(Math.round(boot.fg.g * 255)).toBe(220);
    expect(Math.round(boot.fg.b * 255)).toBe(43);

    const high = resolveDisplayColors({ ...SIRIUS_1_P39_STYLE, contrast: 100 });
    expect(Math.round(high.bg.r * 255)).toBe(5);
    expect(Math.round(high.bg.g * 255)).toBe(11);
    expect(Math.round(high.bg.b * 255)).toBe(6);
    expect(Math.round(high.fg.r * 255)).toBe(0x33);
    expect(Math.round(high.fg.g * 255)).toBe(0xff);
    expect(Math.round(high.fg.b * 255)).toBe(0x33);

    const half = resolveDisplayColors({ ...SIRIUS_1_P39_STYLE, contrast: 55 });
    expect(Math.round(half.bg.r * 255)).toBe(5);
    expect(Math.round(half.bg.g * 255)).toBe(11);
    expect(Math.round(half.bg.b * 255)).toBe(6);
    expect(Math.round(half.fg.r * 255)).toBe(25);
    expect(Math.round(half.fg.g * 255)).toBe(142);
    expect(Math.round(half.fg.b * 255)).toBe(26);

    const brightGlow = resolveDisplayColors({
      ...SIRIUS_1_P39_STYLE,
      brightness: 150,
      contrast: 100,
    });
    expect(Math.round(brightGlow.bg.r * 255)).toBe(12);
    expect(Math.round(brightGlow.bg.g * 255)).toBe(22);
    expect(Math.round(brightGlow.bg.b * 255)).toBe(14);
    expect(Math.round(brightGlow.fg.r * 255)).toBe(145);
    expect(Math.round(brightGlow.fg.g * 255)).toBe(255);
    expect(Math.round(brightGlow.fg.b * 255)).toBe(145);

    const overdrive = resolveDisplayColors({
      ...SIRIUS_1_P39_STYLE,
      brightness: 150,
      contrast: 150,
    });
    expect(Math.round(overdrive.bg.r * 255)).toBe(12);
    expect(Math.round(overdrive.bg.g * 255)).toBe(22);
    expect(Math.round(overdrive.bg.b * 255)).toBe(14);
    expect(Math.round(overdrive.fg.r * 255)).toBe(197);
    expect(Math.round(overdrive.fg.g * 255)).toBe(255);
    expect(Math.round(overdrive.fg.b * 255)).toBe(197);
    expect(overdrive.fg.r).toBeGreaterThan(0.7);
    expect(overdrive.fg.b).toBeGreaterThan(0.7);
  });

  it('adds white-tinted overdrive bloom to saturated presets pushed above 100%', () => {
    const emerald = resolveDisplayColors({
      ...CIE_P1_EMERALD_STYLE,
      brightness: 140,
      contrast: 140,
    });
    expect(emerald.fg.r).toBeGreaterThan(0.5);
    expect(emerald.fg.g).toBe(1);
    expect(emerald.fg.b).toBe(1);

    const amber = resolveDisplayColors({
      ...AMBER_CRT_STYLE,
      brightness: 140,
      contrast: 140,
    });
    expect(amber.fg.r).toBe(1);
    expect(amber.fg.g).toBe(1);
    expect(amber.fg.b).toBeGreaterThan(0.5);
  });

  it('exposes the 6 unified presets without Phosphor Green P1 and matches styles accurately', () => {
    expect(DISPLAY_PRESETS).toHaveLength(6);
    expect(DISPLAY_PRESETS.some((p) => p.label.includes('Phosphor Green P1'))).toBe(false);
    expect(getDisplayPreset('sirius1')?.style).toEqual(SIRIUS_1_P39_STYLE);
    expect(getDisplayPreset('green')).toBeUndefined();
    expect(getDisplayPreset('custom')).toBeUndefined();

    expect(
      matchDisplayPresetId({
        ...SIRIUS_1_P39_STYLE,
        fgColor: '#33FF33',
        interpolation: 'bicubic',
      }),
    ).toBe('sirius1');
    expect(matchDisplayPresetId({ ...SIRIUS_1_P39_STYLE, swapColors: true })).toBeNull();
    expect(matchDisplayPresetId({ ...SIRIUS_1_P39_STYLE, contrast: 100 })).toBeNull();
    expect(matchDisplayPresetId({ ...SIRIUS_1_P39_STYLE, brightness: 120 })).toBeNull();
    expect(matchDisplayPresetId({ ...SIRIUS_1_P39_STYLE, bgColor: '#000000' })).toBeNull();
  });

  it('scales canvas overlay typography and padding smoothly across 1x-4K and portrait sizes', () => {
    const m1 = computeCanvasOverlayMetrics(512, 256);
    const m2 = computeCanvasOverlayMetrics(1024, 512);
    const m3 = computeCanvasOverlayMetrics(1536, 768);
    const mFhd = computeCanvasOverlayMetrics(1920, 1080);
    const m4k = computeCanvasOverlayMetrics(3840, 2160);
    const mPortrait = computeCanvasOverlayMetrics(512, 900);

    expect(m1.fontPx).toBe(13);
    expect(m2.fontPx).toBeGreaterThan(m1.fontPx);
    expect(m3.fontPx).toBeGreaterThan(m2.fontPx);
    expect(mFhd.fontPx).toBeGreaterThanOrEqual(m3.fontPx);
    expect(m4k.fontPx).toBe(56);
    expect(m4k.strokePx).toBe(5);
    expect(m4k.padX).toBe(28);
    expect(m4k.padY).toBe(24);
    expect(mPortrait.fontPx).toBeLessThan(m2.fontPx);
  });

  it('positions and clamps canvas overlay rectangles in all four corners', () => {
    expect(computeCanvasOverlayRect(1024, 512, 120, 28, 'top-left', 12, 10)).toEqual({
      x: 12,
      y: 10,
      width: 120,
      height: 28,
    });
    expect(computeCanvasOverlayRect(1024, 512, 120, 28, 'top-right', 12, 10)).toEqual({
      x: 892,
      y: 10,
      width: 120,
      height: 28,
    });
    expect(computeCanvasOverlayRect(1024, 512, 120, 28, 'bottom-left', 12, 10)).toEqual({
      x: 12,
      y: 474,
      width: 120,
      height: 28,
    });
    expect(computeCanvasOverlayRect(1024, 512, 120, 28, 'bottom-right', 12, 10)).toEqual({
      x: 892,
      y: 474,
      width: 120,
      height: 28,
    });
    expect(computeCanvasOverlayRect(80, 20, 120, 28, 'bottom-right', 12, 10)).toEqual({
      x: 0,
      y: 0,
      width: 120,
      height: 28,
    });
  });
});
