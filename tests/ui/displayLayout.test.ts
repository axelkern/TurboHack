/**
 * Purpose: Unit tests for display layout scaling, unrounded pixel-accurate CSS sizing under
 * fractional OS DPRs, viewport-fit aspect-preserving layout, and subpixel device-pixel snapping.
 */

import { describe, expect, it } from 'vitest';
import { HACK_SCREEN_HEIGHT, HACK_SCREEN_WIDTH } from '../../src/engine/display/screenRenderer.js';
import {
  clampDisplayBackingSize,
  computeDisplayLayout,
  computeSubpixelSnapOffset,
  resolveEffectiveZoomMode,
  type ZoomMode,
} from '../../src/ui/displayLayout.js';

describe('displayLayout', () => {
  it('keeps cssWidth * osDpr equal to exact integer physical multiples under ignoreOsDpr', () => {
    const fractionalDprs = [1.1, 1.25, 1.5, 1.75];
    const modes: readonly ZoomMode[] = ['1', '2', '3', 'auto'];

    for (const osDpr of fractionalDprs) {
      for (const mode of modes) {
        const result = computeDisplayLayout({
          mode,
          availCssW: 1200,
          availCssH: 700,
          osDpr,
          ignoreOsDpr: true,
        });

        expect(result.integerFactor).not.toBeNull();
        const factor = result.integerFactor ?? 1;
        expect(result.backingWidth).toBe(HACK_SCREEN_WIDTH * factor);
        expect(result.backingHeight).toBe(HACK_SCREEN_HEIGHT * factor);
        expect(Math.abs(result.cssWidth * osDpr - HACK_SCREEN_WIDTH * factor)).toBeLessThan(1e-9);
        expect(Math.abs(result.cssHeight * osDpr - HACK_SCREEN_HEIGHT * factor)).toBeLessThan(1e-9);
        expect(result.label).toBe(`${factor}x integer (1:1 px)`);
      }
    }
  });

  it('scales backing buffer by OS DPR when ignoreOsDpr is disabled', () => {
    const result = computeDisplayLayout({
      mode: '2',
      availCssW: 1400,
      availCssH: 800,
      osDpr: 1.5,
      ignoreOsDpr: false,
    });

    expect(result.integerFactor).toBe(2);
    expect(result.cssWidth).toBe(HACK_SCREEN_WIDTH * 2);
    expect(result.cssHeight).toBe(HACK_SCREEN_HEIGHT * 2);
    expect(result.backingWidth).toBe(HACK_SCREEN_WIDTH * 3);
    expect(result.backingHeight).toBe(HACK_SCREEN_HEIGHT * 3);
    expect(result.label).toBe('2x integer');
  });

  it('fits viewport cleanly with exact 2:1 aspect ratio regardless of ignoreOsDpr', () => {
    for (const ignoreOsDpr of [false, true]) {
      const result = computeDisplayLayout({
        mode: 'fit',
        availCssW: 1005,
        availCssH: 601,
        osDpr: 1.25,
        ignoreOsDpr,
      });

      expect(result.integerFactor).toBeNull();
      expect(result.cssWidth).toBe(result.cssHeight * 2);
      expect(result.cssWidth).toBeLessThanOrEqual(1005);
      expect(result.cssHeight).toBeLessThanOrEqual(601);
      expect(result.backingWidth).toBe(Math.round(result.cssWidth * 1.25));
      expect(result.backingHeight).toBe(Math.round(result.cssHeight * 1.25));
    }
  });

  it('computes subpixel snap offsets so edges land on exact integer physical pixels', () => {
    const dprs = [1, 1.25, 1.5, 1.75, 2];
    const edges = [0, 10.2, 43.33, 127.5, 311.87];

    for (const dpr of dprs) {
      for (const edge of edges) {
        const offset = computeSubpixelSnapOffset(edge, dpr);
        const snappedPhys = (edge + offset) * dpr;
        expect(Math.abs(snappedPhys - Math.round(snappedPhys))).toBeLessThan(1e-9);
      }
    }
  });

  it('stretches to fill the viewport independently of aspect ratio regardless of ignoreOsDpr', () => {
    for (const ignoreOsDpr of [false, true]) {
      const result = computeDisplayLayout({
        mode: 'stretch',
        availCssW: 1005.9,
        availCssH: 601.7,
        osDpr: 1.25,
        ignoreOsDpr,
      });

      expect(result.integerFactor).toBeNull();
      expect(result.cssWidth).toBe(1005);
      expect(result.cssHeight).toBe(601);
      expect(result.backingWidth).toBe(Math.round(1005 * 1.25));
      expect(result.backingHeight).toBe(Math.round(601 * 1.25));
      expect(result.label).toBe('1.96×2.35 fill');
    }
  });

  it('promotes fixed integer scales to auto while preserving fit and stretch in fullscreen', () => {
    expect(resolveEffectiveZoomMode('1', false)).toBe('1');
    expect(resolveEffectiveZoomMode('2', false)).toBe('2');
    expect(resolveEffectiveZoomMode('3', false)).toBe('3');
    expect(resolveEffectiveZoomMode('auto', false)).toBe('auto');
    expect(resolveEffectiveZoomMode('fit', false)).toBe('fit');
    expect(resolveEffectiveZoomMode('stretch', false)).toBe('stretch');

    expect(resolveEffectiveZoomMode('1', true)).toBe('auto');
    expect(resolveEffectiveZoomMode('2', true)).toBe('auto');
    expect(resolveEffectiveZoomMode('3', true)).toBe('auto');
    expect(resolveEffectiveZoomMode('auto', true)).toBe('auto');
    expect(resolveEffectiveZoomMode('fit', true)).toBe('fit');
    expect(resolveEffectiveZoomMode('stretch', true)).toBe('stretch');
  });

  it('never exceeds fractional maximized or portrait viewport bounds in fit and stretch', () => {
    const viewports = [
      { w: 1535.6, h: 842.78 },
      { w: 1919.6, h: 1005.78 },
      { w: 500.4, h: 900.8 },
      { w: 320.9, h: 850.5 },
      { w: 200.6, h: 90.8 },
    ];
    const dprs = [1, 1.25, 1.5];
    const modes: readonly ZoomMode[] = ['fit', 'stretch'];

    for (const vp of viewports) {
      for (const osDpr of dprs) {
        for (const mode of modes) {
          const result = computeDisplayLayout({
            mode,
            availCssW: vp.w,
            availCssH: vp.h,
            osDpr,
            ignoreOsDpr: true,
          });
          expect(result.cssWidth).toBeLessThanOrEqual(vp.w);
          expect(result.cssHeight).toBeLessThanOrEqual(vp.h);
          expect(result.backingWidth).toBeGreaterThanOrEqual(HACK_SCREEN_WIDTH);
          expect(result.backingHeight).toBeGreaterThanOrEqual(HACK_SCREEN_HEIGHT);
        }
      }
    }
  });

  it('falls back cleanly for zero or invalid dimensions in fit and stretch', () => {
    for (const mode of ['fit', 'stretch'] as const) {
      for (const bad of [0, -10, Number.NaN, Number.POSITIVE_INFINITY]) {
        const result = computeDisplayLayout({
          mode,
          availCssW: bad,
          availCssH: bad,
          osDpr: 1.25,
          ignoreOsDpr: false,
        });
        expect(result.cssWidth).toBe(HACK_SCREEN_WIDTH);
        expect(result.cssHeight).toBe(HACK_SCREEN_HEIGHT);
        expect(result.backingWidth).toBeGreaterThanOrEqual(HACK_SCREEN_WIDTH);
        expect(result.backingHeight).toBeGreaterThanOrEqual(HACK_SCREEN_HEIGHT);
      }
    }
  });

  it('clamps backing buffer dimensions to at least native 512x256 resolution', () => {
    expect(clampDisplayBackingSize(200.4, 90.8)).toEqual({
      width: HACK_SCREEN_WIDTH,
      height: HACK_SCREEN_HEIGHT,
    });
    expect(clampDisplayBackingSize(1280.6, 720.2)).toEqual({ width: 1281, height: 720 });
    expect(clampDisplayBackingSize(Number.NaN, Number.POSITIVE_INFINITY)).toEqual({
      width: HACK_SCREEN_WIDTH,
      height: HACK_SCREEN_HEIGHT,
    });
  });
});
