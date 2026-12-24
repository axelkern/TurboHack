/**
 * Purpose: Unit tests for `src/ui/frequencyOverlay.ts` covering palette-aware high-contrast color
 * selection, corner validation/labels, and `Alt+Shift+F` shortcut matching and state cycling.
 * Public API: Vitest suite covering frequencyOverlay.ts.
 * Usage: `npm test -- tests/ui/frequencyOverlay.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  AMBER_CRT_STYLE,
  CIE_P1_EMERALD_STYLE,
  CRT_P31_STYLE,
  DARK_MONO_STYLE,
  DEFAULT_DISPLAY_STYLE,
  SIRIUS_1_P39_STYLE,
} from '../../src/engine/display/screenRenderer.js';
import {
  cycleFrequencyOverlayState,
  formatFrequencyOverlayCornerLabel,
  isFrequencyOverlayCorner,
  isFrequencyOverlayToggleShortcut,
  resolveFrequencyOverlayColors,
} from '../../src/ui/frequencyOverlay.js';

describe('frequencyOverlay', () => {
  it('picks high-contrast palette-aware accents for all built-in presets', () => {
    expect(resolveFrequencyOverlayColors(DEFAULT_DISPLAY_STYLE)).toEqual({
      color: '#10853b',
      outline: '#ffffff',
    });
    expect(resolveFrequencyOverlayColors(SIRIUS_1_P39_STYLE)).toEqual({
      color: '#fbbf24',
      outline: '#000000',
    });
    expect(resolveFrequencyOverlayColors(CIE_P1_EMERALD_STYLE)).toEqual({
      color: '#fbbf24',
      outline: '#000000',
    });
    expect(resolveFrequencyOverlayColors(CRT_P31_STYLE)).toEqual({
      color: '#fbbf24',
      outline: '#000000',
    });
    expect(resolveFrequencyOverlayColors(DARK_MONO_STYLE)).toEqual({
      color: '#4ade80',
      outline: '#000000',
    });
    expect(resolveFrequencyOverlayColors(AMBER_CRT_STYLE)).toEqual({
      color: '#38d9ff',
      outline: '#000000',
    });
  });

  it('adapts cleanly to swapped presets and adversarial custom palettes', () => {
    expect(resolveFrequencyOverlayColors({ ...DEFAULT_DISPLAY_STYLE, swapColors: true })).toEqual({
      color: '#4ade80',
      outline: '#000000',
    });
    expect(resolveFrequencyOverlayColors({ ...SIRIUS_1_P39_STYLE, swapColors: true })).toEqual({
      color: '#1d4ed8',
      outline: '#ffffff',
    });
    expect(
      resolveFrequencyOverlayColors({
        ...DEFAULT_DISPLAY_STYLE,
        fgColor: '#00aa33',
        bgColor: '#ffffff',
      }),
    ).toEqual({
      color: '#1d4ed8',
      outline: '#ffffff',
    });
    expect(
      resolveFrequencyOverlayColors({
        ...DEFAULT_DISPLAY_STYLE,
        fgColor: '#ffd43b',
        bgColor: '#1fa3cc',
      }),
    ).toEqual({
      color: '#ff66e5',
      outline: '#000000',
    });
  });

  it('cycles overlay state through Off -> all 4 corners -> Off -> Top Left', () => {
    const s1 = cycleFrequencyOverlayState(false, 'bottom-right');
    expect(s1).toEqual({ enabled: true, corner: 'top-left' });
    const s2 = cycleFrequencyOverlayState(s1.enabled, s1.corner);
    expect(s2).toEqual({ enabled: true, corner: 'top-right' });
    const s3 = cycleFrequencyOverlayState(s2.enabled, s2.corner);
    expect(s3).toEqual({ enabled: true, corner: 'bottom-left' });
    const s4 = cycleFrequencyOverlayState(s3.enabled, s3.corner);
    expect(s4).toEqual({ enabled: true, corner: 'bottom-right' });
    const s5 = cycleFrequencyOverlayState(s4.enabled, s4.corner);
    expect(s5).toEqual({ enabled: false, corner: 'bottom-right' });
    const s6 = cycleFrequencyOverlayState(s5.enabled, s5.corner);
    expect(s6).toEqual({ enabled: true, corner: 'top-left' });
  });

  it('matches Alt+Shift+F across platforms without firing on repeats or extra modifiers', () => {
    expect(
      isFrequencyOverlayToggleShortcut({
        code: 'KeyF',
        key: 'F',
        altKey: true,
        shiftKey: true,
        ctrlKey: false,
        metaKey: false,
      }),
    ).toBe(true);

    // macOS Option+Shift+F emits a non-ASCII key value.
    expect(
      isFrequencyOverlayToggleShortcut({
        code: 'KeyF',
        key: 'Ï',
        altKey: true,
        shiftKey: true,
        ctrlKey: false,
        metaKey: false,
      }),
    ).toBe(true);

    expect(
      isFrequencyOverlayToggleShortcut({
        code: 'KeyF',
        key: 'F',
        altKey: true,
        shiftKey: true,
        ctrlKey: false,
        metaKey: false,
        repeat: true,
      }),
    ).toBe(false);

    expect(
      isFrequencyOverlayToggleShortcut({
        code: 'KeyF',
        key: 'f',
        altKey: true,
        shiftKey: false,
        ctrlKey: false,
        metaKey: false,
      }),
    ).toBe(false);

    expect(
      isFrequencyOverlayToggleShortcut({
        code: 'KeyF',
        key: 'F',
        altKey: true,
        shiftKey: true,
        ctrlKey: true,
        metaKey: false,
      }),
    ).toBe(false);
  });

  it('validates and labels supported overlay anchor corners', () => {
    expect(isFrequencyOverlayCorner('top-left')).toBe(true);
    expect(isFrequencyOverlayCorner('top-right')).toBe(true);
    expect(isFrequencyOverlayCorner('bottom-left')).toBe(true);
    expect(isFrequencyOverlayCorner('bottom-right')).toBe(true);
    expect(isFrequencyOverlayCorner('center')).toBe(false);
    expect(isFrequencyOverlayCorner(null)).toBe(false);

    expect(formatFrequencyOverlayCornerLabel('top-left')).toBe('Top Left');
    expect(formatFrequencyOverlayCornerLabel('top-right')).toBe('Top Right');
    expect(formatFrequencyOverlayCornerLabel('bottom-left')).toBe('Bottom Left');
    expect(formatFrequencyOverlayCornerLabel('bottom-right')).toBe('Bottom Right');
  });
});
