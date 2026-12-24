/**
 * Purpose: Pure display scaling and subpixel-snapping math for pixel-accurate 1:1 Hack display
 * rendering and viewport-fit sizing across integer and fractional OS DPRs.
 * Public API: ZoomMode, DisplayLayoutInput, DisplayLayoutResult, clampDisplayBackingSize(),
 * computeDisplayLayout(), computeSubpixelSnapOffset(), resolveEffectiveZoomMode().
 * Usage: const layout = computeDisplayLayout({ mode: 'auto', availCssW, availCssH, osDpr, ignoreOsDpr });
 */

import { HACK_SCREEN_HEIGHT, HACK_SCREEN_WIDTH } from '../engine/display/screenRenderer.js';

/** Supported display zoom modes from the toolbar selector. */
export type ZoomMode = 'auto' | '1' | '2' | '3' | 'fit' | 'stretch';

/**
 * Resolves the active zoom mode for windowed vs. fullscreen presentation.
 * In fullscreen, `'fit'` (2:1) and `'stretch'` (fill) stay active while fixed integer steps
 * promote to `'auto'` so the Hack display scales up cleanly to the largest crisp multiple fitting the monitor.
 */
export function resolveEffectiveZoomMode(mode: ZoomMode, isFullscreen: boolean): ZoomMode {
  if (!isFullscreen) {
    return mode;
  }
  return mode === 'fit' || mode === 'stretch' ? mode : 'auto';
}

/** Input dimensions and DPR options for computing Hack canvas CSS and backing sizes. */
export interface DisplayLayoutInput {
  readonly mode: ZoomMode;
  readonly availCssW: number;
  readonly availCssH: number;
  readonly osDpr: number;
  readonly ignoreOsDpr: boolean;
}

/** Computed CSS dimensions, canvas backing buffer dimensions, and zoom status label. */
export interface DisplayLayoutResult {
  readonly cssWidth: number;
  readonly cssHeight: number;
  readonly backingWidth: number;
  readonly backingHeight: number;
  readonly integerFactor: number | null;
  readonly label: string;
}

/**
 * Clamps backing-buffer pixel dimensions to integers at least the native 512x256 Hack resolution.
 * Falls back to native dimensions for non-finite inputs.
 */
export function clampDisplayBackingSize(
  width: number,
  height: number,
): { readonly width: number; readonly height: number } {
  const safeW = Number.isFinite(width) ? Math.round(width) : HACK_SCREEN_WIDTH;
  const safeH = Number.isFinite(height) ? Math.round(height) : HACK_SCREEN_HEIGHT;
  return {
    width: Math.max(HACK_SCREEN_WIDTH, safeW),
    height: Math.max(HACK_SCREEN_HEIGHT, safeH),
  };
}

/**
 * Computes exact CSS and physical backing dimensions for the 512x256 Hack display.
 * Under `ignoreOsDpr`, CSS dimensions remain unrounded floating-point pixels so that
 * `cssSize * osDpr` equals the exact integer physical pixel count `512 * factor`.
 */
export function computeDisplayLayout(input: DisplayLayoutInput): DisplayLayoutResult {
  const safeDpr = Number.isFinite(input.osDpr) && input.osDpr > 0 ? input.osDpr : 1;
  const availW =
    Number.isFinite(input.availCssW) && input.availCssW > 0 ? input.availCssW : HACK_SCREEN_WIDTH;
  const availH =
    Number.isFinite(input.availCssH) && input.availCssH > 0 ? input.availCssH : HACK_SCREEN_HEIGHT;

  if (input.mode === 'stretch') {
    const cssWidth = Math.max(1, Math.floor(availW));
    const cssHeight = Math.max(1, Math.floor(availH));
    const scaleX = cssWidth / HACK_SCREEN_WIDTH;
    const scaleY = cssHeight / HACK_SCREEN_HEIGHT;
    const backing = clampDisplayBackingSize(cssWidth * safeDpr, cssHeight * safeDpr);
    return {
      cssWidth,
      cssHeight,
      backingWidth: backing.width,
      backingHeight: backing.height,
      integerFactor: null,
      label: `${scaleX.toFixed(2)}×${scaleY.toFixed(2)} fill`,
    };
  }

  if (input.mode === 'fit') {
    const cssHeight = Math.max(1, Math.floor(Math.min(availH, availW / 2)));
    const cssWidth = cssHeight * 2;
    const actualScale = cssWidth / HACK_SCREEN_WIDTH;
    const backing = clampDisplayBackingSize(cssWidth * safeDpr, cssHeight * safeDpr);
    return {
      cssWidth,
      cssHeight,
      backingWidth: backing.width,
      backingHeight: backing.height,
      integerFactor: null,
      label: `${actualScale.toFixed(2)}x fit`,
    };
  }

  const safeAvailW = Math.max(256, availW);
  const safeAvailH = Math.max(128, availH);

  let factor: number;
  if (input.mode === 'auto') {
    const spaceW = input.ignoreOsDpr ? safeAvailW * safeDpr : safeAvailW;
    const spaceH = input.ignoreOsDpr ? safeAvailH * safeDpr : safeAvailH;
    factor = Math.max(
      1,
      Math.floor(Math.min(spaceW / HACK_SCREEN_WIDTH, spaceH / HACK_SCREEN_HEIGHT)),
    );
  } else {
    factor = Math.max(1, Number.parseInt(input.mode, 10) || 1);
  }

  if (input.ignoreOsDpr) {
    const backingWidth = HACK_SCREEN_WIDTH * factor;
    const backingHeight = HACK_SCREEN_HEIGHT * factor;
    const cssWidth = backingWidth / safeDpr;
    const cssHeight = backingHeight / safeDpr;
    return {
      cssWidth,
      cssHeight,
      backingWidth,
      backingHeight,
      integerFactor: factor,
      label: `${factor}x integer (1:1 px)`,
    };
  }

  const cssWidth = HACK_SCREEN_WIDTH * factor;
  const cssHeight = HACK_SCREEN_HEIGHT * factor;
  const backingWidth = Math.max(HACK_SCREEN_WIDTH, Math.round(cssWidth * safeDpr));
  const backingHeight = Math.max(HACK_SCREEN_HEIGHT, Math.round(cssHeight * safeDpr));
  return {
    cssWidth,
    cssHeight,
    backingWidth,
    backingHeight,
    integerFactor: factor,
    label: `${factor}x integer`,
  };
}

/**
 * Computes the CSS-pixel translation needed to snap `edgeCssPx` onto the nearest exact
 * integer physical device pixel at the given OS DPR.
 */
export function computeSubpixelSnapOffset(edgeCssPx: number, osDpr: number): number {
  const safeDpr = Number.isFinite(osDpr) && osDpr > 0 ? osDpr : 1;
  const phys = edgeCssPx * safeDpr;
  return (Math.round(phys) - phys) / safeDpr;
}
