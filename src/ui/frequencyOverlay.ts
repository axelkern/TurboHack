/**
 * Purpose: Pure helpers for the lightweight canvas-composited frequency overlay — corner
 * validation, `Alt+Shift+F` shortcut matching and corner cycling, and palette-aware
 * high-contrast color selection.
 * Public API: FrequencyOverlayCorner, FREQUENCY_OVERLAY_CORNERS, DEFAULT_FREQUENCY_OVERLAY_CORNER,
 * FrequencyOverlayCycleState, FrequencyOverlayColors, FrequencyOverlayShortcutEventLike,
 * isFrequencyOverlayCorner(), formatFrequencyOverlayCornerLabel(), cycleFrequencyOverlayState(),
 * isFrequencyOverlayToggleShortcut(), resolveFrequencyOverlayColors().
 * Usage: const { color, outline } = resolveFrequencyOverlayColors(displayStyle);
 */

import {
  resolveDisplayColors,
  type DisplayOverlayCorner,
  type DisplayStyleSettings,
} from '../engine/display/screenRenderer.js';

/** Screen corner where the canvas-composited frequency overlay is anchored. */
export type FrequencyOverlayCorner = DisplayOverlayCorner;

/** Ordered corner cycle used by `Alt+Shift+F` (`Off → Top Left → … → Bottom Right → Off`). */
export const FREQUENCY_OVERLAY_CORNERS: readonly FrequencyOverlayCorner[] = [
  'top-left',
  'top-right',
  'bottom-left',
  'bottom-right',
];

/** Default anchor corner (avoids the top-right fullscreen exit bar). */
export const DEFAULT_FREQUENCY_OVERLAY_CORNER: FrequencyOverlayCorner = 'top-left';

/** Enabled flag and anchor corner returned by `cycleFrequencyOverlayState()`. */
export interface FrequencyOverlayCycleState {
  readonly enabled: boolean;
  readonly corner: FrequencyOverlayCorner;
}

/** High-contrast foreground and outline hex colors for the frequency overlay text. */
export interface FrequencyOverlayColors {
  readonly color: string;
  readonly outline: string;
}

/** Minimal keyboard event shape for matching the frequency overlay toggle shortcut. */
export interface FrequencyOverlayShortcutEventLike {
  readonly code: string;
  readonly key: string;
  readonly altKey: boolean;
  readonly ctrlKey: boolean;
  readonly metaKey: boolean;
  readonly shiftKey: boolean;
  readonly repeat?: boolean;
}

interface RgbUnit {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

interface AccentCandidate {
  readonly hex: string;
  readonly rgb: RgbUnit;
}

const DARK_GREEN: AccentCandidate = { hex: '#4ade80', rgb: { r: 0.2902, g: 0.8706, b: 0.502 } };
const DARK_AMBER: AccentCandidate = { hex: '#fbbf24', rgb: { r: 0.9843, g: 0.749, b: 0.1412 } };
const DARK_CYAN: AccentCandidate = { hex: '#38d9ff', rgb: { r: 0.2196, g: 0.851, b: 1 } };
const DARK_MAGENTA: AccentCandidate = { hex: '#ff66e5', rgb: { r: 1, g: 0.4, b: 0.898 } };

const LIGHT_GREEN: AccentCandidate = { hex: '#10853b', rgb: { r: 0.0627, g: 0.5216, b: 0.2314 } };
const LIGHT_COBALT: AccentCandidate = { hex: '#1d4ed8', rgb: { r: 0.1137, g: 0.3059, b: 0.8471 } };
const LIGHT_AMBER: AccentCandidate = { hex: '#b45309', rgb: { r: 0.7059, g: 0.3255, b: 0.0353 } };

const MIN_SEPARATION = 0.32;

const CORNER_LABELS: Record<FrequencyOverlayCorner, string> = {
  'top-left': 'Top Left',
  'top-right': 'Top Right',
  'bottom-left': 'Bottom Left',
  'bottom-right': 'Bottom Right',
};

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function relativeLuminance(rgb: RgbUnit): number {
  return 0.2126 * srgbToLinear(rgb.r) + 0.7152 * srgbToLinear(rgb.g) + 0.0722 * srgbToLinear(rgb.b);
}

function colorChroma(rgb: RgbUnit): number {
  return Math.max(rgb.r, rgb.g, rgb.b) - Math.min(rgb.r, rgb.g, rgb.b);
}

function isGreenDominant(rgb: RgbUnit): boolean {
  return colorChroma(rgb) >= 0.15 && rgb.g > rgb.r + 0.1 && rgb.g > rgb.b + 0.1;
}

function isWarmDominant(rgb: RgbUnit): boolean {
  return colorChroma(rgb) >= 0.15 && rgb.r > rgb.b + 0.25 && rgb.r >= rgb.g - 0.05;
}

/**
 * Weighted perceptual RGB distance ("redmean" approximation) normalized to `[0, 1]`.
 */
function perceptualDistance(a: RgbUnit, b: RgbUnit): number {
  const rMean = (a.r + b.r) * 0.5;
  const dr = a.r - b.r;
  const dg = a.g - b.g;
  const db = a.b - b.b;
  return Math.sqrt(((2 + rMean) * dr * dr + 4 * dg * dg + (3 - rMean) * db * db) / 9);
}

/** Returns `true` when `val` is one of the 4 supported overlay anchor corners. */
export function isFrequencyOverlayCorner(val: unknown): val is FrequencyOverlayCorner {
  return (
    val === 'top-left' || val === 'top-right' || val === 'bottom-left' || val === 'bottom-right'
  );
}

/** Returns the human-readable label for a frequency overlay anchor corner. */
export function formatFrequencyOverlayCornerLabel(corner: FrequencyOverlayCorner): string {
  return CORNER_LABELS[corner];
}

/**
 * Advances the `Alt+Shift+F` overlay cycle:
 * `Off → Top Left → Top Right → Bottom Left → Bottom Right → Off`.
 */
export function cycleFrequencyOverlayState(
  enabled: boolean,
  corner: FrequencyOverlayCorner,
): FrequencyOverlayCycleState {
  if (!enabled) {
    return { enabled: true, corner: DEFAULT_FREQUENCY_OVERLAY_CORNER };
  }
  const idx = FREQUENCY_OVERLAY_CORNERS.indexOf(corner);
  if (idx >= 0 && idx < FREQUENCY_OVERLAY_CORNERS.length - 1) {
    return {
      enabled: true,
      corner: FREQUENCY_OVERLAY_CORNERS[idx + 1] ?? DEFAULT_FREQUENCY_OVERLAY_CORNER,
    };
  }
  return { enabled: false, corner };
}

/**
 * Matches `Alt+Shift+F` (without repeat, Ctrl, or Meta). Uses `code === 'KeyF'` so macOS
 * `Option+Shift+F` (which emits a non-ASCII `key`) still cycles reliably.
 */
export function isFrequencyOverlayToggleShortcut(ev: FrequencyOverlayShortcutEventLike): boolean {
  return (
    !ev.repeat &&
    ev.altKey &&
    ev.shiftKey &&
    !ev.ctrlKey &&
    !ev.metaKey &&
    (ev.code === 'KeyF' || ev.key.toLowerCase() === 'f')
  );
}

/**
 * Chooses a vivid, high-contrast overlay text color and halo outline that stand out against
 * both the resolved foreground and background colors of the active Hack display style.
 * Uses classic HUD/FPS green on neutral black-and-white themes, warm amber on green CRTs,
 * and cyan on warm/amber CRTs.
 */
export function resolveFrequencyOverlayColors(style: DisplayStyleSettings): FrequencyOverlayColors {
  const { fg, bg } = resolveDisplayColors(style);
  const bgLum = relativeLuminance(bg);

  let outline: string;
  let candidates: readonly AccentCandidate[];

  if (bgLum <= 0.35) {
    outline = '#000000';
    if (isGreenDominant(fg) || isGreenDominant(bg)) {
      candidates = [DARK_AMBER, DARK_CYAN, DARK_MAGENTA, DARK_GREEN];
    } else if (isWarmDominant(fg)) {
      candidates = [DARK_CYAN, DARK_GREEN, DARK_MAGENTA, DARK_AMBER];
    } else {
      candidates = [DARK_GREEN, DARK_CYAN, DARK_AMBER, DARK_MAGENTA];
    }
  } else {
    outline = '#ffffff';
    candidates =
      isGreenDominant(fg) || isGreenDominant(bg)
        ? [LIGHT_COBALT, LIGHT_AMBER, LIGHT_GREEN]
        : [LIGHT_GREEN, LIGHT_COBALT, LIGHT_AMBER];
  }

  let best = candidates[0] ?? DARK_GREEN;
  let bestMinDist = -1;
  for (const candidate of candidates) {
    const minDist = Math.min(
      perceptualDistance(candidate.rgb, fg),
      perceptualDistance(candidate.rgb, bg),
    );
    if (minDist >= MIN_SEPARATION) {
      return { color: candidate.hex, outline };
    }
    if (minDist > bestMinDist) {
      bestMinDist = minDist;
      best = candidate;
    }
  }
  return { color: best.hex, outline };
}
