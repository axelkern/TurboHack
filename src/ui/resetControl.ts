/**
 * Purpose: Pure UI metadata, anchor-fallback positioning, and keyboard navigation helpers for
 * the 3-mode split Reset button (Clear, Keep, Random).
 * Public API: ResetModeMeta, RESET_MODE_OPTIONS, getResetModeMeta(), parseResetModeAttr(),
 * computeResetMenuCoords(), nextResetMenuIndex().
 * Usage: const meta = getResetModeMeta(ResetRamMode.RANDOM); btn.title = meta.title;
 */

import { ResetRamMode, type ResetRamModeValue } from '../engine/memory/memoryLayout.js';

/** Display metadata for one free-RAM reset mode option. */
export interface ResetModeMeta {
  readonly mode: ResetRamModeValue;
  readonly buttonLabel: string;
  readonly menuLabel: string;
  readonly description: string;
  readonly title: string;
}

const CLEAR_RESET_META: ResetModeMeta = {
  mode: ResetRamMode.CLEAR,
  buttonLabel: 'Reset (Clear)',
  menuLabel: 'Full Reset (Clear)',
  description: 'Zero free RAM and screen; keep preloaded file RAM',
  title: 'Full reset — reset registers/cycles, clear free RAM, restore preloaded file RAM',
};

/** Ordered menu options shown in the split Reset dropdown. */
export const RESET_MODE_OPTIONS: readonly ResetModeMeta[] = [
  CLEAR_RESET_META,
  {
    mode: ResetRamMode.KEEP,
    buttonLabel: 'Reset (Keep)',
    menuLabel: 'Reset (Keep)',
    description: 'Preserve free RAM; restore preloaded file RAM',
    title: 'Soft reset — reset registers/cycles, keep free RAM, restore preloaded file RAM',
  },
  {
    mode: ResetRamMode.RANDOM,
    buttonLabel: 'Reset (Random)',
    menuLabel: 'Reset (Random)',
    description: 'Randomize free RAM to catch uninitialized-memory bugs',
    title: 'Random reset — reset registers/cycles, randomize free RAM, restore preloaded file RAM',
  },
];

/** Returns display metadata for `mode`, falling back to `CLEAR` for unknown values. */
export function getResetModeMeta(mode: ResetRamModeValue): ResetModeMeta {
  for (const opt of RESET_MODE_OPTIONS) {
    if (opt.mode === mode) {
      return opt;
    }
  }
  return CLEAR_RESET_META;
}

/** Parses a `data-reset-mode` attribute string into a validated `ResetRamModeValue` or `null`. */
export function parseResetModeAttr(raw: string | undefined): ResetRamModeValue | null {
  const parsed = Number.parseInt(raw ?? '', 10);
  if (
    parsed === ResetRamMode.KEEP ||
    parsed === ResetRamMode.CLEAR ||
    parsed === ResetRamMode.RANDOM
  ) {
    return parsed;
  }
  return null;
}

/** Rectangle metrics for anchor-positioning fallback calculation. */
export interface AnchorRectLike {
  readonly left: number;
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
}

/** Width and height pair in CSS pixels. */
export interface SizeLike {
  readonly width: number;
  readonly height: number;
}

/** Viewport-clamped fixed coordinates for a popover menu fallback. */
export interface MenuCoords {
  readonly left: number;
  readonly top: number;
}

/**
 * Computes viewport-safe `{ left, top }` coordinates for the reset dropdown menu when CSS Anchor
 * Positioning is unavailable. Flips above or aligns to the right edge if needed.
 */
export function computeResetMenuCoords(
  anchorRect: AnchorRectLike,
  menuSize: SizeLike,
  viewportSize: SizeLike,
  gap = 4,
): MenuCoords {
  const vw = Math.max(0, viewportSize.width);
  const vh = Math.max(0, viewportSize.height);
  const mw = Math.max(0, menuSize.width);
  const mh = Math.max(0, menuSize.height);

  let left = anchorRect.left;
  if (left + mw > vw - gap) {
    left = anchorRect.right - mw;
  }
  left = Math.max(gap, Math.min(left, Math.max(gap, vw - mw - gap)));

  let top = anchorRect.bottom + gap;
  if (top + mh > vh - gap) {
    const flippedTop = anchorRect.top - mh - gap;
    top = flippedTop >= gap ? flippedTop : Math.max(gap, vh - mh - gap);
  }
  return { left, top };
}

/**
 * Resolves the next focused item index for roving menu keyboard navigation when native
 * `focusgroup="menu"` is unavailable. Returns `null` if `key` is not a navigation key.
 */
export function nextResetMenuIndex(
  currentIndex: number,
  key: string,
  itemCount: number,
): number | null {
  if (itemCount <= 0) {
    return null;
  }
  const safeCurrent = currentIndex >= 0 && currentIndex < itemCount ? currentIndex : 0;
  switch (key) {
    case 'ArrowDown':
      return (safeCurrent + 1) % itemCount;
    case 'ArrowUp':
      return (safeCurrent - 1 + itemCount) % itemCount;
    case 'Home':
      return 0;
    case 'End':
      return itemCount - 1;
    default:
      return null;
  }
}
