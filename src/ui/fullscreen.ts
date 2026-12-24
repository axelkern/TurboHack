/**
 * Purpose: Pure browser Fullscreen API, Chromium Keyboard Lock (`Escape` capture), and
 * fullscreen shortcut/hint helpers for screen-only emulation without DOM globals coupling.
 * Public API: FULLSCREEN_LOCK_KEYS, FullscreenElementLike, FullscreenDocumentLike, NavigatorWithKeyboardLike,
 * FullscreenShortcutEventLike, isFullscreenSupported(), getFullscreenElement(),
 * requestElementFullscreen(), exitDocumentFullscreen(), isKeyboardLockSupported(),
 * lockEscapeKey(), unlockKeyboard(), isFullscreenToggleShortcut(), getFullscreenExitHint().
 * Usage: if (isFullscreenToggleShortcut(ev)) { await requestElementFullscreen(screenFrame); }
 */

/** Minimal structural element shape for standard and webkit-prefixed Fullscreen APIs. */
export interface FullscreenElementLike {
  readonly requestFullscreen?: () => Promise<void>;
  readonly webkitRequestFullscreen?: () => Promise<void> | void;
}

/** Minimal structural document shape for standard and webkit-prefixed Fullscreen APIs. */
export interface FullscreenDocumentLike {
  readonly fullscreenEnabled?: boolean;
  readonly webkitFullscreenEnabled?: boolean;
  readonly fullscreenElement?: Element | null;
  readonly webkitFullscreenElement?: Element | null;
  readonly exitFullscreen?: () => Promise<void>;
  readonly webkitExitFullscreen?: () => Promise<void> | void;
}

/** Minimal structural Keyboard Lock API interface (Chromium). */
export interface NavigatorKeyboardLike {
  readonly lock?: (keyCodes?: readonly string[]) => Promise<void>;
  readonly unlock?: () => void;
}

/** Minimal structural navigator shape carrying optional Keyboard Lock support. */
export interface NavigatorWithKeyboardLike {
  readonly keyboard?: NavigatorKeyboardLike;
}

/** Minimal keyboard event shape for matching the fullscreen toggle shortcut. */
export interface FullscreenShortcutEventLike {
  readonly code: string;
  readonly key: string;
  readonly altKey: boolean;
  readonly ctrlKey: boolean;
  readonly metaKey: boolean;
  readonly shiftKey: boolean;
  readonly repeat?: boolean;
}

/** Returns `true` when the browser permits entering fullscreen on `el`. */
export function isFullscreenSupported(
  doc: FullscreenDocumentLike,
  el: FullscreenElementLike,
): boolean {
  const hasMethod =
    typeof el.requestFullscreen === 'function' || typeof el.webkitRequestFullscreen === 'function';
  if (!hasMethod) {
    return false;
  }
  if (doc.fullscreenEnabled === false || doc.webkitFullscreenEnabled === false) {
    return false;
  }
  return true;
}

/** Returns the active fullscreen element, or `null` when not in fullscreen. */
export function getFullscreenElement(doc: FullscreenDocumentLike): Element | null {
  return doc.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
}

/** Requests native fullscreen on `el`, supporting both standard and webkit-prefixed methods. */
export async function requestElementFullscreen(el: FullscreenElementLike): Promise<void> {
  if (typeof el.requestFullscreen === 'function') {
    await el.requestFullscreen();
    return;
  }
  if (typeof el.webkitRequestFullscreen === 'function') {
    await el.webkitRequestFullscreen();
    return;
  }
  throw new Error('Fullscreen API is not supported in this browser.');
}

/** Exits native fullscreen on `doc`, returning cleanly if already windowed. */
export async function exitDocumentFullscreen(doc: FullscreenDocumentLike): Promise<void> {
  if (getFullscreenElement(doc) === null) {
    return;
  }
  if (typeof doc.exitFullscreen === 'function') {
    await doc.exitFullscreen();
    return;
  }
  if (typeof doc.webkitExitFullscreen === 'function') {
    await doc.webkitExitFullscreen();
  }
}

/** Returns `true` when `navigator.keyboard.lock` / `unlock` are available. */
export function isKeyboardLockSupported(nav: NavigatorWithKeyboardLike): boolean {
  const kbd = nav.keyboard;
  return Boolean(kbd && typeof kbd.lock === 'function' && typeof kbd.unlock === 'function');
}

/** Default browser-reserved keys requested via Chromium Keyboard Lock in fullscreen. */
export const FULLSCREEN_LOCK_KEYS: readonly string[] = ['Escape', 'F11', 'F6'];

/**
 * Attempts to lock browser-reserved keys (`Escape`, `F11`, `F6`) via the Chromium Keyboard Lock API
 * so short `Esc` presses and function keys reach the Hack CPU while holding `Esc` (~1.5 s) or
 * `Alt+Enter` exits fullscreen. Falls back to locking `['Escape']` if locking the full set fails.
 */
export async function lockEscapeKey(nav: NavigatorWithKeyboardLike): Promise<boolean> {
  const lockFn = nav.keyboard?.lock;
  if (typeof lockFn !== 'function') {
    return false;
  }
  try {
    await lockFn.call(nav.keyboard, FULLSCREEN_LOCK_KEYS);
    return true;
  } catch {
    try {
      await lockFn.call(nav.keyboard, ['Escape']);
      return true;
    } catch {
      return false;
    }
  }
}

/** Releases any active Keyboard Lock without throwing if unsupported or already unlocked. */
export function unlockKeyboard(nav: NavigatorWithKeyboardLike): void {
  const unlockFn = nav.keyboard?.unlock;
  if (typeof unlockFn !== 'function') {
    return;
  }
  try {
    unlockFn.call(nav.keyboard);
  } catch {
    // Ignore errors when keyboard lock was already released by the browser.
  }
}

/** Matches `Alt+Enter` (without repeat or extra modifiers) for toggling fullscreen. */
export function isFullscreenToggleShortcut(ev: FullscreenShortcutEventLike): boolean {
  return (
    !ev.repeat &&
    ev.altKey &&
    !ev.ctrlKey &&
    !ev.metaKey &&
    !ev.shiftKey &&
    (ev.key === 'Enter' || ev.code === 'Enter')
  );
}

/** Returns a concise exit instruction matching whether `Esc` is captured by Keyboard Lock. */
export function getFullscreenExitHint(escapeLocked: boolean): string {
  return escapeLocked ? 'Hold Esc or press Alt+Enter to exit' : 'Esc or Alt+Enter to exit';
}
