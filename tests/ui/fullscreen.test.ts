/**
 * Purpose: Unit tests for Fullscreen API wrappers, Chromium Keyboard Lock helpers,
 * shortcut detection, and exit hint formatting.
 * Public API: Vitest suite covering src/ui/fullscreen.ts.
 * Usage: `npm test -- tests/ui/fullscreen.test.ts`.
 */

import { describe, expect, it, vi } from 'vitest';
import {
  exitDocumentFullscreen,
  FULLSCREEN_LOCK_KEYS,
  getFullscreenElement,
  getFullscreenExitHint,
  isFullscreenSupported,
  isFullscreenToggleShortcut,
  isKeyboardLockSupported,
  lockEscapeKey,
  requestElementFullscreen,
  unlockKeyboard,
  type FullscreenDocumentLike,
  type FullscreenElementLike,
  type NavigatorWithKeyboardLike,
} from '../../src/ui/fullscreen.js';

describe('fullscreen helpers', () => {
  it('detects standard and webkit fullscreen capability cleanly', () => {
    expect(
      isFullscreenSupported(
        { fullscreenEnabled: true },
        { requestFullscreen: () => Promise.resolve() },
      ),
    ).toBe(true);
    expect(
      isFullscreenSupported(
        { webkitFullscreenEnabled: true },
        { webkitRequestFullscreen: () => undefined },
      ),
    ).toBe(true);
    expect(
      isFullscreenSupported(
        { fullscreenEnabled: false },
        { requestFullscreen: () => Promise.resolve() },
      ),
    ).toBe(false);
    expect(isFullscreenSupported({ fullscreenEnabled: true }, {})).toBe(false);
  });

  it('resolves, requests, and exits fullscreen across standard and webkit APIs', async () => {
    const stdReq = vi.fn<() => Promise<void>>().mockResolvedValue(undefined);
    const stdEl: FullscreenElementLike = { requestFullscreen: stdReq };
    await requestElementFullscreen(stdEl);
    expect(stdReq).toHaveBeenCalledTimes(1);

    const wkReq = vi.fn<() => void>();
    const wkEl: FullscreenElementLike = { webkitRequestFullscreen: wkReq };
    await requestElementFullscreen(wkEl);
    expect(wkReq).toHaveBeenCalledTimes(1);

    await expect(requestElementFullscreen({})).rejects.toThrow(/not supported/i);

    const fakeEl = {} as Element;
    const exitStd = vi.fn<() => Promise<void>>().mockResolvedValue(undefined);
    const docStd: FullscreenDocumentLike = {
      fullscreenElement: fakeEl,
      exitFullscreen: exitStd,
    };
    expect(getFullscreenElement(docStd)).toBe(fakeEl);
    await exitDocumentFullscreen(docStd);
    expect(exitStd).toHaveBeenCalledTimes(1);

    const exitWk = vi.fn<() => void>();
    const docWk: FullscreenDocumentLike = {
      webkitFullscreenElement: fakeEl,
      webkitExitFullscreen: exitWk,
    };
    expect(getFullscreenElement(docWk)).toBe(fakeEl);
    await exitDocumentFullscreen(docWk);
    expect(exitWk).toHaveBeenCalledTimes(1);

    // Exiting when already windowed is a safe no-op.
    const exitNoop = vi.fn<() => Promise<void>>();
    await exitDocumentFullscreen({ fullscreenElement: null, exitFullscreen: exitNoop });
    expect(exitNoop).not.toHaveBeenCalled();
  });

  it('handles Keyboard Lock full key set capture, Escape fallback, and unlock safely', async () => {
    expect(isKeyboardLockSupported({})).toBe(false);
    expect(await lockEscapeKey({})).toBe(false);
    expect(() => {
      unlockKeyboard({});
    }).not.toThrow();

    const lockOk = vi
      .fn<(keys?: readonly string[]) => Promise<void>>()
      .mockResolvedValue(undefined);
    const unlockOk = vi.fn<() => void>();
    const navSupported: NavigatorWithKeyboardLike = {
      keyboard: { lock: lockOk, unlock: unlockOk },
    };
    expect(isKeyboardLockSupported(navSupported)).toBe(true);
    expect(await lockEscapeKey(navSupported)).toBe(true);
    expect(lockOk).toHaveBeenCalledWith(FULLSCREEN_LOCK_KEYS);
    unlockKeyboard(navSupported);
    expect(unlockOk).toHaveBeenCalledTimes(1);

    const lockFallback = vi
      .fn<(keys?: readonly string[]) => Promise<void>>()
      .mockRejectedValueOnce(new Error('Unsupported key code'))
      .mockResolvedValueOnce(undefined);
    expect(await lockEscapeKey({ keyboard: { lock: lockFallback } })).toBe(true);
    expect(lockFallback).toHaveBeenNthCalledWith(1, FULLSCREEN_LOCK_KEYS);
    expect(lockFallback).toHaveBeenNthCalledWith(2, ['Escape']);

    const lockFail: NavigatorWithKeyboardLike = {
      keyboard: {
        lock: () => Promise.reject(new Error('Permission denied')),
        unlock: () => {
          throw new Error('Already unlocked');
        },
      },
    };
    expect(await lockEscapeKey(lockFail)).toBe(false);
    expect(() => {
      unlockKeyboard(lockFail);
    }).not.toThrow();
  });

  it('matches only non-repeating Alt+Enter for toggling fullscreen', () => {
    expect(
      isFullscreenToggleShortcut({
        code: 'Enter',
        key: 'Enter',
        altKey: true,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
        repeat: false,
      }),
    ).toBe(true);

    // Reject repeats, plain Enter, and extra modifiers.
    expect(
      isFullscreenToggleShortcut({
        code: 'Enter',
        key: 'Enter',
        altKey: true,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
        repeat: true,
      }),
    ).toBe(false);
    expect(
      isFullscreenToggleShortcut({
        code: 'Enter',
        key: 'Enter',
        altKey: false,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
      }),
    ).toBe(false);
    expect(
      isFullscreenToggleShortcut({
        code: 'Enter',
        key: 'Enter',
        altKey: true,
        ctrlKey: true,
        metaKey: false,
        shiftKey: false,
      }),
    ).toBe(false);
  });

  it('formats exit hints based on whether Escape is locked', () => {
    expect(getFullscreenExitHint(false)).toBe('Esc or Alt+Enter to exit');
    expect(getFullscreenExitHint(true)).toBe('Hold Esc or press Alt+Enter to exit');
  });
});
