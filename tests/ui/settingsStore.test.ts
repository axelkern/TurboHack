/**
 * Purpose: Unit tests for strict opt-in localStorage settings persistence (`src/ui/settingsStore.ts`),
 * verifying zero writes unless explicitly opted in, sanitization, clear-on-opt-out, and storage errors.
 * Public API: Vitest suite covering settingsStore.ts.
 * Usage: `npm test -- tests/ui/settingsStore.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import { DARK_MONO_STYLE } from '../../src/engine/display/screenRenderer.js';
import {
  ExecutionMode,
  IllegalAccessMode,
  ResetRamMode,
} from '../../src/engine/memory/memoryLayout.js';
import {
  DEFAULT_PERSISTED_SETTINGS,
  SETTINGS_STORAGE_KEY,
  clearPersistedSettings,
  loadPersistedSettings,
  resolveEffectiveUiTheme,
  savePersistedSettings,
  type PersistedSettings,
  type StorageLike,
} from '../../src/ui/settingsStore.js';

class MemoryStorageMock implements StorageLike {
  readonly data = new Map<string, string>();
  setCalls = 0;

  getItem(key: string): string | null {
    return this.data.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.setCalls++;
    this.data.set(key, value);
  }

  removeItem(key: string): void {
    this.data.delete(key);
  }
}

describe('settingsStore', () => {
  it('performs zero writes when storage is empty and uses crisp Auto Integer defaults', () => {
    expect(DEFAULT_PERSISTED_SETTINGS.executionMode).toBe(ExecutionMode.WASM_JIT);
    expect(DEFAULT_PERSISTED_SETTINGS.zoomMode).toBe('auto');
    expect(DEFAULT_PERSISTED_SETTINGS.uiTheme).toBe('dark');
    expect(DEFAULT_PERSISTED_SETTINGS.frequencyOverlay).toBe(false);
    expect(DEFAULT_PERSISTED_SETTINGS.frequencyOverlayCorner).toBe('top-left');
    expect(DEFAULT_PERSISTED_SETTINGS.autoRun).toBe(true);
    expect(DEFAULT_PERSISTED_SETTINGS.ignoreOsDpr).toBe(true);
    expect(DEFAULT_PERSISTED_SETTINGS.capsLockOverride).toBe(false);
    expect(DEFAULT_PERSISTED_SETTINGS.captureTab).toBe(false);
    expect(DEFAULT_PERSISTED_SETTINGS.haltDetection).toBe(true);
    expect(DEFAULT_PERSISTED_SETTINGS.smartKbdIdle).toBe(true);
    expect(DEFAULT_PERSISTED_SETTINGS.allowHighBitJump).toBe(false);
    expect(DEFAULT_PERSISTED_SETTINGS.resetRamMode).toBe(ResetRamMode.CLEAR);

    const store = new MemoryStorageMock();
    expect(loadPersistedSettings(store)).toBeNull();
    expect(store.setCalls).toBe(0);
    expect(store.data.size).toBe(0);
  });

  it('round-trips explicitly saved settings and clears immediately on opt-out', () => {
    const store = new MemoryStorageMock();
    const custom: PersistedSettings = {
      executionMode: ExecutionMode.INTERPRETER,
      autoRun: false,
      illegalAccessMode: IllegalAccessMode.STOP,
      hardwareAlu: true,
      allowHighBitJump: true,
      haltDetection: false,
      smartKbdIdle: false,
      countVramWrites: true,
      capsLockOverride: true,
      captureTab: true,
      fullscreenLockEsc: true,
      uiTheme: 'system',
      zoomMode: 'stretch',
      ignoreOsDpr: true,
      frequencyOverlay: true,
      frequencyOverlayCorner: 'bottom-right',
      speedMax: false,
      speedMhz: 12.5,
      resetRamMode: ResetRamMode.RANDOM,
      statsDock: 'bottom',
      statsBottomHeightPx: 420,
      statsRightWidthPx: 640,
      statsAutoHostProbe: false,
      statsVramUnit: 'screens',
      plugins: {
        masterEnabled: true,
        plugins: {
          rtc: {
            enabled: true,
            baseAddr: 24700,
            options: { timezone: 'utc', includeMicroseconds: false },
          },
          rng: {
            enabled: false,
            baseAddr: 24720,
            options: { seedMode: 'fixed', fixedSeed: 99 },
          },
        },
      },
      displayStyle: {
        ...DARK_MONO_STYLE,
        swapColors: true,
        brightness: 110,
        contrast: 95,
        interpolation: 'bilinear',
      },
    };

    expect(savePersistedSettings(custom, store)).toBe(true);
    expect(store.setCalls).toBe(1);
    expect(loadPersistedSettings(store)).toEqual(custom);

    clearPersistedSettings(store);
    expect(loadPersistedSettings(store)).toBeNull();
    expect(store.data.has(SETTINGS_STORAGE_KEY)).toBe(false);
  });

  it('sanitizes malformed or out-of-range persisted values back to safe defaults', () => {
    const store = new MemoryStorageMock();
    store.data.set(
      SETTINGS_STORAGE_KEY,
      JSON.stringify({
        executionMode: 999,
        illegalAccessMode: -1,
        hardwareAlu: 'yes',
        allowHighBitJump: 'yes',
        uiTheme: 'neon',
        zoomMode: 'bogus',
        frequencyOverlay: 'yes',
        frequencyOverlayCorner: 'center',
        speedMhz: 999_999,
        resetRamMode: 42,
        statsDock: 'top',
        statsSplitSegment: true, // legacy removed key must be ignored safely
        statsBottomHeightPx: 50,
        statsRightWidthPx: 5000,
        statsAutoHostProbe: 'nope',
        plugins: {
          masterEnabled: 'invalid',
          plugins: {
            rtc: { baseAddr: 100 },
            rng: { baseAddr: 99999, options: { seedMode: 'bogus', fixedSeed: -5 } },
          },
        },
        displayStyle: {
          fgColor: 'red',
          bgColor: '#12ABEF',
          brightness: 999,
          contrast: 5,
          interpolation: 'lanczos',
        },
      }),
    );

    const loaded = loadPersistedSettings(store);
    expect(loaded).not.toBeNull();
    expect(loaded?.executionMode).toBe(DEFAULT_PERSISTED_SETTINGS.executionMode);
    expect(loaded?.illegalAccessMode).toBe(DEFAULT_PERSISTED_SETTINGS.illegalAccessMode);
    expect(loaded?.hardwareAlu).toBe(false);
    expect(loaded?.allowHighBitJump).toBe(false);
    expect(loaded?.captureTab).toBe(false);
    expect(loaded?.haltDetection).toBe(true);
    expect(loaded?.smartKbdIdle).toBe(true);
    expect(loaded?.uiTheme).toBe('dark');
    expect(loaded?.zoomMode).toBe('auto');
    expect(loaded?.frequencyOverlay).toBe(false);
    expect(loaded?.frequencyOverlayCorner).toBe('top-left');
    expect(loaded?.speedMhz).toBe(10000);
    expect(loaded?.resetRamMode).toBe(ResetRamMode.CLEAR);
    expect(DEFAULT_PERSISTED_SETTINGS.statsDock).toBe('right');
    expect(DEFAULT_PERSISTED_SETTINGS.statsRightWidthPx).toBe(540);
    expect(DEFAULT_PERSISTED_SETTINGS.statsAutoHostProbe).toBe(true);
    expect(loaded?.statsDock).toBe('right');
    expect(loaded?.statsBottomHeightPx).toBe(180);
    expect(loaded?.statsRightWidthPx).toBe(900);
    expect(loaded?.statsAutoHostProbe).toBe(true);
    expect(loaded?.plugins.masterEnabled).toBe(false);
    expect(loaded?.plugins.plugins.rtc?.baseAddr).toBe(24600);
    expect(loaded?.plugins.plugins.rng?.baseAddr).toBe(24608);
    expect(loaded?.plugins.plugins.rng?.options.seedMode).toBe('auto');
    expect(loaded?.plugins.plugins.rng?.options.fixedSeed).toBe(0);
    expect(loaded?.displayStyle.fgColor).toBe('#000000');
    expect(loaded?.displayStyle.bgColor).toBe('#12abef');
    expect(loaded?.displayStyle.brightness).toBe(150);
    expect(loaded?.displayStyle.contrast).toBe(20);
    expect(loaded?.displayStyle.interpolation).toBe('nearest');
  });

  it('handles corrupt JSON, non-object JSON, and throwing storage gracefully', () => {
    const store = new MemoryStorageMock();
    store.data.set(SETTINGS_STORAGE_KEY, '{not json');
    expect(loadPersistedSettings(store)).toBeNull();

    store.data.set(SETTINGS_STORAGE_KEY, '[1, 2, 3]');
    expect(loadPersistedSettings(store)).toBeNull();

    const throwingStore: StorageLike = {
      getItem(): string | null {
        throw new Error('SecurityError');
      },
      setItem(): void {
        throw new Error('QuotaExceededError');
      },
      removeItem(): void {
        throw new Error('SecurityError');
      },
    };
    expect(loadPersistedSettings(throwingStore)).toBeNull();
    expect(savePersistedSettings(DEFAULT_PERSISTED_SETTINGS, throwingStore)).toBe(false);
    expect(() => {
      clearPersistedSettings(throwingStore);
    }).not.toThrow();
  });

  it('resolves Dark, Light, and System UI themes cleanly', () => {
    expect(resolveEffectiveUiTheme('dark', false)).toBe('dark');
    expect(resolveEffectiveUiTheme('dark', true)).toBe('dark');
    expect(resolveEffectiveUiTheme('light', false)).toBe('light');
    expect(resolveEffectiveUiTheme('light', true)).toBe('light');
    expect(resolveEffectiveUiTheme('system', false)).toBe('dark');
    expect(resolveEffectiveUiTheme('system', true)).toBe('light');
  });

  it('migrates legacy v0.3.43 persisted setting keys to canonical names', () => {
    const store = new MemoryStorageMock();
    store.data.set(
      SETTINGS_STORAGE_KEY,
      JSON.stringify({
        execMode: ExecutionMode.INTERPRETER,
        illegalMode: IllegalAccessMode.WARN,
        detectHalt: false,
        vramTelemetry: true,
        capsLockHack: true,
        fsLockEsc: true,
        freqOverlay: true,
        freqOverlayCorner: 'bottom-left',
        resetMode: ResetRamMode.KEEP,
      }),
    );

    const loaded = loadPersistedSettings(store);
    expect(loaded).not.toBeNull();
    expect(loaded?.executionMode).toBe(ExecutionMode.INTERPRETER);
    expect(
      savePersistedSettings(
        {
          ...DEFAULT_PERSISTED_SETTINGS,
          executionMode: ExecutionMode.WASM_JIT,
        },
        store,
      ),
    ).toBe(true);
    expect(loadPersistedSettings(store)?.executionMode).toBe(ExecutionMode.WASM_JIT);
    expect(
      savePersistedSettings(
        {
          ...DEFAULT_PERSISTED_SETTINGS,
          executionMode: ExecutionMode.JS_JIT,
        },
        store,
      ),
    ).toBe(true);
    expect(loadPersistedSettings(store)?.executionMode).toBe(ExecutionMode.JS_JIT);
    expect(loaded?.illegalAccessMode).toBe(IllegalAccessMode.WARN);
    expect(loaded?.haltDetection).toBe(false);
    expect(loaded?.countVramWrites).toBe(true);
    expect(loaded?.capsLockOverride).toBe(true);
    expect(loaded?.fullscreenLockEsc).toBe(true);
    expect(loaded?.frequencyOverlay).toBe(true);
    expect(loaded?.frequencyOverlayCorner).toBe('bottom-left');
    expect(loaded?.resetRamMode).toBe(ResetRamMode.KEEP);
    expect(loaded?.statsVramUnit).toBe('words');
  });
});
