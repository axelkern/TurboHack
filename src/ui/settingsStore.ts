/**
 * Purpose: Strict opt-in browser localStorage persistence for TurboHack user settings
 * (zero cookies, zero storage reads/writes unless explicitly opted in or loaded cleanly).
 * Public API: SETTINGS_STORAGE_KEY, DEFAULT_PERSISTED_SETTINGS, UiTheme, ResolvedUiTheme,
 * resolveEffectiveUiTheme(), PersistedSettings, StorageLike, loadPersistedSettings,
 * savePersistedSettings, clearPersistedSettings.
 * Usage: const saved = loadPersistedSettings(); if (saved) applySettings(saved);
 */

import {
  DEFAULT_DISPLAY_STYLE,
  type DisplayStyleSettings,
  type InterpolationMode,
} from '../engine/display/screenRenderer.js';
import {
  ExecutionMode,
  IllegalAccessMode,
  ResetRamMode,
  type ExecutionModeValue,
  type IllegalAccessModeValue,
  type ResetRamModeValue,
} from '../engine/memory/memoryLayout.js';
import { getDefaultPluginsConfig, sanitizePluginsConfig } from '../engine/plugins/registry.js';
import type { PluginsConfig } from '../engine/plugins/types.js';
import type { ZoomMode } from './displayLayout.js';
import {
  DEFAULT_FREQUENCY_OVERLAY_CORNER,
  isFrequencyOverlayCorner,
  type FrequencyOverlayCorner,
} from './frequencyOverlay.js';
import type { VramDisplayUnit } from './overlays.js';
import { clampSpeedMhz } from './speedControl.js';

/** Storage key for explicit opt-in user preferences in `localStorage`. */
export const SETTINGS_STORAGE_KEY = 'turbohack.settings.v1';

/** Minimal storage interface allowing mock injection in isolated unit tests. */
export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/** User-selectable UI theme preference. */
export type UiTheme = 'dark' | 'light' | 'system';

/** Concrete applied UI theme resolved from `UiTheme` and OS color-scheme preference. */
export type ResolvedUiTheme = 'dark' | 'light';

/** Resolves `'dark' | 'light' | 'system'` into a concrete `'dark' | 'light'` theme. */
export function resolveEffectiveUiTheme(theme: UiTheme, prefersLight: boolean): ResolvedUiTheme {
  if (theme === 'dark' || theme === 'light') {
    return theme;
  }
  return prefersLight ? 'light' : 'dark';
}

/** User-selectable dock side for the resizable Statistics drawer. */
export type StatsDockSetting = 'bottom' | 'right';

/** Validated snapshot of persisted UI and emulator preferences. */
export interface PersistedSettings {
  readonly executionMode: ExecutionModeValue;
  readonly autoRun: boolean;
  readonly illegalAccessMode: IllegalAccessModeValue;
  readonly hardwareAlu: boolean;
  readonly allowHighBitJump: boolean;
  readonly haltDetection: boolean;
  readonly smartKbdIdle: boolean;
  readonly countVramWrites: boolean;
  readonly capsLockOverride: boolean;
  readonly captureTab: boolean;
  readonly fullscreenLockEsc: boolean;
  readonly uiTheme: UiTheme;
  readonly zoomMode: ZoomMode;
  readonly ignoreOsDpr: boolean;
  readonly frequencyOverlay: boolean;
  readonly frequencyOverlayCorner: FrequencyOverlayCorner;
  readonly speedMax: boolean;
  readonly speedMhz: number;
  readonly resetRamMode: ResetRamModeValue;
  readonly statsDock: StatsDockSetting;
  readonly statsBottomHeightPx: number;
  readonly statsRightWidthPx: number;
  readonly statsAutoHostProbe: boolean;
  readonly statsVramUnit: VramDisplayUnit;
  readonly plugins: PluginsConfig;
  readonly displayStyle: DisplayStyleSettings;
}

/** Default factory settings matching initial HTML control values. */
export const DEFAULT_PERSISTED_SETTINGS: PersistedSettings = {
  executionMode: ExecutionMode.WASM_JIT,
  autoRun: true,
  illegalAccessMode: IllegalAccessMode.IGNORE,
  hardwareAlu: false,
  allowHighBitJump: false,
  haltDetection: true,
  smartKbdIdle: true,
  countVramWrites: false,
  capsLockOverride: false,
  captureTab: false,
  fullscreenLockEsc: false,
  uiTheme: 'dark',
  zoomMode: 'auto',
  ignoreOsDpr: true,
  frequencyOverlay: false,
  frequencyOverlayCorner: DEFAULT_FREQUENCY_OVERLAY_CORNER,
  speedMax: true,
  speedMhz: 2,
  resetRamMode: ResetRamMode.CLEAR,
  statsDock: 'right',
  statsBottomHeightPx: 310,
  statsRightWidthPx: 540,
  statsAutoHostProbe: true,
  statsVramUnit: 'words',
  plugins: getDefaultPluginsConfig(),
  displayStyle: { ...DEFAULT_DISPLAY_STYLE },
};

function getDefaultStorage(): StorageLike | null {
  try {
    const storage = (globalThis as { localStorage?: StorageLike }).localStorage;
    return storage ?? null;
  } catch {
    return null;
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function sanitizeExecutionMode(val: unknown): ExecutionModeValue {
  if (
    val === ExecutionMode.INTERPRETER ||
    val === ExecutionMode.JS_JIT ||
    val === ExecutionMode.WASM_JIT
  ) {
    return val;
  }
  return DEFAULT_PERSISTED_SETTINGS.executionMode;
}

function sanitizeIllegalAccessMode(val: unknown): IllegalAccessModeValue {
  if (
    val === IllegalAccessMode.IGNORE ||
    val === IllegalAccessMode.WARN ||
    val === IllegalAccessMode.STOP
  ) {
    return val;
  }
  return DEFAULT_PERSISTED_SETTINGS.illegalAccessMode;
}

function sanitizeResetRamMode(val: unknown): ResetRamModeValue {
  if (val === ResetRamMode.KEEP || val === ResetRamMode.CLEAR || val === ResetRamMode.RANDOM) {
    return val;
  }
  return DEFAULT_PERSISTED_SETTINGS.resetRamMode;
}

function sanitizeUiTheme(val: unknown): UiTheme {
  if (val === 'dark' || val === 'light' || val === 'system') {
    return val;
  }
  return DEFAULT_PERSISTED_SETTINGS.uiTheme;
}

function sanitizeZoomMode(val: unknown): ZoomMode {
  if (
    val === 'auto' ||
    val === '1' ||
    val === '2' ||
    val === '3' ||
    val === 'fit' ||
    val === 'stretch'
  ) {
    return val;
  }
  return DEFAULT_PERSISTED_SETTINGS.zoomMode;
}

function sanitizeFrequencyOverlayCorner(val: unknown): FrequencyOverlayCorner {
  return isFrequencyOverlayCorner(val) ? val : DEFAULT_FREQUENCY_OVERLAY_CORNER;
}

function sanitizeInterpolation(val: unknown): InterpolationMode {
  if (val === 'nearest' || val === 'bilinear' || val === 'bicubic') {
    return val;
  }
  return DEFAULT_DISPLAY_STYLE.interpolation;
}

function sanitizeHexColor(val: unknown, fallback: string): string {
  if (typeof val === 'string' && /^#[0-9a-fA-F]{6}$/.test(val.trim())) {
    return val.trim().toLowerCase();
  }
  return fallback;
}

function sanitizePercent(val: unknown, fallback: number): number {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return Math.max(20, Math.min(150, Math.round(val)));
  }
  return fallback;
}

function sanitizeBoolean(val: unknown, fallback: boolean): boolean {
  return typeof val === 'boolean' ? val : fallback;
}

function sanitizeStatsDock(val: unknown): StatsDockSetting {
  return val === 'bottom' ? 'bottom' : 'right';
}

function sanitizeBoundedPx(val: unknown, min: number, max: number, fallback: number): number {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return Math.max(min, Math.min(max, Math.round(val)));
  }
  return fallback;
}

function sanitizeDisplayStyle(raw: unknown): DisplayStyleSettings {
  if (!isPlainRecord(raw)) {
    return { ...DEFAULT_DISPLAY_STYLE };
  }
  return {
    fgColor: sanitizeHexColor(raw.fgColor, DEFAULT_DISPLAY_STYLE.fgColor),
    bgColor: sanitizeHexColor(raw.bgColor, DEFAULT_DISPLAY_STYLE.bgColor),
    swapColors: sanitizeBoolean(raw.swapColors, DEFAULT_DISPLAY_STYLE.swapColors),
    brightness: sanitizePercent(raw.brightness, DEFAULT_DISPLAY_STYLE.brightness),
    contrast: sanitizePercent(raw.contrast, DEFAULT_DISPLAY_STYLE.contrast),
    interpolation: sanitizeInterpolation(raw.interpolation),
  };
}

function sanitizeSettings(raw: unknown): PersistedSettings | null {
  if (!isPlainRecord(raw)) {
    return null;
  }
  const rawSpeed = raw.speedMhz;
  const speedMhz =
    typeof rawSpeed === 'number' && Number.isFinite(rawSpeed)
      ? clampSpeedMhz(rawSpeed)
      : DEFAULT_PERSISTED_SETTINGS.speedMhz;

  return {
    executionMode: sanitizeExecutionMode(raw.executionMode ?? raw.execMode),
    autoRun: sanitizeBoolean(raw.autoRun, DEFAULT_PERSISTED_SETTINGS.autoRun),
    illegalAccessMode: sanitizeIllegalAccessMode(raw.illegalAccessMode ?? raw.illegalMode),
    hardwareAlu: sanitizeBoolean(raw.hardwareAlu, DEFAULT_PERSISTED_SETTINGS.hardwareAlu),
    allowHighBitJump: sanitizeBoolean(
      raw.allowHighBitJump,
      DEFAULT_PERSISTED_SETTINGS.allowHighBitJump,
    ),
    haltDetection: sanitizeBoolean(
      raw.haltDetection ?? raw.detectHalt,
      DEFAULT_PERSISTED_SETTINGS.haltDetection,
    ),
    smartKbdIdle: sanitizeBoolean(raw.smartKbdIdle, DEFAULT_PERSISTED_SETTINGS.smartKbdIdle),
    countVramWrites: sanitizeBoolean(
      raw.countVramWrites ?? raw.vramTelemetry,
      DEFAULT_PERSISTED_SETTINGS.countVramWrites,
    ),
    capsLockOverride: sanitizeBoolean(
      raw.capsLockOverride ?? raw.capsLockHack,
      DEFAULT_PERSISTED_SETTINGS.capsLockOverride,
    ),
    captureTab: sanitizeBoolean(raw.captureTab, DEFAULT_PERSISTED_SETTINGS.captureTab),
    fullscreenLockEsc: sanitizeBoolean(
      raw.fullscreenLockEsc ?? raw.fsLockEsc,
      DEFAULT_PERSISTED_SETTINGS.fullscreenLockEsc,
    ),
    uiTheme: sanitizeUiTheme(raw.uiTheme),
    zoomMode: sanitizeZoomMode(raw.zoomMode),
    ignoreOsDpr: sanitizeBoolean(raw.ignoreOsDpr, DEFAULT_PERSISTED_SETTINGS.ignoreOsDpr),
    frequencyOverlay: sanitizeBoolean(
      raw.frequencyOverlay ?? raw.freqOverlay,
      DEFAULT_PERSISTED_SETTINGS.frequencyOverlay,
    ),
    frequencyOverlayCorner: sanitizeFrequencyOverlayCorner(
      raw.frequencyOverlayCorner ?? raw.freqOverlayCorner,
    ),
    speedMax: sanitizeBoolean(raw.speedMax, DEFAULT_PERSISTED_SETTINGS.speedMax),
    speedMhz,
    resetRamMode: sanitizeResetRamMode(raw.resetRamMode ?? raw.resetMode),
    statsDock: sanitizeStatsDock(raw.statsDock),
    statsBottomHeightPx: sanitizeBoundedPx(
      raw.statsBottomHeightPx,
      180,
      700,
      DEFAULT_PERSISTED_SETTINGS.statsBottomHeightPx,
    ),
    statsRightWidthPx: sanitizeBoundedPx(
      raw.statsRightWidthPx,
      320,
      900,
      DEFAULT_PERSISTED_SETTINGS.statsRightWidthPx,
    ),
    statsAutoHostProbe: sanitizeBoolean(
      raw.statsAutoHostProbe,
      DEFAULT_PERSISTED_SETTINGS.statsAutoHostProbe,
    ),
    statsVramUnit: raw.statsVramUnit === 'screens' ? 'screens' : 'words',
    plugins: sanitizePluginsConfig(raw.plugins),
    displayStyle: sanitizeDisplayStyle(raw.displayStyle),
  };
}

/**
 * Loads previously saved opt-in settings without modifying storage.
 * Returns `null` when nothing is stored, storage is unavailable, or JSON is invalid.
 */
export function loadPersistedSettings(storage?: StorageLike | null): PersistedSettings | null {
  const target = storage === undefined ? getDefaultStorage() : storage;
  if (!target) {
    return null;
  }
  try {
    const raw = target.getItem(SETTINGS_STORAGE_KEY);
    if (raw === null) {
      return null;
    }
    const parsed: unknown = JSON.parse(raw);
    return sanitizeSettings(parsed);
  } catch {
    return null;
  }
}

/**
 * Persists user settings after explicit opt-in. Returns `false` if storage is unavailable or full.
 */
export function savePersistedSettings(
  settings: PersistedSettings,
  storage?: StorageLike | null,
): boolean {
  const target = storage === undefined ? getDefaultStorage() : storage;
  if (!target) {
    return false;
  }
  try {
    const clean = sanitizeSettings(settings) ?? DEFAULT_PERSISTED_SETTINGS;
    target.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(clean));
    return true;
  } catch {
    return false;
  }
}

/**
 * Removes any persisted settings entry immediately (called when user opts out or resets).
 */
export function clearPersistedSettings(storage?: StorageLike | null): void {
  const target = storage === undefined ? getDefaultStorage() : storage;
  if (!target) {
    return;
  }
  try {
    target.removeItem(SETTINGS_STORAGE_KEY);
  } catch {
    // Ignore storage errors during opt-out cleanup.
  }
}
