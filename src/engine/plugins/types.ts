/**
 * Purpose: Core interfaces and constants for TurboHack's modular memory-mapped I/O (MMIO)
 * plugin framework. Reserves address space `24577..32767` above standard Hack KBD (`24576`)
 * and exposes declarative option schemas for auto-generated Settings UI.
 * Public API: MMIO_PLUGIN_MIN_ADDR, MMIO_PLUGIN_MAX_ADDR, MMIO_UNMAPPED, MmioWriteResult,
 * PluginOptionSpec, PluginDescriptor, MmioPluginInstance, PluginInstanceConfig,
 * PluginsConfig, PluginValidationError.
 * Usage: import { MMIO_PLUGIN_MIN_ADDR, type MmioPluginInstance } from './types.js';
 */

/** Lowest legal MMIO plugin address (immediately above Hack KBD at `24576`). */
export const MMIO_PLUGIN_MIN_ADDR = 24577;

/** Highest legal positive 15-bit Hack MMIO plugin address (`0x7FFF`). */
export const MMIO_PLUGIN_MAX_ADDR = 32767;

/**
 * Sentinel returned by `MmioBus.readFast()` when no active plugin claims the address.
 * Lies strictly outside the 16-bit signed (`-32768..32767`) and unsigned (`0..65535`) range.
 */
export const MMIO_UNMAPPED = 0x10000;

/** Return code produced by `MmioBus.writeFast()`. */
export const MmioWriteResult = {
  /** Plugin accepted and handled the write. */
  HANDLED: 0,
  /** Plugin owns the address, but the register is read-only (subject to Illegal Access mode). */
  READ_ONLY: 1,
  /** No active plugin owns the address. */
  UNMAPPED: 2,
} as const;
export type MmioWriteResultValue = (typeof MmioWriteResult)[keyof typeof MmioWriteResult];

/** Primitive value stored inside a plugin's declarative options map. */
export type PluginOptionValue = string | number | boolean;

/** Declarative dropdown option rendered automatically in Settings. */
export interface PluginSelectOptionSpec {
  readonly kind: 'select';
  readonly key: string;
  readonly label: string;
  readonly description?: string;
  readonly defaultValue: string;
  readonly choices: readonly { readonly value: string; readonly label: string }[];
}

/** Declarative checkbox option rendered automatically in Settings. */
export interface PluginBooleanOptionSpec {
  readonly kind: 'boolean';
  readonly key: string;
  readonly label: string;
  readonly description?: string;
  readonly defaultValue: boolean;
}

/** Declarative bounded numeric option rendered automatically in Settings. */
export interface PluginNumberOptionSpec {
  readonly kind: 'number';
  readonly key: string;
  readonly label: string;
  readonly description?: string;
  readonly defaultValue: number;
  readonly min: number;
  readonly max: number;
  readonly step?: number;
}

/** Union of all declarative plugin configuration option descriptors. */
export type PluginOptionSpec =
  PluginSelectOptionSpec | PluginBooleanOptionSpec | PluginNumberOptionSpec;

/** Static metadata and factory for a built-in MMIO peripheral plugin. */
export interface PluginDescriptor {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly defaultEnabled: boolean;
  readonly defaultBaseAddr: number;
  readonly wordCount: number;
  readonly options: readonly PluginOptionSpec[];
  readonly registerLabels?: readonly string[];
  createInstance(): MmioPluginInstance;
}

/** Runtime instance of a mounted MMIO peripheral plugin. */
export interface MmioPluginInstance {
  readonly descriptor: PluginDescriptor;
  /** Applies sanitized plugin-specific options without requiring a CPU reset. */
  configure(options: Readonly<Record<string, PluginOptionValue>>): void;
  /** Resets internal transient state (e.g. latch masks) on CPU Reset or ROM load. */
  reset(): void;
  /** Reads a signed 16-bit word at `offset` (`0..wordCount - 1`). */
  read(offset: number): number;
  /** Handles a write at `offset`; returns `false` if the register is read-only. */
  write(offset: number, value: number): boolean;
  /** Side-effect-free peek for HUD/debugger display (must not mutate latches or FIFOs). */
  inspect(offset: number): number;
  /** Reserved hook for future interrupt-driven plugins matching `CtrlIndex.IRQ_FLAGS`. */
  getIrqFlags?(): number;
}

/** Persisted and live configuration for a single plugin. */
export interface PluginInstanceConfig {
  readonly enabled: boolean;
  readonly baseAddr: number;
  readonly options: Readonly<Record<string, PluginOptionValue>>;
}

/** Top-level configuration covering the master switch and every registered plugin. */
export interface PluginsConfig {
  readonly masterEnabled: boolean;
  readonly plugins: Readonly<Record<string, PluginInstanceConfig>>;
}

/** Human-readable validation error for an invalid address or overlapping range. */
export interface PluginValidationError {
  readonly pluginId: string;
  readonly message: string;
}
