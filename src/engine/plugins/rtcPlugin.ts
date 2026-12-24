/**
 * Purpose: Read-only 8-word Real-Time Clock (RTC) MMIO plugin exposing phase-locked wall-clock
 * date/time fields (`yyyy/mm/dd/hh/mm/ss/ms/µs`) with automatic 8-bit `readMask` smart-latching
 * to prevent torn reads across clock rollovers.
 * Public API: RTC_PLUGIN_ID, RTC_DEFAULT_BASE_ADDR, RTC_WORD_COUNT, RtcTimezone,
 * RtcPluginOptions, RTC_PLUGIN_DESCRIPTOR, RtcPlugin.
 * Usage: const rtc = new RtcPlugin(); const year = rtc.read(0); const month = rtc.read(1);
 */

import type { MmioPluginInstance, PluginDescriptor, PluginOptionValue } from './types.js';

/** Unique identifier for the built-in Real-Time Clock plugin. */
export const RTC_PLUGIN_ID = 'rtc';

/** Default base MMIO address (`24600..24607`). */
export const RTC_DEFAULT_BASE_ADDR = 24600;

/** Number of contiguous 16-bit Hack words occupied by the RTC register block. */
export const RTC_WORD_COUNT = 8;

/** Timezone mode for date/time decomposition. */
export type RtcTimezone = 'local' | 'utc';

/** Typed options accepted by `RtcPlugin`. */
export interface RtcPluginOptions {
  readonly timezone: RtcTimezone;
  readonly includeMicroseconds: boolean;
}

const DEFAULT_RTC_OPTIONS: RtcPluginOptions = {
  timezone: 'local',
  includeMicroseconds: true,
};

function defaultWallClockMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.timeOrigin === 'number') {
    return performance.timeOrigin + performance.now();
  }
  return Date.now();
}

/**
 * 8-word read-only Real-Time Clock peripheral:
 * - `+0`: Year (`yyyy`)
 * - `+1`: Month (`1..12`)
 * - `+2`: Day of month (`1..31`)
 * - `+3`: Hour (`0..23`)
 * - `+4`: Minute (`0..59`)
 * - `+5`: Second (`0..59`)
 * - `+6`: Millisecond (`0..999`)
 * - `+7`: Microsecond (`0..999` when enabled, else `0`)
 *
 * Smart-latch uses an 8-bit `readMask`: the first read snapshots all 8 words atomically from a
 * single wall-clock instant; unread offsets return that snapshot, while re-reading any already-read
 * offset takes a fresh snapshot automatically.
 */
export class RtcPlugin implements MmioPluginInstance {
  readonly descriptor: PluginDescriptor = RTC_PLUGIN_DESCRIPTOR;
  private readonly clockSource: () => number;
  private readonly latched = new Int16Array(RTC_WORD_COUNT);
  private readMask = 0;
  private timezone: RtcTimezone = DEFAULT_RTC_OPTIONS.timezone;
  private includeMicroseconds = DEFAULT_RTC_OPTIONS.includeMicroseconds;

  /** Constructs an RTC instance with an optional injected clock returning fractional epoch ms. */
  constructor(clockSource: () => number = defaultWallClockMs) {
    this.clockSource = clockSource;
  }

  /** Applies timezone and sub-millisecond options and clears any active read latch. */
  configure(options: Readonly<Record<string, PluginOptionValue>>): void {
    this.timezone = options.timezone === 'utc' ? 'utc' : 'local';
    this.includeMicroseconds =
      typeof options.includeMicroseconds === 'boolean'
        ? options.includeMicroseconds
        : DEFAULT_RTC_OPTIONS.includeMicroseconds;
    this.readMask = 0;
  }

  /** Clears the active read latch so the next read observes a fresh clock snapshot. */
  reset(): void {
    this.readMask = 0;
  }

  /** Reads one RTC field with automatic tear-free smart-latching. */
  read(offset: number): number {
    const idx = offset | 0;
    if (idx < 0 || idx >= RTC_WORD_COUNT) {
      return 0;
    }
    const bit = 1 << idx;
    if (this.readMask === 0 || (this.readMask & bit) !== 0) {
      this.fillSnapshot(this.latched);
      this.readMask = bit;
    } else {
      this.readMask |= bit;
    }
    return this.latched[idx] ?? 0;
  }

  /** Always returns `false` because all RTC registers are read-only. */
  write(): boolean {
    return false;
  }

  /** Reads a fresh live field value without mutating the smart-latch state. */
  inspect(offset: number): number {
    const idx = offset | 0;
    if (idx < 0 || idx >= RTC_WORD_COUNT) {
      return 0;
    }
    const temp = new Int16Array(RTC_WORD_COUNT);
    this.fillSnapshot(temp);
    return temp[idx] ?? 0;
  }

  private fillSnapshot(out: Int16Array): void {
    const rawMs = this.clockSource();
    const safeMs = Number.isFinite(rawMs) ? rawMs : Date.now();
    const wholeMs = Math.floor(safeMs);
    // Use Math.round because epoch-scale IEEE-754 floats (~1.8e12 ms) have ~0.24 µs precision.
    const fracUs = Math.round((safeMs - wholeMs) * 1000);
    const us = fracUs < 0 ? 0 : fracUs > 999 ? 999 : fracUs;

    const d = new Date(wholeMs);
    if (this.timezone === 'utc') {
      out[0] = d.getUTCFullYear();
      out[1] = d.getUTCMonth() + 1;
      out[2] = d.getUTCDate();
      out[3] = d.getUTCHours();
      out[4] = d.getUTCMinutes();
      out[5] = d.getUTCSeconds();
      out[6] = d.getUTCMilliseconds();
    } else {
      out[0] = d.getFullYear();
      out[1] = d.getMonth() + 1;
      out[2] = d.getDate();
      out[3] = d.getHours();
      out[4] = d.getMinutes();
      out[5] = d.getSeconds();
      out[6] = d.getMilliseconds();
    }
    out[7] = this.includeMicroseconds ? us : 0;
  }
}

/** Static descriptor for the built-in Real-Time Clock plugin. */
export const RTC_PLUGIN_DESCRIPTOR: PluginDescriptor = {
  id: RTC_PLUGIN_ID,
  name: 'Real-Time Clock (RTC)',
  description:
    '8-word read-only wall clock (yyyy, mm, dd, hh, mm, ss, ms, µs) with automatic tear-free read latching.',
  defaultEnabled: true,
  defaultBaseAddr: RTC_DEFAULT_BASE_ADDR,
  wordCount: RTC_WORD_COUNT,
  registerLabels: [
    'Year',
    'Month',
    'Day',
    'Hour',
    'Minute',
    'Second',
    'Millisecond',
    'Microsecond',
  ],
  options: [
    {
      kind: 'select',
      key: 'timezone',
      label: 'Timezone',
      defaultValue: 'local',
      choices: [
        { value: 'local', label: 'Local Time' },
        { value: 'utc', label: 'UTC' },
      ],
    },
    {
      kind: 'boolean',
      key: 'includeMicroseconds',
      label: 'Include sub-ms µs word (+7)',
      description: 'When unchecked, offset +7 reads 0. Resolution depends on browser timer policy.',
      defaultValue: true,
    },
  ],
  createInstance: () => new RtcPlugin(),
};
