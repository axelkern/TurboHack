/**
 * Purpose: Allocation-free MMIO dispatch bus and configuration validator routing Hack addresses
 * in `24577..32767` to mounted peripheral plugins while keeping zero overhead when inactive.
 * Public API: ActivePluginSummary, MmioBus, validatePluginsConfig().
 * Usage: const bus = new MmioBus(); const val = bus.readFast(24600);
 */

import {
  MMIO_PLUGIN_MAX_ADDR,
  MMIO_PLUGIN_MIN_ADDR,
  MMIO_UNMAPPED,
  MmioWriteResult,
  type MmioPluginInstance,
  type MmioWriteResultValue,
  type PluginDescriptor,
  type PluginsConfig,
  type PluginValidationError,
} from './types.js';

interface MountedPlugin {
  readonly startAddr: number;
  readonly endAddr: number;
  readonly instance: MmioPluginInstance;
}

/** Public metadata describing an active mounted plugin's mapped address window. */
export interface ActivePluginSummary {
  readonly id: string;
  readonly name: string;
  readonly startAddr: number;
  readonly endAddr: number;
}

/**
 * Validates all plugin base addresses and checks for pairwise address overlaps among enabled
 * plugins when `config.masterEnabled` is true.
 */
export function validatePluginsConfig(
  config: PluginsConfig,
  descriptors: readonly PluginDescriptor[],
): PluginValidationError[] {
  const errors: PluginValidationError[] = [];
  const activeRanges: {
    readonly id: string;
    readonly name: string;
    readonly start: number;
    readonly end: number;
  }[] = [];

  for (const desc of descriptors) {
    const entry = config.plugins[desc.id];
    if (!entry) continue;
    const maxBase = MMIO_PLUGIN_MAX_ADDR - desc.wordCount + 1;
    if (
      !Number.isInteger(entry.baseAddr) ||
      entry.baseAddr < MMIO_PLUGIN_MIN_ADDR ||
      entry.baseAddr > maxBase
    ) {
      errors.push({
        pluginId: desc.id,
        message: `Base address must be an integer between ${MMIO_PLUGIN_MIN_ADDR} and ${maxBase} (${desc.wordCount} words).`,
      });
      continue;
    }
    if (entry.enabled) {
      activeRanges.push({
        id: desc.id,
        name: desc.name,
        start: entry.baseAddr,
        end: entry.baseAddr + desc.wordCount - 1,
      });
    }
  }

  if (config.masterEnabled) {
    for (let i = 0; i < activeRanges.length; i++) {
      const a = activeRanges[i];
      if (!a) continue;
      for (let j = i + 1; j < activeRanges.length; j++) {
        const b = activeRanges[j];
        if (!b) continue;
        if (a.start <= b.end && b.start <= a.end) {
          errors.push({
            pluginId: b.id,
            message: `Address range ${b.start}–${b.end} overlaps ${a.name} (${a.start}–${a.end}).`,
          });
        }
      }
    }
  }

  return errors;
}

/**
 * Fast, allocation-free dispatch bus for active MMIO peripheral plugins.
 */
export class MmioBus {
  private mounted: MountedPlugin[] = [];
  private minAddr = MMIO_PLUGIN_MAX_ADDR + 1;
  private maxAddr = MMIO_PLUGIN_MIN_ADDR - 1;

  /** Returns `true` when at least one plugin is actively mounted. */
  isActive(): boolean {
    return this.mounted.length > 0;
  }

  /** Returns the number of actively mounted plugins. */
  getActiveCount(): number {
    return this.mounted.length;
  }

  /** Replaces the mounted plugin list atomically (expects pre-validated non-overlapping ranges). */
  setMounted(entries: readonly MountedPlugin[]): void {
    const sorted = [...entries].sort((a, b) => a.startAddr - b.startAddr);
    this.mounted = sorted;
    if (sorted.length === 0) {
      this.minAddr = MMIO_PLUGIN_MAX_ADDR + 1;
      this.maxAddr = MMIO_PLUGIN_MIN_ADDR - 1;
      return;
    }
    this.minAddr = sorted[0]?.startAddr ?? MMIO_PLUGIN_MAX_ADDR + 1;
    this.maxAddr = sorted[sorted.length - 1]?.endAddr ?? MMIO_PLUGIN_MIN_ADDR - 1;
  }

  /** Removes all mounted plugins. */
  clear(): void {
    this.mounted = [];
    this.minAddr = MMIO_PLUGIN_MAX_ADDR + 1;
    this.maxAddr = MMIO_PLUGIN_MIN_ADDR - 1;
  }

  /** Checks whether `addr` is claimed by an active plugin (fast bounds gate). */
  hasAddress(addr: number): boolean {
    if (addr < this.minAddr || addr > this.maxAddr) {
      return false;
    }
    for (const m of this.mounted) {
      if (addr >= m.startAddr && addr <= m.endAddr) {
        return true;
      }
      if (addr < m.startAddr) {
        break;
      }
    }
    return false;
  }

  /**
   * Reads a signed 16-bit value from the owning plugin, or returns `MMIO_UNMAPPED` (`0x10000`).
   * Hot-path method: performs zero allocations.
   */
  readFast(addr: number): number {
    if (addr < this.minAddr || addr > this.maxAddr) {
      return MMIO_UNMAPPED;
    }
    for (const m of this.mounted) {
      if (addr >= m.startAddr && addr <= m.endAddr) {
        return (m.instance.read(addr - m.startAddr) << 16) >> 16;
      }
      if (addr < m.startAddr) {
        break;
      }
    }
    return MMIO_UNMAPPED;
  }

  /**
   * Dispatches a write to the owning plugin; returns `HANDLED`, `READ_ONLY`, or `UNMAPPED`.
   * Hot-path method: performs zero allocations.
   */
  writeFast(addr: number, value: number): MmioWriteResultValue {
    if (addr < this.minAddr || addr > this.maxAddr) {
      return MmioWriteResult.UNMAPPED;
    }
    for (const m of this.mounted) {
      if (addr >= m.startAddr && addr <= m.endAddr) {
        return m.instance.write(addr - m.startAddr, (value << 16) >> 16)
          ? MmioWriteResult.HANDLED
          : MmioWriteResult.READ_ONLY;
      }
      if (addr < m.startAddr) {
        break;
      }
    }
    return MmioWriteResult.UNMAPPED;
  }

  /** Side-effect-free peek for CPU HUD / debugger display. */
  inspect(addr: number): { readonly handled: boolean; readonly value: number } {
    if (addr < this.minAddr || addr > this.maxAddr) {
      return { handled: false, value: 0 };
    }
    for (const m of this.mounted) {
      if (addr >= m.startAddr && addr <= m.endAddr) {
        return {
          handled: true,
          value: (m.instance.inspect(addr - m.startAddr) << 16) >> 16,
        };
      }
      if (addr < m.startAddr) {
        break;
      }
    }
    return { handled: false, value: 0 };
  }

  /** Resets transient state across all mounted plugins. */
  resetAll(): void {
    for (const m of this.mounted) {
      m.instance.reset();
    }
  }

  /** Returns active plugin names and address windows for tooltips and status UI. */
  getActiveSummary(): readonly ActivePluginSummary[] {
    return this.mounted.map((m) => ({
      id: m.instance.descriptor.id,
      name: m.instance.descriptor.name,
      startAddr: m.startAddr,
      endAddr: m.endAddr,
    }));
  }

  /** Reserved OR-combined IRQ flag mask for future interrupt-driven plugins. */
  collectIrqFlags(): number {
    let flags = 0;
    for (const m of this.mounted) {
      if (typeof m.instance.getIrqFlags === 'function') {
        flags |= m.instance.getIrqFlags();
      }
    }
    return flags;
  }
}
