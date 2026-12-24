/**
 * Purpose: Central registry, default configuration, strict sanitization, and bus mounting helper
 * for all built-in TurboHack MMIO peripheral plugins.
 * Public API: BUILTIN_PLUGINS, getDefaultPluginOptions(), isPluginConfigAtDefault(),
 * getDefaultPluginsConfig(), sanitizePluginsConfig(), applyPluginsConfigToBus().
 * Usage: const cfg = getDefaultPluginsConfig(); applyPluginsConfigToBus(bus, cfg);
 */

import { type MmioBus, validatePluginsConfig } from './mmioBus.js';
import { RNG_PLUGIN_DESCRIPTOR } from './rngPlugin.js';
import { RTC_PLUGIN_DESCRIPTOR } from './rtcPlugin.js';
import {
  MMIO_PLUGIN_MAX_ADDR,
  MMIO_PLUGIN_MIN_ADDR,
  type MmioPluginInstance,
  type PluginDescriptor,
  type PluginInstanceConfig,
  type PluginOptionSpec,
  type PluginOptionValue,
  type PluginsConfig,
} from './types.js';

/** Ordered list of all built-in MMIO peripheral plugins shipped with TurboHack. */
export const BUILTIN_PLUGINS: readonly PluginDescriptor[] = [
  RTC_PLUGIN_DESCRIPTOR,
  RNG_PLUGIN_DESCRIPTOR,
];

/**
 * Returns a fresh map containing every declarative option's default value for `desc`.
 */
export function getDefaultPluginOptions(desc: PluginDescriptor): Record<string, PluginOptionValue> {
  const options: Record<string, PluginOptionValue> = {};
  for (const spec of desc.options) {
    options[spec.key] = spec.defaultValue;
  }
  return options;
}

/**
 * Returns `true` when `entry`'s base address and all declared option values match `desc`'s
 * defaults. Intentionally ignores `entry.enabled` so toggling a plugin on/off does not affect
 * whether its configurable address and options are at factory defaults.
 */
export function isPluginConfigAtDefault(
  desc: PluginDescriptor,
  entry: PluginInstanceConfig | undefined,
): boolean {
  if (entry?.baseAddr !== desc.defaultBaseAddr) {
    return false;
  }
  return desc.options.every(
    (spec) => (entry.options[spec.key] ?? spec.defaultValue) === spec.defaultValue,
  );
}

function sanitizeOptionValue(spec: PluginOptionSpec, raw: unknown): PluginOptionValue {
  switch (spec.kind) {
    case 'boolean':
      return typeof raw === 'boolean' ? raw : spec.defaultValue;
    case 'select':
      return typeof raw === 'string' && spec.choices.some((c) => c.value === raw)
        ? raw
        : spec.defaultValue;
    case 'number': {
      if (typeof raw !== 'number' || !Number.isFinite(raw)) {
        return spec.defaultValue;
      }
      return Math.max(spec.min, Math.min(spec.max, raw));
    }
  }
}

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === 'object' && val !== null && !Array.isArray(val);
}

/**
 * Returns factory plugin configuration: master switch OFF (0% standard Hack overhead),
 * with RTC pre-selected inside the Plugins section at `24600`.
 */
export function getDefaultPluginsConfig(
  descriptors: readonly PluginDescriptor[] = BUILTIN_PLUGINS,
): PluginsConfig {
  const plugins: Record<string, PluginInstanceConfig> = {};
  for (const desc of descriptors) {
    plugins[desc.id] = {
      enabled: desc.defaultEnabled,
      baseAddr: desc.defaultBaseAddr,
      options: getDefaultPluginOptions(desc),
    };
  }
  return {
    masterEnabled: false,
    plugins,
  };
}

/**
 * Strictly validates and sanitizes an untrusted plugin configuration payload (e.g. from
 * `localStorage` or shared-memory mailbox JSON), falling back to safe defaults on invalid fields.
 */
export function sanitizePluginsConfig(
  raw: unknown,
  descriptors: readonly PluginDescriptor[] = BUILTIN_PLUGINS,
): PluginsConfig {
  const defaults = getDefaultPluginsConfig(descriptors);
  if (!isPlainRecord(raw)) {
    return defaults;
  }

  const masterEnabled = typeof raw.masterEnabled === 'boolean' ? raw.masterEnabled : false;
  const rawPlugins = isPlainRecord(raw.plugins) ? raw.plugins : {};
  const plugins: Record<string, PluginInstanceConfig> = {};

  for (const desc of descriptors) {
    const candidate = rawPlugins[desc.id];
    const rawEntry: Record<string, unknown> = isPlainRecord(candidate) ? candidate : {};
    const maxBase = MMIO_PLUGIN_MAX_ADDR - desc.wordCount + 1;
    const enabled = typeof rawEntry.enabled === 'boolean' ? rawEntry.enabled : desc.defaultEnabled;
    const rawBase = rawEntry.baseAddr;
    const baseAddr =
      typeof rawBase === 'number' &&
      Number.isInteger(rawBase) &&
      rawBase >= MMIO_PLUGIN_MIN_ADDR &&
      rawBase <= maxBase
        ? rawBase
        : desc.defaultBaseAddr;

    const rawOptsCandidate = rawEntry.options;
    const rawOpts: Record<string, unknown> = isPlainRecord(rawOptsCandidate)
      ? rawOptsCandidate
      : {};
    const options: Record<string, PluginOptionValue> = {};
    for (const spec of desc.options) {
      options[spec.key] = sanitizeOptionValue(spec, rawOpts[spec.key]);
    }
    plugins[desc.id] = { enabled, baseAddr, options };
  }

  return { masterEnabled, plugins };
}

/**
 * Applies `config` to `bus`, reusing existing plugin instances when possible and clearing the bus
 * when master is disabled. Throws nothing; skips invalid/overlapping configurations defensively.
 */
export function applyPluginsConfigToBus(
  bus: MmioBus,
  config: PluginsConfig,
  descriptors: readonly PluginDescriptor[] = BUILTIN_PLUGINS,
  instancePool?: Map<string, MmioPluginInstance>,
): boolean {
  if (!config.masterEnabled) {
    bus.clear();
    return true;
  }

  const errors = validatePluginsConfig(config, descriptors);
  if (errors.length > 0) {
    return false;
  }

  const mounted: { startAddr: number; endAddr: number; instance: MmioPluginInstance }[] = [];
  for (const desc of descriptors) {
    const entry = config.plugins[desc.id];
    if (!entry?.enabled) continue;
    let instance = instancePool?.get(desc.id);
    if (!instance) {
      instance = desc.createInstance();
      instancePool?.set(desc.id, instance);
    }
    instance.configure(entry.options);
    mounted.push({
      startAddr: entry.baseAddr,
      endAddr: entry.baseAddr + desc.wordCount - 1,
      instance,
    });
  }

  bus.setMounted(mounted);
  return true;
}
