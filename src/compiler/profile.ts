/**
 * Purpose: Defines compiler specialization profiles and dense cache-key encoding for separating
 * zero-branch fast JIT regions from bounds-checked, VRAM-counted, hardware-ALU, shared-memory,
 * and speculative-guard modes.
 * Public API: CompileProfile, makeCompileProfile(), compileProfileKey().
 * Usage: const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
 */

import { IllegalAccessMode, type IllegalAccessModeValue } from '../engine/memory/memoryLayout.js';

/** Compilation specialization profile affecting emitted bounds checks, telemetry, and Atomics. */
export interface CompileProfile {
  readonly illegalAccessMode: IllegalAccessModeValue;
  readonly countVramWrites: boolean;
  readonly hardwareAlu: boolean;
  readonly isShared: boolean;
  readonly speculativeGuards: boolean;
  readonly allowHighBitJump: boolean;
  readonly pluginsEnabled: boolean;
}

/**
 * Constructs a `CompileProfile` object.
 */
export function makeCompileProfile(
  illegalAccessMode: IllegalAccessModeValue,
  countVramWrites: boolean,
  hardwareAlu: boolean,
  isShared: boolean,
  speculativeGuards = true,
  allowHighBitJump = false,
  pluginsEnabled = false,
): CompileProfile {
  return {
    illegalAccessMode,
    countVramWrites,
    hardwareAlu,
    isShared,
    speculativeGuards,
    allowHighBitJump,
    pluginsEnabled,
  };
}

/**
 * Encodes a `CompileProfile` into a compact 8-bit numeric key for JIT cache lookup.
 * `allowHighBitJump` is masked out in `IGNORE` mode so toggling it never splits fast-mode caches.
 */
export function compileProfileKey(profile: CompileProfile): number {
  return (
    (profile.illegalAccessMode & 0x3) |
    (profile.countVramWrites ? 4 : 0) |
    (profile.hardwareAlu ? 8 : 0) |
    (profile.isShared ? 16 : 0) |
    (profile.speculativeGuards ? 0 : 32) |
    (profile.illegalAccessMode !== IllegalAccessMode.IGNORE && profile.allowHighBitJump ? 64 : 0) |
    (profile.pluginsEnabled ? 128 : 0)
  );
}
