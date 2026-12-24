/**
 * Purpose: Defines the target-agnostic Shared SSA IR nodes, terminators, memory effect tags,
 * and branch/RAM-classification helpers consumed by both Step 1 JS and Step 2 WASM backends.
 * Public API: IrOp, IrTerm, IrBlock, IrRegion, LocalSlot, BranchCond, RamRegionTag, RamEffect,
 * jumpBitsToCond(), invertCond(), evalBranchCond(), classifyRamAddress().
 * Usage: const { regionTag, effect } = classifyRamAddress(24576);
 */

import { HACK_KBD_ADDR, HACK_RAM_SIZE } from '../../platforms/hack/isa.js';

/** Minimum constant word offset tracked for guarded pointer base+offset dereferences. */
export const GUARDED_PTR_MIN_OFFSET = -64;

/** Maximum constant word offset tracked for guarded pointer base+offset dereferences. */
export const GUARDED_PTR_MAX_OFFSET = 64;

/** Unique SSA value identifier within an `IrRegion`. */
export type ValId = number;

/** Persistent register slot identifiers across region blocks and exits. */
export const LocalSlot = {
  A: 0,
  D: 1,
} as const;
export type LocalSlotId = (typeof LocalSlot)[keyof typeof LocalSlot];

export type AluUnaryOp = 'Not' | 'Neg' | 'Inc' | 'Dec';
export type AluBinaryOp = 'Add' | 'Sub' | 'And' | 'Or' | 'Shl';
export type BranchCond = 'JGT' | 'JEQ' | 'JGE' | 'JLT' | 'JNE' | 'JLE';
export type RamRegionTag = 'RAM_CONST' | 'VRAM_CONST' | 'KBD_CONST' | 'DYNAMIC';
export type RamEffect = 'PURE_RAM' | 'VOLATILE_MMIO';

/** Pre-instruction snapshot metadata for exact `STOP`-mode fault reporting. */
export interface FaultMeta {
  readonly pc: number;
  readonly preA: ValId;
  readonly preD: ValId;
}

/** Single SSA instruction within an `IrBlock`. */
export type IrOp =
  | { readonly kind: 'Const16'; readonly dst: ValId; readonly value: number }
  | { readonly kind: 'GetLocal'; readonly dst: ValId; readonly slot: LocalSlotId }
  | { readonly kind: 'GetGuardBase'; readonly dst: ValId; readonly ramAddr: number }
  | { readonly kind: 'GetPromoted'; readonly dst: ValId; readonly slot: number }
  | { readonly kind: 'SetLocal'; readonly slot: LocalSlotId; readonly val: ValId }
  | { readonly kind: 'SetPromoted'; readonly slot: number; readonly val: ValId }
  | {
      readonly kind: 'AluUnary';
      readonly dst: ValId;
      readonly op: AluUnaryOp;
      readonly src: ValId;
      readonly noWrap16?: boolean;
    }
  | {
      readonly kind: 'AluBinary';
      readonly dst: ValId;
      readonly op: AluBinaryOp;
      readonly lhs: ValId;
      readonly rhs: ValId;
      readonly noWrap16?: boolean;
    }
  | {
      readonly kind: 'LoadRam';
      readonly dst: ValId;
      readonly addr: ValId;
      readonly regionTag: RamRegionTag;
      readonly effect: RamEffect;
      readonly constAddr: number | null;
      readonly fault?: FaultMeta;
      readonly warnPc?: number;
      readonly pureRamGuardSafe?: boolean;
      readonly vramGuardSafe?: boolean;
    }
  | {
      readonly kind: 'StoreRam';
      readonly addr: ValId;
      readonly val: ValId;
      readonly regionTag: RamRegionTag;
      readonly effect: RamEffect;
      readonly constAddr: number | null;
      readonly fault?: FaultMeta;
      readonly warnPc?: number;
      readonly pureRamGuardSafe?: boolean;
      readonly vramGuardSafe?: boolean;
    }
  | { readonly kind: 'AddCycles'; readonly count: number }
  | {
      readonly kind: 'IllegalOpcode';
      readonly dst: ValId;
      readonly opcode: number;
      readonly fault: FaultMeta;
    }
  | {
      readonly kind: 'CheckJumpTarget';
      readonly target: ValId;
      readonly condVal?: ValId;
      readonly cond?: BranchCond;
      readonly constTarget: number | null;
      readonly fault?: FaultMeta;
      readonly warnPc: number;
    };

/** Control transfer exiting a compiled region. */
export type ExitTarget =
  | { readonly kind: 'Direct'; readonly nextPc: number }
  | { readonly kind: 'Indirect'; readonly targetVal: ValId };

/** Single specialized target case inside a profile-guided `PicSwitch` terminator. */
export interface PicSwitchCase {
  readonly targetPc: number;
  readonly internalBlock: number | null;
}

/** Terminator of an SSA basic block inside an `IrRegion`. */
export type IrTerm =
  | { readonly kind: 'Jump'; readonly targetBlock: number }
  | {
      readonly kind: 'Branch';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      readonly trueBlock: number;
      readonly falseBlock: number;
    }
  | { readonly kind: 'Exit'; readonly target: ExitTarget }
  | {
      readonly kind: 'ExitCond';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      readonly trueTarget: ExitTarget;
      readonly falseTarget: ExitTarget;
    }
  | {
      readonly kind: 'BranchExit';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      readonly internalBlock: number;
      readonly internalOnTrue: boolean;
      readonly exitTarget: ExitTarget;
    }
  | {
      readonly kind: 'PicSwitch';
      readonly targetVal: ValId;
      readonly cases: readonly PicSwitchCase[];
      readonly fallbackTarget: ExitTarget;
    };

/** Program-counter half-open interval `[startPc, endPc)` covered by an IR block. */
export interface PcRange {
  readonly startPc: number;
  readonly endPc: number;
}

/** Basic block of SSA operations inside an `IrRegion`. */
export interface IrBlock {
  id: number;
  readonly startPc: number;
  readonly endPc: number;
  pcRanges?: PcRange[];
  ops: IrOp[];
  term: IrTerm;
  exitA: ValId | null;
  exitD: ValId | null;
  exitConstA: number | null;
  exitConstD: number | null;
}

/** Half-open pure-RAM address interval `[lo, hi)` guaranteed free of constant accesses. */
export interface SafeRamInterval {
  readonly lo: number;
  readonly hi: number;
}

/** Returns true if `addr` lies inside any interval in `intervals`. */
export function isAddrInSafeIntervals(
  addr: number,
  intervals: readonly SafeRamInterval[],
): boolean {
  for (const iv of intervals) {
    if (addr >= iv.lo && addr < iv.hi) {
      return true;
    }
  }
  return false;
}

/** Recompilable SSA IR region covering one or more basic blocks. */
export interface IrRegion {
  readonly entryPc: number;
  readonly blocks: IrBlock[];
  isLoopRegion: boolean;
  loopHeaderId: number | null;
  nextValId: number;
  guardSafeLo?: number;
  guardSafeHi?: number;
  guardSafeRanges?: readonly SafeRamInterval[];
  guardSafeByPtr?: ReadonlyMap<number, SafeRamInterval>;
}

const JUMP_BITS_TO_COND: readonly (BranchCond | null)[] = [
  null,
  'JGT',
  'JEQ',
  'JGE',
  'JLT',
  'JNE',
  'JLE',
  null,
];

/** Converts 3-bit Hack jump encoding (`1..6`) to a `BranchCond`. */
export function jumpBitsToCond(jmp: number): BranchCond | null {
  return JUMP_BITS_TO_COND[jmp & 7] ?? null;
}

/** Returns the logical negation of a `BranchCond`. */
export function invertCond(cond: BranchCond): BranchCond {
  switch (cond) {
    case 'JGT':
      return 'JLE';
    case 'JEQ':
      return 'JNE';
    case 'JGE':
      return 'JLT';
    case 'JLT':
      return 'JGE';
    case 'JNE':
      return 'JEQ';
    case 'JLE':
      return 'JGT';
  }
}

/** Evaluates a Hack conditional jump predicate against a signed integer value. */
export function evalBranchCond(cond: BranchCond, val: number): boolean {
  switch (cond) {
    case 'JGT':
      return val > 0;
    case 'JEQ':
      return val === 0;
    case 'JGE':
      return val >= 0;
    case 'JLT':
      return val < 0;
    case 'JNE':
      return val !== 0;
    case 'JLE':
      return val <= 0;
  }
}

/**
 * Classifies a constant Hack memory address into region and volatility metadata.
 * Keyboard (`24576`) and out-of-bounds addresses are strictly `VOLATILE_MMIO`.
 */
export function classifyRamAddress(addr: number): {
  readonly regionTag: RamRegionTag;
  readonly effect: RamEffect;
} {
  if (addr >= 0 && addr < HACK_RAM_SIZE) {
    return { regionTag: 'RAM_CONST', effect: 'PURE_RAM' };
  }
  if (addr >= HACK_RAM_SIZE && addr < HACK_KBD_ADDR) {
    return { regionTag: 'VRAM_CONST', effect: 'PURE_RAM' };
  }
  if (addr === HACK_KBD_ADDR) {
    return { regionTag: 'KBD_CONST', effect: 'VOLATILE_MMIO' };
  }
  return { regionTag: 'DYNAMIC', effect: 'VOLATILE_MMIO' };
}
