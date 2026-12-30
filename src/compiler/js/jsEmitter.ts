/**
 * Purpose: Step 1 JavaScript emitter lowering target-agnostic `StructuredRegion` trees into
 * compact, monomorphic `| 0` integer functions with safe expression inlining, cold-exit
 * register materialization, compact 4-line Atomics safepoints, and profile-specialized bounds.
 * Public API: BlockExitCode, StateIndex, BlockFn, JsEmitResult, JsEmitOptions, emitJsRegion().
 * Usage: const { fn, source } = emitJsRegion(structured, analysis, profile);
 */

import { ErrorCode, IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import { MMIO_UNMAPPED, MmioWriteResult } from '../../engine/plugins/types.js';
import { HACK_KBD_ADDR, HACK_VRAM_END, HACK_VRAM_START } from '../../platforms/hack/isa.js';
import type { RomStaticAnalysis } from '../analyzer/staticAnalyzer.js';
import { LocalSlot, type BranchCond, type ExitTarget, type ValId } from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import {
  BRANCH_PROFILE_SAMPLES,
  type ColdExitMonitorConfig,
  type HotProfileEmitConfig,
} from '../runtimeUtils.js';
import type {
  ColdExitValues,
  StructuredNode,
  StructuredRegion,
} from '../structurer/structuredIr.js';
import { collectFusedEqSubs, EMPTY_FUSED_EQ, type FusedEqSubs } from '../structurer/wrapElision.js';

/** Return codes returned by compiled region functions to the JS dispatch loop. */
export const BlockExitCode = {
  CONTINUE: 0,
  COMPILE_MISS: 1,
  EXTERNAL_EVENT: 2,
  FAULT: 3,
  GUARD_FALLBACK: 4,
  INDIRECT_PROFILE: 5,
  SUSPECT_HALT: 6,
  BRANCH_PROFILE: 7,
  COLD_EXIT_CHECK: 8,
} as const;
export type BlockExitCodeValue = (typeof BlockExitCode)[keyof typeof BlockExitCode];

/** Indices into the 9-word `Int32Array` runtime CPU state vector. */
export const StateIndex = {
  A: 0,
  D: 1,
  PC: 2,
  BUDGET: 3,
  VRAM_WRITES: 4,
  WARNINGS: 5,
  FAULT_CODE: 6,
  FAULT_ADDR: 7,
  FAST_HALT_ENABLED: 8,
} as const;

/** Signature of every compiled Hack region function. */
export type BlockFn = (ram: Int16Array, state: Int32Array) => number;

/** Compiled JS region function together with its generated source text (for debugging/tests). */
export interface JsEmitResult {
  readonly fn: BlockFn;
  readonly source: string;
}

/** Optional annotation and profiling settings when emitting JS region code. */
export interface JsEmitOptions {
  readonly includeComments?: boolean;
  readonly labelByPc?: ReadonlyMap<number, string>;
  readonly ramCommentByAddr?: ReadonlyMap<number, string>;
  readonly profileIndirectExits?: boolean;
  readonly reportGuardFallback?: boolean;
  readonly onWarn?: (code: number, pc: number, addr: number) => void;
  readonly mmioRead?: (addr: number) => number;
  readonly mmioWrite?: (addr: number, val: number) => number;
  readonly hotProfile?: HotProfileEmitConfig;
  readonly coldExitMonitor?: ColdExitMonitorConfig;
  readonly branchProfileCounters?: Int32Array;
}

interface PromotedSlotEpoch {
  readonly slot: number;
  readonly epoch: number;
}

interface ExprBinding {
  readonly expr: string;
  readonly simple: boolean;
  readonly depth: number;
  readonly usesA: boolean;
  readonly usesD: boolean;
  readonly epochA: number;
  readonly epochD: number;
  readonly promotedMask?: number;
  readonly promotedDeps?: readonly PromotedSlotEpoch[];
}

interface ActivePromotedLoopEntry {
  readonly label: string;
  readonly depth: number;
  readonly slots: readonly {
    readonly slot: number;
    readonly written: boolean;
    readonly addrExpr: string;
    readonly ramAddr?: number;
  }[];
}

function mergePromotedDeps(
  a: ExprBinding,
  b: ExprBinding,
): { readonly promotedMask?: number; readonly promotedDeps?: readonly PromotedSlotEpoch[] } {
  const maskA = a.promotedMask ?? 0;
  const maskB = b.promotedMask ?? 0;
  if (maskA === 0 && maskB === 0) return {};
  if (maskB === 0)
    return { promotedMask: maskA, ...(a.promotedDeps ? { promotedDeps: a.promotedDeps } : {}) };
  if (maskA === 0)
    return { promotedMask: maskB, ...(b.promotedDeps ? { promotedDeps: b.promotedDeps } : {}) };
  const merged = new Map<number, number>();
  for (const dep of a.promotedDeps ?? []) merged.set(dep.slot, dep.epoch);
  for (const dep of b.promotedDeps ?? []) {
    const prev = merged.get(dep.slot);
    merged.set(dep.slot, prev !== undefined ? Math.max(prev, dep.epoch) : dep.epoch);
  }
  return {
    promotedMask: maskA | maskB,
    promotedDeps: Array.from(merged, ([slot, epoch]) => ({ slot, epoch })),
  };
}

function slotVar(slot: number): string {
  return slot === LocalSlot.A ? 'a' : 'd';
}

function wrapArg(expr: string, simple: boolean): string {
  return simple && !expr.startsWith('-') ? expr : `(${expr})`;
}

function formatCondExpr(expr: string, simple: boolean, cond: BranchCond): string {
  const lhs = wrapArg(expr, simple);
  switch (cond) {
    case 'JGT':
      return `${lhs} > 0`;
    case 'JEQ':
      return `${lhs} === 0`;
    case 'JGE':
      return `${lhs} >= 0`;
    case 'JLT':
      return `${lhs} < 0`;
    case 'JNE':
      return `${lhs} !== 0`;
    case 'JLE':
      return `${lhs} <= 0`;
  }
}

function compileBlockFunction(
  source: string,
  warnCallback?: (code: number, pc: number, addr: number) => void,
  mmioRead?: (addr: number) => number,
  mmioWrite?: (addr: number, val: number) => number,
  branchProfileCounters?: Int32Array,
): BlockFn {
  // Compiled Hack region functions execute pure numeric code generated internally from Hack ROMs.
  if (branchProfileCounters) {
    const argNames = ['__bp'];
    const argValues: unknown[] = [branchProfileCounters];
    if (warnCallback) {
      argNames.push('onWarn');
      argValues.push(warnCallback);
    }
    if (mmioRead && mmioWrite) {
      argNames.push('mmioRead', 'mmioWrite');
      argValues.push(mmioRead, mmioWrite);
    }
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const factory = new Function(
      ...argNames,
      `return function(ram, state) {\n${source}\n};`,
    ) as unknown as (...args: unknown[]) => BlockFn;
    return factory(...argValues);
  }
  if (warnCallback && mmioRead && mmioWrite) {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const factory = new Function(
      'onWarn',
      'mmioRead',
      'mmioWrite',
      `return function(ram, state) {\n${source}\n};`,
    ) as unknown as (
      w: (code: number, pc: number, addr: number) => void,
      r: (addr: number) => number,
      wr: (addr: number, val: number) => number,
    ) => BlockFn;
    return factory(warnCallback, mmioRead, mmioWrite);
  }
  if (mmioRead && mmioWrite) {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const factory = new Function(
      'mmioRead',
      'mmioWrite',
      `return function(ram, state) {\n${source}\n};`,
    ) as unknown as (
      r: (addr: number) => number,
      wr: (addr: number, val: number) => number,
    ) => BlockFn;
    return factory(mmioRead, mmioWrite);
  }
  if (warnCallback) {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const factory = new Function(
      'onWarn',
      `return function(ram, state) {\n${source}\n};`,
    ) as unknown as (cb: (code: number, pc: number, addr: number) => void) => BlockFn;
    return factory(warnCallback);
  }
  // eslint-disable-next-line @typescript-eslint/no-implied-eval
  return new Function('ram', 'state', source) as unknown as BlockFn;
}

const noopWarn = (): void => {
  // Intentionally empty fallback when WARN mode omits a callback.
};

const noopMmioRead = (): number => MMIO_UNMAPPED;
const noopMmioWrite = (): number => MmioWriteResult.UNMAPPED;

function collectTreeAnalysis(
  root: StructuredNode,
  profile: CompileProfile,
): {
  readonly opUseCounts: Map<ValId, number>;
  readonly externalUseCounts: Map<ValId, number>;
  readonly crossBlockVals: Set<ValId>;
  readonly totalAddCycles: number;
  readonly singleAddCyclesCount: number;
  readonly opsBlockCount: number;
  readonly hasDispatchLoop: boolean;
} {
  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const opUseCounts = new Map<ValId, number>();
  const externalUseCounts = new Map<ValId, number>();
  const crossBlockVals = new Set<ValId>();
  let lastOpsDefs = new Set<ValId>();
  let totalAddCycles = 0;
  let singleAddCyclesCount = 0;
  let opsBlockCount = 0;
  let hasDispatchLoop = false;

  const bumpOp = (v: ValId): void => {
    opUseCounts.set(v, (opUseCounts.get(v) ?? 0) + 1);
  };
  const bumpExt = (v: ValId | null | undefined): void => {
    if (v === null || v === undefined) return;
    externalUseCounts.set(v, (externalUseCounts.get(v) ?? 0) + 1);
    if (!lastOpsDefs.has(v)) {
      crossBlockVals.add(v);
    }
  };
  const bumpCold = (c: ColdExitValues | undefined): void => {
    if (!c) return;
    bumpExt(c.exitA);
    bumpExt(c.exitD);
  };

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        lastOpsDefs = new Set<ValId>();
        walk(node.body);
        lastOpsDefs = new Set<ValId>();
        break;
      case 'If':
        bumpExt(node.condVal);
        lastOpsDefs = new Set<ValId>();
        walk(node.thenBranch);
        if (node.elseBranch) {
          lastOpsDefs = new Set<ValId>();
          walk(node.elseBranch);
        }
        lastOpsDefs = new Set<ValId>();
        break;
      case 'SelectIf': {
        bumpExt(node.condVal);
        opsBlockCount++;
        totalAddCycles += 2;
        const localDefs = new Set<ValId>();
        const noteSelUse = (v: ValId): void => {
          bumpOp(v);
          if (!localDefs.has(v)) crossBlockVals.add(v);
        };
        for (const op of [...node.thenOps, ...node.elseOps]) {
          switch (op.kind) {
            case 'Const16':
            case 'GetLocal':
            case 'GetGuardBase':
            case 'GetPromoted':
              localDefs.add(op.dst);
              break;
            case 'AluUnary':
              noteSelUse(op.src);
              localDefs.add(op.dst);
              break;
            case 'AluBinary':
              noteSelUse(op.lhs);
              noteSelUse(op.rhs);
              localDefs.add(op.dst);
              break;
            default:
              break;
          }
        }
        for (const a of node.assigns) {
          if (a.thenVal !== null) noteSelUse(a.thenVal);
          if (a.elseVal !== null) noteSelUse(a.elseVal);
        }
        lastOpsDefs = localDefs;
        break;
      }
      case 'Guard': {
        const fastStats = collectTreeAnalysis(node.fastBranch, profile);
        const fallbackStats = collectTreeAnalysis(node.fallbackBranch, profile);
        for (const k of fastStats.crossBlockVals) crossBlockVals.add(k);
        for (const k of fallbackStats.crossBlockVals) crossBlockVals.add(k);
        lastOpsDefs = new Set<ValId>();
        const allOpKeys = new Set<ValId>([
          ...fastStats.opUseCounts.keys(),
          ...fallbackStats.opUseCounts.keys(),
        ]);
        for (const k of allOpKeys) {
          const maxCount = Math.max(
            fastStats.opUseCounts.get(k) ?? 0,
            fallbackStats.opUseCounts.get(k) ?? 0,
          );
          if (maxCount > 0) {
            opUseCounts.set(k, (opUseCounts.get(k) ?? 0) + maxCount);
          }
        }
        const allExtKeys = new Set<ValId>([
          ...fastStats.externalUseCounts.keys(),
          ...fallbackStats.externalUseCounts.keys(),
        ]);
        for (const k of allExtKeys) {
          const maxCount = Math.max(
            fastStats.externalUseCounts.get(k) ?? 0,
            fallbackStats.externalUseCounts.get(k) ?? 0,
          );
          if (maxCount > 0) {
            externalUseCounts.set(k, (externalUseCounts.get(k) ?? 0) + maxCount);
          }
        }
        totalAddCycles += fastStats.totalAddCycles + fallbackStats.totalAddCycles;
        opsBlockCount += fastStats.opsBlockCount + fallbackStats.opsBlockCount;
        if (fastStats.hasDispatchLoop || fallbackStats.hasDispatchLoop) {
          hasDispatchLoop = true;
        }
        break;
      }
      case 'DispatchLoop':
        hasDispatchLoop = true;
        for (const c of node.cases) {
          lastOpsDefs = new Set<ValId>();
          walk(c.body);
        }
        lastOpsDefs = new Set<ValId>();
        break;
      case 'Safepoint':
        bumpCold(node.coldExit);
        break;
      case 'Exit':
        if (node.target.kind === 'Indirect') bumpExt(node.target.targetVal);
        bumpCold(node.coldExit);
        break;
      case 'ExitCond':
        bumpExt(node.condVal);
        if (node.trueTarget.kind === 'Indirect') bumpExt(node.trueTarget.targetVal);
        if (node.falseTarget.kind === 'Indirect') bumpExt(node.falseTarget.targetVal);
        bumpCold(node.coldExit);
        break;
      case 'SwitchPc':
        bumpExt(node.targetVal);
        for (const c of node.cases) {
          lastOpsDefs = new Set<ValId>();
          walk(c.branch);
        }
        lastOpsDefs = new Set<ValId>();
        walk(node.fallbackBranch);
        lastOpsDefs = new Set<ValId>();
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
      case 'Ops': {
        opsBlockCount++;
        const localDefs = new Set<ValId>();
        const noteOpUse = (v: ValId): void => {
          bumpOp(v);
          if (!localDefs.has(v)) {
            crossBlockVals.add(v);
          }
        };
        for (const op of node.ops) {
          switch (op.kind) {
            case 'Const16':
            case 'GetLocal':
            case 'GetGuardBase':
            case 'GetPromoted':
              localDefs.add(op.dst);
              break;
            case 'AddCycles':
              totalAddCycles++;
              singleAddCyclesCount = op.count;
              break;
            case 'SetLocal':
            case 'SetPromoted':
              noteOpUse(op.val);
              break;
            case 'AluUnary':
              noteOpUse(op.src);
              localDefs.add(op.dst);
              break;
            case 'AluBinary':
              noteOpUse(op.lhs);
              noteOpUse(op.rhs);
              localDefs.add(op.dst);
              break;
            case 'LoadRam': {
              const guardSafe = op.pureRamGuardSafe === true || op.vramGuardSafe === true;
              if (op.constAddr === null) {
                noteOpUse(op.addr);
                if (!guardSafe && profile.illegalAccessMode !== IllegalAccessMode.IGNORE) {
                  bumpOp(op.addr);
                }
                if (!guardSafe && profile.illegalAccessMode === IllegalAccessMode.WARN) {
                  bumpOp(op.addr);
                }
              }
              if (isStopMode && op.fault && !guardSafe) {
                noteOpUse(op.fault.preA);
                noteOpUse(op.fault.preD);
              }
              localDefs.add(op.dst);
              break;
            }
            case 'StoreRam': {
              const guardSafe = op.pureRamGuardSafe === true || op.vramGuardSafe === true;
              if (op.constAddr === null) {
                noteOpUse(op.addr);
                if (
                  !guardSafe &&
                  (profile.illegalAccessMode !== IllegalAccessMode.IGNORE ||
                    profile.countVramWrites)
                ) {
                  bumpOp(op.addr);
                }
                if (!guardSafe && profile.illegalAccessMode === IllegalAccessMode.WARN) {
                  bumpOp(op.addr);
                }
              }
              noteOpUse(op.val);
              if (isStopMode && op.fault && !guardSafe) {
                noteOpUse(op.fault.preA);
                noteOpUse(op.fault.preD);
              }
              break;
            }
            case 'IllegalOpcode':
              if (isStopMode) {
                noteOpUse(op.fault.preA);
                noteOpUse(op.fault.preD);
              }
              localDefs.add(op.dst);
              break;
            case 'CheckJumpTarget':
              if (
                profile.illegalAccessMode !== IllegalAccessMode.IGNORE &&
                !profile.allowHighBitJump &&
                (op.constTarget === null || op.constTarget < 0)
              ) {
                if (op.constTarget === null) {
                  noteOpUse(op.target);
                  bumpOp(op.target);
                }
                if (op.condVal !== undefined) {
                  noteOpUse(op.condVal);
                }
                if (isStopMode && op.fault) {
                  noteOpUse(op.fault.preA);
                  noteOpUse(op.fault.preD);
                }
              }
              break;
          }
        }
        lastOpsDefs = localDefs;
        break;
      }
    }
  };

  walk(root);
  return {
    opUseCounts,
    externalUseCounts,
    crossBlockVals,
    totalAddCycles,
    singleAddCyclesCount,
    opsBlockCount,
    hasDispatchLoop,
  };
}

/**
 * Emits and JIT-compiles a monomorphic JavaScript function for a `StructuredRegion`.
 */
export function emitJsRegion(
  structured: StructuredRegion,
  analysis: RomStaticAnalysis,
  profile: CompileProfile,
  options?: JsEmitOptions,
): JsEmitResult {
  const includeComments = options?.includeComments === true;
  const labelByPc = options?.labelByPc;
  const ramCommentByAddr = options?.ramCommentByAddr;
  const ramNote = (addr: number): string => {
    if (!includeComments || !ramCommentByAddr) return '';
    const sym = ramCommentByAddr.get(addr);
    return sym ? ` // ${sym}` : '';
  };
  const profileIndirectExits = options?.profileIndirectExits === true;
  const reportGuardFallback = options?.reportGuardFallback !== false;
  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const isWarnMode = profile.illegalAccessMode === IllegalAccessMode.WARN;
  const pluginsEnabled = profile.pluginsEnabled;
  const onWarn = isWarnMode ? (options?.onWarn ?? noopWarn) : undefined;
  const mmioRead = pluginsEnabled ? (options?.mmioRead ?? noopMmioRead) : undefined;
  const mmioWrite = pluginsEnabled ? (options?.mmioWrite ?? noopMmioWrite) : undefined;
  const hotProfile =
    options?.hotProfile && options.branchProfileCounters ? options.hotProfile : undefined;
  const coldExitMonitor =
    options?.coldExitMonitor && options.branchProfileCounters ? options.coldExitMonitor : undefined;
  const branchProfileCounters =
    hotProfile || coldExitMonitor ? options?.branchProfileCounters : undefined;
  const stats = collectTreeAnalysis(structured.body, profile);

  const fusedEq: FusedEqSubs = stats.hasDispatchLoop
    ? EMPTY_FUSED_EQ
    : collectFusedEqSubs(structured.body);
  let fusedEqExprs: Map<
    ValId,
    {
      readonly lhsExpr: string;
      readonly lhsSimple: boolean;
      readonly rhsExpr: string;
      readonly rhsSimple: boolean;
    }
  > | null = null;
  const formatCondForNode = (
    node: Extract<StructuredNode, { kind: 'If' | 'ExitCond' | 'SelectIf' }>,
  ): string => {
    if (
      fusedEqExprs !== null &&
      fusedEq.fusedCondNodes.size > 0 &&
      (node.cond === 'JEQ' || node.cond === 'JNE')
    ) {
      const fused = fusedEq.fusedCondNodes.get(node);
      if (fused) {
        const exprs = fusedEqExprs.get(node.condVal);
        if (exprs) {
          fusedEqExprs.delete(node.condVal);
          const l = wrapArg(exprs.lhsExpr, exprs.lhsSimple);
          const r = wrapArg(exprs.rhsExpr, exprs.rhsSimple);
          return `${l} ${node.cond === 'JEQ' ? '===' : '!=='} ${r}`;
        }
      }
    }
    const condB = getBinding(node.condVal);
    return formatCondExpr(condB.expr, condB.simple, node.cond);
  };

  const inlineSingleBudget =
    !structured.hasLoop && stats.totalAddCycles === 1 && stats.opsBlockCount === 1 && !isStopMode;

  const lines: string[] = [];
  if (includeComments) {
    const entryLabel = labelByPc?.get(structured.entryPc);
    lines.push(`// Region entry PC ${structured.entryPc}${entryLabel ? ` (${entryLabel})` : ''}`);
  }
  lines.push("'use strict';");
  if (hotProfile) {
    const sampleLimit = hotProfile.sampleLimit ?? BRANCH_PROFILE_SAMPLES;
    if (sampleLimit > 0) {
      lines.push(`const __pcnt = __bp[${hotProfile.entryCountSlot}] | 0;`);
      lines.push(
        `if (__pcnt >= ${sampleLimit}) { state[${StateIndex.PC}] = ${structured.entryPc & 0x7fff}; return ${BlockExitCode.BRANCH_PROFILE}; }`,
      );
      lines.push(`__bp[${hotProfile.entryCountSlot}] = (__pcnt + 1) | 0;`);
    } else {
      lines.push(
        `__bp[${hotProfile.entryCountSlot}] = ((__bp[${hotProfile.entryCountSlot}] | 0) + 1) | 0;`,
      );
    }
    if (hotProfile.entryDSlot >= 0) {
      const candSlot = hotProfile.entryDSlot;
      const netSlot = candSlot + 1;
      lines.push(`const __pnet = __bp[${netSlot}] | 0;`);
      lines.push(`const __pd = state[${StateIndex.D}] | 0;`);
      lines.push(
        `if (__pnet === 0) { __bp[${candSlot}] = __pd; __bp[${netSlot}] = 1; } else if ((__bp[${candSlot}] | 0) === __pd) { __bp[${netSlot}] = (__pnet + 1) | 0; } else { __bp[${netSlot}] = (__pnet - 1) | 0; }`,
      );
    }
  }
  if (structured.writesA || structured.needsEntryA) {
    lines.push(`let a = ${structured.needsEntryA ? `state[${StateIndex.A}] | 0` : '0'};`);
  }
  if (structured.writesD || structured.needsEntryD) {
    lines.push(`let d = ${structured.needsEntryD ? `state[${StateIndex.D}] | 0` : '0'};`);
  }
  if (!inlineSingleBudget) {
    lines.push(`let b = state[${StateIndex.BUDGET}] | 0;`);
  }

  if (stats.hasDispatchLoop) {
    lines.push('let __bb = 0;');
  }

  const bindings = new Map<ValId, ExprBinding>();
  const constMap = new Map<ValId, number>();
  const declaredVals = new Set<ValId>();
  if (stats.hasDispatchLoop && stats.crossBlockVals.size > 0) {
    for (const id of stats.crossBlockVals) {
      declaredVals.add(id);
      lines.push(`let v${id} = 0;`);
    }
  }
  const emitValAssign = (dst: ValId, expr: string, indent: string, comment = ''): void => {
    if (stats.hasDispatchLoop && stats.crossBlockVals.has(dst)) {
      lines.push(`${indent}v${dst} = ${expr};${comment}`);
    } else {
      declaredVals.add(dst);
      lines.push(`${indent}const v${dst} = ${expr};${comment}`);
    }
  };
  const guardRamVars = new Map<number, string>();
  const guardBaseVars = new Map<number, string>();
  const promotedEpochs = new Map<number, number>();
  const promotedSlotWritten = new Map<number, boolean>();
  const activeLoopDepths = new Map<string, number>();
  const activePromotedLoops: ActivePromotedLoopEntry[] = [];
  let currentLoopDepth = 0;
  let epochA = 0;
  let epochD = 0;
  let nextGuardTmp = 0;
  let nextMmioTmp = 0;

  const snapshotPromotedEpochs = (): Map<number, number> | null =>
    promotedEpochs.size > 0 ? new Map(promotedEpochs) : null;

  const restorePromotedEpochs = (saved: ReadonlyMap<number, number> | null): void => {
    promotedEpochs.clear();
    if (saved) {
      for (const [k, v] of saved) promotedEpochs.set(k, v);
    }
  };

  const mergePromotedEpochs = (other: ReadonlyMap<number, number> | null): void => {
    if (!other) return;
    for (const [k, v] of other) {
      const cur = promotedEpochs.get(k) ?? 0;
      if (v > cur) promotedEpochs.set(k, v);
    }
  };

  const emitPromotedFlushes = (indent: string, targetLabel?: string, inclusive = true): void => {
    const minDepth =
      targetLabel !== undefined
        ? (activeLoopDepths.get(targetLabel) ?? 0) + (inclusive ? 0 : 1)
        : 0;
    for (let i = activePromotedLoops.length - 1; i >= 0; i--) {
      const entry = activePromotedLoops[i];
      if (!entry || entry.depth < minDepth) break;
      for (const s of entry.slots) {
        if (s.written) {
          lines.push(
            `${indent}ram[${s.addrExpr}] = __m${s.slot};${s.ramAddr !== undefined ? ramNote(s.ramAddr) : ''}`,
          );
        }
      }
    }
  };

  const formatPromotedFlushInline = (): string => {
    const parts: string[] = [];
    for (let i = activePromotedLoops.length - 1; i >= 0; i--) {
      const entry = activePromotedLoops[i];
      if (!entry) continue;
      for (const s of entry.slots) {
        if (s.written) {
          parts.push(`ram[${s.addrExpr}] = __m${s.slot}; `);
        }
      }
    }
    return parts.join('');
  };

  const restoreScope = (
    savedBindings: ReadonlyMap<ValId, ExprBinding>,
    savedDeclared: ReadonlySet<ValId>,
    savedGuardVars?: ReadonlyMap<number, string>,
    savedGuardBaseVars?: ReadonlyMap<number, string>,
  ): void => {
    bindings.clear();
    for (const [k, v] of savedBindings) bindings.set(k, v);
    declaredVals.clear();
    for (const v of savedDeclared) declaredVals.add(v);
    if (savedGuardVars) {
      guardRamVars.clear();
      for (const [k, v] of savedGuardVars) guardRamVars.set(k, v);
    }
    if (savedGuardBaseVars) {
      guardBaseVars.clear();
      for (const [k, v] of savedGuardBaseVars) guardBaseVars.set(k, v);
    }
  };

  const emitBranchedPair = (
    thenFn: () => void,
    elseFn: (() => void) | null,
    elseIndent: string,
  ): void => {
    const savedBindings = new Map(bindings);
    const savedDeclared = new Set(declaredVals);
    const savedGuardVars = new Map(guardRamVars);
    const savedGuardBaseVars = new Map(guardBaseVars);
    const savedEpochA = epochA;
    const savedEpochD = epochD;
    const savedPromotedEpochs = snapshotPromotedEpochs();
    thenFn();
    const afterThenEpochA = epochA;
    const afterThenEpochD = epochD;
    const afterThenPromotedEpochs = snapshotPromotedEpochs();
    restoreScope(savedBindings, savedDeclared, savedGuardVars, savedGuardBaseVars);
    epochA = savedEpochA;
    epochD = savedEpochD;
    restorePromotedEpochs(savedPromotedEpochs);
    if (elseFn) {
      lines.push(`${elseIndent}} else {`);
      elseFn();
    }
    restoreScope(savedBindings, savedDeclared, undefined, savedGuardBaseVars);
    guardRamVars.clear();
    epochA = Math.max(afterThenEpochA, epochA);
    epochD = Math.max(afterThenEpochD, epochD);
    mergePromotedEpochs(afterThenPromotedEpochs);
    lines.push(`${elseIndent}}`);
  };

  const getBinding = (v: ValId): ExprBinding => {
    const b = bindings.get(v);
    let promotedFresh = true;
    if (b?.promotedDeps) {
      for (const dep of b.promotedDeps) {
        if ((promotedEpochs.get(dep.slot) ?? 0) !== dep.epoch) {
          promotedFresh = false;
          break;
        }
      }
    }
    if (
      b &&
      (!b.usesA || b.epochA === epochA) &&
      (!b.usesD || b.epochD === epochD) &&
      promotedFresh
    ) {
      return b;
    }
    if (!declaredVals.has(v)) {
      throw new Error(`Internal compiler error: unbound SSA value v${v}`);
    }
    return {
      expr: `v${v}`,
      simple: true,
      depth: 0,
      usesA: false,
      usesD: false,
      epochA: 0,
      epochD: 0,
    };
  };

  const resolveColdA = (cold: ColdExitValues | undefined): string | null => {
    if (cold?.exitConstA !== undefined && cold.exitConstA !== null) {
      return String(cold.exitConstA);
    }
    if (cold?.exitA !== undefined && cold.exitA !== null) {
      return getBinding(cold.exitA).expr;
    }
    return structured.writesA ? 'a' : null;
  };

  const resolveColdD = (cold: ColdExitValues | undefined): string | null => {
    if (cold?.exitConstD !== undefined && cold.exitConstD !== null) {
      return String(cold.exitConstD);
    }
    if (cold?.exitD !== undefined && cold.exitD !== null) {
      return getBinding(cold.exitD).expr;
    }
    return structured.writesD ? 'd' : null;
  };

  const emitExit = (
    target: ExitTarget,
    cold: ColdExitValues | undefined,
    indent: string,
    inGuardFallback = false,
    skipPromotedFlush = false,
    nodeStaticHalt = false,
    selfHaltPc?: number,
  ): void => {
    if (!skipPromotedFlush) {
      emitPromotedFlushes(indent);
    }
    const exitCode =
      inGuardFallback && reportGuardFallback
        ? BlockExitCode.GUARD_FALLBACK
        : BlockExitCode.CONTINUE;
    const exprA = resolveColdA(cold);
    const exprD = resolveColdD(cold);

    if (target.kind === 'Direct') {
      const nextPc = target.nextPc;
      const coldMonitorSlot = !inGuardFallback
        ? coldExitMonitor?.coldTargetSlots.get(nextPc)
        : undefined;
      const alwaysFlush =
        profile.illegalAccessMode !== IllegalAccessMode.IGNORE ||
        nodeStaticHalt ||
        coldMonitorSlot !== undefined;
      const needHotA = exprA !== null && (alwaysFlush || (analysis.killsA[nextPc] ?? 0) === 0);
      const needHotD = exprD !== null && (alwaysFlush || (analysis.killsD[nextPc] ?? 0) === 0);

      const coldFlushes: string[] = [];
      if (exprA !== null && !needHotA) coldFlushes.push(`state[${StateIndex.A}] = ${exprA};`);
      if (exprD !== null && !needHotD) coldFlushes.push(`state[${StateIndex.D}] = ${exprD};`);

      const budgetExpr = inlineSingleBudget
        ? `(state[${StateIndex.BUDGET}] - ${stats.singleAddCyclesCount}) | 0`
        : 'b';
      const needBLocal = inlineSingleBudget && coldFlushes.length > 0;
      if (needBLocal) {
        lines.push(`${indent}const b = ${budgetExpr};`);
      }

      if (needHotA) lines.push(`${indent}state[${StateIndex.A}] = ${exprA};`);
      if (needHotD) lines.push(`${indent}state[${StateIndex.D}] = ${exprD};`);
      if (coldFlushes.length > 0) {
        lines.push(`${indent}if (b <= 0) { ${coldFlushes.join(' ')} }`);
      }

      const targetLabel = includeComments ? labelByPc?.get(nextPc) : undefined;
      lines.push(
        `${indent}state[${StateIndex.PC}] = ${nextPc};${targetLabel ? ` // -> ${targetLabel}` : ''}`,
      );
      lines.push(`${indent}state[${StateIndex.BUDGET}] = ${needBLocal ? 'b' : budgetExpr};`);
      if (nodeStaticHalt) {
        lines.push(
          `${indent}if (state[${StateIndex.FAST_HALT_ENABLED}] !== 0) return ${BlockExitCode.SUSPECT_HALT};`,
        );
      }
      if (coldMonitorSlot !== undefined && coldExitMonitor) {
        lines.push(
          `${indent}const __ce = ((__bp[${coldMonitorSlot}] | 0) + 1) | 0; __bp[${coldMonitorSlot}] = __ce; if (__ce >= ${coldExitMonitor.checkThreshold}) return ${BlockExitCode.COLD_EXIT_CHECK};`,
        );
      }
      lines.push(`${indent}return ${exitCode};`);
      return;
    }

    if (exprA !== null) lines.push(`${indent}state[${StateIndex.A}] = ${exprA};`);
    if (exprD !== null) lines.push(`${indent}state[${StateIndex.D}] = ${exprD};`);
    const targetB = getBinding(target.targetVal);
    const indirectExitCode =
      !inGuardFallback && profileIndirectExits ? BlockExitCode.INDIRECT_PROFILE : exitCode;
    if (selfHaltPc !== undefined) {
      lines.push(`${indent}const __pc = ${wrapArg(targetB.expr, targetB.simple)} & 0x7fff;`);
      lines.push(`${indent}state[${StateIndex.PC}] = __pc;`);
      lines.push(
        `${indent}state[${StateIndex.BUDGET}] = ${inlineSingleBudget ? `(state[${StateIndex.BUDGET}] - ${stats.singleAddCyclesCount}) | 0` : 'b'};`,
      );
      lines.push(
        `${indent}return __pc === ${selfHaltPc} && state[${StateIndex.FAST_HALT_ENABLED}] !== 0 ? ${BlockExitCode.SUSPECT_HALT} : ${indirectExitCode};`,
      );
    } else {
      lines.push(
        `${indent}state[${StateIndex.PC}] = ${wrapArg(targetB.expr, targetB.simple)} & 0x7fff;`,
      );
      lines.push(
        `${indent}state[${StateIndex.BUDGET}] = ${inlineSingleBudget ? `(state[${StateIndex.BUDGET}] - ${stats.singleAddCyclesCount}) | 0` : 'b'};`,
      );
      lines.push(`${indent}return ${indirectExitCode};`);
    }
  };

  const emitFaultReturn = (
    errCode: number,
    pc: number,
    preA: ValId,
    preD: ValId,
    addrExpr: string,
    indent: string,
  ): void => {
    const flushPromoted = formatPromotedFlushInline();
    const aExpr = getBinding(preA).expr;
    const dExpr = getBinding(preD).expr;
    lines.push(
      `${indent}${flushPromoted}state[${StateIndex.A}] = ${aExpr}; state[${StateIndex.D}] = ${dExpr}; state[${StateIndex.PC}] = ${pc}; state[${StateIndex.BUDGET}] = b; state[${StateIndex.FAULT_CODE}] = ${errCode}; state[${StateIndex.FAULT_ADDR}] = ${addrExpr}; return ${BlockExitCode.FAULT};`,
    );
  };

  const emitOpsBlock = (node: Extract<StructuredNode, { kind: 'Ops' }>, indent: string): void => {
    if (includeComments && node.startPc !== undefined && node.endPc !== undefined) {
      const blkLabel = labelByPc?.get(node.startPc);
      const rangesDesc =
        node.pcRanges && node.pcRanges.length > 1
          ? node.pcRanges.map((r) => `${r.startPc}..${r.endPc - 1}`).join(', ')
          : `${node.startPc}..${node.endPc - 1}`;
      lines.push(
        `${indent}// B${node.blockId ?? 0} [PC ${rangesDesc}]${blkLabel ? ` (${blkLabel})` : ''}`,
      );
    }

    const ops = node.ops;
    const lastSetIdx: [number, number] = [-1, -1];
    const setIndicesA: number[] = [];
    const setIndicesD: number[] = [];
    const setIndicesPromoted = new Map<number, number[]>();
    const lastOpUseIdx = new Map<ValId, number>();

    const noteUse = (v: ValId, idx: number): void => {
      const prev = lastOpUseIdx.get(v) ?? -1;
      if (idx > prev) lastOpUseIdx.set(v, idx);
    };

    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (!op) continue;
      if (op.kind === 'SetLocal') {
        if (op.slot === LocalSlot.A) setIndicesA.push(i);
        else setIndicesD.push(i);
        lastSetIdx[op.slot] = i;
        noteUse(op.val, i);
      } else if (op.kind === 'SetPromoted') {
        let arr = setIndicesPromoted.get(op.slot);
        if (!arr) {
          arr = [];
          setIndicesPromoted.set(op.slot, arr);
        }
        arr.push(i);
        noteUse(op.val, i);
      } else if (op.kind === 'AluUnary') {
        noteUse(op.src, i);
      } else if (op.kind === 'AluBinary') {
        noteUse(op.lhs, i);
        noteUse(op.rhs, i);
      } else if (op.kind === 'LoadRam') {
        if (op.constAddr === null) noteUse(op.addr, i);
        if (isStopMode && op.fault && !op.pureRamGuardSafe && !op.vramGuardSafe) {
          noteUse(op.fault.preA, i);
          noteUse(op.fault.preD, i);
        }
      } else if (op.kind === 'StoreRam') {
        if (op.constAddr === null) noteUse(op.addr, i);
        noteUse(op.val, i);
        if (isStopMode && op.fault && !op.pureRamGuardSafe && !op.vramGuardSafe) {
          noteUse(op.fault.preA, i);
          noteUse(op.fault.preD, i);
        }
      } else if (op.kind === 'IllegalOpcode' && isStopMode) {
        noteUse(op.fault.preA, i);
        noteUse(op.fault.preD, i);
      } else if (op.kind === 'CheckJumpTarget') {
        if (op.constTarget === null) noteUse(op.target, i);
        if (op.condVal !== undefined) noteUse(op.condVal, i);
        if (isStopMode && op.fault) {
          noteUse(op.fault.preA, i);
          noteUse(op.fault.preD, i);
        }
      }
    }

    // Track which values are directly materialized via their trailing `SetLocal`.
    const setLocalAliasSlot = new Map<ValId, number>();
    for (const slot of [LocalSlot.A, LocalSlot.D] as const) {
      const idx = lastSetIdx[slot];
      if (idx >= 0) {
        const setOp = ops[idx];
        if (setOp?.kind === 'SetLocal') {
          const valOpUses = stats.opUseCounts.get(setOp.val) ?? 0;
          const usedLateInOps = (lastOpUseIdx.get(setOp.val) ?? -1) > idx;
          if (!usedLateInOps && valOpUses === 1) {
            setLocalAliasSlot.set(setOp.val, slot);
          }
        }
      }
    }

    const canInlineAt = (binding: ExprBinding, defIdx: number, valId: ValId): boolean => {
      if (stats.crossBlockVals.has(valId)) return false;
      if (binding.depth > 2) return false;
      const extUses = stats.externalUseCounts.get(valId) ?? 0;
      const opUses = stats.opUseCounts.get(valId) ?? 0;
      const isFinalSetLocalVal = setLocalAliasSlot.has(valId);

      const lastUse = lastOpUseIdx.get(valId) ?? -1;
      const hasConflict = (setIndices: readonly number[]): boolean => {
        for (const s of setIndices) {
          if (s <= defIdx) continue;
          if (lastUse > s) return true;
          if (extUses > 0 && !isFinalSetLocalVal) return true;
        }
        return false;
      };
      if (binding.usesA && hasConflict(setIndicesA)) return false;
      if (binding.usesD && hasConflict(setIndicesD)) return false;
      if (binding.promotedMask && binding.promotedDeps) {
        for (const dep of binding.promotedDeps) {
          if (!promotedSlotWritten.get(dep.slot)) continue;
          if (extUses > 0 && !isFinalSetLocalVal) return false;
          const setIndices = setIndicesPromoted.get(dep.slot);
          if (setIndices && hasConflict(setIndices)) return false;
        }
      }
      if (binding.simple) return true;

      return isFinalSetLocalVal ? opUses === 1 : opUses + extUses === 1;
    };

    let pendingVramWrites = 0;
    const emitPendingVramFlush = (targetIndent: string): void => {
      if (pendingVramWrites > 0) {
        lines.push(
          `${targetIndent}state[${StateIndex.VRAM_WRITES}] = (state[${StateIndex.VRAM_WRITES}] + ${pendingVramWrites}) | 0;`,
        );
      }
    };
    const flushPendingVramWrites = (): void => {
      if (pendingVramWrites > 0) {
        emitPendingVramFlush(indent);
        pendingVramWrites = 0;
      }
    };

    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (!op) continue;

      switch (op.kind) {
        case 'Const16': {
          constMap.set(op.dst, op.value);
          if (stats.hasDispatchLoop && stats.crossBlockVals.has(op.dst)) {
            lines.push(`${indent}v${op.dst} = ${op.value};`);
          }
          bindings.set(op.dst, {
            expr: String(op.value),
            simple: true,
            depth: 0,
            usesA: false,
            usesD: false,
            epochA: 0,
            epochD: 0,
          });
          break;
        }
        case 'GetLocal': {
          const name = slotVar(op.slot);
          const candidate: ExprBinding = {
            expr: name,
            simple: true,
            depth: 0,
            usesA: op.slot === LocalSlot.A,
            usesD: op.slot === LocalSlot.D,
            epochA,
            epochD,
          };
          if (canInlineAt(candidate, i, op.dst)) {
            bindings.set(op.dst, candidate);
          } else {
            emitValAssign(op.dst, name, indent);
          }
          break;
        }
        case 'GetGuardBase': {
          const gVar = guardBaseVars.get(op.ramAddr);
          if (!gVar) {
            throw new Error(`Internal compiler error: unbound guard base RAM[${op.ramAddr}]`);
          }
          const candidate: ExprBinding = {
            expr: gVar,
            simple: true,
            depth: 0,
            usesA: false,
            usesD: false,
            epochA: 0,
            epochD: 0,
          };
          if (canInlineAt(candidate, i, op.dst)) {
            bindings.set(op.dst, candidate);
          } else {
            emitValAssign(op.dst, gVar, indent);
          }
          break;
        }
        case 'GetPromoted': {
          const mVar = `__m${op.slot}`;
          const candidate: ExprBinding = {
            expr: mVar,
            simple: true,
            depth: 0,
            usesA: false,
            usesD: false,
            epochA: 0,
            epochD: 0,
            promotedMask: 1 << op.slot,
            promotedDeps: [{ slot: op.slot, epoch: promotedEpochs.get(op.slot) ?? 0 }],
          };
          if (canInlineAt(candidate, i, op.dst)) {
            bindings.set(op.dst, candidate);
          } else {
            emitValAssign(op.dst, mVar, indent);
          }
          break;
        }
        case 'SetPromoted': {
          const rhsB = getBinding(op.val);
          const targetVar = `__m${op.slot}`;
          if (rhsB.expr !== targetVar) {
            lines.push(`${indent}${targetVar} = ${rhsB.expr};`);
            promotedEpochs.set(op.slot, (promotedEpochs.get(op.slot) ?? 0) + 1);
          }
          break;
        }
        case 'SetLocal': {
          const rhsB = getBinding(op.val);
          const targetVar = slotVar(op.slot);
          if (rhsB.expr !== targetVar) {
            lines.push(`${indent}${targetVar} = ${rhsB.expr};`);
            if (op.slot === LocalSlot.A) epochA++;
            else epochD++;
          }

          if (
            i === lastSetIdx[op.slot] &&
            !constMap.has(op.val) &&
            !stats.crossBlockVals.has(op.val)
          ) {
            bindings.set(op.val, {
              expr: targetVar,
              simple: true,
              depth: 0,
              usesA: op.slot === LocalSlot.A,
              usesD: op.slot === LocalSlot.D,
              epochA,
              epochD,
            });
          }
          break;
        }
        case 'AddCycles': {
          if (!inlineSingleBudget) {
            lines.push(`${indent}b = (b - ${op.count}) | 0;`);
          }
          break;
        }
        case 'AluUnary': {
          const srcB = getBinding(op.src);
          const s = wrapArg(srcB.expr, srcB.simple);
          let expr: string;
          if (op.op === 'Not') {
            expr = `~${s}`;
          } else if (op.op === 'Neg') {
            expr = op.noWrap16 ? `(-${s}) | 0` : `(-${s} << 16) >> 16`;
          } else if (op.op === 'Inc') {
            expr = op.noWrap16 ? `(${s} + 1) | 0` : `((${s} + 1) << 16) >> 16`;
          } else {
            expr = op.noWrap16 ? `(${s} - 1) | 0` : `((${s} - 1) << 16) >> 16`;
          }

          const candidate: ExprBinding = {
            expr,
            simple: false,
            depth: srcB.depth + 1,
            usesA: srcB.usesA,
            usesD: srcB.usesD,
            epochA,
            epochD,
            ...(srcB.promotedMask ? { promotedMask: srcB.promotedMask } : {}),
            ...(srcB.promotedDeps ? { promotedDeps: srcB.promotedDeps } : {}),
          };
          if (canInlineAt(candidate, i, op.dst)) {
            bindings.set(op.dst, candidate);
          } else {
            emitValAssign(op.dst, expr, indent);
          }
          break;
        }
        case 'AluBinary': {
          const lhsB = getBinding(op.lhs);
          const rhsB = getBinding(op.rhs);
          if (fusedEq.fusedSubOps.size > 0 && fusedEq.fusedSubOps.has(op)) {
            let mutA = false;
            let mutD = false;
            let mutPromMask = 0;
            for (let j = i + 1; j < node.ops.length; j++) {
              const later = node.ops[j];
              if (!later) continue;
              if (later.kind === 'SetLocal') {
                if (later.slot === LocalSlot.A) mutA = true;
                else mutD = true;
              } else if (later.kind === 'SetPromoted') {
                mutPromMask |= 1 << later.slot;
              }
            }
            const needsSnap = (b: ExprBinding): boolean =>
              (mutA && b.usesA) ||
              (mutD && b.usesD) ||
              (mutPromMask !== 0 && ((b.promotedMask ?? 0) & mutPromMask) !== 0);
            let lhsExpr = lhsB.expr;
            let lhsSimple = lhsB.simple;
            let rhsExpr = rhsB.expr;
            let rhsSimple = rhsB.simple;
            if (needsSnap(lhsB)) {
              const tmp = `__eq${nextGuardTmp++}`;
              lines.push(`${indent}const ${tmp} = ${lhsExpr};`);
              lhsExpr = tmp;
              lhsSimple = true;
            }
            if (needsSnap(rhsB)) {
              const tmp = `__eq${nextGuardTmp++}`;
              lines.push(`${indent}const ${tmp} = ${rhsExpr};`);
              rhsExpr = tmp;
              rhsSimple = true;
            }
            fusedEqExprs ??= new Map();
            fusedEqExprs.set(op.dst, { lhsExpr, lhsSimple, rhsExpr, rhsSimple });
            break;
          }
          const l = wrapArg(lhsB.expr, lhsB.simple);
          const r = wrapArg(rhsB.expr, rhsB.simple);
          const rhsConst = constMap.get(op.rhs);
          let expr: string;

          if (op.op === 'Add') {
            if (rhsConst !== undefined && rhsConst < 0) {
              expr = op.noWrap16
                ? `(${l} - ${-rhsConst}) | 0`
                : `((${l} - ${-rhsConst}) << 16) >> 16`;
            } else {
              expr = op.noWrap16 ? `(${l} + ${r}) | 0` : `((${l} + ${r}) << 16) >> 16`;
            }
          } else if (op.op === 'Sub') {
            if (rhsConst !== undefined && rhsConst < 0) {
              expr = op.noWrap16
                ? `(${l} + ${-rhsConst}) | 0`
                : `((${l} + ${-rhsConst}) << 16) >> 16`;
            } else {
              expr = op.noWrap16 ? `(${l} - ${r}) | 0` : `((${l} - ${r}) << 16) >> 16`;
            }
          } else if (op.op === 'And') {
            expr = `${l} & ${r}`;
          } else if (op.op === 'Or') {
            expr = `${l} | ${r}`;
          } else {
            const shiftExpr = rhsConst !== undefined ? String(rhsConst & 31) : `(${r} & 31)`;
            expr = op.noWrap16 ? `${l} << ${shiftExpr}` : `((${l} << ${shiftExpr}) << 16) >> 16`;
          }

          const candidate: ExprBinding = {
            expr,
            simple: false,
            depth: Math.max(lhsB.depth, rhsB.depth) + 1,
            usesA: lhsB.usesA || rhsB.usesA,
            usesD: lhsB.usesD || rhsB.usesD,
            epochA,
            epochD,
            ...mergePromotedDeps(lhsB, rhsB),
          };
          if (canInlineAt(candidate, i, op.dst)) {
            bindings.set(op.dst, candidate);
          } else {
            emitValAssign(op.dst, expr, indent);
          }
          break;
        }
        case 'IllegalOpcode': {
          if (isStopMode) {
            flushPendingVramWrites();
            emitFaultReturn(
              ErrorCode.ILLEGAL_OPCODE,
              op.fault.pc,
              op.fault.preA,
              op.fault.preD,
              String(op.opcode),
              indent,
            );
            emitValAssign(op.dst, '0', indent);
          } else {
            if (isWarnMode) {
              lines.push(
                `${indent}state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
              );
              lines.push(
                `${indent}onWarn(${ErrorCode.ILLEGAL_OPCODE}, ${op.fault.pc}, ${op.opcode});`,
              );
            }
            emitValAssign(op.dst, '0', indent);
          }
          break;
        }
        case 'CheckJumpTarget': {
          if (
            profile.illegalAccessMode === IllegalAccessMode.IGNORE ||
            profile.allowHighBitJump ||
            (op.constTarget !== null && op.constTarget >= 0)
          ) {
            break;
          }
          const isConstNeg = op.constTarget !== null;
          const targetB = isConstNeg ? null : getBinding(op.target);
          const targetSafe = targetB ? wrapArg(targetB.expr, targetB.simple) : '';
          const targetExpr = isConstNeg
            ? String(op.constTarget & 0xffff)
            : `${targetSafe} & 0xffff`;
          const negCheck = isConstNeg ? '' : `${targetSafe} < 0`;
          const condCheck =
            op.condVal !== undefined && op.cond !== undefined
              ? formatCondExpr(getBinding(op.condVal).expr, getBinding(op.condVal).simple, op.cond)
              : '';
          const guard =
            condCheck && negCheck ? `${condCheck} && ${negCheck}` : condCheck || negCheck;

          if (isStopMode) {
            const fault = op.fault;
            if (!guard) {
              flushPendingVramWrites();
              if (fault) {
                emitFaultReturn(
                  ErrorCode.ILLEGAL_PC,
                  fault.pc,
                  fault.preA,
                  fault.preD,
                  targetExpr,
                  indent,
                );
              } else {
                lines.push(
                  `${indent}state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_PC}; return ${BlockExitCode.FAULT};`,
                );
              }
            } else {
              lines.push(`${indent}if (${guard}) {`);
              emitPendingVramFlush(`${indent}  `);
              if (fault) {
                emitFaultReturn(
                  ErrorCode.ILLEGAL_PC,
                  fault.pc,
                  fault.preA,
                  fault.preD,
                  targetExpr,
                  `${indent}  `,
                );
              } else {
                lines.push(
                  `${indent}  state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_PC}; return ${BlockExitCode.FAULT};`,
                );
              }
              lines.push(`${indent}}`);
            }
          } else if (isWarnMode) {
            if (!guard) {
              lines.push(
                `${indent}state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
              );
              lines.push(`${indent}onWarn(${ErrorCode.ILLEGAL_PC}, ${op.warnPc}, ${targetExpr});`);
            } else {
              lines.push(
                `${indent}if (${guard}) { state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0; onWarn(${ErrorCode.ILLEGAL_PC}, ${op.warnPc}, ${targetExpr}); }`,
              );
            }
          }
          break;
        }
        case 'LoadRam': {
          const c = op.constAddr;
          if (c !== null && c >= 0 && c <= HACK_KBD_ADDR) {
            const gVar = guardRamVars.get(c);
            if (gVar !== undefined) {
              if (stats.hasDispatchLoop && stats.crossBlockVals.has(op.dst)) {
                lines.push(`${indent}v${op.dst} = ${gVar};`);
              } else {
                bindings.set(op.dst, {
                  expr: gVar,
                  simple: true,
                  depth: 0,
                  usesA: false,
                  usesD: false,
                  epochA: 0,
                  epochD: 0,
                });
              }
              break;
            }
            emitValAssign(op.dst, `ram[${c}]`, indent, ramNote(c));
          } else if (c !== null) {
            if (pluginsEnabled && c > HACK_KBD_ADDR) {
              const mr = `_mr${nextMmioTmp++}`;
              lines.push(`${indent}let ${mr} = mmioRead(${c});${ramNote(c)}`);
              lines.push(`${indent}if (${mr} === ${MMIO_UNMAPPED}) {`);
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                lines.push(`${indent}  ${mr} = ram[${c & 0xffff}];`);
              } else if (isWarnMode) {
                lines.push(
                  `${indent}  state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
                );
                lines.push(
                  `${indent}  onWarn(${ErrorCode.ILLEGAL_RAM_READ}, ${op.warnPc ?? 0}, ${c});`,
                );
                lines.push(`${indent}  ${mr} = ram[${c & 0xffff}];`);
              } else {
                emitPendingVramFlush(`${indent}  `);
                if (op.fault) {
                  emitFaultReturn(
                    ErrorCode.ILLEGAL_RAM_READ,
                    op.fault.pc,
                    op.fault.preA,
                    op.fault.preD,
                    String(c),
                    `${indent}  `,
                  );
                } else {
                  lines.push(
                    `${indent}  state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_RAM_READ}; return ${BlockExitCode.FAULT};`,
                  );
                }
                lines.push(`${indent}  ${mr} = 0;`);
              }
              lines.push(`${indent}}`);
              emitValAssign(op.dst, mr, indent);
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              emitValAssign(op.dst, `ram[${c & 0xffff}]`, indent, ramNote(c & 0xffff));
            } else if (isWarnMode) {
              lines.push(
                `${indent}state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
              );
              lines.push(
                `${indent}onWarn(${ErrorCode.ILLEGAL_RAM_READ}, ${op.warnPc ?? 0}, ${c});`,
              );
              emitValAssign(op.dst, `ram[${c & 0xffff}]`, indent, ramNote(c & 0xffff));
            } else {
              flushPendingVramWrites();
              if (op.fault) {
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_READ,
                  op.fault.pc,
                  op.fault.preA,
                  op.fault.preD,
                  String(c),
                  indent,
                );
              } else {
                lines.push(
                  `${indent}state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_RAM_READ}; return ${BlockExitCode.FAULT};`,
                );
              }
              emitValAssign(op.dst, '0', indent);
            }
          } else {
            const addrB = getBinding(op.addr);
            const addrVar = addrB.expr;
            const addrSafe = wrapArg(addrVar, addrB.simple);
            if (op.pureRamGuardSafe || op.vramGuardSafe) {
              emitValAssign(op.dst, `ram[${addrVar}]`, indent);
            } else if (pluginsEnabled) {
              const mr = `_mr${nextMmioTmp++}`;
              lines.push(`${indent}let ${mr};`);
              lines.push(`${indent}if ((${addrSafe} >>> 0) > ${HACK_KBD_ADDR}) {`);
              lines.push(`${indent}  ${mr} = mmioRead(${addrVar});`);
              lines.push(`${indent}  if (${mr} === ${MMIO_UNMAPPED}) {`);
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                lines.push(`${indent}    ${mr} = ram[${addrSafe} & 0xffff];`);
              } else if (isWarnMode) {
                lines.push(
                  `${indent}    state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
                );
                lines.push(
                  `${indent}    onWarn(${ErrorCode.ILLEGAL_RAM_READ}, ${op.warnPc ?? 0}, ${addrVar});`,
                );
                lines.push(`${indent}    ${mr} = ram[${addrSafe} & 0xffff];`);
              } else {
                emitPendingVramFlush(`${indent}    `);
                if (op.fault) {
                  emitFaultReturn(
                    ErrorCode.ILLEGAL_RAM_READ,
                    op.fault.pc,
                    op.fault.preA,
                    op.fault.preD,
                    addrVar,
                    `${indent}    `,
                  );
                } else {
                  lines.push(
                    `${indent}    state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_RAM_READ}; return ${BlockExitCode.FAULT};`,
                  );
                }
                lines.push(`${indent}    ${mr} = 0;`);
              }
              lines.push(`${indent}  }`);
              lines.push(`${indent}} else {`);
              lines.push(`${indent}  ${mr} = ram[${addrVar}];`);
              lines.push(`${indent}}`);
              emitValAssign(op.dst, mr, indent);
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              emitValAssign(op.dst, `ram[${addrSafe} & 0xffff]`, indent);
            } else if (isWarnMode) {
              lines.push(
                `${indent}if ((${addrSafe} >>> 0) > ${HACK_KBD_ADDR}) { state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0; onWarn(${ErrorCode.ILLEGAL_RAM_READ}, ${op.warnPc ?? 0}, ${addrVar}); }`,
              );
              emitValAssign(op.dst, `ram[${addrSafe} & 0xffff]`, indent);
            } else {
              if (!op.fault) flushPendingVramWrites();
              lines.push(`${indent}if ((${addrSafe} >>> 0) > ${HACK_KBD_ADDR}) {`);
              if (op.fault) {
                emitPendingVramFlush(`${indent}  `);
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_READ,
                  op.fault.pc,
                  op.fault.preA,
                  op.fault.preD,
                  addrVar,
                  `${indent}  `,
                );
              }
              lines.push(`${indent}}`);
              emitValAssign(op.dst, `ram[${addrVar}]`, indent);
            }
          }
          break;
        }
        case 'StoreRam': {
          const c = op.constAddr;
          const valExpr = getBinding(op.val).expr;
          if (c !== null && c >= 0 && c < HACK_KBD_ADDR) {
            lines.push(`${indent}ram[${c}] = ${valExpr};${ramNote(c)}`);
            if (profile.countVramWrites && op.regionTag === 'VRAM_CONST') {
              pendingVramWrites++;
            }
            guardRamVars.delete(c);
          } else if (c !== null) {
            if (pluginsEnabled && c > HACK_KBD_ADDR) {
              const mw = `_mw${nextMmioTmp++}`;
              lines.push(`${indent}const ${mw} = mmioWrite(${c}, ${valExpr});${ramNote(c)}`);
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                lines.push(`${indent}if (${mw} === ${MmioWriteResult.UNMAPPED}) {`);
                lines.push(`${indent}  ram[${c & 0xffff}] = ${valExpr};`);
                lines.push(`${indent}}`);
                guardRamVars.delete(c & 0xffff);
              } else if (isWarnMode) {
                lines.push(`${indent}if (${mw} !== ${MmioWriteResult.HANDLED}) {`);
                lines.push(
                  `${indent}  state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
                );
                lines.push(
                  `${indent}  onWarn(${ErrorCode.ILLEGAL_RAM_WRITE}, ${op.warnPc ?? 0}, ${c});`,
                );
                lines.push(`${indent}}`);
              } else if (op.fault) {
                lines.push(`${indent}if (${mw} !== ${MmioWriteResult.HANDLED}) {`);
                emitPendingVramFlush(`${indent}  `);
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_WRITE,
                  op.fault.pc,
                  op.fault.preA,
                  op.fault.preD,
                  String(c),
                  `${indent}  `,
                );
                lines.push(`${indent}}`);
              }
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              lines.push(`${indent}ram[${c & 0xffff}] = ${valExpr};${ramNote(c & 0xffff)}`);
              guardRamVars.delete(c & 0xffff);
            } else if (isWarnMode) {
              lines.push(
                `${indent}state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
              );
              lines.push(
                `${indent}onWarn(${ErrorCode.ILLEGAL_RAM_WRITE}, ${op.warnPc ?? 0}, ${c});`,
              );
            } else if (op.fault) {
              flushPendingVramWrites();
              emitFaultReturn(
                ErrorCode.ILLEGAL_RAM_WRITE,
                op.fault.pc,
                op.fault.preA,
                op.fault.preD,
                String(c),
                indent,
              );
            }
          } else {
            const addrB = getBinding(op.addr);
            const addrVar = addrB.expr;
            const addrSafe = wrapArg(addrVar, addrB.simple);
            if (op.pureRamGuardSafe) {
              lines.push(`${indent}ram[${addrVar}] = ${valExpr};`);
            } else if (op.vramGuardSafe) {
              lines.push(`${indent}ram[${addrVar}] = ${valExpr};`);
              if (profile.countVramWrites) {
                pendingVramWrites++;
              }
            } else {
              guardRamVars.clear();
              if (pluginsEnabled) {
                const mw = `_mw${nextMmioTmp++}`;
                lines.push(`${indent}if ((${addrSafe} >>> 0) >= ${HACK_KBD_ADDR}) {`);
                lines.push(
                  `${indent}  const ${mw} = (${addrSafe} >>> 0) > ${HACK_KBD_ADDR} ? mmioWrite(${addrVar}, ${valExpr}) : ${MmioWriteResult.UNMAPPED};`,
                );
                if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                  lines.push(`${indent}  if (${mw} === ${MmioWriteResult.UNMAPPED}) {`);
                  lines.push(`${indent}    ram[${addrSafe} & 0xffff] = ${valExpr};`);
                  lines.push(`${indent}  }`);
                } else if (isWarnMode) {
                  lines.push(`${indent}  if (${mw} !== ${MmioWriteResult.HANDLED}) {`);
                  lines.push(
                    `${indent}    state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
                  );
                  lines.push(
                    `${indent}    onWarn(${ErrorCode.ILLEGAL_RAM_WRITE}, ${op.warnPc ?? 0}, ${addrVar});`,
                  );
                  lines.push(`${indent}  }`);
                } else {
                  lines.push(`${indent}  if (${mw} !== ${MmioWriteResult.HANDLED}) {`);
                  emitPendingVramFlush(`${indent}    `);
                  if (op.fault) {
                    emitFaultReturn(
                      ErrorCode.ILLEGAL_RAM_WRITE,
                      op.fault.pc,
                      op.fault.preA,
                      op.fault.preD,
                      addrVar,
                      `${indent}    `,
                    );
                  } else {
                    lines.push(
                      `${indent}    state[${StateIndex.FAULT_CODE}] = ${ErrorCode.ILLEGAL_RAM_WRITE}; return ${BlockExitCode.FAULT};`,
                    );
                  }
                  lines.push(`${indent}  }`);
                }
                lines.push(`${indent}} else {`);
                lines.push(`${indent}  ram[${addrVar}] = ${valExpr};`);
                if (profile.countVramWrites) {
                  lines.push(
                    `${indent}  if (${addrSafe} >= ${HACK_VRAM_START} && ${addrSafe} <= ${HACK_VRAM_END}) state[${StateIndex.VRAM_WRITES}] = (state[${StateIndex.VRAM_WRITES}] + 1) | 0;`,
                  );
                }
                lines.push(`${indent}}`);
              } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                lines.push(`${indent}ram[${addrSafe} & 0xffff] = ${valExpr};`);
                if (profile.countVramWrites) {
                  lines.push(
                    `${indent}if (${addrSafe} >= ${HACK_VRAM_START} && ${addrSafe} <= ${HACK_VRAM_END}) state[${StateIndex.VRAM_WRITES}] = (state[${StateIndex.VRAM_WRITES}] + 1) | 0;`,
                  );
                }
              } else if (isWarnMode) {
                lines.push(`${indent}if ((${addrSafe} >>> 0) >= ${HACK_KBD_ADDR}) {`);
                lines.push(
                  `${indent}  state[${StateIndex.WARNINGS}] = (state[${StateIndex.WARNINGS}] + 1) | 0;`,
                );
                lines.push(
                  `${indent}  onWarn(${ErrorCode.ILLEGAL_RAM_WRITE}, ${op.warnPc ?? 0}, ${addrVar});`,
                );
                lines.push(`${indent}} else {`);
                lines.push(`${indent}  ram[${addrVar}] = ${valExpr};`);
                if (profile.countVramWrites) {
                  lines.push(
                    `${indent}  if (${addrSafe} >= ${HACK_VRAM_START} && ${addrSafe} <= ${HACK_VRAM_END}) state[${StateIndex.VRAM_WRITES}] = (state[${StateIndex.VRAM_WRITES}] + 1) | 0;`,
                  );
                }
                lines.push(`${indent}}`);
              } else {
                if (!op.fault) flushPendingVramWrites();
                lines.push(`${indent}if ((${addrSafe} >>> 0) >= ${HACK_KBD_ADDR}) {`);
                if (op.fault) {
                  emitPendingVramFlush(`${indent}  `);
                  emitFaultReturn(
                    ErrorCode.ILLEGAL_RAM_WRITE,
                    op.fault.pc,
                    op.fault.preA,
                    op.fault.preD,
                    addrVar,
                    `${indent}  `,
                  );
                }
                lines.push(`${indent}}`);
                lines.push(`${indent}ram[${addrVar}] = ${valExpr};`);
                if (profile.countVramWrites) {
                  lines.push(
                    `${indent}if (${addrSafe} >= ${HACK_VRAM_START} && ${addrSafe} <= ${HACK_VRAM_END}) state[${StateIndex.VRAM_WRITES}] = (state[${StateIndex.VRAM_WRITES}] + 1) | 0;`,
                  );
                }
              }
            }
          }
          break;
        }
      }
    }
    flushPendingVramWrites();
  };

  const emitNode = (
    node: StructuredNode,
    indent: string,
    loopTailLabel: string | null = null,
    inGuardFallback = false,
    inStaticHaltLoop = false,
  ): void => {
    switch (node.kind) {
      case 'Seq':
        for (let idx = 0; idx < node.nodes.length; idx++) {
          const child = node.nodes[idx];
          if (child) {
            emitNode(
              child,
              indent,
              idx === node.nodes.length - 1 ? loopTailLabel : null,
              inGuardFallback,
              inStaticHaltLoop,
            );
          }
        }
        break;
      case 'Ops':
        emitOpsBlock(node, indent);
        break;
      case 'Loop': {
        const savedBindings = new Map(bindings);
        const savedDeclared = new Set(declaredVals);
        const savedGuardBaseVars = new Map(guardBaseVars);
        const loopDepth = ++currentLoopDepth;
        activeLoopDepths.set(node.label, loopDepth);
        const loopSlots: {
          readonly slot: number;
          readonly written: boolean;
          readonly addrExpr: string;
          readonly ramAddr?: number;
        }[] = [];
        if (node.promotedSlots && node.promotedSlots.length > 0) {
          for (const s of node.promotedSlots) {
            let addrExpr: string;
            let constRamAddr: number | undefined;
            if (s.kind === 'ConstRam') {
              addrExpr = String(s.ramAddr);
              constRamAddr = s.ramAddr;
            } else {
              const gVar = guardBaseVars.get(s.ramAddr);
              if (!gVar) {
                throw new Error(`Internal compiler error: unbound guard base RAM[${s.ramAddr}]`);
              }
              if (s.offset === 0) {
                addrExpr = gVar;
              } else {
                const aVar = `__a${s.slot}`;
                const offExpr = s.offset > 0 ? `${gVar} + ${s.offset}` : `${gVar} - ${-s.offset}`;
                lines.push(`${indent}const ${aVar} = (${offExpr}) | 0;`);
                addrExpr = aVar;
              }
            }
            lines.push(
              `${indent}${s.written ? 'let' : 'const'} __m${s.slot} = ram[${addrExpr}];${constRamAddr !== undefined ? ramNote(constRamAddr) : ''}`,
            );
            promotedSlotWritten.set(s.slot, s.written);
            loopSlots.push({
              slot: s.slot,
              written: s.written,
              addrExpr,
              ...(constRamAddr !== undefined ? { ramAddr: constRamAddr } : {}),
            });
          }
          activePromotedLoops.push({ label: node.label, depth: loopDepth, slots: loopSlots });
        }
        guardRamVars.clear();
        lines.push(`${indent}${node.label}: for (;;) {`);
        emitNode(node.body, `${indent}  `, node.label, inGuardFallback, node.staticHalt === true);
        lines.push(`${indent}}`);
        if (loopSlots.length > 0) {
          activePromotedLoops.pop();
          for (const s of loopSlots) {
            promotedSlotWritten.delete(s.slot);
            promotedEpochs.set(s.slot, (promotedEpochs.get(s.slot) ?? 0) + 1);
          }
        }
        activeLoopDepths.delete(node.label);
        currentLoopDepth--;
        restoreScope(savedBindings, savedDeclared, undefined, savedGuardBaseVars);
        guardRamVars.clear();
        epochA++;
        epochD++;
        break;
      }
      case 'If': {
        const elseBranch = node.elseBranch;
        const armSlots = hotProfile?.ifArmSlots.get(node);
        lines.push(`${indent}if (${formatCondForNode(node)}) {`);
        emitBranchedPair(
          () => {
            if (armSlots) {
              lines.push(
                `${indent}  __bp[${armSlots.thenSlot}] = (__bp[${armSlots.thenSlot}] + 1) | 0;`,
              );
            }
            emitNode(node.thenBranch, `${indent}  `, null, inGuardFallback);
          },
          elseBranch
            ? () => {
                if (armSlots) {
                  lines.push(
                    `${indent}  __bp[${armSlots.elseSlot}] = (__bp[${armSlots.elseSlot}] + 1) | 0;`,
                  );
                }
                emitNode(elseBranch, `${indent}  `, null, inGuardFallback);
              }
            : armSlots
              ? () => {
                  lines.push(
                    `${indent}  __bp[${armSlots.elseSlot}] = (__bp[${armSlots.elseSlot}] + 1) | 0;`,
                  );
                }
              : null,
          indent,
        );
        break;
      }
      case 'SelectIf': {
        const writtenLocals = new Set<number>();
        const writtenPromoted = new Set<number>();
        for (const a of node.assigns) {
          if (a.target.kind === 'Local') writtenLocals.add(a.target.slot);
          else writtenPromoted.add(a.target.slot);
        }
        let writtenPromotedMask = 0;
        for (const slot of writtenPromoted) writtenPromotedMask |= 1 << slot;
        const writesA = writtenLocals.has(LocalSlot.A);
        const writesD = writtenLocals.has(LocalSlot.D);
        const needsSnapshot = (b: ExprBinding, ownTargetVar: string): boolean => {
          if (node.assigns.length <= 1 || b.expr === ownTargetVar) return false;
          if (writesA && b.usesA) return true;
          if (writesD && b.usesD) return true;
          return writtenPromotedMask !== 0 && ((b.promotedMask ?? 0) & writtenPromotedMask) !== 0;
        };

        const emitPureOps = (ops: readonly (typeof node.thenOps)[number][]): void => {
          for (const op of ops) {
            switch (op.kind) {
              case 'Const16':
                constMap.set(op.dst, op.value);
                if (stats.hasDispatchLoop && stats.crossBlockVals.has(op.dst)) {
                  lines.push(`${indent}v${op.dst} = ${op.value};`);
                }
                bindings.set(op.dst, {
                  expr: String(op.value),
                  simple: true,
                  depth: 0,
                  usesA: false,
                  usesD: false,
                  epochA: 0,
                  epochD: 0,
                });
                break;
              case 'GetLocal': {
                const name = slotVar(op.slot);
                if (writtenLocals.has(op.slot)) {
                  emitValAssign(op.dst, name, indent);
                } else {
                  bindings.set(op.dst, {
                    expr: name,
                    simple: true,
                    depth: 0,
                    usesA: op.slot === LocalSlot.A,
                    usesD: op.slot === LocalSlot.D,
                    epochA,
                    epochD,
                  });
                }
                break;
              }
              case 'GetGuardBase': {
                const gVar = guardBaseVars.get(op.ramAddr);
                if (!gVar) {
                  throw new Error(`Internal compiler error: unbound guard base RAM[${op.ramAddr}]`);
                }
                bindings.set(op.dst, {
                  expr: gVar,
                  simple: true,
                  depth: 0,
                  usesA: false,
                  usesD: false,
                  epochA: 0,
                  epochD: 0,
                });
                break;
              }
              case 'GetPromoted': {
                const mVar = `__m${op.slot}`;
                if (writtenPromoted.has(op.slot)) {
                  emitValAssign(op.dst, mVar, indent);
                } else {
                  bindings.set(op.dst, {
                    expr: mVar,
                    simple: true,
                    depth: 0,
                    usesA: false,
                    usesD: false,
                    epochA: 0,
                    epochD: 0,
                    promotedMask: 1 << op.slot,
                    promotedDeps: [{ slot: op.slot, epoch: promotedEpochs.get(op.slot) ?? 0 }],
                  });
                }
                break;
              }
              case 'AluUnary': {
                const srcB = getBinding(op.src);
                const s = wrapArg(srcB.expr, srcB.simple);
                let expr: string;
                if (op.op === 'Not') {
                  expr = `~${s}`;
                } else if (op.op === 'Neg') {
                  expr = op.noWrap16 ? `(-${s}) | 0` : `(-${s} << 16) >> 16`;
                } else if (op.op === 'Inc') {
                  expr = op.noWrap16 ? `(${s} + 1) | 0` : `((${s} + 1) << 16) >> 16`;
                } else {
                  expr = op.noWrap16 ? `(${s} - 1) | 0` : `((${s} - 1) << 16) >> 16`;
                }
                emitValAssign(op.dst, expr, indent);
                break;
              }
              case 'AluBinary': {
                const lhsB = getBinding(op.lhs);
                const rhsB = getBinding(op.rhs);
                const l = wrapArg(lhsB.expr, lhsB.simple);
                const r = wrapArg(rhsB.expr, rhsB.simple);
                const rhsConst = constMap.get(op.rhs);
                let expr: string;
                if (op.op === 'Add') {
                  if (rhsConst !== undefined && rhsConst < 0) {
                    expr = op.noWrap16
                      ? `(${l} - ${-rhsConst}) | 0`
                      : `((${l} - ${-rhsConst}) << 16) >> 16`;
                  } else {
                    expr = op.noWrap16 ? `(${l} + ${r}) | 0` : `((${l} + ${r}) << 16) >> 16`;
                  }
                } else if (op.op === 'Sub') {
                  if (rhsConst !== undefined && rhsConst < 0) {
                    expr = op.noWrap16
                      ? `(${l} + ${-rhsConst}) | 0`
                      : `((${l} + ${-rhsConst}) << 16) >> 16`;
                  } else {
                    expr = op.noWrap16 ? `(${l} - ${r}) | 0` : `((${l} - ${r}) << 16) >> 16`;
                  }
                } else if (op.op === 'And') {
                  expr = `${l} & ${r}`;
                } else if (op.op === 'Or') {
                  expr = `${l} | ${r}`;
                } else {
                  const shiftExpr = rhsConst !== undefined ? String(rhsConst & 31) : `(${r} & 31)`;
                  expr = op.noWrap16
                    ? `${l} << ${shiftExpr}`
                    : `((${l} << ${shiftExpr}) << 16) >> 16`;
                }
                emitValAssign(op.dst, expr, indent);
                break;
              }
              default:
                throw new Error(`Internal JS compiler error: impure op ${op.kind} in SelectIf`);
            }
          }
        };

        emitPureOps(node.thenOps);
        emitPureOps(node.elseOps);

        const condExpr = formatCondForNode(node);
        const diffCycles = node.thenCycles !== node.elseCycles;
        const selectCount = node.assigns.length + (diffCycles ? 1 : 0);

        const resolved = node.assigns.map((a) => {
          const targetVar =
            a.target.kind === 'Local' ? slotVar(a.target.slot) : `__m${a.target.slot}`;
          const tBind = a.thenVal !== null ? getBinding(a.thenVal) : null;
          const eBind = a.elseVal !== null ? getBinding(a.elseVal) : null;
          let tExpr = tBind ? tBind.expr : targetVar;
          let eExpr = eBind ? eBind.expr : targetVar;
          if (tBind && needsSnapshot(tBind, targetVar)) {
            const tmp = `__sv${nextGuardTmp++}`;
            lines.push(`${indent}const ${tmp} = ${tExpr};`);
            tExpr = tmp;
          }
          if (eBind && needsSnapshot(eBind, targetVar)) {
            const tmp = `__sv${nextGuardTmp++}`;
            lines.push(`${indent}const ${tmp} = ${eExpr};`);
            eExpr = tmp;
          }
          return { a, targetVar, tExpr, eExpr };
        });

        let cRef = condExpr;
        if (selectCount > 1) {
          cRef = `__c${nextGuardTmp++}`;
          lines.push(`${indent}const ${cRef} = ${condExpr};`);
        }

        for (const { a, targetVar, tExpr, eExpr } of resolved) {
          if (tExpr !== eExpr) {
            lines.push(`${indent}${targetVar} = ${cRef} ? ${tExpr} : ${eExpr};`);
          } else if (tExpr !== targetVar) {
            lines.push(`${indent}${targetVar} = ${tExpr};`);
          }
          if (a.target.kind === 'Local') {
            if (a.target.slot === LocalSlot.A) epochA++;
            else epochD++;
          } else {
            promotedEpochs.set(a.target.slot, (promotedEpochs.get(a.target.slot) ?? 0) + 1);
          }
        }

        if (diffCycles) {
          lines.push(`${indent}b = (b - (${cRef} ? ${node.thenCycles} : ${node.elseCycles})) | 0;`);
        } else if (node.thenCycles > 0) {
          lines.push(`${indent}b = (b - ${node.thenCycles}) | 0;`);
        }
        break;
      }
      case 'Guard': {
        const rangeVars = new Map<number, string>();
        for (const chk of node.checks) {
          if (chk.kind === 'Range') {
            const gVar = `__g${nextGuardTmp++}`;
            rangeVars.set(chk.ramAddr, gVar);
            lines.push(`${indent}const ${gVar} = ram[${chk.ramAddr}];${ramNote(chk.ramAddr)}`);
          }
        }
        const conds = node.checks.map((chk) => {
          if (chk.kind === 'RegEq') {
            return `${slotVar(chk.slot)} === ${chk.expectedValue}`;
          }
          if (chk.kind === 'Eq') {
            return `ram[${chk.ramAddr}] === ${chk.expectedValue}`;
          }
          if (chk.kind === 'Disjoint') {
            const gA = rangeVars.get(chk.ramAddrA) ?? `ram[${chk.ramAddrA}]`;
            const gB = rangeVars.get(chk.ramAddrB) ?? `ram[${chk.ramAddrB}]`;
            const lo = chk.minOffB - chk.maxOffA;
            const width = chk.maxOffB - chk.minOffA - lo;
            const diffExpr =
              lo === 0
                ? `${gA} - ${gB}`
                : lo > 0
                  ? `${gA} - ${gB} - ${lo}`
                  : `${gA} - ${gB} + ${-lo}`;
            return `(((${diffExpr}) >>> 0) > ${width})`;
          }
          const gVar = rangeVars.get(chk.ramAddr) ?? `ram[${chk.ramAddr}]`;
          return `${gVar} >= ${chk.minInclusive} && ${gVar} < ${chk.maxExclusive}`;
        });
        lines.push(`${indent}if (${conds.join(' && ')}) {`);
        emitBranchedPair(
          () => {
            for (const [ramAddr, gVar] of rangeVars) {
              guardRamVars.set(ramAddr, gVar);
              guardBaseVars.set(ramAddr, gVar);
            }
            emitNode(node.fastBranch, `${indent}  `, loopTailLabel, false);
          },
          () => {
            emitNode(node.fallbackBranch, `${indent}  `, loopTailLabel, true);
          },
          indent,
        );
        break;
      }
      case 'SwitchPc': {
        const targetB = getBinding(node.targetVal);
        const tVar = `__t${nextGuardTmp++}`;
        lines.push(`${indent}const ${tVar} = ${wrapArg(targetB.expr, targetB.simple)} & 0x7fff;`);
        const savedBindings = new Map(bindings);
        const savedDeclared = new Set(declaredVals);
        const savedGuardVars = new Map(guardRamVars);
        const savedGuardBaseVars = new Map(guardBaseVars);
        const savedEpochA = epochA;
        const savedEpochD = epochD;
        const savedPromotedEpochs = snapshotPromotedEpochs();
        let maxEpochA = epochA;
        let maxEpochD = epochD;
        let maxPromotedEpochs: Map<number, number> | null = savedPromotedEpochs
          ? new Map(savedPromotedEpochs)
          : null;

        const recordBranchEpochs = (): void => {
          if (epochA > maxEpochA) maxEpochA = epochA;
          if (epochD > maxEpochD) maxEpochD = epochD;
          if (promotedEpochs.size > 0) {
            maxPromotedEpochs ??= new Map();
            for (const [k, v] of promotedEpochs) {
              const cur = maxPromotedEpochs.get(k) ?? 0;
              if (v > cur) maxPromotedEpochs.set(k, v);
            }
          }
        };

        for (let idx = 0; idx < node.cases.length; idx++) {
          const c = node.cases[idx];
          if (!c) continue;
          const kw = idx === 0 ? 'if' : '} else if';
          lines.push(`${indent}${kw} (${tVar} === ${c.targetPc}) {`);
          restoreScope(savedBindings, savedDeclared, savedGuardVars, savedGuardBaseVars);
          epochA = savedEpochA;
          epochD = savedEpochD;
          restorePromotedEpochs(savedPromotedEpochs);
          emitNode(c.branch, `${indent}  `, loopTailLabel, inGuardFallback);
          recordBranchEpochs();
        }
        lines.push(`${indent}} else {`);
        restoreScope(savedBindings, savedDeclared, savedGuardVars, savedGuardBaseVars);
        epochA = savedEpochA;
        epochD = savedEpochD;
        restorePromotedEpochs(savedPromotedEpochs);
        emitNode(node.fallbackBranch, `${indent}  `, loopTailLabel, true);
        recordBranchEpochs();
        lines.push(`${indent}}`);
        restoreScope(savedBindings, savedDeclared, undefined, savedGuardBaseVars);
        guardRamVars.clear();
        epochA = maxEpochA;
        epochD = maxEpochD;
        restorePromotedEpochs(maxPromotedEpochs);
        break;
      }
      case 'Br':
        if (node.label !== loopTailLabel) {
          emitPromotedFlushes(indent, node.label, false);
          lines.push(`${indent}continue ${node.label};`);
        }
        break;
      case 'Break':
        emitPromotedFlushes(indent, node.label, true);
        lines.push(`${indent}break ${node.label};`);
        break;
      case 'SetDispatch':
        lines.push(`${indent}__bb = ${node.targetBlock};`);
        break;
      case 'Safepoint': {
        const budgetExit =
          inGuardFallback && reportGuardFallback
            ? BlockExitCode.GUARD_FALLBACK
            : BlockExitCode.CONTINUE;
        const flushPromoted = formatPromotedFlushInline();
        const exprA = resolveColdA(node.coldExit);
        const exprD = resolveColdD(node.coldExit);
        const flushA = exprA !== null ? `state[${StateIndex.A}] = ${exprA}; ` : '';
        const flushD = exprD !== null ? `state[${StateIndex.D}] = ${exprD}; ` : '';
        if (inStaticHaltLoop) {
          lines.push(
            `${indent}if (state[${StateIndex.FAST_HALT_ENABLED}] !== 0) { ${flushPromoted}${flushA}${flushD}state[${StateIndex.PC}] = ${node.resumePc}; state[${StateIndex.BUDGET}] = b; return ${BlockExitCode.SUSPECT_HALT}; }`,
          );
        }
        lines.push(
          `${indent}if (b <= 0) { ${flushPromoted}${flushA}${flushD}state[${StateIndex.PC}] = ${node.resumePc}; state[${StateIndex.BUDGET}] = b; return ${budgetExit}; }`,
        );
        break;
      }
      case 'Exit':
        emitExit(
          node.target,
          node.coldExit,
          indent,
          inGuardFallback,
          false,
          node.staticHalt === true,
          node.selfHaltPc,
        );
        break;
      case 'ExitCond': {
        emitPromotedFlushes(indent);
        lines.push(`${indent}if (${formatCondForNode(node)}) {`);
        emitExit(node.trueTarget, node.coldExit, `${indent}  `, inGuardFallback, true);
        lines.push(`${indent}} else {`);
        emitExit(node.falseTarget, node.coldExit, `${indent}  `, inGuardFallback, true);
        lines.push(`${indent}}`);
        break;
      }
      case 'DispatchLoop': {
        const savedBindings = new Map(bindings);
        const savedDeclared = new Set(declaredVals);
        const savedGuardBaseVars = new Map(guardBaseVars);
        const savedEpochA = epochA;
        const savedEpochD = epochD;
        const savedPromotedEpochs = snapshotPromotedEpochs();
        let maxPromotedEpochs: Map<number, number> | null = savedPromotedEpochs
          ? new Map(savedPromotedEpochs)
          : null;
        guardRamVars.clear();
        lines.push(`${indent}${node.label}: for (;;) {`);
        lines.push(`${indent}  switch (__bb) {`);
        for (const c of node.cases) {
          restoreScope(savedBindings, savedDeclared, undefined, savedGuardBaseVars);
          guardRamVars.clear();
          epochA = savedEpochA;
          epochD = savedEpochD;
          restorePromotedEpochs(savedPromotedEpochs);
          lines.push(`${indent}    case ${c.blockId}: {`);
          emitNode(c.body, `${indent}      `, null, inGuardFallback);
          lines.push(`${indent}    }`);
          if (promotedEpochs.size > 0) {
            maxPromotedEpochs ??= new Map();
            for (const [k, v] of promotedEpochs) {
              const cur = maxPromotedEpochs.get(k) ?? 0;
              if (v > cur) maxPromotedEpochs.set(k, v);
            }
          }
        }
        lines.push(
          `${indent}    default: return ${inGuardFallback ? BlockExitCode.GUARD_FALLBACK : BlockExitCode.CONTINUE};`,
        );
        lines.push(`${indent}  }`);
        lines.push(`${indent}}`);
        restoreScope(savedBindings, savedDeclared, undefined, savedGuardBaseVars);
        guardRamVars.clear();
        epochA++;
        epochD++;
        restorePromotedEpochs(maxPromotedEpochs);
        break;
      }
    }
  };

  emitNode(structured.body, '');
  const source = lines.join('\n');
  return {
    fn: compileBlockFunction(source, onWarn, mmioRead, mmioWrite, branchProfileCounters),
    source,
  };
}
