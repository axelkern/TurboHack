/**
 * Purpose: Step 2 WebAssembly binary emitter lowering target-agnostic `StructuredRegion` trees
 * (`Ignore`, `Warn`, `Stop`, and modular MMIO plugin profiles) into batched multi-region WASM
 * modules, a table miss stub, and a tail-call or loop/call_indirect dispatcher sharing zero-copy
 * linear memory with the engine.
 * Public API: WasmExitTag, WasmExitTagValue, WasmEmitOptions, WasmRegionBatchItem,
 * WasmBatchOptions, emitWasmMissStubModule(), emitWasmDispatchModule(), emitWasmRegionBatch().
 * Usage: const bytes = emitWasmRegionBatch(items, { isSharedMemory, useTailCalls });
 */

import {
  BRANCH_PROFILE_OFFSET,
  ErrorCode,
  IllegalAccessMode,
  INITIAL_WASM_PAGES,
  MAX_ROM_WORDS,
  MAX_WASM_PAGES,
  RAM_OFFSET,
  WASM_SCRATCH_A,
  WASM_SCRATCH_BUDGET,
  WASM_SCRATCH_D,
  WASM_SCRATCH_FAST_HALT,
  WASM_SCRATCH_FAULT_ADDR,
  WASM_SCRATCH_FAULT_CODE,
  WASM_SCRATCH_SOURCE_PC,
  WASM_SCRATCH_VRAM_WRITES,
  WASM_SCRATCH_WARNINGS,
} from '../../engine/memory/memoryLayout.js';
import { MMIO_UNMAPPED, MmioWriteResult } from '../../engine/plugins/types.js';
import { HACK_KBD_ADDR, HACK_VRAM_END, HACK_VRAM_START } from '../../platforms/hack/isa.js';
import { LocalSlot, type BranchCond, type ExitTarget, type ValId } from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import {
  BRANCH_PROFILE_SAMPLES,
  type ColdExitMonitorConfig,
  type HotProfileEmitConfig,
} from '../runtimeUtils.js';
import type {
  ColdExitValues,
  GuardCheck,
  StructuredNode,
  StructuredRegion,
} from '../structurer/structuredIr.js';
import { collectFusedEqSubs, type FusedEqSubs } from '../structurer/wrapElision.js';
import {
  encodeActiveElemSegment,
  encodeFuncExport,
  encodeFuncImport,
  encodeFuncType,
  encodeFunctionBody,
  encodeMemoryImport,
  encodeSection,
  encodeTableImport,
  encodeVec,
  encodeWasmModule,
  WasmCodeWriter,
  WasmOp,
  WasmSectionId,
  WasmValType,
} from './wasmEncoder.js';

/** High 16-bit exit tag packed into `(tag << 16) | (pc & 0x7fff)` by compiled WASM regions. */
export const WasmExitTag = {
  CONTINUE: 0,
  COMPILE_MISS: 1,
  GUARD_FALLBACK: 2,
  INDIRECT_PROFILE: 3,
  SUSPECT_HALT: 4,
  CHAIN: 5,
  FAULT: 6,
  BRANCH_PROFILE: 7,
  COLD_EXIT_CHECK: 8,
} as const;
export type WasmExitTagValue = (typeof WasmExitTag)[keyof typeof WasmExitTag];

/** Per-region profiling and fallback emission options for WASM code generation. */
export interface WasmEmitOptions {
  readonly profileIndirectExits?: boolean;
  readonly reportGuardFallback?: boolean;
  readonly hotProfile?: HotProfileEmitConfig;
  readonly coldExitMonitor?: ColdExitMonitorConfig;
}

/** One region entry compiled into a batched multi-region WASM module. */
export interface WasmRegionBatchItem {
  readonly entryPc: number;
  readonly structured: StructuredRegion;
  readonly profile: CompileProfile;
  readonly emitOptions?: WasmEmitOptions;
}

/** Target memory and tail-call dispatch configuration for emitted WASM modules. */
export interface WasmBatchOptions {
  readonly isSharedMemory: boolean;
  readonly useTailCalls: boolean;
  readonly enableDirectCalls?: boolean;
  readonly enableStackForwarding?: boolean;
  readonly outOfLineGuardFallback?: boolean;
  readonly killsA?: Uint8Array;
  readonly killsD?: Uint8Array;
}

// Fixed parameter local indices matching Type 0: (pc, a, d, budget) -> (tagPc, a, d, remBudget).
const LOCAL_PC = 0;
const LOCAL_A = 1;
const LOCAL_D = 2;
const LOCAL_BUDGET = 3;
const FIRST_EXTRA_LOCAL = 4;

const REGION_FUNC_TYPE = encodeFuncType(
  [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
  [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
);

const DISPATCH_FUNC_TYPE = encodeFuncType(
  [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
  [WasmValType.I32],
);

const ON_WARN_FUNC_TYPE = encodeFuncType([WasmValType.I32, WasmValType.I32, WasmValType.I32], []);
const MMIO_READ_FUNC_TYPE = encodeFuncType([WasmValType.I32], [WasmValType.I32]);
const MMIO_WRITE_FUNC_TYPE = encodeFuncType([WasmValType.I32, WasmValType.I32], [WasmValType.I32]);

interface WasmBatchImportIndices {
  readonly onWarnFuncIdx: number;
  readonly mmioReadFuncIdx: number;
  readonly mmioWriteFuncIdx: number;
}

const VRAM_SPAN = HACK_VRAM_END - HACK_VRAM_START;

/**
 * Emits the minimal miss-stub module exported as `"m"`, filling all uncompiled table slots.
 */
export function emitWasmMissStubModule(): Uint8Array {
  const typeSec = encodeSection(WasmSectionId.TYPE, encodeVec([REGION_FUNC_TYPE]));
  const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0]));
  const exportSec = encodeSection(WasmSectionId.EXPORT, encodeVec([encodeFuncExport('m', 0)]));

  const code = new WasmCodeWriter(24);
  code.localGet(LOCAL_PC);
  code.i32Const(WasmExitTag.COMPILE_MISS << 16);
  code.op(WasmOp.I32_OR);
  code.localGet(LOCAL_A);
  code.localGet(LOCAL_D);
  code.localGet(LOCAL_BUDGET);
  code.end();

  const codeSec = encodeSection(
    WasmSectionId.CODE,
    encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
  );
  return encodeWasmModule([typeSec, funcSec, exportSec, codeSec]);
}

/**
 * Emits the WASM entry dispatcher module exported as `"d"`.
 * When `useTailCalls` is `false`, loops on `WasmExitTag.CHAIN` via `call_indirect`.
 */
export function emitWasmDispatchModule(isSharedMemory: boolean, useTailCalls: boolean): Uint8Array {
  const typeSec = encodeSection(
    WasmSectionId.TYPE,
    encodeVec([REGION_FUNC_TYPE, DISPATCH_FUNC_TYPE]),
  );
  const importSec = encodeSection(
    WasmSectionId.IMPORT,
    encodeVec([
      encodeMemoryImport('env', 'mem', INITIAL_WASM_PAGES, MAX_WASM_PAGES, isSharedMemory),
      encodeTableImport('env', 'tbl', MAX_ROM_WORDS),
    ]),
  );
  const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 1]));
  const exportSec = encodeSection(WasmSectionId.EXPORT, encodeVec([encodeFuncExport('d', 0)]));

  const localTagPc = 4;
  const code = new WasmCodeWriter(96);

  if (!useTailCalls) {
    code.loop();
  }

  code.localGet(LOCAL_PC);
  code.localGet(LOCAL_A);
  code.localGet(LOCAL_D);
  code.localGet(LOCAL_BUDGET);
  code.localGet(LOCAL_PC);
  code.callIndirect(0, 0);
  // Stack order: (tagPc, a, d, remBudget) with remBudget on top.
  code.localSet(LOCAL_BUDGET);
  code.localSet(LOCAL_D);
  code.localSet(LOCAL_A);
  code.localSet(localTagPc);

  if (!useTailCalls) {
    code.localGet(localTagPc);
    code.i32Const(16);
    code.op(WasmOp.I32_SHR_U);
    code.i32Const(WasmExitTag.CHAIN);
    code.op(WasmOp.I32_EQ);
    code.ifVoid();
    code.localGet(localTagPc);
    code.i32Const(0x7fff);
    code.op(WasmOp.I32_AND);
    code.localSet(LOCAL_PC);
    code.br(1); // continue outer loop
    code.end();
    code.end();
  }

  code.i32Const(0);
  code.localGet(LOCAL_A);
  code.i32Store(WASM_SCRATCH_A);
  code.i32Const(0);
  code.localGet(LOCAL_D);
  code.i32Store(WASM_SCRATCH_D);
  code.i32Const(0);
  code.localGet(LOCAL_BUDGET);
  code.i32Store(WASM_SCRATCH_BUDGET);
  code.localGet(localTagPc);
  code.end();

  const codeSec = encodeSection(
    WasmSectionId.CODE,
    encodeVec([encodeFunctionBody(1, code.toUint8Array())]),
  );
  return encodeWasmModule([typeSec, importSec, funcSec, exportSec, codeSec]);
}

interface WasmTreeAnalysis {
  readonly opUseCounts: Map<ValId, number>;
  readonly externalUseCounts: Map<ValId, number>;
  readonly crossBlockVals: Set<ValId>;
  readonly totalAddCycles: number;
  readonly singleAddCyclesCount: number;
  readonly opsBlockCount: number;
  readonly hasDispatchLoop: boolean;
  readonly fusedEq: FusedEqSubs;
}

function collectWasmTreeAnalysis(
  root: StructuredNode,
  profile: CompileProfile,
  precomputedFusedEq?: FusedEqSubs,
): WasmTreeAnalysis {
  const fusedEq = precomputedFusedEq ?? collectFusedEqSubs(root);
  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const opUseCounts = new Map<ValId, number>();
  const externalUseCounts = new Map<ValId, number>();
  const crossBlockVals = new Set<ValId>();
  let totalAddCycles = 0;
  let singleAddCyclesCount = 0;
  let opsBlockCount = 0;
  let hasDispatchLoop = false;
  let lastOpsDefs = new Set<ValId>();

  const bumpOp = (v: ValId): void => {
    opUseCounts.set(v, (opUseCounts.get(v) ?? 0) + 1);
  };
  const bumpExt = (v: ValId): void => {
    externalUseCounts.set(v, (externalUseCounts.get(v) ?? 0) + 1);
    if (!lastOpsDefs.has(v)) {
      crossBlockVals.add(v);
    }
  };
  const bumpCold = (cold: ColdExitValues | undefined): void => {
    if (!cold) return;
    if (cold.exitA !== undefined && cold.exitA !== null) bumpExt(cold.exitA);
    if (cold.exitD !== undefined && cold.exitD !== null) bumpExt(cold.exitD);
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
        const fastStats = collectWasmTreeAnalysis(node.fastBranch, profile, fusedEq);
        const fallbackStats = collectWasmTreeAnalysis(node.fallbackBranch, profile, fusedEq);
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
              if (fusedEq.fusedSubOps.size > 0 && fusedEq.fusedSubOps.has(op)) {
                // Prevent stack-forwarding operands into a skipped fused Sub op.
                bumpExt(op.lhs);
                bumpExt(op.rhs);
              } else {
                noteOpUse(op.lhs);
                noteOpUse(op.rhs);
              }
              localDefs.add(op.dst);
              break;
            case 'LoadRam': {
              const guardSafe = op.pureRamGuardSafe === true || op.vramGuardSafe === true;
              if (op.constAddr === null) {
                noteOpUse(op.addr);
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
    fusedEq,
  };
}

function collectUsedGuardBases(root: StructuredNode): Set<number> {
  const used = new Set<number>();
  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        if (node.promotedSlots) {
          for (const s of node.promotedSlots) {
            if (s.kind === 'GuardedOffset') {
              used.add(s.ramAddr);
            }
          }
        }
        walk(node.body);
        break;
      case 'If':
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        break;
      case 'Guard':
        walk(node.fastBranch);
        walk(node.fallbackBranch);
        break;
      case 'SwitchPc':
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of node.ops) {
          if (op.kind === 'GetGuardBase') {
            used.add(op.ramAddr);
          }
        }
        break;
      default:
        break;
    }
  };
  walk(root);
  return used;
}

interface GuardPtrOrigin {
  readonly ramAddr: number;
  readonly offset: number;
}

interface GuardRangeBound {
  readonly minInclusive: number;
  readonly maxExclusive: number;
}

function tryComputeGuardPtrOffset(
  baseVal: ValId,
  delta: number,
  ptrOrigins: ReadonlyMap<ValId, GuardPtrOrigin>,
  rangeBounds: ReadonlyMap<number, GuardRangeBound>,
  byteBaseLocals: ReadonlyMap<number, number>,
): GuardPtrOrigin | null {
  const orig = ptrOrigins.get(baseVal);
  if (!orig) return null;
  if (!byteBaseLocals.has(orig.ramAddr)) return null;
  const bounds = rangeBounds.get(orig.ramAddr);
  if (!bounds || bounds.maxExclusive <= bounds.minInclusive) return null;
  const nextOff = orig.offset + delta;
  if (RAM_OFFSET + nextOff * 2 < 0) return null;
  // Prove no signed 16-bit wraparound across the entire guarded interval.
  if (bounds.minInclusive + nextOff < 0 || bounds.maxExclusive - 1 + nextOff > 32767) {
    return null;
  }
  return { ramAddr: orig.ramAddr, offset: nextOff };
}

interface ControlFrame {
  readonly kind: 'block' | 'loop' | 'if';
  readonly breakLabel?: string;
  readonly continueLabel?: string;
}

interface PromotedLocalInfo {
  readonly slot: number;
  readonly written: boolean;
  readonly valLocal: number;
  readonly isConstAddr: boolean;
  readonly useByteBase: boolean;
  readonly addrOrOffset: number;
  readonly addrLocal: number;
}

interface ActivePromotedLoop {
  readonly label: string;
  readonly depth: number;
  readonly slots: readonly PromotedLocalInfo[];
}

function hasLoopNode(node: StructuredNode): boolean {
  switch (node.kind) {
    case 'Loop':
    case 'DispatchLoop':
      return true;
    case 'Seq':
      for (const child of node.nodes) {
        if (hasLoopNode(child)) return true;
      }
      return false;
    case 'If':
      return (
        hasLoopNode(node.thenBranch) || (node.elseBranch ? hasLoopNode(node.elseBranch) : false)
      );
    case 'Guard':
      return hasLoopNode(node.fastBranch) || hasLoopNode(node.fallbackBranch);
    case 'SwitchPc':
      for (const c of node.cases) {
        if (hasLoopNode(c.branch)) return true;
      }
      return hasLoopNode(node.fallbackBranch);
    default:
      return false;
  }
}

function emitRegionBody(
  item: WasmRegionBatchItem,
  useTailCalls: boolean,
  importIndices: WasmBatchImportIndices,
  directTargetFuncIdx: ReadonlyMap<number, number> | null,
  enableStackForwarding: boolean,
  killsA?: Uint8Array,
  killsD?: Uint8Array,
  topGuardFallbackFuncIdx = -1,
  bodyOverride?: StructuredNode,
  initialInGuardFallback = false,
  suppressHotProfile = false,
): Uint8Array {
  const { entryPc, structured, profile, emitOptions } = item;
  const isWarnMode = profile.illegalAccessMode === IllegalAccessMode.WARN;
  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const pluginsEnabled = profile.pluginsEnabled;
  const profileIndirectExits = emitOptions?.profileIndirectExits === true;
  const reportGuardFallback = emitOptions?.reportGuardFallback !== false;
  const hotProfile = suppressHotProfile ? undefined : emitOptions?.hotProfile;
  const coldExitMonitor = emitOptions?.coldExitMonitor;
  const topGuard =
    bodyOverride === undefined &&
    topGuardFallbackFuncIdx >= 0 &&
    structured.body.kind === 'Guard' &&
    structured.body.checks.length > 0
      ? structured.body
      : null;
  const rootBody = bodyOverride ?? (topGuard ? topGuard.fastBranch : structured.body);
  const scan = collectWasmTreeAnalysis(rootBody, profile);
  const bodyHasLoop = hasLoopNode(rootBody);
  // Disable single-budget inlining in STOP mode so LOCAL_BUDGET stays exact at faulting ops.
  const inlineSingleBudget =
    !bodyHasLoop && scan.totalAddCycles === 1 && scan.opsBlockCount === 1 && !isStopMode;

  const code = new WasmCodeWriter(256);
  let nextLocal = FIRST_EXTRA_LOCAL;
  const allocLocal = (): number => nextLocal++;

  const dispatchLocal = scan.hasDispatchLoop ? allocLocal() : -1;
  // Track scoped Const16 bindings so fast/fallback branches sharing ValIds never collide.
  const constMap = new Map<ValId, number>();
  const valToLocal = new Map<ValId, number>();
  const guardRamLocals = new Map<number, number>();
  const guardBaseLocals = new Map<number, number>();
  const guardByteBaseLocals = new Map<number, number>();
  const guardRangeBounds = new Map<number, GuardRangeBound>();
  const guardPtrOrigins = new Map<ValId, GuardPtrOrigin>();
  const promotedBySlot = new Map<number, PromotedLocalInfo>();
  const activeLoopDepths = new Map<string, number>();
  const activePromotedLoops: ActivePromotedLoop[] = [];
  const controlStack: ControlFrame[] = [];
  let currentLoopDepth = 0;

  // Scratch locals for single-budget exit math, indirect PC masking, SelectIf, and MMIO write results.
  let singleBudgetTemp = -1;
  let exitPcTemp = -1;
  let mmioTmpLocal = -1;
  let selectCondLocal = -1;
  const selectTempLocals: number[] = [];
  let stackedVal: ValId | null = null;
  const getMmioTmp = (): number => {
    if (mmioTmpLocal < 0) mmioTmpLocal = allocLocal();
    return mmioTmpLocal;
  };

  const pushFrame = (frame: ControlFrame): void => {
    controlStack.push(frame);
  };
  const popFrame = (): void => {
    controlStack.pop();
  };
  const findContinueDepth = (label: string): number => {
    for (let i = controlStack.length - 1; i >= 0; i--) {
      if (controlStack[i]?.continueLabel === label) {
        return controlStack.length - 1 - i;
      }
    }
    throw new Error(`Internal WASM compiler error: missing continue label ${label}`);
  };
  const findBreakDepth = (label: string): number => {
    for (let i = controlStack.length - 1; i >= 0; i--) {
      if (controlStack[i]?.breakLabel === label) {
        return controlStack.length - 1 - i;
      }
    }
    throw new Error(`Internal WASM compiler error: missing break label ${label}`);
  };

  const emitPushVal = (v: ValId): void => {
    if (stackedVal === v) {
      stackedVal = null;
      return;
    }
    const c = constMap.get(v);
    if (c !== undefined) {
      code.i32Const(c);
      return;
    }
    const localIdx = valToLocal.get(v);
    if (localIdx === undefined) {
      throw new Error(`Internal WASM compiler error: unbound SSA value v${v}`);
    }
    code.localGet(localIdx);
  };

  const getOrAllocValLocal = (dst: ValId): number => {
    constMap.delete(dst);
    const existing = valToLocal.get(dst);
    if (existing !== undefined) return existing;
    const idx = allocLocal();
    valToLocal.set(dst, idx);
    return idx;
  };

  const emitCond = (condVal: ValId, cond: BranchCond, condNode?: StructuredNode): void => {
    if (condNode && scan.fusedEq.fusedCondNodes.size > 0 && (cond === 'JEQ' || cond === 'JNE')) {
      const fused = scan.fusedEq.fusedCondNodes.get(condNode);
      if (fused) {
        emitPushVal(fused.lhs);
        emitPushVal(fused.rhs);
        code.op(cond === 'JEQ' ? WasmOp.I32_EQ : WasmOp.I32_NE);
        return;
      }
    }
    emitPushVal(condVal);
    switch (cond) {
      case 'JEQ':
        code.op(WasmOp.I32_EQZ);
        break;
      case 'JNE':
        // Non-zero is already truthy for WASM `if`.
        break;
      case 'JGT':
        code.i32Const(0);
        code.op(WasmOp.I32_GT_S);
        break;
      case 'JGE':
        code.i32Const(0);
        code.op(WasmOp.I32_GE_S);
        break;
      case 'JLT':
        code.i32Const(0);
        code.op(WasmOp.I32_LT_S);
        break;
      case 'JLE':
        code.i32Const(0);
        code.op(WasmOp.I32_LE_S);
        break;
    }
  };

  const emitRamLoadConst = (addr: number): void => {
    code.i32Const(0);
    code.i32Load16S(RAM_OFFSET + ((addr & 0xffff) << 1));
  };

  const emitRamLoadDyn = (addrVal: ValId, guardSafe: boolean): void => {
    emitPushVal(addrVal);
    if (!guardSafe) {
      code.i32Const(0xffff);
      code.op(WasmOp.I32_AND);
    }
    code.i32Const(1);
    code.op(WasmOp.I32_SHL);
    code.i32Load16S(RAM_OFFSET);
  };

  const emitVramCounterAdd = (delta: number): void => {
    code.i32Const(0);
    code.i32Const(0);
    code.i32Load(WASM_SCRATCH_VRAM_WRITES);
    code.i32Const(delta);
    code.op(WasmOp.I32_ADD);
    code.i32Store(WASM_SCRATCH_VRAM_WRITES);
  };

  const emitWarnEvent = (errCode: number, warnPc: number, emitPushAddr: () => void): void => {
    code.i32Const(0);
    code.i32Const(0);
    code.i32Load(WASM_SCRATCH_WARNINGS);
    code.i32Const(1);
    code.op(WasmOp.I32_ADD);
    code.i32Store(WASM_SCRATCH_WARNINGS);
    code.i32Const(errCode);
    code.i32Const(warnPc);
    emitPushAddr();
    code.call(importIndices.onWarnFuncIdx);
  };

  const emitPromotedFlushes = (targetLabel?: string, inclusive = true): void => {
    const minDepth =
      targetLabel !== undefined
        ? (activeLoopDepths.get(targetLabel) ?? 0) + (inclusive ? 0 : 1)
        : 0;
    for (let i = activePromotedLoops.length - 1; i >= 0; i--) {
      const entry = activePromotedLoops[i];
      if (!entry || entry.depth < minDepth) break;
      for (const s of entry.slots) {
        if (!s.written) continue;
        if (s.isConstAddr) {
          code.i32Const(0);
          code.localGet(s.valLocal);
          code.i32Store16(RAM_OFFSET + ((s.addrOrOffset & 0xffff) << 1));
        } else if (s.useByteBase) {
          code.localGet(s.addrLocal);
          code.localGet(s.valLocal);
          code.i32Store16(s.addrOrOffset);
        } else {
          code.localGet(s.addrLocal);
          code.i32Const(1);
          code.op(WasmOp.I32_SHL);
          code.localGet(s.valLocal);
          code.i32Store16(RAM_OFFSET);
        }
      }
    }
  };

  const emitColdA = (cold: ColdExitValues | undefined): void => {
    if (cold?.exitConstA !== undefined && cold.exitConstA !== null) {
      code.i32Const(cold.exitConstA | 0);
    } else if (cold?.exitA !== undefined && cold.exitA !== null) {
      emitPushVal(cold.exitA);
    } else {
      code.localGet(LOCAL_A);
    }
  };

  const emitColdD = (cold: ColdExitValues | undefined): void => {
    if (cold?.exitConstD !== undefined && cold.exitConstD !== null) {
      code.i32Const(cold.exitConstD | 0);
    } else if (cold?.exitD !== undefined && cold.exitD !== null) {
      emitPushVal(cold.exitD);
    } else {
      code.localGet(LOCAL_D);
    }
  };

  const emitStoreSourcePc = (): void => {
    code.i32Const(0);
    code.i32Const(entryPc & 0x7fff);
    code.i32Store(WASM_SCRATCH_SOURCE_PC);
  };

  const emitFaultReturn = (
    errCode: number,
    pc: number,
    preA: ValId | null,
    preD: ValId | null,
    emitPushAddr: () => void,
    pendingVramWrites: number,
  ): void => {
    if (pendingVramWrites > 0) {
      emitVramCounterAdd(pendingVramWrites);
    }
    emitPromotedFlushes();
    code.i32Const(0);
    code.i32Const(errCode);
    code.i32Store(WASM_SCRATCH_FAULT_CODE);
    code.i32Const(0);
    emitPushAddr();
    code.i32Store(WASM_SCRATCH_FAULT_ADDR);
    code.i32Const((WasmExitTag.FAULT << 16) | (pc & 0x7fff));
    if (preA !== null) {
      emitPushVal(preA);
    } else {
      code.localGet(LOCAL_A);
    }
    if (preD !== null) {
      emitPushVal(preD);
    } else {
      code.localGet(LOCAL_D);
    }
    code.localGet(LOCAL_BUDGET);
    code.ret();
  };

  const emitTaggedReturn = (
    tag: WasmExitTagValue,
    targetPc: number | null,
    targetPcLocal: number,
    cold: ColdExitValues | undefined,
    budgetLocal: number,
    elideA = false,
    elideD = false,
  ): void => {
    if (targetPc !== null) {
      code.i32Const((tag << 16) | (targetPc & 0x7fff));
    } else {
      code.localGet(targetPcLocal);
      if (tag !== 0) {
        code.i32Const(tag << 16);
        code.op(WasmOp.I32_OR);
      }
    }
    if (elideA) {
      code.i32Const(0);
    } else {
      emitColdA(cold);
    }
    if (elideD) {
      code.i32Const(0);
    } else {
      emitColdD(cold);
    }
    code.localGet(budgetLocal);
    code.ret();
  };

  const emitExit = (
    target: ExitTarget,
    cold: ColdExitValues | undefined,
    inGuardFallback: boolean,
    skipPromotedFlush: boolean,
    nodeStaticHalt: boolean,
    selfHaltPc?: number,
  ): void => {
    if (!skipPromotedFlush) {
      emitPromotedFlushes();
    }

    let budgetLocal = LOCAL_BUDGET;
    if (inlineSingleBudget) {
      if (singleBudgetTemp < 0) singleBudgetTemp = allocLocal();
      code.localGet(LOCAL_BUDGET);
      code.i32Const(scan.singleAddCyclesCount);
      code.op(WasmOp.I32_SUB);
      code.localSet(singleBudgetTemp);
      budgetLocal = singleBudgetTemp;
    }

    if (target.kind === 'Direct') {
      const nextPc = target.nextPc & 0x7fff;
      if (nodeStaticHalt) {
        code.i32Const(0);
        code.i32Load(WASM_SCRATCH_FAST_HALT);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        emitTaggedReturn(WasmExitTag.SUSPECT_HALT, nextPc, -1, cold, budgetLocal);
        popFrame();
        code.end();
      }

      if (inGuardFallback && reportGuardFallback) {
        emitStoreSourcePc();
        emitTaggedReturn(WasmExitTag.GUARD_FALLBACK, nextPc, -1, cold, budgetLocal);
        return;
      }

      const coldMonitorSlot = !inGuardFallback
        ? coldExitMonitor?.coldTargetSlots.get(nextPc)
        : undefined;
      if (coldMonitorSlot !== undefined && coldExitMonitor) {
        const monLocal = allocLocal();
        const byteOff = BRANCH_PROFILE_OFFSET + coldMonitorSlot * 4;
        code.i32Const(0);
        code.i32Const(0);
        code.i32Load(byteOff);
        code.i32Const(1);
        code.op(WasmOp.I32_ADD);
        code.localTee(monLocal);
        code.i32Store(byteOff);
        code.localGet(monLocal);
        code.i32Const(coldExitMonitor.checkThreshold);
        code.op(WasmOp.I32_GE_S);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        emitStoreSourcePc();
        // Never elide A or D on COLD_EXIT_CHECK: host resumes at nextPc with exact A, D, budget.
        emitTaggedReturn(WasmExitTag.COLD_EXIT_CHECK, nextPc, -1, cold, budgetLocal);
        popFrame();
        code.end();
      }

      const canElideDeadRegs =
        profile.illegalAccessMode === IllegalAccessMode.IGNORE && !nodeStaticHalt;
      const elideA = canElideDeadRegs && (killsA?.[nextPc] ?? 0) === 1;
      const elideD = canElideDeadRegs && (killsD?.[nextPc] ?? 0) === 1;

      code.localGet(budgetLocal);
      code.i32Const(0);
      code.op(WasmOp.I32_GT_S);
      code.ifVoid();
      pushFrame({ kind: 'if' });
      if (useTailCalls) {
        const directFuncIdx = directTargetFuncIdx?.get(nextPc);
        code.i32Const(nextPc);
        if (elideA) {
          code.i32Const(0);
        } else {
          emitColdA(cold);
        }
        if (elideD) {
          code.i32Const(0);
        } else {
          emitColdD(cold);
        }
        code.localGet(budgetLocal);
        if (directFuncIdx !== undefined) {
          code.returnCall(directFuncIdx);
        } else {
          code.i32Const(nextPc);
          code.returnCallIndirect(0, 0);
        }
      } else {
        emitTaggedReturn(WasmExitTag.CHAIN, nextPc, -1, cold, budgetLocal, elideA, elideD);
      }
      popFrame();
      code.end();

      emitTaggedReturn(WasmExitTag.CONTINUE, nextPc, -1, cold, budgetLocal);
      return;
    }

    // Indirect target
    if (exitPcTemp < 0) exitPcTemp = allocLocal();
    const pcLocal = exitPcTemp;
    emitPushVal(target.targetVal);
    code.i32Const(0x7fff);
    code.op(WasmOp.I32_AND);
    code.localSet(pcLocal);

    if (selfHaltPc !== undefined) {
      code.localGet(pcLocal);
      code.i32Const(selfHaltPc & 0x7fff);
      code.op(WasmOp.I32_EQ);
      code.i32Const(0);
      code.i32Load(WASM_SCRATCH_FAST_HALT);
      code.op(WasmOp.I32_AND);
      code.ifVoid();
      pushFrame({ kind: 'if' });
      emitTaggedReturn(WasmExitTag.SUSPECT_HALT, null, pcLocal, cold, budgetLocal);
      popFrame();
      code.end();
    }

    if (inGuardFallback && reportGuardFallback) {
      emitStoreSourcePc();
      emitTaggedReturn(WasmExitTag.GUARD_FALLBACK, null, pcLocal, cold, budgetLocal);
      return;
    }

    if (!inGuardFallback && profileIndirectExits) {
      emitStoreSourcePc();
      emitTaggedReturn(WasmExitTag.INDIRECT_PROFILE, null, pcLocal, cold, budgetLocal);
      return;
    }

    code.localGet(budgetLocal);
    code.i32Const(0);
    code.op(WasmOp.I32_GT_S);
    code.ifVoid();
    pushFrame({ kind: 'if' });
    if (useTailCalls) {
      code.localGet(pcLocal);
      emitColdA(cold);
      emitColdD(cold);
      code.localGet(budgetLocal);
      code.localGet(pcLocal);
      code.returnCallIndirect(0, 0);
    } else {
      emitTaggedReturn(WasmExitTag.CHAIN, null, pcLocal, cold, budgetLocal);
    }
    popFrame();
    code.end();

    emitTaggedReturn(WasmExitTag.CONTINUE, null, pcLocal, cold, budgetLocal);
  };

  const emitOpsBlock = (
    node: Extract<StructuredNode, { kind: 'Ops' }>,
    inDispatchLoop: boolean,
  ): void => {
    let pendingVramWrites = 0;

    // Pre-scan guarded pointer arithmetic within straight-line blocks to fold
    // LoadRam/StoreRam into `g_bytes + static offset` and elide dead address ops.
    const skipDeadGuardAddrOps = new Set<ValId>();
    const precomputedOrigins = new Map<ValId, GuardPtrOrigin>();
    const foldedAddrOps = new Set<number>();
    if (!inDispatchLoop && guardByteBaseLocals.size > 0) {
      const scanConsts = new Map(constMap);
      const scanPtrs = new Map(guardPtrOrigins);
      for (let i = 0; i < node.ops.length; i++) {
        const op = node.ops[i];
        if (!op) continue;
        switch (op.kind) {
          case 'Const16':
            scanPtrs.delete(op.dst);
            scanConsts.set(op.dst, op.value | 0);
            break;
          case 'IllegalOpcode':
            scanPtrs.delete(op.dst);
            scanConsts.set(op.dst, 0);
            break;
          case 'GetGuardBase':
            scanConsts.delete(op.dst);
            if (guardByteBaseLocals.has(op.ramAddr)) {
              const orig: GuardPtrOrigin = { ramAddr: op.ramAddr, offset: 0 };
              scanPtrs.set(op.dst, orig);
              precomputedOrigins.set(op.dst, orig);
            } else {
              scanPtrs.delete(op.dst);
            }
            break;
          case 'GetLocal':
          case 'GetPromoted':
            scanConsts.delete(op.dst);
            scanPtrs.delete(op.dst);
            break;
          case 'AluUnary': {
            scanConsts.delete(op.dst);
            scanPtrs.delete(op.dst);
            if (op.op === 'Inc' || op.op === 'Dec') {
              const orig = tryComputeGuardPtrOffset(
                op.src,
                op.op === 'Inc' ? 1 : -1,
                scanPtrs,
                guardRangeBounds,
                guardByteBaseLocals,
              );
              if (orig) {
                scanPtrs.set(op.dst, orig);
                precomputedOrigins.set(op.dst, orig);
              }
            }
            break;
          }
          case 'AluBinary': {
            scanConsts.delete(op.dst);
            scanPtrs.delete(op.dst);
            let orig: GuardPtrOrigin | null = null;
            if (op.op === 'Add') {
              const rhsC = scanConsts.get(op.rhs);
              const lhsC = scanConsts.get(op.lhs);
              if (rhsC !== undefined) {
                orig = tryComputeGuardPtrOffset(
                  op.lhs,
                  rhsC,
                  scanPtrs,
                  guardRangeBounds,
                  guardByteBaseLocals,
                );
              } else if (lhsC !== undefined) {
                orig = tryComputeGuardPtrOffset(
                  op.rhs,
                  lhsC,
                  scanPtrs,
                  guardRangeBounds,
                  guardByteBaseLocals,
                );
              }
            } else if (op.op === 'Sub') {
              const rhsC = scanConsts.get(op.rhs);
              if (rhsC !== undefined) {
                orig = tryComputeGuardPtrOffset(
                  op.lhs,
                  -rhsC,
                  scanPtrs,
                  guardRangeBounds,
                  guardByteBaseLocals,
                );
              }
            }
            if (orig) {
              scanPtrs.set(op.dst, orig);
              precomputedOrigins.set(op.dst, orig);
            }
            break;
          }
          case 'LoadRam':
            scanConsts.delete(op.dst);
            scanPtrs.delete(op.dst);
            if (
              op.constAddr === null &&
              (op.pureRamGuardSafe || op.vramGuardSafe) &&
              scanPtrs.has(op.addr)
            ) {
              foldedAddrOps.add(i);
            }
            break;
          case 'StoreRam':
            if (
              op.constAddr === null &&
              (op.pureRamGuardSafe || op.vramGuardSafe) &&
              scanPtrs.has(op.addr)
            ) {
              foldedAddrOps.add(i);
            }
            break;
          default:
            break;
        }
      }

      if (foldedAddrOps.size > 0) {
        const liveInBlock = new Set<ValId>();
        for (const v of precomputedOrigins.keys()) {
          if (scan.crossBlockVals.has(v) || (scan.externalUseCounts.get(v) ?? 0) > 0) {
            liveInBlock.add(v);
          }
        }
        for (let i = node.ops.length - 1; i >= 0; i--) {
          const op = node.ops[i];
          if (!op) continue;
          switch (op.kind) {
            case 'SetLocal':
            case 'SetPromoted':
              liveInBlock.add(op.val);
              break;
            case 'AluUnary':
              if (precomputedOrigins.has(op.dst) && !liveInBlock.has(op.dst)) {
                skipDeadGuardAddrOps.add(op.dst);
              } else {
                liveInBlock.add(op.src);
              }
              break;
            case 'AluBinary':
              if (precomputedOrigins.has(op.dst) && !liveInBlock.has(op.dst)) {
                skipDeadGuardAddrOps.add(op.dst);
              } else {
                liveInBlock.add(op.lhs);
                liveInBlock.add(op.rhs);
              }
              break;
            case 'LoadRam': {
              const guardSafe = op.pureRamGuardSafe === true || op.vramGuardSafe === true;
              if (op.constAddr === null && !foldedAddrOps.has(i)) {
                liveInBlock.add(op.addr);
              }
              if (isStopMode && op.fault && !guardSafe) {
                liveInBlock.add(op.fault.preA);
                liveInBlock.add(op.fault.preD);
              }
              break;
            }
            case 'StoreRam': {
              const guardSafe = op.pureRamGuardSafe === true || op.vramGuardSafe === true;
              if (op.constAddr === null && !foldedAddrOps.has(i)) {
                liveInBlock.add(op.addr);
              }
              liveInBlock.add(op.val);
              if (isStopMode && op.fault && !guardSafe) {
                liveInBlock.add(op.fault.preA);
                liveInBlock.add(op.fault.preD);
              }
              break;
            }
            case 'IllegalOpcode':
              if (isStopMode) {
                liveInBlock.add(op.fault.preA);
                liveInBlock.add(op.fault.preD);
              }
              break;
            case 'CheckJumpTarget':
              if (
                profile.illegalAccessMode !== IllegalAccessMode.IGNORE &&
                !profile.allowHighBitJump &&
                (op.constTarget === null || op.constTarget < 0)
              ) {
                if (op.constTarget === null) liveInBlock.add(op.target);
                if (op.condVal !== undefined) liveInBlock.add(op.condVal);
                if (isStopMode && op.fault) {
                  liveInBlock.add(op.fault.preA);
                  liveInBlock.add(op.fault.preD);
                }
              }
              break;
            default:
              break;
          }
        }
      }
    }

    const allowStackFwd = enableStackForwarding && !inDispatchLoop;
    const isZeroEmissionOp = (idx: number): boolean => {
      const cand = node.ops[idx];
      if (!cand) return true;
      switch (cand.kind) {
        case 'Const16':
        case 'GetGuardBase':
          return true;
        case 'GetLocal':
          return cand.slot === LocalSlot.A ? !structured.writesA : !structured.writesD;
        case 'GetPromoted':
          return !(promotedBySlot.get(cand.slot)?.written ?? true);
        case 'AddCycles':
          return inlineSingleBudget;
        case 'LoadRam':
          return (
            cand.constAddr !== null &&
            cand.constAddr >= 0 &&
            cand.constAddr <= HACK_KBD_ADDR &&
            guardRamLocals.has(cand.constAddr)
          );
        case 'AluUnary':
          return skipDeadGuardAddrOps.has(cand.dst);
        case 'AluBinary':
          return (
            skipDeadGuardAddrOps.has(cand.dst) ||
            (scan.fusedEq.fusedSubOps.size > 0 && scan.fusedEq.fusedSubOps.has(cand))
          );
        default:
          return false;
      }
    };
    const canForwardToNextEmitting = (opIdx: number, dst: ValId): boolean => {
      if (
        !allowStackFwd ||
        scan.crossBlockVals.has(dst) ||
        (scan.externalUseCounts.get(dst) ?? 0) > 0 ||
        (scan.opUseCounts.get(dst) ?? 0) !== 1
      ) {
        return false;
      }
      let nextIdx = opIdx + 1;
      while (nextIdx < node.ops.length && isZeroEmissionOp(nextIdx)) {
        nextIdx++;
      }
      const nextOp = node.ops[nextIdx];
      if (!nextOp) return false;
      switch (nextOp.kind) {
        case 'SetLocal':
        case 'SetPromoted':
          return nextOp.val === dst;
        case 'AluUnary':
          return nextOp.op !== 'Neg' && nextOp.src === dst;
        case 'AluBinary':
          if (nextOp.lhs === dst) return true;
          return (
            nextOp.rhs === dst && (nextOp.op === 'Add' || nextOp.op === 'And' || nextOp.op === 'Or')
          );
        case 'LoadRam':
          return (
            nextOp.constAddr === null &&
            nextOp.addr === dst &&
            !foldedAddrOps.has(nextIdx) &&
            (nextOp.pureRamGuardSafe === true ||
              nextOp.vramGuardSafe === true ||
              (profile.illegalAccessMode === IllegalAccessMode.IGNORE && !pluginsEnabled))
          );
        case 'StoreRam':
          return (
            nextOp.constAddr === null &&
            nextOp.addr === dst &&
            !foldedAddrOps.has(nextIdx) &&
            (nextOp.pureRamGuardSafe === true ||
              nextOp.vramGuardSafe === true ||
              (profile.illegalAccessMode === IllegalAccessMode.IGNORE &&
                !pluginsEnabled &&
                !profile.countVramWrites))
          );
        default:
          return false;
      }
    };
    const finishProducedVal = (dst: ValId, opIdx: number): void => {
      if (canForwardToNextEmitting(opIdx, dst)) {
        if (stackedVal !== null) {
          throw new Error(
            `Internal WASM compiler error: overlapping stackedVal v${stackedVal} and v${dst}`,
          );
        }
        constMap.delete(dst);
        valToLocal.delete(dst);
        stackedVal = dst;
        return;
      }
      code.localSet(getOrAllocValLocal(dst));
    };

    for (let opIdx = 0; opIdx < node.ops.length; opIdx++) {
      const op = node.ops[opIdx];
      if (!op) continue;
      switch (op.kind) {
        case 'Const16':
          guardPtrOrigins.delete(op.dst);
          if (inDispatchLoop) {
            const dstLocal = getOrAllocValLocal(op.dst);
            code.i32Const(op.value | 0);
            code.localSet(dstLocal);
          } else {
            valToLocal.delete(op.dst);
            constMap.set(op.dst, op.value | 0);
          }
          break;
        case 'IllegalOpcode':
          guardPtrOrigins.delete(op.dst);
          if (isStopMode) {
            emitFaultReturn(
              ErrorCode.ILLEGAL_OPCODE,
              op.fault.pc,
              op.fault.preA,
              op.fault.preD,
              () => {
                code.i32Const(op.opcode);
              },
              pendingVramWrites,
            );
            pendingVramWrites = 0;
          } else if (isWarnMode) {
            emitWarnEvent(ErrorCode.ILLEGAL_OPCODE, op.fault.pc, () => {
              code.i32Const(op.opcode);
            });
          }
          if (inDispatchLoop) {
            const dstLocal = getOrAllocValLocal(op.dst);
            code.i32Const(0);
            code.localSet(dstLocal);
          } else {
            valToLocal.delete(op.dst);
            constMap.set(op.dst, 0);
          }
          break;
        case 'CheckJumpTarget': {
          if (
            profile.illegalAccessMode === IllegalAccessMode.IGNORE ||
            profile.allowHighBitJump ||
            (op.constTarget !== null && op.constTarget >= 0)
          ) {
            break;
          }
          const isConstNeg = op.constTarget !== null;
          const emitTargetAddr = (): void => {
            if (isConstNeg) {
              code.i32Const(op.constTarget & 0xffff);
            } else {
              emitPushVal(op.target);
              code.i32Const(0xffff);
              code.op(WasmOp.I32_AND);
            }
          };
          const hasOuterCond = op.condVal !== undefined && op.cond !== undefined;
          const hasInnerNeg = !isConstNeg;
          if (hasOuterCond) {
            emitCond(op.condVal, op.cond);
            code.ifVoid();
            pushFrame({ kind: 'if' });
          }
          if (hasInnerNeg) {
            emitPushVal(op.target);
            code.i32Const(0);
            code.op(WasmOp.I32_LT_S);
            code.ifVoid();
            pushFrame({ kind: 'if' });
          }
          if (isStopMode) {
            emitFaultReturn(
              ErrorCode.ILLEGAL_PC,
              op.fault?.pc ?? entryPc,
              op.fault?.preA ?? null,
              op.fault?.preD ?? null,
              emitTargetAddr,
              pendingVramWrites,
            );
            if (!hasOuterCond && !hasInnerNeg) {
              pendingVramWrites = 0;
            }
          } else if (isWarnMode) {
            emitWarnEvent(ErrorCode.ILLEGAL_PC, op.warnPc, emitTargetAddr);
          }
          if (hasInnerNeg) {
            popFrame();
            code.end();
          }
          if (hasOuterCond) {
            popFrame();
            code.end();
          }
          break;
        }
        case 'GetLocal': {
          guardPtrOrigins.delete(op.dst);
          const srcLocal = op.slot === LocalSlot.A ? LOCAL_A : LOCAL_D;
          const isReadOnly = op.slot === LocalSlot.A ? !structured.writesA : !structured.writesD;
          if (isReadOnly) {
            constMap.delete(op.dst);
            valToLocal.set(op.dst, srcLocal);
          } else {
            code.localGet(srcLocal);
            finishProducedVal(op.dst, opIdx);
          }
          break;
        }
        case 'GetGuardBase': {
          const gLocal = guardBaseLocals.get(op.ramAddr);
          if (gLocal === undefined) {
            throw new Error(`Internal WASM compiler error: unbound guard base RAM[${op.ramAddr}]`);
          }
          constMap.delete(op.dst);
          valToLocal.set(op.dst, gLocal);
          if (!inDispatchLoop && guardByteBaseLocals.has(op.ramAddr)) {
            guardPtrOrigins.set(op.dst, { ramAddr: op.ramAddr, offset: 0 });
          } else {
            guardPtrOrigins.delete(op.dst);
          }
          break;
        }
        case 'GetPromoted': {
          guardPtrOrigins.delete(op.dst);
          const info = promotedBySlot.get(op.slot);
          if (!info) {
            throw new Error(`Internal WASM compiler error: unbound promoted slot ${op.slot}`);
          }
          if (!info.written) {
            constMap.delete(op.dst);
            valToLocal.set(op.dst, info.valLocal);
          } else {
            code.localGet(info.valLocal);
            finishProducedVal(op.dst, opIdx);
          }
          break;
        }
        case 'SetPromoted': {
          const info = promotedBySlot.get(op.slot);
          if (!info) {
            throw new Error(`Internal WASM compiler error: unbound promoted slot ${op.slot}`);
          }
          emitPushVal(op.val);
          code.localSet(info.valLocal);
          break;
        }
        case 'SetLocal': {
          const targetLocal = op.slot === LocalSlot.A ? LOCAL_A : LOCAL_D;
          emitPushVal(op.val);
          code.localSet(targetLocal);
          break;
        }
        case 'AddCycles': {
          if (!inlineSingleBudget) {
            code.localGet(LOCAL_BUDGET);
            code.i32Const(op.count);
            code.op(WasmOp.I32_SUB);
            code.localSet(LOCAL_BUDGET);
          }
          break;
        }
        case 'AluUnary': {
          const preOrig = precomputedOrigins.get(op.dst);
          if (preOrig) {
            guardPtrOrigins.set(op.dst, preOrig);
          } else {
            guardPtrOrigins.delete(op.dst);
          }
          if (skipDeadGuardAddrOps.has(op.dst)) {
            constMap.delete(op.dst);
            break;
          }
          if (op.op === 'Not') {
            emitPushVal(op.src);
            code.i32Const(-1);
            code.op(WasmOp.I32_XOR);
          } else if (op.op === 'Neg') {
            code.i32Const(0);
            emitPushVal(op.src);
            code.op(WasmOp.I32_SUB);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          } else if (op.op === 'Inc') {
            emitPushVal(op.src);
            code.i32Const(1);
            code.op(WasmOp.I32_ADD);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          } else {
            emitPushVal(op.src);
            code.i32Const(1);
            code.op(WasmOp.I32_SUB);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          }
          finishProducedVal(op.dst, opIdx);
          break;
        }
        case 'AluBinary': {
          if (scan.fusedEq.fusedSubOps.size > 0 && scan.fusedEq.fusedSubOps.has(op)) {
            guardPtrOrigins.delete(op.dst);
            constMap.delete(op.dst);
            break;
          }
          const preOrig = precomputedOrigins.get(op.dst);
          if (preOrig) {
            guardPtrOrigins.set(op.dst, preOrig);
          } else {
            guardPtrOrigins.delete(op.dst);
          }
          if (skipDeadGuardAddrOps.has(op.dst)) {
            constMap.delete(op.dst);
            break;
          }
          if (
            stackedVal !== null &&
            op.rhs === stackedVal &&
            (op.op === 'Add' || op.op === 'And' || op.op === 'Or')
          ) {
            emitPushVal(op.rhs);
            emitPushVal(op.lhs);
          } else {
            emitPushVal(op.lhs);
            emitPushVal(op.rhs);
          }
          if (op.op === 'Add') {
            code.op(WasmOp.I32_ADD);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          } else if (op.op === 'Sub') {
            code.op(WasmOp.I32_SUB);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          } else if (op.op === 'And') {
            code.op(WasmOp.I32_AND);
          } else if (op.op === 'Or') {
            code.op(WasmOp.I32_OR);
          } else {
            code.op(WasmOp.I32_SHL);
            if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
          }
          finishProducedVal(op.dst, opIdx);
          break;
        }
        case 'LoadRam': {
          guardPtrOrigins.delete(op.dst);
          const c = op.constAddr;
          if (c !== null && c >= 0 && c <= HACK_KBD_ADDR) {
            const gLocal = guardRamLocals.get(c);
            if (gLocal !== undefined) {
              constMap.delete(op.dst);
              valToLocal.set(op.dst, gLocal);
              break;
            }
            emitRamLoadConst(c);
            finishProducedVal(op.dst, opIdx);
          } else if (c !== null) {
            const dstLocal = getOrAllocValLocal(op.dst);
            if (pluginsEnabled && c > HACK_KBD_ADDR) {
              code.i32Const(c);
              code.call(importIndices.mmioReadFuncIdx);
              code.localTee(dstLocal);
              code.i32Const(MMIO_UNMAPPED);
              code.op(WasmOp.I32_EQ);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                emitRamLoadConst(c);
                code.localSet(dstLocal);
              } else if (isWarnMode) {
                emitWarnEvent(ErrorCode.ILLEGAL_RAM_READ, op.warnPc ?? 0, () => {
                  code.i32Const(c);
                });
                emitRamLoadConst(c);
                code.localSet(dstLocal);
              } else {
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_READ,
                  op.fault?.pc ?? entryPc,
                  op.fault?.preA ?? null,
                  op.fault?.preD ?? null,
                  () => {
                    code.i32Const(c);
                  },
                  pendingVramWrites,
                );
              }
              popFrame();
              code.end();
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              emitRamLoadConst(c);
              code.localSet(dstLocal);
            } else if (isWarnMode) {
              emitWarnEvent(ErrorCode.ILLEGAL_RAM_READ, op.warnPc ?? 0, () => {
                code.i32Const(c);
              });
              emitRamLoadConst(c);
              code.localSet(dstLocal);
            } else {
              emitFaultReturn(
                ErrorCode.ILLEGAL_RAM_READ,
                op.fault?.pc ?? entryPc,
                op.fault?.preA ?? null,
                op.fault?.preD ?? null,
                () => {
                  code.i32Const(c);
                },
                pendingVramWrites,
              );
              pendingVramWrites = 0;
              code.i32Const(0);
              code.localSet(dstLocal);
            }
          } else {
            if (op.pureRamGuardSafe || op.vramGuardSafe) {
              const orig = !inDispatchLoop ? guardPtrOrigins.get(op.addr) : undefined;
              const gByteLocal = orig ? guardByteBaseLocals.get(orig.ramAddr) : undefined;
              if (orig && gByteLocal !== undefined) {
                code.localGet(gByteLocal);
                code.i32Load16S(RAM_OFFSET + orig.offset * 2);
              } else {
                emitRamLoadDyn(op.addr, true);
              }
              finishProducedVal(op.dst, opIdx);
            } else if (pluginsEnabled) {
              const dstLocal = getOrAllocValLocal(op.dst);
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GT_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitPushVal(op.addr);
              code.call(importIndices.mmioReadFuncIdx);
              code.localTee(dstLocal);
              code.i32Const(MMIO_UNMAPPED);
              code.op(WasmOp.I32_EQ);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                emitRamLoadDyn(op.addr, false);
                code.localSet(dstLocal);
              } else if (isWarnMode) {
                emitWarnEvent(ErrorCode.ILLEGAL_RAM_READ, op.warnPc ?? 0, () => {
                  emitPushVal(op.addr);
                });
                emitRamLoadDyn(op.addr, false);
                code.localSet(dstLocal);
              } else {
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_READ,
                  op.fault?.pc ?? entryPc,
                  op.fault?.preA ?? null,
                  op.fault?.preD ?? null,
                  () => {
                    emitPushVal(op.addr);
                  },
                  pendingVramWrites,
                );
              }
              popFrame();
              code.end();
              code.elseOp();
              emitRamLoadDyn(op.addr, true);
              code.localSet(dstLocal);
              popFrame();
              code.end();
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              emitRamLoadDyn(op.addr, false);
              finishProducedVal(op.dst, opIdx);
            } else if (isWarnMode) {
              const dstLocal = getOrAllocValLocal(op.dst);
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GT_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitWarnEvent(ErrorCode.ILLEGAL_RAM_READ, op.warnPc ?? 0, () => {
                emitPushVal(op.addr);
              });
              popFrame();
              code.end();
              emitRamLoadDyn(op.addr, false);
              code.localSet(dstLocal);
            } else {
              const dstLocal = getOrAllocValLocal(op.dst);
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GT_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitFaultReturn(
                ErrorCode.ILLEGAL_RAM_READ,
                op.fault?.pc ?? entryPc,
                op.fault?.preA ?? null,
                op.fault?.preD ?? null,
                () => {
                  emitPushVal(op.addr);
                },
                pendingVramWrites,
              );
              popFrame();
              code.end();
              emitRamLoadDyn(op.addr, true);
              code.localSet(dstLocal);
            }
          }
          break;
        }
        case 'StoreRam': {
          const emitDynValidRamStore = (addrVal: ValId, valVal: ValId): void => {
            emitPushVal(addrVal);
            code.i32Const(1);
            code.op(WasmOp.I32_SHL);
            emitPushVal(valVal);
            code.i32Store16(RAM_OFFSET);
            if (profile.countVramWrites) {
              emitPushVal(addrVal);
              code.i32Const(HACK_VRAM_START);
              code.op(WasmOp.I32_SUB);
              code.i32Const(VRAM_SPAN);
              code.op(WasmOp.I32_LE_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitVramCounterAdd(1);
              popFrame();
              code.end();
            }
          };

          const c = op.constAddr;
          if (c !== null && c >= 0 && c < HACK_KBD_ADDR) {
            code.i32Const(0);
            emitPushVal(op.val);
            code.i32Store16(RAM_OFFSET + (c << 1));
            guardRamLocals.delete(c);
            if (profile.countVramWrites && op.regionTag === 'VRAM_CONST') {
              pendingVramWrites++;
            }
          } else if (c !== null) {
            if (pluginsEnabled && c > HACK_KBD_ADDR) {
              const mwLocal = getMmioTmp();
              code.i32Const(c);
              emitPushVal(op.val);
              code.call(importIndices.mmioWriteFuncIdx);
              code.localSet(mwLocal);
              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.UNMAPPED);
                code.op(WasmOp.I32_EQ);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                code.i32Const(0);
                emitPushVal(op.val);
                code.i32Store16(RAM_OFFSET + ((c & 0xffff) << 1));
                guardRamLocals.delete(c & 0xffff);
                popFrame();
                code.end();
              } else if (isWarnMode) {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.HANDLED);
                code.op(WasmOp.I32_NE);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitWarnEvent(ErrorCode.ILLEGAL_RAM_WRITE, op.warnPc ?? 0, () => {
                  code.i32Const(c);
                });
                popFrame();
                code.end();
              } else {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.HANDLED);
                code.op(WasmOp.I32_NE);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_WRITE,
                  op.fault?.pc ?? entryPc,
                  op.fault?.preA ?? null,
                  op.fault?.preD ?? null,
                  () => {
                    code.i32Const(c);
                  },
                  pendingVramWrites,
                );
                popFrame();
                code.end();
              }
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              code.i32Const(0);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET + ((c & 0xffff) << 1));
              guardRamLocals.delete(c & 0xffff);
            } else if (isWarnMode) {
              emitWarnEvent(ErrorCode.ILLEGAL_RAM_WRITE, op.warnPc ?? 0, () => {
                code.i32Const(c);
              });
            } else {
              emitFaultReturn(
                ErrorCode.ILLEGAL_RAM_WRITE,
                op.fault?.pc ?? entryPc,
                op.fault?.preA ?? null,
                op.fault?.preD ?? null,
                () => {
                  code.i32Const(c);
                },
                pendingVramWrites,
              );
              pendingVramWrites = 0;
            }
          } else if (op.pureRamGuardSafe) {
            const orig = !inDispatchLoop ? guardPtrOrigins.get(op.addr) : undefined;
            const gByteLocal = orig ? guardByteBaseLocals.get(orig.ramAddr) : undefined;
            if (orig && gByteLocal !== undefined) {
              code.localGet(gByteLocal);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET + orig.offset * 2);
            } else {
              emitPushVal(op.addr);
              code.i32Const(1);
              code.op(WasmOp.I32_SHL);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET);
            }
          } else if (op.vramGuardSafe) {
            const orig = !inDispatchLoop ? guardPtrOrigins.get(op.addr) : undefined;
            const gByteLocal = orig ? guardByteBaseLocals.get(orig.ramAddr) : undefined;
            if (orig && gByteLocal !== undefined) {
              code.localGet(gByteLocal);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET + orig.offset * 2);
            } else {
              emitPushVal(op.addr);
              code.i32Const(1);
              code.op(WasmOp.I32_SHL);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET);
            }
            if (profile.countVramWrites) {
              pendingVramWrites++;
            }
          } else {
            guardRamLocals.clear();
            if (pluginsEnabled) {
              const mwLocal = getMmioTmp();
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GE_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GT_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitPushVal(op.addr);
              emitPushVal(op.val);
              code.call(importIndices.mmioWriteFuncIdx);
              code.localSet(mwLocal);
              code.elseOp();
              code.i32Const(MmioWriteResult.UNMAPPED);
              code.localSet(mwLocal);
              popFrame();
              code.end();

              if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.UNMAPPED);
                code.op(WasmOp.I32_EQ);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitPushVal(op.addr);
                code.i32Const(0xffff);
                code.op(WasmOp.I32_AND);
                code.i32Const(1);
                code.op(WasmOp.I32_SHL);
                emitPushVal(op.val);
                code.i32Store16(RAM_OFFSET);
                popFrame();
                code.end();
              } else if (isWarnMode) {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.HANDLED);
                code.op(WasmOp.I32_NE);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitWarnEvent(ErrorCode.ILLEGAL_RAM_WRITE, op.warnPc ?? 0, () => {
                  emitPushVal(op.addr);
                });
                popFrame();
                code.end();
              } else {
                code.localGet(mwLocal);
                code.i32Const(MmioWriteResult.HANDLED);
                code.op(WasmOp.I32_NE);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitFaultReturn(
                  ErrorCode.ILLEGAL_RAM_WRITE,
                  op.fault?.pc ?? entryPc,
                  op.fault?.preA ?? null,
                  op.fault?.preD ?? null,
                  () => {
                    emitPushVal(op.addr);
                  },
                  pendingVramWrites,
                );
                popFrame();
                code.end();
              }
              code.elseOp();
              emitDynValidRamStore(op.addr, op.val);
              popFrame();
              code.end();
            } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
              emitPushVal(op.addr);
              code.i32Const(0xffff);
              code.op(WasmOp.I32_AND);
              code.i32Const(1);
              code.op(WasmOp.I32_SHL);
              emitPushVal(op.val);
              code.i32Store16(RAM_OFFSET);
              if (profile.countVramWrites) {
                emitPushVal(op.addr);
                code.i32Const(HACK_VRAM_START);
                code.op(WasmOp.I32_SUB);
                code.i32Const(VRAM_SPAN);
                code.op(WasmOp.I32_LE_U);
                code.ifVoid();
                pushFrame({ kind: 'if' });
                emitVramCounterAdd(1);
                popFrame();
                code.end();
              }
            } else if (isWarnMode) {
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GE_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitWarnEvent(ErrorCode.ILLEGAL_RAM_WRITE, op.warnPc ?? 0, () => {
                emitPushVal(op.addr);
              });
              code.elseOp();
              emitDynValidRamStore(op.addr, op.val);
              popFrame();
              code.end();
            } else {
              emitPushVal(op.addr);
              code.i32Const(HACK_KBD_ADDR);
              code.op(WasmOp.I32_GE_U);
              code.ifVoid();
              pushFrame({ kind: 'if' });
              emitFaultReturn(
                ErrorCode.ILLEGAL_RAM_WRITE,
                op.fault?.pc ?? entryPc,
                op.fault?.preA ?? null,
                op.fault?.preD ?? null,
                () => {
                  emitPushVal(op.addr);
                },
                pendingVramWrites,
              );
              popFrame();
              code.end();
              emitDynValidRamStore(op.addr, op.val);
            }
          }
          break;
        }
      }
    }

    if (stackedVal !== null) {
      throw new Error(`Internal WASM compiler error: unconsumed stackedVal v${stackedVal}`);
    }

    if (pendingVramWrites > 0) {
      emitVramCounterAdd(pendingVramWrites);
    }
  };

  const emitGuardChecksAndScopes = (
    checks: readonly GuardCheck[],
    fastBranch: StructuredNode,
  ): { readonly pushed: number; readonly activateFastGuardScopes: () => void } => {
    const rangeLocals = new Map<number, number>();
    const newBounds = new Map<number, GuardRangeBound>();

    for (const chk of checks) {
      if (chk.kind === 'Range') {
        if (!rangeLocals.has(chk.ramAddr)) {
          const gLocal = allocLocal();
          emitRamLoadConst(chk.ramAddr);
          code.localSet(gLocal);
          rangeLocals.set(chk.ramAddr, gLocal);
        }
        const prevBound = newBounds.get(chk.ramAddr) ?? guardRangeBounds.get(chk.ramAddr);
        if (prevBound) {
          newBounds.set(chk.ramAddr, {
            minInclusive: Math.max(prevBound.minInclusive, chk.minInclusive),
            maxExclusive: Math.min(prevBound.maxExclusive, chk.maxExclusive),
          });
        } else {
          newBounds.set(chk.ramAddr, {
            minInclusive: chk.minInclusive,
            maxExclusive: chk.maxExclusive,
          });
        }
      }
    }

    let pushed = 0;
    for (const chk of checks) {
      if (chk.kind === 'RegEq') {
        code.localGet(chk.slot === LocalSlot.A ? LOCAL_A : LOCAL_D);
        code.i32Const(chk.expectedValue | 0);
        code.op(WasmOp.I32_EQ);
      } else if (chk.kind === 'Eq') {
        emitRamLoadConst(chk.ramAddr);
        code.i32Const(chk.expectedValue | 0);
        code.op(WasmOp.I32_EQ);
      } else if (chk.kind === 'Disjoint') {
        const gA = rangeLocals.get(chk.ramAddrA);
        const gB = rangeLocals.get(chk.ramAddrB);
        if (gA !== undefined) code.localGet(gA);
        else emitRamLoadConst(chk.ramAddrA);
        if (gB !== undefined) code.localGet(gB);
        else emitRamLoadConst(chk.ramAddrB);
        code.op(WasmOp.I32_SUB);
        const lo = chk.minOffB - chk.maxOffA;
        if (lo !== 0) {
          code.i32Const(lo);
          code.op(WasmOp.I32_SUB);
        }
        const width = chk.maxOffB - chk.minOffA - lo;
        code.i32Const(width);
        code.op(WasmOp.I32_GT_U);
      } else {
        if (chk.maxExclusive <= chk.minInclusive) {
          code.i32Const(0);
        } else {
          const gLocal = rangeLocals.get(chk.ramAddr);
          if (gLocal !== undefined) code.localGet(gLocal);
          else emitRamLoadConst(chk.ramAddr);
          if (chk.minInclusive !== 0) {
            code.i32Const(chk.minInclusive);
            code.op(WasmOp.I32_SUB);
          }
          code.i32Const(chk.maxExclusive - chk.minInclusive);
          code.op(WasmOp.I32_LT_U);
        }
      }
      if (pushed > 0) {
        code.op(WasmOp.I32_AND);
      }
      pushed++;
    }

    const usedGuardBases = collectUsedGuardBases(fastBranch);
    const activateFastGuardScopes = (): void => {
      for (const [ramAddr, b] of newBounds) {
        guardRangeBounds.set(ramAddr, b);
      }
      for (const [ramAddr, gLocal] of rangeLocals) {
        guardRamLocals.set(ramAddr & 0xffff, gLocal);
        guardBaseLocals.set(ramAddr, gLocal);
        if (usedGuardBases.has(ramAddr) && !guardByteBaseLocals.has(ramAddr)) {
          const gByteLocal = allocLocal();
          code.localGet(gLocal);
          code.i32Const(1);
          code.op(WasmOp.I32_SHL);
          code.localSet(gByteLocal);
          guardByteBaseLocals.set(ramAddr, gByteLocal);
        }
      }
    };

    return { pushed, activateFastGuardScopes };
  };

  const emitNode = (
    node: StructuredNode,
    inGuardFallback = false,
    inStaticHaltLoop = false,
    inDispatchLoop = false,
  ): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) {
          emitNode(child, inGuardFallback, inStaticHaltLoop, inDispatchLoop);
        }
        break;
      case 'Ops':
        emitOpsBlock(node, inDispatchLoop);
        break;
      case 'Loop': {
        const savedConst = new Map(constMap);
        const savedGuardBase = new Map(guardBaseLocals);
        const savedGuardByteBase = new Map(guardByteBaseLocals);
        const savedGuardBounds = new Map(guardRangeBounds);
        const savedGuardPtrs = new Map(guardPtrOrigins);
        const loopDepth = ++currentLoopDepth;
        activeLoopDepths.set(node.label, loopDepth);
        const loopSlots: PromotedLocalInfo[] = [];

        if (node.promotedSlots && node.promotedSlots.length > 0) {
          for (const s of node.promotedSlots) {
            const valLocal = allocLocal();
            let isConstAddr = true;
            let useByteBase = false;
            let addrOrOffset = s.ramAddr & 0xffff;
            let addrLocal = -1;

            if (s.kind === 'ConstRam') {
              emitRamLoadConst(addrOrOffset);
              code.localSet(valLocal);
            } else {
              isConstAddr = false;
              const gByteLocal = guardByteBaseLocals.get(s.ramAddr);
              const foldedOffset = RAM_OFFSET + s.offset * 2;
              if (gByteLocal !== undefined && foldedOffset >= 0) {
                useByteBase = true;
                addrLocal = gByteLocal;
                addrOrOffset = foldedOffset;
                code.localGet(gByteLocal);
                code.i32Load16S(foldedOffset);
                code.localSet(valLocal);
              } else {
                const gLocal = guardBaseLocals.get(s.ramAddr);
                if (gLocal === undefined) {
                  throw new Error(
                    `Internal WASM compiler error: unbound guard base RAM[${s.ramAddr}]`,
                  );
                }
                addrOrOffset = s.offset;
                if (s.offset === 0) {
                  addrLocal = gLocal;
                } else {
                  addrLocal = allocLocal();
                  code.localGet(gLocal);
                  code.i32Const(s.offset);
                  code.op(WasmOp.I32_ADD);
                  code.localSet(addrLocal);
                }
                code.localGet(addrLocal);
                code.i32Const(1);
                code.op(WasmOp.I32_SHL);
                code.i32Load16S(RAM_OFFSET);
                code.localSet(valLocal);
              }
            }
            const info: PromotedLocalInfo = {
              slot: s.slot,
              written: s.written,
              valLocal,
              isConstAddr,
              useByteBase,
              addrOrOffset,
              addrLocal,
            };
            promotedBySlot.set(s.slot, info);
            loopSlots.push(info);
          }
          activePromotedLoops.push({ label: node.label, depth: loopDepth, slots: loopSlots });
        }

        guardRamLocals.clear();
        code.block();
        pushFrame({ kind: 'block', breakLabel: node.label });
        code.loop();
        pushFrame({ kind: 'loop', continueLabel: node.label });

        emitNode(node.body, inGuardFallback, node.staticHalt === true, inDispatchLoop);
        code.br(0); // explicit loop back-edge (WASM loop does not auto-repeat)

        popFrame();
        code.end(); // loop
        popFrame();
        code.end(); // break block

        if (loopSlots.length > 0) {
          activePromotedLoops.pop();
          for (const s of loopSlots) {
            promotedBySlot.delete(s.slot);
          }
        }
        activeLoopDepths.delete(node.label);
        currentLoopDepth--;
        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        guardRamLocals.clear();
        break;
      }
      case 'If': {
        const savedConst = new Map(constMap);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
        const savedGuardByteBase = new Map(guardByteBaseLocals);
        const savedGuardBounds = new Map(guardRangeBounds);
        const savedGuardPtrs = new Map(guardPtrOrigins);
        const armSlots = hotProfile?.ifArmSlots.get(node);
        const emitIncProfileSlot = (slot: number): void => {
          const byteOff = BRANCH_PROFILE_OFFSET + slot * 4;
          code.i32Const(0);
          code.i32Const(0);
          code.i32Load(byteOff);
          code.i32Const(1);
          code.op(WasmOp.I32_ADD);
          code.i32Store(byteOff);
        };
        emitCond(node.condVal, node.cond, node);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        if (armSlots) {
          emitIncProfileSlot(armSlots.thenSlot);
        }
        emitNode(node.thenBranch, inGuardFallback, false, inDispatchLoop);
        if (node.elseBranch) {
          constMap.clear();
          for (const [k, v] of savedConst) constMap.set(k, v);
          guardRamLocals.clear();
          for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
          guardBaseLocals.clear();
          for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
          guardByteBaseLocals.clear();
          for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
          guardRangeBounds.clear();
          for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
          guardPtrOrigins.clear();
          for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
          code.elseOp();
          if (armSlots) {
            emitIncProfileSlot(armSlots.elseSlot);
          }
          emitNode(node.elseBranch, inGuardFallback, false, inDispatchLoop);
        } else if (armSlots) {
          code.elseOp();
          emitIncProfileSlot(armSlots.elseSlot);
        }
        popFrame();
        code.end();
        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardRamLocals.clear();
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        break;
      }
      case 'SelectIf': {
        const writtenLocals = new Set<number>();
        const writtenPromoted = new Set<number>();
        const directAssignVals = new Set<ValId>();
        const selUses = new Map<ValId, number>();
        const bumpSelUse = (v: ValId): void => {
          selUses.set(v, (selUses.get(v) ?? 0) + 1);
        };
        for (const a of node.assigns) {
          if (a.target.kind === 'Local') writtenLocals.add(a.target.slot);
          else writtenPromoted.add(a.target.slot);
          if (a.thenVal !== null) {
            directAssignVals.add(a.thenVal);
            bumpSelUse(a.thenVal);
          }
          if (a.elseVal !== null) {
            directAssignVals.add(a.elseVal);
            bumpSelUse(a.elseVal);
          }
        }
        const allPureOps = [...node.thenOps, ...node.elseOps];
        for (const op of allPureOps) {
          if (op.kind === 'AluUnary') bumpSelUse(op.src);
          else if (op.kind === 'AluBinary') {
            bumpSelUse(op.lhs);
            bumpSelUse(op.rhs);
          }
        }

        const selectLocalDefs = new Set<ValId>();
        const inlineOps = new Map<ValId, (typeof node.thenOps)[number]>();
        const canInlineOps = node.assigns.length === 1;
        let tempIdx = 0;
        const allocSelectTemp = (dst: ValId): number => {
          let localIdx = selectTempLocals[tempIdx];
          if (localIdx === undefined) {
            localIdx = allocLocal();
            selectTempLocals.push(localIdx);
          }
          tempIdx++;
          constMap.delete(dst);
          valToLocal.set(dst, localIdx);
          selectLocalDefs.add(dst);
          return localIdx;
        };

        const emitAluOp = (
          op: (typeof node.thenOps)[number],
          pushVal: (v: ValId) => void,
        ): void => {
          if (op.kind === 'AluUnary') {
            if (op.op === 'Not') {
              pushVal(op.src);
              code.i32Const(-1);
              code.op(WasmOp.I32_XOR);
            } else if (op.op === 'Neg') {
              code.i32Const(0);
              pushVal(op.src);
              code.op(WasmOp.I32_SUB);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            } else if (op.op === 'Inc') {
              pushVal(op.src);
              code.i32Const(1);
              code.op(WasmOp.I32_ADD);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            } else {
              pushVal(op.src);
              code.i32Const(1);
              code.op(WasmOp.I32_SUB);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            }
            return;
          }
          if (op.kind === 'AluBinary') {
            pushVal(op.lhs);
            pushVal(op.rhs);
            if (op.op === 'Add') {
              code.op(WasmOp.I32_ADD);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            } else if (op.op === 'Sub') {
              code.op(WasmOp.I32_SUB);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            } else if (op.op === 'And') {
              code.op(WasmOp.I32_AND);
            } else if (op.op === 'Or') {
              code.op(WasmOp.I32_OR);
            } else {
              code.op(WasmOp.I32_SHL);
              if (!op.noWrap16) code.op(WasmOp.I32_EXTEND16_S);
            }
            return;
          }
          throw new Error(`Internal WASM compiler error: unexpected ALU op ${op.kind} in SelectIf`);
        };

        const emitSelectVal = (v: ValId): void => {
          const inlined = inlineOps.get(v);
          if (!inlined) {
            emitPushVal(v);
            return;
          }
          switch (inlined.kind) {
            case 'Const16':
              code.i32Const(inlined.value | 0);
              break;
            case 'GetGuardBase': {
              const gLocal = guardBaseLocals.get(inlined.ramAddr);
              if (gLocal === undefined) {
                throw new Error(
                  `Internal WASM compiler error: unbound guard base RAM[${inlined.ramAddr}]`,
                );
              }
              code.localGet(gLocal);
              break;
            }
            case 'GetLocal':
              code.localGet(inlined.slot === LocalSlot.A ? LOCAL_A : LOCAL_D);
              break;
            case 'GetPromoted': {
              const info = promotedBySlot.get(inlined.slot);
              if (!info) {
                throw new Error(
                  `Internal WASM compiler error: unbound promoted slot ${inlined.slot}`,
                );
              }
              code.localGet(info.valLocal);
              break;
            }
            case 'AluUnary':
            case 'AluBinary':
              emitAluOp(inlined, emitSelectVal);
              break;
            default:
              throw new Error(
                `Internal WASM compiler error: impure op ${inlined.kind} in SelectIf`,
              );
          }
        };

        for (const op of allPureOps) {
          switch (op.kind) {
            case 'Const16':
              guardPtrOrigins.delete(op.dst);
              selectLocalDefs.add(op.dst);
              if (canInlineOps && selUses.get(op.dst) === 1) {
                inlineOps.set(op.dst, op);
              } else if (inDispatchLoop) {
                code.i32Const(op.value | 0);
                code.localSet(allocSelectTemp(op.dst));
              } else {
                valToLocal.delete(op.dst);
                constMap.set(op.dst, op.value | 0);
              }
              break;
            case 'GetGuardBase': {
              guardPtrOrigins.delete(op.dst);
              const gLocal = guardBaseLocals.get(op.ramAddr);
              if (gLocal === undefined) {
                throw new Error(
                  `Internal WASM compiler error: unbound guard base RAM[${op.ramAddr}]`,
                );
              }
              selectLocalDefs.add(op.dst);
              if (canInlineOps && selUses.get(op.dst) === 1) {
                inlineOps.set(op.dst, op);
              } else {
                constMap.delete(op.dst);
                valToLocal.set(op.dst, gLocal);
              }
              break;
            }
            case 'GetLocal': {
              guardPtrOrigins.delete(op.dst);
              const srcLocal = op.slot === LocalSlot.A ? LOCAL_A : LOCAL_D;
              const canAlias =
                node.assigns.length <= 1 ||
                !writtenLocals.has(op.slot) ||
                !directAssignVals.has(op.dst);
              selectLocalDefs.add(op.dst);
              if (canAlias) {
                if (canInlineOps && selUses.get(op.dst) === 1) {
                  inlineOps.set(op.dst, op);
                } else {
                  constMap.delete(op.dst);
                  valToLocal.set(op.dst, srcLocal);
                }
              } else {
                code.localGet(srcLocal);
                code.localSet(allocSelectTemp(op.dst));
              }
              break;
            }
            case 'GetPromoted': {
              guardPtrOrigins.delete(op.dst);
              const info = promotedBySlot.get(op.slot);
              if (!info) {
                throw new Error(`Internal WASM compiler error: unbound promoted slot ${op.slot}`);
              }
              const canAlias =
                node.assigns.length <= 1 ||
                !writtenPromoted.has(op.slot) ||
                !directAssignVals.has(op.dst);
              selectLocalDefs.add(op.dst);
              if (canAlias) {
                if (canInlineOps && selUses.get(op.dst) === 1) {
                  inlineOps.set(op.dst, op);
                } else {
                  constMap.delete(op.dst);
                  valToLocal.set(op.dst, info.valLocal);
                }
              } else {
                code.localGet(info.valLocal);
                code.localSet(allocSelectTemp(op.dst));
              }
              break;
            }
            case 'AluUnary':
            case 'AluBinary':
              guardPtrOrigins.delete(op.dst);
              selectLocalDefs.add(op.dst);
              if (canInlineOps && selUses.get(op.dst) === 1) {
                inlineOps.set(op.dst, op);
              } else {
                emitAluOp(op, emitSelectVal);
                code.localSet(allocSelectTemp(op.dst));
              }
              break;
            default:
              throw new Error(`Internal WASM compiler error: impure op ${op.kind} in SelectIf`);
          }
        }

        const diffCycles = node.thenCycles !== node.elseCycles;
        const selectCount = node.assigns.length + (diffCycles ? 1 : 0);
        if (selectCount > 1 && selectCondLocal < 0) {
          selectCondLocal = allocLocal();
        }
        let condComputed = false;
        const emitSelectCond = (): void => {
          if (!condComputed) {
            emitCond(node.condVal, node.cond, node);
            if (selectCount > 1) {
              code.localTee(selectCondLocal);
            }
            condComputed = true;
          } else {
            code.localGet(selectCondLocal);
          }
        };

        for (const a of node.assigns) {
          const targetLocal =
            a.target.kind === 'Local'
              ? a.target.slot === LocalSlot.A
                ? LOCAL_A
                : LOCAL_D
              : promotedBySlot.get(a.target.slot)?.valLocal;
          if (targetLocal === undefined) {
            throw new Error(`Internal WASM compiler error: unbound SelectIf target`);
          }
          if (a.thenVal !== null) emitSelectVal(a.thenVal);
          else code.localGet(targetLocal);
          if (a.elseVal !== null) emitSelectVal(a.elseVal);
          else code.localGet(targetLocal);
          emitSelectCond();
          code.op(WasmOp.SELECT);
          code.localSet(targetLocal);
        }

        if (node.thenCycles === 1 && node.elseCycles === 0) {
          code.localGet(LOCAL_BUDGET);
          emitSelectCond();
          code.op(WasmOp.I32_SUB);
          code.localSet(LOCAL_BUDGET);
        } else if (diffCycles) {
          code.localGet(LOCAL_BUDGET);
          code.i32Const(node.thenCycles);
          code.i32Const(node.elseCycles);
          emitSelectCond();
          code.op(WasmOp.SELECT);
          code.op(WasmOp.I32_SUB);
          code.localSet(LOCAL_BUDGET);
        } else if (node.thenCycles > 0) {
          code.localGet(LOCAL_BUDGET);
          code.i32Const(node.thenCycles);
          code.op(WasmOp.I32_SUB);
          code.localSet(LOCAL_BUDGET);
        }

        for (const dst of selectLocalDefs) {
          valToLocal.delete(dst);
          constMap.delete(dst);
          guardPtrOrigins.delete(dst);
        }
        break;
      }
      case 'Guard': {
        const savedConst = new Map(constMap);
        const savedValToLocal = new Map(valToLocal);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
        const savedGuardByteBase = new Map(guardByteBaseLocals);
        const savedGuardBounds = new Map(guardRangeBounds);
        const savedGuardPtrs = new Map(guardPtrOrigins);
        const { pushed, activateFastGuardScopes } = emitGuardChecksAndScopes(
          node.checks,
          node.fastBranch,
        );

        if (pushed === 0) {
          activateFastGuardScopes();
          emitNode(node.fastBranch, false);
          break;
        }

        code.ifVoid();
        pushFrame({ kind: 'if' });
        activateFastGuardScopes();
        emitNode(node.fastBranch, false, false, inDispatchLoop);

        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        valToLocal.clear();
        for (const [k, v] of savedValToLocal) valToLocal.set(k, v);
        guardRamLocals.clear();
        for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        code.elseOp();
        emitNode(node.fallbackBranch, true, false, inDispatchLoop);
        popFrame();
        code.end();

        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        valToLocal.clear();
        for (const [k, v] of savedValToLocal) valToLocal.set(k, v);
        guardRamLocals.clear();
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        break;
      }
      case 'SwitchPc': {
        const savedConst = new Map(constMap);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
        const savedGuardByteBase = new Map(guardByteBaseLocals);
        const savedGuardBounds = new Map(guardRangeBounds);
        const savedGuardPtrs = new Map(guardPtrOrigins);
        const tLocal = allocLocal();
        emitPushVal(node.targetVal);
        code.i32Const(0x7fff);
        code.op(WasmOp.I32_AND);
        code.localSet(tLocal);

        for (const c of node.cases) {
          constMap.clear();
          for (const [k, v] of savedConst) constMap.set(k, v);
          guardRamLocals.clear();
          for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
          guardBaseLocals.clear();
          for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
          guardByteBaseLocals.clear();
          for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
          guardRangeBounds.clear();
          for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
          guardPtrOrigins.clear();
          for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
          code.localGet(tLocal);
          code.i32Const(c.targetPc & 0x7fff);
          code.op(WasmOp.I32_EQ);
          code.ifVoid();
          pushFrame({ kind: 'if' });
          emitNode(c.branch, inGuardFallback, false, inDispatchLoop);
          code.elseOp();
        }
        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardRamLocals.clear();
        for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        emitNode(node.fallbackBranch, true, false, inDispatchLoop);
        node.cases.forEach(() => {
          popFrame();
          code.end();
        });
        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardRamLocals.clear();
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        break;
      }
      case 'Br':
        emitPromotedFlushes(node.label, false);
        code.br(findContinueDepth(node.label));
        break;
      case 'Break':
        emitPromotedFlushes(node.label, true);
        code.br(findBreakDepth(node.label));
        break;
      case 'SetDispatch':
        code.i32Const(node.targetBlock);
        code.localSet(dispatchLocal);
        break;
      case 'Safepoint': {
        const resumePc = node.resumePc & 0x7fff;
        if (inStaticHaltLoop) {
          code.i32Const(0);
          code.i32Load(WASM_SCRATCH_FAST_HALT);
          code.ifVoid();
          pushFrame({ kind: 'if' });
          emitPromotedFlushes();
          emitTaggedReturn(WasmExitTag.SUSPECT_HALT, resumePc, -1, node.coldExit, LOCAL_BUDGET);
          popFrame();
          code.end();
        }
        code.localGet(LOCAL_BUDGET);
        code.i32Const(0);
        code.op(WasmOp.I32_LE_S);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        emitPromotedFlushes();
        if (inGuardFallback && reportGuardFallback) {
          emitStoreSourcePc();
          emitTaggedReturn(WasmExitTag.GUARD_FALLBACK, resumePc, -1, node.coldExit, LOCAL_BUDGET);
        } else {
          emitTaggedReturn(WasmExitTag.CONTINUE, resumePc, -1, node.coldExit, LOCAL_BUDGET);
        }
        popFrame();
        code.end();
        break;
      }
      case 'Exit':
        emitExit(
          node.target,
          node.coldExit,
          inGuardFallback,
          false,
          node.staticHalt === true,
          node.selfHaltPc,
        );
        break;
      case 'ExitCond': {
        emitPromotedFlushes();
        emitCond(node.condVal, node.cond, node);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        emitExit(node.trueTarget, node.coldExit, inGuardFallback, true, false);
        code.elseOp();
        emitExit(node.falseTarget, node.coldExit, inGuardFallback, true, false);
        popFrame();
        code.end();
        break;
      }
      case 'DispatchLoop': {
        const savedConst = new Map(constMap);
        const savedGuardBase = new Map(guardBaseLocals);
        const savedGuardByteBase = new Map(guardByteBaseLocals);
        const savedGuardBounds = new Map(guardRangeBounds);
        const savedGuardPtrs = new Map(guardPtrOrigins);
        const caseCount = node.cases.length;
        if (caseCount === 0) {
          emitTaggedReturn(
            inGuardFallback && reportGuardFallback
              ? WasmExitTag.GUARD_FALLBACK
              : WasmExitTag.CONTINUE,
            entryPc,
            -1,
            undefined,
            LOCAL_BUDGET,
          );
          break;
        }
        let maxId = 0;
        const idToIdx = new Map<number, number>();
        for (let i = 0; i < caseCount; i++) {
          const c = node.cases[i];
          if (!c) continue;
          idToIdx.set(c.blockId, i);
          if (c.blockId > maxId) maxId = c.blockId;
        }
        const targets: number[] = [];
        for (let id = 0; id <= maxId; id++) {
          targets.push(idToIdx.get(id) ?? caseCount);
        }

        // Pre-allocate locals for all value-producing ops inside cases so cross-case uses
        // resolve cleanly regardless of case emission order.
        const preAllocCaseVals = (n: StructuredNode): void => {
          switch (n.kind) {
            case 'Seq':
              for (const ch of n.nodes) preAllocCaseVals(ch);
              break;
            case 'Loop':
              preAllocCaseVals(n.body);
              break;
            case 'If':
              preAllocCaseVals(n.thenBranch);
              if (n.elseBranch) preAllocCaseVals(n.elseBranch);
              break;
            case 'SelectIf':
              for (const op of [...n.thenOps, ...n.elseOps]) {
                if ('dst' in op) getOrAllocValLocal(op.dst);
              }
              break;
            case 'Guard':
              preAllocCaseVals(n.fastBranch);
              preAllocCaseVals(n.fallbackBranch);
              break;
            case 'SwitchPc':
              for (const sc of n.cases) preAllocCaseVals(sc.branch);
              preAllocCaseVals(n.fallbackBranch);
              break;
            case 'DispatchLoop':
              for (const dc of n.cases) preAllocCaseVals(dc.body);
              break;
            case 'Ops':
              for (const op of n.ops) {
                if (
                  op.kind === 'Const16' ||
                  op.kind === 'IllegalOpcode' ||
                  op.kind === 'GetLocal' ||
                  op.kind === 'GetGuardBase' ||
                  op.kind === 'GetPromoted' ||
                  op.kind === 'AluUnary' ||
                  op.kind === 'AluBinary' ||
                  op.kind === 'LoadRam'
                ) {
                  getOrAllocValLocal(op.dst);
                }
              }
              break;
            default:
              break;
          }
        };
        for (const c of node.cases) {
          preAllocCaseVals(c.body);
        }

        guardRamLocals.clear();
        code.block();
        pushFrame({ kind: 'block', breakLabel: node.label });
        code.loop();
        pushFrame({ kind: 'loop', continueLabel: node.label });
        // Default block + one block per case (innermost = case 0).
        for (let i = 0; i <= caseCount; i++) {
          code.block();
          pushFrame({ kind: 'block' });
        }
        code.localGet(dispatchLocal);
        code.brTable(targets, caseCount);

        for (let i = 0; i < caseCount; i++) {
          popFrame();
          code.end();
          const c = node.cases[i];
          if (c) {
            constMap.clear();
            for (const [k, v] of savedConst) constMap.set(k, v);
            guardRamLocals.clear();
            guardBaseLocals.clear();
            for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
            guardByteBaseLocals.clear();
            for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
            guardRangeBounds.clear();
            for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
            guardPtrOrigins.clear();
            for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
            emitNode(c.body, inGuardFallback, false, true);
          }
          code.br(findContinueDepth(node.label));
        }

        // Default case block close.
        popFrame();
        code.end();
        if (inGuardFallback && reportGuardFallback) {
          emitStoreSourcePc();
          emitTaggedReturn(WasmExitTag.GUARD_FALLBACK, entryPc, -1, undefined, LOCAL_BUDGET);
        } else {
          emitTaggedReturn(WasmExitTag.CONTINUE, entryPc, -1, undefined, LOCAL_BUDGET);
        }

        popFrame();
        code.end(); // loop
        popFrame();
        code.end(); // break block

        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        guardByteBaseLocals.clear();
        for (const [k, v] of savedGuardByteBase) guardByteBaseLocals.set(k, v);
        guardRangeBounds.clear();
        for (const [k, v] of savedGuardBounds) guardRangeBounds.set(k, v);
        guardPtrOrigins.clear();
        for (const [k, v] of savedGuardPtrs) guardPtrOrigins.set(k, v);
        guardRamLocals.clear();
        break;
      }
    }
  };

  if (hotProfile) {
    const pLocal = allocLocal();
    const countOff = BRANCH_PROFILE_OFFSET + hotProfile.entryCountSlot * 4;
    const sampleLimit = hotProfile.sampleLimit ?? BRANCH_PROFILE_SAMPLES;
    if (sampleLimit > 0) {
      code.i32Const(0);
      code.i32Load(countOff);
      code.localTee(pLocal);
      code.i32Const(sampleLimit);
      code.op(WasmOp.I32_GE_S);
      code.ifVoid();
      emitStoreSourcePc();
      code.i32Const((WasmExitTag.BRANCH_PROFILE << 16) | (entryPc & 0x7fff));
      code.localGet(LOCAL_A);
      code.localGet(LOCAL_D);
      code.localGet(LOCAL_BUDGET);
      code.ret();
      code.end();

      code.i32Const(0);
      code.localGet(pLocal);
      code.i32Const(1);
      code.op(WasmOp.I32_ADD);
      code.i32Store(countOff);
    } else {
      code.i32Const(0);
      code.i32Const(0);
      code.i32Load(countOff);
      code.i32Const(1);
      code.op(WasmOp.I32_ADD);
      code.i32Store(countOff);
    }

    if (hotProfile.entryDSlot >= 0) {
      const candOff = BRANCH_PROFILE_OFFSET + hotProfile.entryDSlot * 4;
      const netOff = candOff + 4;
      code.i32Const(0);
      code.i32Load(netOff);
      code.localTee(pLocal);
      code.op(WasmOp.I32_EQZ);
      code.ifVoid();
      code.i32Const(0);
      code.localGet(LOCAL_D);
      code.i32Store(candOff);
      code.i32Const(0);
      code.i32Const(1);
      code.i32Store(netOff);
      code.elseOp();
      code.i32Const(0);
      code.i32Load(candOff);
      code.localGet(LOCAL_D);
      code.op(WasmOp.I32_EQ);
      code.ifVoid();
      code.i32Const(0);
      code.localGet(pLocal);
      code.i32Const(1);
      code.op(WasmOp.I32_ADD);
      code.i32Store(netOff);
      code.elseOp();
      code.i32Const(0);
      code.localGet(pLocal);
      code.i32Const(1);
      code.op(WasmOp.I32_SUB);
      code.i32Store(netOff);
      code.end();
      code.end();
    }
  }

  if (topGuard !== null) {
    const { pushed, activateFastGuardScopes } = emitGuardChecksAndScopes(
      topGuard.checks,
      topGuard.fastBranch,
    );
    if (pushed > 0) {
      code.op(WasmOp.I32_EQZ);
      code.ifVoid();
      pushFrame({ kind: 'if' });
      code.localGet(LOCAL_PC);
      code.localGet(LOCAL_A);
      code.localGet(LOCAL_D);
      code.localGet(LOCAL_BUDGET);
      if (useTailCalls) {
        code.returnCall(topGuardFallbackFuncIdx);
      } else {
        code.call(topGuardFallbackFuncIdx);
        code.ret();
      }
      popFrame();
      code.end();
    }
    activateFastGuardScopes();
    emitNode(topGuard.fastBranch, false, false, false);
  } else {
    emitNode(rootBody, initialInGuardFallback, false, false);
  }
  code.op(WasmOp.UNREACHABLE);
  code.end();

  return encodeFunctionBody(nextLocal - FIRST_EXTRA_LOCAL, code.toUint8Array());
}

/**
 * Emits a single WebAssembly module containing one or more compiled regions and active
 * element segments that install them directly into the imported `env.tbl` dispatch table.
 */
export function emitWasmRegionBatch(
  items: readonly WasmRegionBatchItem[],
  options: WasmBatchOptions,
): Uint8Array {
  if (items.length === 0) {
    throw new RangeError('emitWasmRegionBatch requires at least one region item');
  }
  const needsOnWarn = items.some((it) => it.profile.illegalAccessMode === IllegalAccessMode.WARN);
  const needsMmio = items.some((it) => it.profile.pluginsEnabled);

  const types: Uint8Array[] = [REGION_FUNC_TYPE];
  const imports: Uint8Array[] = [
    encodeMemoryImport('env', 'mem', INITIAL_WASM_PAGES, MAX_WASM_PAGES, options.isSharedMemory),
    encodeTableImport('env', 'tbl', MAX_ROM_WORDS),
  ];

  let nextImportFuncIdx = 0;
  let onWarnFuncIdx = -1;
  let mmioReadFuncIdx = -1;
  let mmioWriteFuncIdx = -1;

  if (needsOnWarn) {
    const onWarnTypeIdx = types.length;
    types.push(ON_WARN_FUNC_TYPE);
    imports.push(encodeFuncImport('env', 'onWarn', onWarnTypeIdx));
    onWarnFuncIdx = nextImportFuncIdx++;
  }
  if (needsMmio) {
    const mmioReadTypeIdx = types.length;
    types.push(MMIO_READ_FUNC_TYPE);
    imports.push(encodeFuncImport('env', 'mmioRead', mmioReadTypeIdx));
    mmioReadFuncIdx = nextImportFuncIdx++;

    const mmioWriteTypeIdx = types.length;
    types.push(MMIO_WRITE_FUNC_TYPE);
    imports.push(encodeFuncImport('env', 'mmioWrite', mmioWriteTypeIdx));
    mmioWriteFuncIdx = nextImportFuncIdx++;
  }

  const importIndices: WasmBatchImportIndices = {
    onWarnFuncIdx,
    mmioReadFuncIdx,
    mmioWriteFuncIdx,
  };

  const seenPcs = new Set<number>();
  const funcTypeIndices: Uint8Array[] = [];
  const elemSegments: Uint8Array[] = [];
  const useDirectCalls = options.useTailCalls && options.enableDirectCalls !== false;
  const directTargetFuncIdx = useDirectCalls ? new Map<number, number>() : null;
  const useOutOfLineGuard = options.outOfLineGuardFallback !== false;
  const coldFallbackJobs: {
    readonly item: WasmRegionBatchItem;
    readonly fallbackNode: StructuredNode;
  }[] = [];
  const coldFuncIdxByItem: number[] = new Array<number>(items.length).fill(-1);

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (!item) continue;
    const pc = item.entryPc & 0x7fff;
    if (pc !== item.entryPc || pc >= MAX_ROM_WORDS) {
      throw new RangeError(`Invalid WASM region entry PC: ${item.entryPc}`);
    }
    if (seenPcs.has(pc)) {
      throw new RangeError(`Duplicate WASM region entry PC in batch: ${pc}`);
    }
    seenPcs.add(pc);
    const funcIdx = nextImportFuncIdx + i;
    funcTypeIndices.push(new Uint8Array([0]));
    elemSegments.push(encodeActiveElemSegment(pc, [funcIdx]));
    // Exclude PROFILING targets so callers keep dispatching via env.tbl until profiling finishes.
    if (
      directTargetFuncIdx &&
      item.emitOptions?.profileIndirectExits !== true &&
      item.emitOptions?.hotProfile === undefined
    ) {
      directTargetFuncIdx.set(pc, funcIdx);
    }
    if (
      useOutOfLineGuard &&
      item.structured.body.kind === 'Guard' &&
      item.structured.body.checks.length > 0
    ) {
      const coldIdx = nextImportFuncIdx + items.length + coldFallbackJobs.length;
      coldFuncIdxByItem[i] = coldIdx;
      funcTypeIndices.push(new Uint8Array([0]));
      coldFallbackJobs.push({ item, fallbackNode: item.structured.body.fallbackBranch });
    }
  }

  const enableStackForwarding = options.enableStackForwarding !== false;
  const bodies: Uint8Array[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (!item) continue;
    bodies.push(
      emitRegionBody(
        item,
        options.useTailCalls,
        importIndices,
        directTargetFuncIdx,
        enableStackForwarding,
        options.killsA,
        options.killsD,
        coldFuncIdxByItem[i] ?? -1,
      ),
    );
  }
  for (const job of coldFallbackJobs) {
    bodies.push(
      emitRegionBody(
        job.item,
        options.useTailCalls,
        importIndices,
        directTargetFuncIdx,
        enableStackForwarding,
        options.killsA,
        options.killsD,
        -1,
        job.fallbackNode,
        true,
        true,
      ),
    );
  }

  const typeSec = encodeSection(WasmSectionId.TYPE, encodeVec(types));
  const importSec = encodeSection(WasmSectionId.IMPORT, encodeVec(imports));
  const funcSec = encodeSection(WasmSectionId.FUNCTION, encodeVec(funcTypeIndices));
  const elemSec = encodeSection(WasmSectionId.ELEMENT, encodeVec(elemSegments));
  const codeSec = encodeSection(WasmSectionId.CODE, encodeVec(bodies));
  return encodeWasmModule([typeSec, importSec, funcSec, elemSec, codeSec]);
}
