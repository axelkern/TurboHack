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
import type {
  ColdExitValues,
  StructuredNode,
  StructuredRegion,
} from '../structurer/structuredIr.js';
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
} as const;
export type WasmExitTagValue = (typeof WasmExitTag)[keyof typeof WasmExitTag];

/** Per-region profiling and fallback emission options for WASM code generation. */
export interface WasmEmitOptions {
  readonly profileIndirectExits?: boolean;
  readonly reportGuardFallback?: boolean;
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

interface RegionScan {
  readonly totalAddCycles: number;
  readonly singleAddCyclesCount: number;
  readonly opsBlockCount: number;
  readonly hasDispatchLoop: boolean;
}

function scanStructuredRegion(root: StructuredNode): RegionScan {
  let totalAddCycles = 0;
  let singleAddCyclesCount = 0;
  let opsBlockCount = 0;
  let hasDispatchLoop = false;

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        walk(node.body);
        break;
      case 'If':
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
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
        hasDispatchLoop = true;
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        opsBlockCount++;
        for (const op of node.ops) {
          if (op.kind === 'AddCycles') {
            totalAddCycles++;
            singleAddCyclesCount = op.count;
          }
        }
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
      case 'Safepoint':
      case 'Exit':
      case 'ExitCond':
        break;
    }
  };

  walk(root);
  return { totalAddCycles, singleAddCyclesCount, opsBlockCount, hasDispatchLoop };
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
  readonly addrOrOffset: number;
  readonly addrLocal: number;
}

interface ActivePromotedLoop {
  readonly label: string;
  readonly depth: number;
  readonly slots: readonly PromotedLocalInfo[];
}

function emitRegionBody(
  item: WasmRegionBatchItem,
  useTailCalls: boolean,
  importIndices: WasmBatchImportIndices,
  directTargetFuncIdx: ReadonlyMap<number, number> | null,
): Uint8Array {
  const { entryPc, structured, profile, emitOptions } = item;
  const isWarnMode = profile.illegalAccessMode === IllegalAccessMode.WARN;
  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const pluginsEnabled = profile.pluginsEnabled;
  const profileIndirectExits = emitOptions?.profileIndirectExits === true;
  const reportGuardFallback = emitOptions?.reportGuardFallback !== false;
  const scan = scanStructuredRegion(structured.body);
  // Disable single-budget inlining in STOP mode so LOCAL_BUDGET stays exact at faulting ops.
  const inlineSingleBudget =
    !structured.hasLoop && scan.totalAddCycles === 1 && scan.opsBlockCount === 1 && !isStopMode;

  const code = new WasmCodeWriter(256);
  let nextLocal = FIRST_EXTRA_LOCAL;
  const allocLocal = (): number => nextLocal++;

  const dispatchLocal = scan.hasDispatchLoop ? allocLocal() : -1;
  // Track scoped Const16 bindings so fast/fallback branches sharing ValIds never collide.
  const constMap = new Map<ValId, number>();
  const valToLocal = new Map<ValId, number>();
  const guardRamLocals = new Map<number, number>();
  const guardBaseLocals = new Map<number, number>();
  const promotedBySlot = new Map<number, PromotedLocalInfo>();
  const activeLoopDepths = new Map<string, number>();
  const activePromotedLoops: ActivePromotedLoop[] = [];
  const controlStack: ControlFrame[] = [];
  let currentLoopDepth = 0;

  // Scratch locals for single-budget exit math, indirect PC masking, and MMIO write results.
  let singleBudgetTemp = -1;
  let exitPcTemp = -1;
  let mmioTmpLocal = -1;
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

  const emitCond = (condVal: ValId, cond: BranchCond): void => {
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
    emitColdA(cold);
    emitColdD(cold);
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

      code.localGet(budgetLocal);
      code.i32Const(0);
      code.op(WasmOp.I32_GT_S);
      code.ifVoid();
      pushFrame({ kind: 'if' });
      if (useTailCalls) {
        const directFuncIdx = directTargetFuncIdx?.get(nextPc);
        code.i32Const(nextPc);
        emitColdA(cold);
        emitColdD(cold);
        code.localGet(budgetLocal);
        if (directFuncIdx !== undefined) {
          code.returnCall(directFuncIdx);
        } else {
          code.i32Const(nextPc);
          code.returnCallIndirect(0, 0);
        }
      } else {
        emitTaggedReturn(WasmExitTag.CHAIN, nextPc, -1, cold, budgetLocal);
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

    for (const op of node.ops) {
      switch (op.kind) {
        case 'Const16':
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
          const srcLocal = op.slot === LocalSlot.A ? LOCAL_A : LOCAL_D;
          const isReadOnly = op.slot === LocalSlot.A ? !structured.writesA : !structured.writesD;
          if (isReadOnly) {
            constMap.delete(op.dst);
            valToLocal.set(op.dst, srcLocal);
          } else {
            const dstLocal = getOrAllocValLocal(op.dst);
            code.localGet(srcLocal);
            code.localSet(dstLocal);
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
          break;
        }
        case 'GetPromoted': {
          const info = promotedBySlot.get(op.slot);
          if (!info) {
            throw new Error(`Internal WASM compiler error: unbound promoted slot ${op.slot}`);
          }
          if (!info.written) {
            constMap.delete(op.dst);
            valToLocal.set(op.dst, info.valLocal);
          } else {
            const dstLocal = getOrAllocValLocal(op.dst);
            code.localGet(info.valLocal);
            code.localSet(dstLocal);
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
          const dstLocal = getOrAllocValLocal(op.dst);
          if (op.op === 'Not') {
            emitPushVal(op.src);
            code.i32Const(-1);
            code.op(WasmOp.I32_XOR);
          } else if (op.op === 'Neg') {
            code.i32Const(0);
            emitPushVal(op.src);
            code.op(WasmOp.I32_SUB);
            code.op(WasmOp.I32_EXTEND16_S);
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
          code.localSet(dstLocal);
          break;
        }
        case 'AluBinary': {
          const dstLocal = getOrAllocValLocal(op.dst);
          emitPushVal(op.lhs);
          emitPushVal(op.rhs);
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
            code.op(WasmOp.I32_EXTEND16_S);
          }
          code.localSet(dstLocal);
          break;
        }
        case 'LoadRam': {
          const c = op.constAddr;
          if (c !== null && c >= 0 && c <= HACK_KBD_ADDR) {
            const gLocal = guardRamLocals.get(c);
            if (gLocal !== undefined) {
              constMap.delete(op.dst);
              valToLocal.set(op.dst, gLocal);
              break;
            }
            const dstLocal = getOrAllocValLocal(op.dst);
            emitRamLoadConst(c);
            code.localSet(dstLocal);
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
            const dstLocal = getOrAllocValLocal(op.dst);
            if (op.pureRamGuardSafe || op.vramGuardSafe) {
              emitRamLoadDyn(op.addr, true);
              code.localSet(dstLocal);
            } else if (pluginsEnabled) {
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
              code.localSet(dstLocal);
            } else if (isWarnMode) {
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
            emitPushVal(op.addr);
            code.i32Const(1);
            code.op(WasmOp.I32_SHL);
            emitPushVal(op.val);
            code.i32Store16(RAM_OFFSET);
          } else if (op.vramGuardSafe) {
            emitPushVal(op.addr);
            code.i32Const(1);
            code.op(WasmOp.I32_SHL);
            emitPushVal(op.val);
            code.i32Store16(RAM_OFFSET);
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

    if (pendingVramWrites > 0) {
      emitVramCounterAdd(pendingVramWrites);
    }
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
        const loopDepth = ++currentLoopDepth;
        activeLoopDepths.set(node.label, loopDepth);
        const loopSlots: PromotedLocalInfo[] = [];

        if (node.promotedSlots && node.promotedSlots.length > 0) {
          for (const s of node.promotedSlots) {
            const valLocal = allocLocal();
            let isConstAddr = true;
            let addrOrOffset = s.ramAddr & 0xffff;
            let addrLocal = -1;

            if (s.kind === 'ConstRam') {
              emitRamLoadConst(addrOrOffset);
              code.localSet(valLocal);
            } else {
              isConstAddr = false;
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
            const info: PromotedLocalInfo = {
              slot: s.slot,
              written: s.written,
              valLocal,
              isConstAddr,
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
        guardRamLocals.clear();
        break;
      }
      case 'If': {
        const savedConst = new Map(constMap);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
        emitCond(node.condVal, node.cond);
        code.ifVoid();
        pushFrame({ kind: 'if' });
        emitNode(node.thenBranch, inGuardFallback, false, inDispatchLoop);
        if (node.elseBranch) {
          constMap.clear();
          for (const [k, v] of savedConst) constMap.set(k, v);
          guardRamLocals.clear();
          for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
          guardBaseLocals.clear();
          for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
          code.elseOp();
          emitNode(node.elseBranch, inGuardFallback, false, inDispatchLoop);
        }
        popFrame();
        code.end();
        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        guardRamLocals.clear();
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
        break;
      }
      case 'Guard': {
        const savedConst = new Map(constMap);
        const savedValToLocal = new Map(valToLocal);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
        const rangeLocals = new Map<number, number>();

        for (const chk of node.checks) {
          if (chk.kind === 'Range' && !rangeLocals.has(chk.ramAddr)) {
            const gLocal = allocLocal();
            emitRamLoadConst(chk.ramAddr);
            code.localSet(gLocal);
            rangeLocals.set(chk.ramAddr, gLocal);
          }
        }

        let pushed = 0;
        for (const chk of node.checks) {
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

        if (pushed === 0) {
          emitNode(node.fastBranch, false);
          break;
        }

        code.ifVoid();
        pushFrame({ kind: 'if' });
        for (const [ramAddr, gLocal] of rangeLocals) {
          guardRamLocals.set(ramAddr & 0xffff, gLocal);
          guardBaseLocals.set(ramAddr, gLocal);
        }
        emitNode(node.fastBranch, false, false, inDispatchLoop);

        constMap.clear();
        for (const [k, v] of savedConst) constMap.set(k, v);
        valToLocal.clear();
        for (const [k, v] of savedValToLocal) valToLocal.set(k, v);
        guardRamLocals.clear();
        for (const [k, v] of savedGuardRam) guardRamLocals.set(k, v);
        guardBaseLocals.clear();
        for (const [k, v] of savedGuardBase) guardBaseLocals.set(k, v);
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
        break;
      }
      case 'SwitchPc': {
        const savedConst = new Map(constMap);
        const savedGuardRam = new Map(guardRamLocals);
        const savedGuardBase = new Map(guardBaseLocals);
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
        emitCond(node.condVal, node.cond);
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
        guardRamLocals.clear();
        break;
      }
    }
  };

  emitNode(structured.body);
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
    // Exclude PROFILING targets so callers keep dispatching via env.tbl until PIC finishes.
    if (directTargetFuncIdx && item.emitOptions?.profileIndirectExits !== true) {
      directTargetFuncIdx.set(pc, funcIdx);
    }
  }

  const bodies: Uint8Array[] = [];
  for (const item of items) {
    bodies.push(emitRegionBody(item, options.useTailCalls, importIndices, directTargetFuncIdx));
  }

  const typeSec = encodeSection(WasmSectionId.TYPE, encodeVec(types));
  const importSec = encodeSection(WasmSectionId.IMPORT, encodeVec(imports));
  const funcSec = encodeSection(WasmSectionId.FUNCTION, encodeVec(funcTypeIndices));
  const elemSec = encodeSection(WasmSectionId.ELEMENT, encodeVec(elemSegments));
  const codeSec = encodeSection(WasmSectionId.CODE, encodeVec(bodies));
  return encodeWasmModule([typeSec, importSec, funcSec, elemSec, codeSec]);
}
