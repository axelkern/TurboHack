/**
 * Purpose: Unit and differential tests for P4 #12 inter-block memory optimization
 * (`runInterBlockMemoryPass`) and cross-block SSA safety in `optimizer.ts` / `jsEmitter.ts`.
 * Verifies dominator-aware pure-RAM forwarding, redundant-store elimination, backward inter-block
 * DSE, cold-branch store sinking, alias/MMIO/VRAM/fault/safepoint soundness, and lexical scoping
 * (including irreducible `DispatchLoop` CFGs).
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { runInterBlockMemoryPass } from '../../src/compiler/ir/interBlockMemory.js';
import { optimizeRegion } from '../../src/compiler/ir/optimizer.js';
import { LocalSlot, type IrRegion } from '../../src/compiler/ir/ssaIr.js';
import type { GuardedPointerRange } from '../../src/compiler/ir/guardedPointerSsa.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { structureRegion, wrapGuardedRegion } from '../../src/compiler/structurer/structurer.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  TelemetryFlag,
  type IllegalAccessModeValue,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

const IGNORE_PROFILE = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
const STOP_PROFILE = makeCompileProfile(IllegalAccessMode.STOP, false, false, false);
const VRAM_IGNORE_PROFILE = makeCompileProfile(IllegalAccessMode.IGNORE, true, false, false);

function verifyDifferential(
  source: string,
  cycles: number,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly countVramWrites?: boolean;
    readonly initRam?: readonly [number, number][];
    readonly kbdValue?: number;
    readonly initialA?: number;
    readonly initialD?: number;
    readonly initialPc?: number;
  } = {},
): {
  readonly refRam: Int16Array;
  readonly jitRam: Int16Array;
  readonly refVramWrites: bigint;
  readonly jitVramWrites: bigint;
} {
  const rom = assembleHackAsm(source, 'ibm-test.asm');
  const refAlloc = createSharedMemory(false);
  const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
  const jitAlloc = createSharedMemory(false);
  const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);

  const mode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;

  for (const views of [refViews, jitViews]) {
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
    views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
  }

  const cpu = new HackInterpreter(refViews);
  const jitCpu = new HackInterpreter(jitViews);
  const jit = new JsJitRuntime(jitViews, jitCpu);

  cpu.loadRom(rom.instructions);
  jitCpu.loadRom(rom.instructions);
  jit.onRomLoaded(rom.instructions.length);

  if (opts.kbdValue !== undefined) {
    cpu.views.ram[24576] = opts.kbdValue;
    jitCpu.views.ram[24576] = opts.kbdValue;
  }
  if (opts.initRam) {
    for (const [addr, val] of opts.initRam) {
      cpu.views.ram[addr] = val;
      jitCpu.views.ram[addr] = val;
    }
  }
  if (opts.initialA !== undefined) {
    cpu.regA = opts.initialA;
    jitCpu.regA = opts.initialA;
  }
  if (opts.initialD !== undefined) {
    cpu.regD = opts.initialD;
    jitCpu.regD = opts.initialD;
  }
  if (opts.initialPc !== undefined) {
    cpu.regPc = opts.initialPc;
    jitCpu.regPc = opts.initialPc;
  }

  const refRes = cpu.runCycles(cycles, false);
  const jitRes = jit.runCycles(cycles, true);

  expect(jitRes.fault).toEqual(refRes.fault);
  expect(jitRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
  expect(jitCpu.regPc).toBe(cpu.regPc);
  expect(jitCpu.regA).toBe(cpu.regA);
  expect(jitCpu.regD).toBe(cpu.regD);
  expect(jitCpu.warningCount).toBe(cpu.warningCount);
  expect(jitCpu.vramWrites).toBe(cpu.vramWrites);
  expect(jitCpu.views.ram.subarray(0, 24576)).toEqual(cpu.views.ram.subarray(0, 24576));

  return {
    refRam: cpu.views.ram,
    jitRam: jitCpu.views.ram,
    refVramWrites: cpu.vramWrites,
    jitVramWrites: jitCpu.vramWrites,
  };
}

function makePtr(ramAddr: number, overrides?: Partial<GuardedPointerRange>): GuardedPointerRange {
  return {
    ramAddr,
    kind: 'PURE_RAM',
    safeLo: 256,
    safeHi: 2048,
    minOffset: -2,
    maxOffset: 4,
    minInclusive: 258,
    maxExclusive: 2044,
    accessCount: 2,
    hasStore: true,
    ...overrides,
  };
}

describe('interBlockMemory (P4 #12)', () => {
  it('eliminates dead stores across diamond merges and redundant GetGuardBase writes', () => {
    const ptr0 = makePtr(0, { minOffset: -1, maxOffset: 2, minInclusive: 257, maxExclusive: 2046 });
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 20,
      guardSafeRanges: [{ lo: 256, hi: 2048 }],
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 4,
          ops: [
            { kind: 'GetGuardBase', dst: 1, ramAddr: 0 },
            { kind: 'Const16', dst: 2, value: 1 },
            { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2, noWrap16: true },
            {
              kind: 'StoreRam',
              addr: 4,
              val: 3,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 0,
            },
            { kind: 'GetLocal', dst: 5, slot: LocalSlot.D },
          ],
          term: { kind: 'Branch', condVal: 5, cond: 'JEQ', trueBlock: 1, falseBlock: 2 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 4,
          endPc: 6,
          ops: [{ kind: 'AddCycles', count: 2 }],
          term: { kind: 'Jump', targetBlock: 3 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 6,
          endPc: 8,
          ops: [{ kind: 'AddCycles', count: 3 }],
          term: { kind: 'Jump', targetBlock: 3 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 3,
          startPc: 8,
          endPc: 10,
          ops: [
            { kind: 'GetGuardBase', dst: 6, ramAddr: 0 },
            {
              kind: 'StoreRam',
              addr: 7,
              val: 6,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 0,
            },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };

    const res = runInterBlockMemoryPass(ir, IGNORE_PROFILE, [ptr0]);
    expect(res.changed).toBe(true);
    expect(res.eliminatedStores).toBe(2);
    expect(ir.blocks[0]?.ops.some((op) => op.kind === 'StoreRam')).toBe(false);
    expect(ir.blocks[3]?.ops.some((op) => op.kind === 'StoreRam')).toBe(false);

    // End-to-end differential parity on equivalent Hack ASM diamond.
    const asm = `
      @0
      M=M+1
      @ELSE
      D;JEQ
      @1
      D=D+A
      @MERGE
      0;JMP
      (ELSE)
      @2
      D=D+A
      (MERGE)
      @0
      M=M-1
      (DONE)
      @DONE
      0;JMP
    `;
    verifyDifferential(asm, 40, { initRam: [[0, 300]], initialD: 0 });
    verifyDifferential(asm, 40, { initRam: [[0, 300]], initialD: 5 });
  });

  it('forwards non-constant SSA values across dominated blocks and cascades DSE', () => {
    const ptr1 = makePtr(1, { minOffset: 0, maxOffset: 4, minInclusive: 256, maxExclusive: 2044 });
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 30,
      guardSafeRanges: [{ lo: 256, hi: 2048 }],
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 5,
          ops: [
            { kind: 'GetGuardBase', dst: 1, ramAddr: 1 },
            { kind: 'Const16', dst: 2, value: 2 },
            { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2, noWrap16: true },
            {
              kind: 'LoadRam',
              dst: 4,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 20,
            },
            {
              kind: 'StoreRam',
              addr: 3,
              val: 4,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
            { kind: 'GetLocal', dst: 5, slot: LocalSlot.D },
          ],
          term: { kind: 'Branch', condVal: 5, cond: 'JGT', trueBlock: 1, falseBlock: 2 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 5,
          endPc: 8,
          ops: [
            { kind: 'GetGuardBase', dst: 6, ramAddr: 1 },
            { kind: 'Const16', dst: 7, value: 2 },
            { kind: 'AluBinary', dst: 8, op: 'Add', lhs: 6, rhs: 7, noWrap16: true },
            {
              kind: 'LoadRam',
              dst: 9,
              addr: 8,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 9,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 21,
            },
          ],
          term: { kind: 'Jump', targetBlock: 3 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 8,
          endPc: 10,
          ops: [{ kind: 'AddCycles', count: 2 }],
          term: { kind: 'Jump', targetBlock: 3 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 3,
          startPc: 10,
          endPc: 14,
          ops: [
            { kind: 'GetGuardBase', dst: 10, ramAddr: 1 },
            { kind: 'Const16', dst: 11, value: 2 },
            { kind: 'AluBinary', dst: 12, op: 'Add', lhs: 10, rhs: 11, noWrap16: true },
            { kind: 'Const16', dst: 13, value: 77 },
            {
              kind: 'StoreRam',
              addr: 12,
              val: 13,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 14 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };

    const res = runInterBlockMemoryPass(ir, IGNORE_PROFILE, [ptr1]);
    expect(res.forwardedLoads).toBe(1);
    expect(res.eliminatedStores).toBe(1);
    optimizeRegion(ir, IGNORE_PROFILE);
    // B0's dead store to ram[__g1 + 2] is gone and B1's store to ram[21] uses forwarded v4.
    expect(ir.blocks[0]?.ops.some((op) => op.kind === 'StoreRam')).toBe(false);
    expect(ir.blocks[1]?.ops.some((op) => op.kind === 'LoadRam')).toBe(false);
    const b1Store = ir.blocks[1]?.ops.find((op) => op.kind === 'StoreRam');
    expect(b1Store?.kind === 'StoreRam' && b1Store.val).toBe(4);

    // Ensure JS emitter materializes cross-block `v4` properly and executes with exact output.
    const emptyFallback = structureRegion({
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 1,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 1,
          ops: [{ kind: 'AddCycles', count: 1 }],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 14 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    });
    const structured = wrapGuardedRegion(
      [{ kind: 'Range', ramAddr: 1, minInclusive: 256, maxExclusive: 2044 }],
      structureRegion(ir),
      emptyFallback,
      false,
    );
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const emitted = emitJsRegion(structured, dummyAnalysis, IGNORE_PROFILE);
    const ram = new Int16Array(24577);
    const state = new Int32Array(16);
    ram[1] = 300;
    ram[20] = -1234;
    state[1] = 1; // D > 0 takes B1
    state[3] = 100;
    emitted.fn(ram, state);
    expect(ram[21]).toBe(-1234);
    expect(ram[302]).toBe(77);
  });

  it('sinks cold-branch stores into single-predecessor live exit branches', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 20,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 4,
          ops: [
            { kind: 'Const16', dst: 1, value: 42 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 1,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 30,
            },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
          ],
          term: { kind: 'Branch', condVal: 2, cond: 'JEQ', trueBlock: 1, falseBlock: 2 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 4,
          endPc: 6,
          ops: [
            { kind: 'Const16', dst: 3, value: 99 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 3,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 30,
            },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 8 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 6,
          endPc: 8,
          ops: [{ kind: 'AddCycles', count: 1 }],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 9 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };

    const res = runInterBlockMemoryPass(ir, IGNORE_PROFILE);
    expect(res.sunkStores).toBe(1);
    expect(ir.blocks[0]?.ops.some((op) => op.kind === 'StoreRam')).toBe(false);
    expect(ir.blocks[2]?.ops.some((op) => op.kind === 'StoreRam' && op.constAddr === 30)).toBe(
      true,
    );

    const asm = `
      @42
      D=A
      @30
      M=D
      @31
      D=M
      @OVERWRITE
      D;JEQ
      @END
      0;JMP
      (OVERWRITE)
      @99
      D=A
      @30
      M=D
      (END)
      @END
      0;JMP
    `;
    verifyDifferential(asm, 30, { initRam: [[31, 0]] });
    verifyDifferential(asm, 30, { initRam: [[31, 1]] });
  });

  it('never deletes or sinks stores observed by unguarded dynamic loads', () => {
    const asm = `
      @123
      D=A
      @40
      M=D
      @41
      A=M
      D=M
      @42
      M=D
      @456
      D=A
      @40
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    // Dynamic load reads address 40 directly before overwrite!
    const { refRam, jitRam } = verifyDifferential(asm, 30, { initRam: [[41, 40]] });
    expect(refRam[42]).toBe(123);
    expect(jitRam[42]).toBe(123);
    expect(jitRam[40]).toBe(456);
  });

  it('never deletes stores observable at loop back-edge safepoints', () => {
    const asm = `
      @1
      D=A
      @50
      M=D
      (LOOP)
      @51
      D=M
      D=D-1
      M=D
      @2
      D=A
      @50
      M=D
      @51
      D=M
      @LOOP
      D;JGT
      (DONE)
      @DONE
      0;JMP
    `;
    for (const budget of [4, 7, 10, 13, 18, 25, 50]) {
      verifyDifferential(asm, budget, { initRam: [[51, 5]] });
    }
  });

  it('never deletes or sinks VRAM stores and preserves exact countVramWrites', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 10,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 2,
          ops: [
            { kind: 'Const16', dst: 1, value: -1 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 1,
              regionTag: 'VRAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16384,
            },
          ],
          term: { kind: 'Jump', targetBlock: 1 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 2,
          endPc: 4,
          ops: [
            { kind: 'Const16', dst: 2, value: 0 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 2,
              regionTag: 'VRAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16384,
            },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 4 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };
    const res = runInterBlockMemoryPass(ir, VRAM_IGNORE_PROFILE);
    expect(res.changed).toBe(false);

    const asm = `
      @16384
      M=-1
      @SKIP
      D;JEQ
      @16384
      M=0
      (SKIP)
      @16384
      M=1
      (DONE)
      @DONE
      0;JMP
    `;
    const r0 = verifyDifferential(asm, 30, { countVramWrites: true, initialD: 0 });
    expect(r0.jitVramWrites).toBe(r0.refVramWrites);
    const r1 = verifyDifferential(asm, 30, { countVramWrites: true, initialD: 1 });
    expect(r1.jitVramWrites).toBe(r1.refVramWrites);
  });

  it('never forwards or deduplicates KBD_CONST (24576) reads across blocks', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 10,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 2,
          ops: [
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'KBD_CONST',
              effect: 'VOLATILE_MMIO',
              constAddr: 24576,
            },
          ],
          term: { kind: 'Jump', targetBlock: 1 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 2,
          endPc: 4,
          ops: [
            {
              kind: 'LoadRam',
              dst: 2,
              addr: 0,
              regionTag: 'KBD_CONST',
              effect: 'VOLATILE_MMIO',
              constAddr: 24576,
            },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 4 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };
    const res = runInterBlockMemoryPass(ir, IGNORE_PROFILE);
    expect(res.changed).toBe(false);
    expect(ir.blocks[1]?.ops.some((op) => op.kind === 'LoadRam' && op.constAddr === 24576)).toBe(
      true,
    );
  });

  it('blocks DSE and sinking across potentially faulting ops in STOP mode', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 20,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 4,
          ops: [
            { kind: 'Const16', dst: 1, value: 55 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 1,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 60,
            },
            { kind: 'Const16', dst: 2, value: 0 },
            { kind: 'Const16', dst: 3, value: 25000 },
            {
              kind: 'LoadRam',
              dst: 4,
              addr: 3,
              regionTag: 'DYNAMIC',
              effect: 'VOLATILE_MMIO',
              constAddr: 25000,
              fault: { pc: 2, preA: 3, preD: 2 },
            },
          ],
          term: { kind: 'Jump', targetBlock: 1 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 4,
          endPc: 6,
          ops: [
            { kind: 'Const16', dst: 5, value: 88 },
            {
              kind: 'StoreRam',
              addr: 0,
              val: 5,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 60,
            },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 6 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };
    const res = runInterBlockMemoryPass(ir, STOP_PROFILE);
    expect(res.eliminatedStores).toBe(0);

    const asm = `
      @55
      D=A
      @60
      M=D
      @25000
      D=M
      @88
      D=A
      @60
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    const { jitRam } = verifyDifferential(asm, 30, { illegalMode: IllegalAccessMode.STOP });
    expect(jitRam[60]).toBe(55);
  });

  it('never forwards a loop-body SSA ValId into a post-loop exit epilogue', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: true,
      loopHeaderId: 0,
      nextValId: 20,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 4,
          ops: [
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 70,
            },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Branch', condVal: 2, cond: 'JEQ', trueBlock: 1, falseBlock: 0 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 4,
          endPc: 6,
          ops: [
            {
              kind: 'LoadRam',
              dst: 3,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 70,
            },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 3 },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 6 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };

    const res = runInterBlockMemoryPass(ir, IGNORE_PROFILE);
    expect(res.forwardedLoads).toBe(0);
    const structured = structureRegion(ir);
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const emitted = emitJsRegion(structured, dummyAnalysis, IGNORE_PROFILE);
    const ram = new Int16Array(24577);
    const state = new Int32Array(16);
    ram[70] = 321;
    state[1] = 0;
    state[3] = 50;
    expect(emitted.fn(ram, state)).toBe(0);
    expect(state[1]).toBe(321);
  });

  it('hoists cross-block ValIds safely in irreducible DispatchLoop CFGs', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: true,
      loopHeaderId: 0,
      nextValId: 20,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 2,
          ops: [
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 80,
            },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Branch', condVal: 2, cond: 'JEQ', trueBlock: 1, falseBlock: 2 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 2,
          endPc: 4,
          ops: [
            {
              kind: 'StoreRam',
              addr: 0,
              val: 1,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 81,
            },
            { kind: 'Const16', dst: 3, value: 0 },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Branch', condVal: 3, cond: 'JEQ', trueBlock: 2, falseBlock: 1 },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 4,
          endPc: 6,
          ops: [
            {
              kind: 'StoreRam',
              addr: 0,
              val: 1,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 82,
            },
            { kind: 'Const16', dst: 4, value: 1 },
            { kind: 'AddCycles', count: 2 },
          ],
          term: {
            kind: 'BranchExit',
            condVal: 4,
            cond: 'JGT',
            internalBlock: 1,
            internalOnTrue: false,
            exitTarget: { kind: 'Direct', nextPc: 6 },
          },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };
    const structured = structureRegion(ir);
    expect(structured.body.kind).toBe('DispatchLoop');
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const emitted = emitJsRegion(structured, dummyAnalysis, IGNORE_PROFILE);
    expect(emitted.source).toContain('let v1 = 0;');
    const ram = new Int16Array(24577);
    const state = new Int32Array(16);
    ram[80] = 789;
    state[1] = 1;
    state[3] = 50;
    expect(emitted.fn(ram, state)).toBe(0);
    expect(ram[82]).toBe(789);
  });

  it('optimizes hot local ROM regions (Raytracer_max PC 5669/4360, Pong PC 7029) with 0 DispatchLoop', () => {
    const cases: readonly [string, number][] = [
      ['roms/Raytracer_max.asm', 5669],
      ['roms/Raytracer_max.asm', 4360],
      ['roms/Pong.asm', 7029],
    ];
    for (const [relPath, pc] of cases) {
      const fullPath = path.resolve(relPath);
      if (!fs.existsSync(fullPath)) continue;
      const rom = assembleHackAsm(fs.readFileSync(fullPath, 'utf8'), relPath);
      const analysis = analyzeRom(rom.instructions, rom.instructions.length);
      const compiled = compileRegion(
        rom.instructions,
        rom.instructions.length,
        analysis,
        pc,
        IGNORE_PROFILE,
      );
      expect(compiled.structured.body.kind).not.toBe('DispatchLoop');
      const emitted = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE);
      expect(typeof emitted.fn).toBe('function');
    }
  });
});
