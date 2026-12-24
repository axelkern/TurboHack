/**
 * Purpose: Unit and adversarial differential tests for Milestone 3 speculative optimizations
 * (layout-agnostic guarded pointer SSA with symmetric `Disjoint` range checks, `GuardEq`
 * value-specialized threaded tracing, and indirect loop closing) verifying bit-, cycle-,
 * warning-, fault-, and VRAM-exact parity between `JsJitRuntime` and `HackInterpreter`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { inspectRegion } from '../../src/compiler/regionInspector.js';
import { liftRegion } from '../../src/compiler/ir/lifter.js';
import { optimizeRegion } from '../../src/compiler/ir/optimizer.js';
import { LocalSlot } from '../../src/compiler/ir/ssaIr.js';
import {
  areGuardsLoopInvariant,
  checkBackEdgePreservesRegConst,
  cloneIrRegion,
  runGuardedPointerSsaPass,
} from '../../src/compiler/ir/guardedPointerSsa.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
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

function verifyAgainstInterpreter(
  source: string,
  cycles: number,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly countVramWrites?: boolean;
    readonly initRam?: readonly [number, number][];
    readonly initialA?: number;
    readonly initialD?: number;
    readonly initialPc?: number;
    readonly disableSpeculativeGuards?: boolean;
  } = {},
): void {
  const rom = assembleHackAsm(source, 'adversarial.asm');
  const refAlloc = createSharedMemory(false);
  const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
  const jitAlloc = createSharedMemory(false);
  const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);

  const mode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;
  const features = opts.disableSpeculativeGuards ? 1 << 1 : 0;

  for (const v of [refViews, jitViews]) {
    v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
    v.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
    v.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = features;
  }

  const cpu = new HackInterpreter(refViews);
  const jitCpu = new HackInterpreter(jitViews);
  const jit = new JsJitRuntime(jitViews, jitCpu);

  cpu.loadRom(rom.instructions);
  jitCpu.loadRom(rom.instructions);
  jit.onRomLoaded(rom.instructions.length);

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
  expect(jitCpu.regA).toBe(cpu.regA);
  expect(jitCpu.regD).toBe(cpu.regD);
  expect(jitCpu.regPc).toBe(cpu.regPc);
  expect(jitCpu.warningCount).toBe(cpu.warningCount);
  expect(jitCpu.vramWrites).toBe(cpu.vramWrites);
  for (let addr = 0; addr <= 24576; addr++) {
    expect(jitCpu.views.ram[addr], `RAM[${addr}]`).toBe(cpu.views.ram[addr]);
  }
}

describe('M3 guarded stack SSA & indirect-target specialization', () => {
  it('promotes stack pushes/pops under GuardRange(ram[0]) and eliminates dead stack stores & R15 indirect exit', () => {
    const rom = assembleHackAsm(`
      (ALLOC_STEP)
      @SP
      AM=M+1
      A=A-1
      M=0
      @LCL
      D=M
      @SP
      AM=M+1
      A=A-1
      M=D
      @BACK_PC
      D=A
      @R15
      M=D
      @SP
      AM=M-1
      D=M
      A=A-1
      D=M-D
      @LT_NEG
      D;JLT
      @SP
      A=M-1
      M=0
      @END_LT
      0;JMP
      (LT_NEG)
      @SP
      A=M-1
      M=-1
      (END_LT)
      @R15
      A=M
      0;JMP
      (BACK_PC)
      @BACK_PC
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Range')).toBe(true);
    expect(compiled.structured.coveredPcs.length).toBeGreaterThan(20);

    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    expect(js).toContain('>= 16');
    expect(js).toContain('< 16383');
    expect(js).toContain('ram[__g0] = 0;');

    const backPc = [...rom.labelByPc.entries()].find(([, name]) => name === 'BACK_PC')?.[0];
    expect(backPc).toBeDefined();
    expect(js).toContain(`state[2] = ${backPc};`);
  });

  it('specializes threaded code via GuardEq(ram[15] === entryPc) and expands follow-up blocks', () => {
    const rom = assembleHackAsm(`
      @123
      0;JMP
      (PAD)
      @99
      0;JMP
      (THREAD_ENTRY)
      @SP
      AM=M+1
      A=A-1
      M=1
      @11
      D=A
      @INC_PC
      0;JMP
      (INC_PC)
      @R15
      AM=D+M
      0;JMP
      (AFTER_ENTRY)
      @R5
      M=1
      @500
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const entryPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'THREAD_ENTRY')?.[0] ?? 4;
    const info = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      entryPc,
      IGNORE_PROFILE,
      {
        includeComments: true,
        labelByPc: rom.labelByPc,
      },
    );
    expect(info.structuredIr).toContain(`Guard(ram[15] === ${entryPc} && ram[0] in [16..16384))`);
    expect(info.jsSource).toContain(`if (ram[15] === ${entryPc} && __g0 >= 16 && __g0 < 16384)`);
    // Expanded trace includes AFTER_ENTRY (`@R5; M=1`) directly in the fast branch!
    expect(info.jsSource).toContain('ram[5] = 1');

    // Adversarial: SP=15 hits GuardEq(ram[15]===entryPc) then bails on GuardRange(ram[0])!
    verifyAgainstInterpreter(
      `
      @123
      0;JMP
      (PAD)
      @99
      0;JMP
      (THREAD_ENTRY)
      @SP
      AM=M+1
      A=A-1
      M=1
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      `,
      100,
      {
        initialPc: entryPc,
        initRam: [
          [0, 15],
          [15, entryPc],
        ],
      },
    );
  });

  it('matches Interpreter bit- and cycle-exactly across adversarial stack aliasing, VRAM, WARN/STOP bounds, dynamic SP clobber, and GuardEq miss', () => {
    const stackDiamond = `
      @SP
      AM=M+1
      A=A-1
      M=1
      @7
      D=A
      @SP
      AM=M+1
      A=A-1
      M=D
      @SP
      AM=M-1
      D=M
      A=A-1
      D=M-D
      @SP
      A=M-1
      M=D
      @HALT
      (HALT)
      0;JMP
    `;

    // 1. SP aliasing R15 (`ram[15]`) must bail cleanly to unoptimized fallback.
    verifyAgainstInterpreter(stackDiamond, 200, { initRam: [[0, 15]] });

    // 2. SP pointing at SCREEN (16384) with VRAM telemetry enabled must count VRAM writes accurately.
    verifyAgainstInterpreter(stackDiamond, 200, {
      countVramWrites: true,
      initRam: [[0, 16384]],
    });

    // 3. SP pointing near/into OOB (>= 24576) in WARN & STOP modes.
    verifyAgainstInterpreter(stackDiamond, 200, {
      illegalMode: IllegalAccessMode.WARN,
      initRam: [[0, 24576]],
    });
    verifyAgainstInterpreter(stackDiamond, 200, {
      illegalMode: IllegalAccessMode.STOP,
      initRam: [[0, 24576]],
    });

    // 4. Loop where dynamic ram[LCL] overwrites ram[0] (SP) to `5` mid-loop.
    const clobberLoop = `
      (LOOP)
      @SP
      AM=M+1
      A=A-1
      M=1
      @SP
      AM=M-1
      D=M
      @LCL
      A=M
      M=D
      @R2
      DM=M-1
      @LOOP
      D;JGT
      @HALT
      (HALT)
      0;JMP
    `;
    verifyAgainstInterpreter(clobberLoop, 300, {
      initRam: [
        [0, 300], // SP starts safe in [256..2047]
        [1, 0], // LCL = 0 (aliases SP on write!)
        [2, 4], // run 4 iterations
      ],
    });

    // 5. Jumping to a GuardEq(ram[15] === entryPc)-specialized PC when ram[15] differs.
    const threadedMiss = `
      @THREAD_ENTRY
      0;JMP
      (THREAD_ENTRY)
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (MISS_TARGET)
      @R7
      M=1
      @END
      0;JMP
      (END)
      @END
      0;JMP
    `;
    const missRom = assembleHackAsm(threadedMiss);
    const entryPc =
      [...missRom.labelByPc.entries()].find(([, n]) => n === 'THREAD_ENTRY')?.[0] ?? 2;
    const missTargetPc =
      [...missRom.labelByPc.entries()].find(([, n]) => n === 'MISS_TARGET')?.[0] ?? 6;
    verifyAgainstInterpreter(threadedMiss, 100, {
      initialPc: entryPc,
      initRam: [[15, missTargetPc - 2]],
    });
  });

  it('re-inlines shared indirect dispatchers across multi-hop threaded chains under GuardEq', () => {
    const multiHopSource = `
      @END
      0;JMP
      (SHARED_INC_PC)
      @R15
      AM=D+M
      0;JMP
      (STEP_1)
      @SP
      AM=M+1
      A=A-1
      M=1
      @8
      D=A
      @SHARED_INC_PC
      0;JMP
      (STEP_2)
      @SP
      AM=M+1
      A=A-1
      M=-1
      @8
      D=A
      @SHARED_INC_PC
      0;JMP
      (AFTER_CHAIN)
      @R5
      M=1
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(multiHopSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const step1Pc = [...rom.labelByPc.entries()].find(([, n]) => n === 'STEP_1')?.[0] ?? -1;
    const step2Pc = [...rom.labelByPc.entries()].find(([, n]) => n === 'STEP_2')?.[0] ?? -1;
    const afterPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'AFTER_CHAIN')?.[0] ?? -1;
    expect(step1Pc).toBe(5);
    expect(step2Pc).toBe(13);
    expect(afterPc).toBe(21);

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      step1Pc,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Eq' && g.expectedValue === step1Pc)).toBe(true);
    expect(compiled.plan.blocks.some((b) => b.startPc === step2Pc)).toBe(true);
    expect(compiled.plan.blocks.some((b) => b.startPc === afterPc)).toBe(true);

    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    expect(js).toContain(`ram[15] === ${step1Pc}`);
    expect(js).toContain('ram[5] = 1;');
    expect(js).not.toContain(`ram[15] = ${step2Pc};`);

    // Exact parity on GuardEq hit (`ram[15] === step1Pc`) and GuardEq miss (`ram[15] === 100`).
    verifyAgainstInterpreter(multiHopSource, 100, {
      initialPc: step1Pc,
      initRam: [
        [0, 256],
        [15, step1Pc],
      ],
    });
    verifyAgainstInterpreter(multiHopSource, 100, {
      initialPc: step1Pc,
      initRam: [
        [0, 256],
        [15, 100],
      ],
    });
  });

  it('applies fixed-point Stack SSA, noWrap16 arithmetic, and __g0 reuse on guarded loops with exact parity', () => {
    const guardedLoopSource = `
      (LOOP)
      @5
      D=M
      @SP
      A=M
      M=D
      @7
      D=A
      @SP
      M=M+1
      AM=M+1
      A=A-1
      M=D
      @SP
      AM=M-1
      D=M
      @CMP_NEG
      D;JLE
      @SP
      A=M-1
      D=M
      M=0
      (CMP_NEG)
      @SP
      A=M
      D=D-M
      @NEXT_ITER
      D;JLE
      @SP
      A=M-1
      M=-1
      (NEXT_ITER)
      @R2
      DM=M-1
      @LOOP
      D;JGT
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(guardedLoopSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    // Fast branch reuses __g0 via GetGuardBase, uses noWrap16 `(__g0 + 1) | 0`, and folds constant `7` (`v1 - 7`).
    expect(js).toContain('(__g0 + 1) | 0');
    expect(js).toContain('ram[__g0] = 0;');
    expect(js).toContain('v1 - 7');

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(guardedLoopSource, 500, {
        illegalMode: mode,
        initRam: [
          [0, 300],
          [2, 5],
          [5, 9],
        ],
      });
    }
  });

  it('discovers arbitrary non-SP base pointers layout-agnostically inside the widest constant-free RAM interval', () => {
    // Custom memory layout: globals at RAM[10000..10001], custom pointer at RAM[500] (never touches RAM[0] or 256..2047).
    const customLayoutSource = `
      @10000
      D=M
      @500
      A=M
      M=D
      @500
      AM=M+1
      A=A+1
      M=1
      @500
      AM=M-1
      D=M
      @500
      A=M
      M=D+1
      @10001
      M=D
      @HALT
      (HALT)
      0;JMP
    `;
    const rom = assembleHackAsm(customLayoutSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 500)).toBe(true);
    const rangeGuard = compiled.guards.find((g) => g.kind === 'Range');
    expect(rangeGuard?.kind === 'Range' ? rangeGuard.maxExclusive : 0).toBeLessThanOrEqual(10000);
    expect(compiled.structured.coveredPcs.length).toBeGreaterThan(0);

    // Works both inside derived [501..10000) interval and when pointer falls outside (alias into 10000 -> fallback).
    verifyAgainstInterpreter(customLayoutSource, 200, {
      initRam: [
        [500, 3000],
        [10000, 42],
      ],
    });
    verifyAgainstInterpreter(customLayoutSource, 200, {
      initRam: [
        [500, 9999],
        [10000, 42],
      ],
    });
  });

  it('guards two base pointers with symmetric Disjoint checks (upward, downward, and overlapping fallback)', () => {
    const twoPtrSource = `
      @SP
      AM=M+1
      A=A-1
      M=1
      @LCL
      A=M+1
      A=A+1
      A=A+1
      M=D
      @SP
      A=M-1
      D=M
      @LCL
      A=M+1
      A=A+1
      A=A+1
      D=D+M
      @SP
      AM=M-1
      M=D
      @HALT
      (HALT)
      0;JMP
    `;
    const rom = assembleHackAsm(twoPtrSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Disjoint')).toBe(true);

    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    expect(js).toContain('>>> 0) >');

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      // 1. Upward layout (LCL=260 < SP=270): disjoint -> fast branch.
      verifyAgainstInterpreter(twoPtrSource, 200, {
        illegalMode: mode,
        initialD: 5,
        initRam: [
          [0, 270],
          [1, 260],
        ],
      });
      // 2. Inverted/downward layout (LCL=400 > SP=300): disjoint -> still takes fast branch!
      verifyAgainstInterpreter(twoPtrSource, 200, {
        illegalMode: mode,
        initialD: 5,
        initRam: [
          [0, 300],
          [1, 400],
        ],
      });
      // 3. Exact overlap (LCL=260, SP=263 => LCL+3 === 263 === SP): Disjoint guard catches overlap & falls back!
      verifyAgainstInterpreter(twoPtrSource, 200, {
        illegalMode: mode,
        initialD: 5,
        initRam: [
          [0, 263],
          [1, 260],
        ],
      });
    }
  });

  it('preserves exact parity when an inner self-loop mutates a guarded pointer and when speculativeGuards is disabled', () => {
    const nestedInnerLoopSource = `
      (OUTER)
      @SP
      A=M
      M=1
      @R2
      D=M
      @INNER
      D;JGT
      @OUTER_END
      0;JMP
      (INNER)
      @SP
      M=M+1
      A=M
      M=D
      @R2
      DM=M-1
      @INNER
      D;JGT
      (OUTER_END)
      @R3
      DM=M-1
      @OUTER
      D;JGT
      (DONE)
      @DONE
      0;JMP
    `;
    verifyAgainstInterpreter(nestedInnerLoopSource, 400, {
      initRam: [
        [0, 300],
        [2, 3],
        [3, 3],
      ],
    });

    const noGuardsProfile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      false,
    );
    const rom = assembleHackAsm(nestedInnerLoopSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      noGuardsProfile,
    );
    expect(compiled.guards).toHaveLength(0);
    verifyAgainstInterpreter(nestedInnerLoopSource, 400, {
      disableSpeculativeGuards: true,
      initRam: [
        [0, 300],
        [2, 3],
        [3, 3],
      ],
    });
  });

  it('keeps strict negative-only pointer bounds tight without false Disjoint failures on 0-local frames', () => {
    // Region stores to SP+0 (push then pop to SP-1) and writes only to LCL-2..LCL-1 (`maxOffB = -1`).
    // At SP=377, LCL=376: SP[-1..0] = [376..377], LCL[-2..-1] = [374..375] -> strictly disjoint (takes fast branch)!
    // At SP=375, LCL=376: SP[-1..0] = [374..375], LCL[-2..-1] = [374..375] -> overlaps (falls back safely).
    const tightBoundsSource = `
      @SP
      AM=M+1
      A=A-1
      M=1
      @LCL
      A=M-1
      M=D
      @LCL
      A=M-1
      A=A-1
      M=D+1
      @SP
      A=M-1
      D=M
      @SP
      AM=M-1
      A=A-1
      D=D+M
      @LCL
      A=M-1
      M=D+M
      @SP
      A=M-1
      M=D
      @HALT
      (HALT)
      0;JMP
    `;
    const rom = assembleHackAsm(tightBoundsSource);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const dis = compiled.guards.find((g) => g.kind === 'Disjoint');
    expect(dis).toBeDefined();
    if (dis?.kind === 'Disjoint') {
      expect(dis.ramAddrA).toBe(0);
      expect(dis.ramAddrB).toBe(1);
      expect(dis.maxOffB).toBe(-1);
      expect(dis.minOffB).toBe(-2);
    }

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(tightBoundsSource, 200, {
        illegalMode: mode,
        initialD: 7,
        initRam: [
          [0, 377],
          [1, 376],
          [375, 10],
          [376, 20],
        ],
      });
      verifyAgainstInterpreter(tightBoundsSource, 200, {
        illegalMode: mode,
        initialD: 7,
        initRam: [
          [0, 375],
          [1, 376],
          [374, 10],
          [375, 20],
        ],
      });
    }
  });

  it('does not leave dangling GetGuardBase/pureRamGuardSafe when runGuardedPointerSsaPass bails out on invalid bounds or zero derefs', () => {
    // 1. Direct atomic bailout check: offsets [-20..+20] exceed a 24-word safe interval [100..124).
    const narrowSpanAsm = `
      @SP
      D=M
      @20
      A=D-A
      M=1
      @SP
      D=M
      @20
      A=D+A
      M=-1
      @HALT
      (HALT)
      0;JMP
    `;
    const narrowRom = assembleHackAsm(narrowSpanAsm);
    const narrowAnalysis = analyzeRom(narrowRom.instructions, narrowRom.instructions.length);
    const rawIr = liftRegion(
      narrowRom.instructions,
      narrowRom.instructions.length,
      {
        entryPc: 0,
        blocks: [{ id: 0, startPc: 0, endPc: narrowRom.instructions.length - 2, staticBlockId: 0 }],
        pcToLocalBlock: new Map([[0, 0]]),
        isLoopRegion: false,
        loopHeaderLocalId: null,
      },
      IGNORE_PROFILE,
    );
    optimizeRegion(rawIr, IGNORE_PROFILE, { eliminateExitLocals: false });
    rawIr.guardSafeLo = 100;
    rawIr.guardSafeHi = 124;
    const beforeSnapshot = cloneIrRegion(rawIr);

    const res = runGuardedPointerSsaPass(rawIr, IGNORE_PROFILE);
    expect(res.guarded).toBe(false);
    expect(rawIr).toEqual(beforeSnapshot);
    expect(narrowAnalysis.blocks.length).toBeGreaterThan(0);

    // 2. End-to-end M3b GuardEq case where block 0 reads SP, clobbers SP with unknown value, and
    // block 1 dereferences SP (discoverBasePointers picks SP, but pointer deref count is 0).
    // Previously left an unbound GetGuardBase(0) and crashed emitJsRegion().
    const threadedZeroDerefAsm = `
      @HALT
      0;JMP
      (PAD)
      @99
      0;JMP
      (THREAD_ENTRY)
      @SP
      D=M
      @R6
      D=D+M
      @SP
      M=D
      @R7
      D=M
      @DO_STORE
      D;JNE
      @20
      D=A
      @R15
      AM=D+M
      0;JMP
      (DO_STORE)
      @SP
      A=M
      M=1
      @HALT
      0;JMP
      (AFTER_ENTRY)
      @R5
      M=1
      @R8
      M=-1
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(threadedZeroDerefAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const entryPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'THREAD_ENTRY')?.[0] ?? -1;
    expect(entryPc).toBeGreaterThan(0);

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      entryPc,
      IGNORE_PROFILE,
    );
    const emitted = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE);
    expect(emitted.source).toContain(`ram[15] === ${entryPc}`);
    expect(emitted.source).toContain('ram[5] = 1;');

    for (const r7 of [0, 1]) {
      verifyAgainstInterpreter(threadedZeroDerefAsm, 100, {
        initialPc: entryPc,
        initRam: [
          [0, 300],
          [6, 5],
          [7, r7],
          [15, entryPc],
        ],
      });
    }
  });

  it('emits pairwise Disjoint guards when >2 guarded pointers accumulate across continuation hops', () => {
    // Hop 0 dereferences LCL (load-only into live D) and SP (store), then jumps indirectly via R15=HOP1.
    // Hop 1 overwrites D (killing LCL's loads and GetGuardBase(1) via DCE) and dereferences ARG & SP
    // with writes/reads that would silently miscompile if ARG === SP lacked a Disjoint guard.
    const threePtrMultiHopAsm = `
      @HOP1
      D=A
      @R15
      M=D
      @LCL
      A=M
      D=M
      @LCL
      A=M+1
      D=D+M
      @SP
      A=M
      M=1
      @R15
      A=M
      0;JMP
      (HOP1)
      @7
      D=A
      @ARG
      A=M
      M=D
      @SP
      A=M
      M=1
      @ARG
      A=M
      D=M
      @R9
      M=D
      @HALT
      (HALT)
      0;JMP
    `;
    const rom = assembleHackAsm(threePtrMultiHopAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );

    const disjointGuards = compiled.guards.filter((g) => g.kind === 'Disjoint');
    expect(
      disjointGuards.some(
        (g) => (g.ramAddrA === 0 && g.ramAddrB === 2) || (g.ramAddrA === 2 && g.ramAddrB === 0),
      ),
    ).toBe(true);

    const emitted = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE);
    expect(emitted.source).toContain('>>> 0) >');

    // Must preserve exact parity even when SP === ARG (exact aliasing) as well as SP !== ARG.
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(threePtrMultiHopAsm, 200, {
        illegalMode: mode,
        initRam: [
          [0, 300], // SP = 300
          [1, 400], // LCL = 400
          [2, 300], // ARG = 300 === SP! Must NOT return stale 7 after ram[SP] = 1!
          [400, 11],
          [401, 22],
        ],
      });
      verifyAgainstInterpreter(threePtrMultiHopAsm, 200, {
        illegalMode: mode,
        initRam: [
          [0, 300],
          [1, 400],
          [2, 500],
          [400, 11],
          [401, 22],
        ],
      });
    }
  });

  it('uses runtime liveRam hints to select narrower constant-free intervals (e.g. 8192-split stack above 8192) and per-pointer disjoint gaps', () => {
    // Custom stack pointer stored at RAM[8192] with loop counter at RAM[16380]:
    // splits pure RAM into [0..8192) (8192 words, wider) and [8193..16380) (8187 words, narrower).
    // Static widest-gap picks [0..8192), while liveRam[8192]=10000 selects [8193..16380)!
    const split8192Source = `
      (LOOP)
      @8192
      AM=M+1
      A=A-1
      M=1
      @7
      D=A
      @8192
      AM=M+1
      A=A-1
      M=D
      @8192
      AM=M-1
      D=M
      A=A-1
      D=M+D
      @8192
      AM=M-1
      M=D
      @8192
      A=M
      D=M
      @16380
      DM=M-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(split8192Source);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    // Without liveRam: static widest-gap chooses [0..8192).
    const staticCompiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const staticRange = staticCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 8192);
    expect(staticRange?.kind === 'Range' ? staticRange.maxExclusive : 0).toBeLessThanOrEqual(8192);

    // With liveRam[8192] = 10000: runtime-guided selection chooses [8193..16380)!
    const liveRam = new Int16Array(65536);
    liveRam[8192] = 10000;
    const guidedCompiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { liveRam },
    );
    const guidedRange = guidedCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 8192);
    expect(guidedRange?.kind).toBe('Range');
    if (guidedRange?.kind === 'Range') {
      expect(guidedRange.minInclusive).toBeGreaterThanOrEqual(8193);
      expect(guidedRange.maxExclusive).toBeLessThanOrEqual(16380);
    }

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(split8192Source, 400, {
        illegalMode: mode,
        initRam: [
          [8192, 10000],
          [16380, 5],
        ],
      });
    }

    // Two pointers living in two separate constant-free gaps (one below 8192, one above 8193):
    // each gets its own Range guard and no redundant Disjoint guard is needed.
    const splitTwoPtrSource = `
      @8192
      AM=M+1
      A=A-1
      M=1
      @8193
      A=M+1
      M=D
      @8192
      A=M-1
      D=M
      @8193
      A=M+1
      D=D+M
      @8192
      AM=M-1
      M=D
      (HALT)
      @HALT
      0;JMP
    `;
    const splitTwoRom = assembleHackAsm(splitTwoPtrSource);
    const splitTwoAnalysis = analyzeRom(splitTwoRom.instructions, splitTwoRom.instructions.length);
    const twoRam = new Int16Array(65536);
    twoRam[8192] = 500;
    twoRam[8193] = 10000;
    const splitTwoCompiled = compileRegion(
      splitTwoRom.instructions,
      splitTwoRom.instructions.length,
      splitTwoAnalysis,
      0,
      IGNORE_PROFILE,
      { liveRam: twoRam },
    );
    const rA = splitTwoCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 8192);
    const rB = splitTwoCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 8193);
    expect(rA?.kind === 'Range' && rA.maxExclusive <= 8192).toBe(true);
    // RAM[8193] is accessed only at offset +1 (`minOffset = 1`) in safe gap [8194..16384) -> minInclusive = 8193!
    expect(rB?.kind === 'Range' && rB.minInclusive === 8193 && rB.maxExclusive === 16383).toBe(
      true,
    );
    expect(splitTwoCompiled.guards.some((g) => g.kind === 'Disjoint')).toBe(false);

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(splitTwoPtrSource, 200, {
        illegalMode: mode,
        initialD: 9,
        initRam: [
          [8192, 500],
          [8193, 10000],
        ],
      });
      // Overlapping fallback when both pointers are moved to the exact same address.
      verifyAgainstInterpreter(splitTwoPtrSource, 200, {
        illegalMode: mode,
        initialD: 9,
        initRam: [
          [8192, 500],
          [8193, 499],
        ],
      });
    }
  });

  it('adaptively recompiles a background-compiled region on guard misses and handles phase shifts and flip-backs', () => {
    const phaseShiftSource = `
      (WORK)
      @8192
      AM=M+1
      A=A-1
      M=1
      @7
      D=A
      @8192
      AM=M+1
      A=A-1
      M=D
      @8192
      AM=M-1
      D=M
      A=A-1
      D=M+D
      @8192
      AM=M-1
      M=D
      @WORK
      0;JMP
    `;
    const rom = assembleHackAsm(phaseShiftSource);
    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);

    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);

    // Pre-compile while RAM[8192] === 0 -> compiles static widest gap [0..8192).
    while (jit.compileBackgroundBatch(64) > 0) {
      // Drain background queue.
    }
    expect(jit.guardRecompileCount).toBe(0);

    // Phase 1: Pointer moves to 10000 (upper half [8193..16384)) -> triggers adaptive recompile #1!
    refViews.ram[8192] = 10000;
    jitViews.ram[8192] = 10000;
    refCpu.runCycles(2000, false);
    jit.runCycles(2000, true);
    expect(jit.guardRecompileCount).toBe(1);
    expect(jitViews.ram[10000]).toBe(refViews.ram[10000]);
    expect(jitCpu.regA).toBe(refCpu.regA);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);

    // Phase 2: Pointer stays at 10000 -> hits fast path with zero additional recompiles!
    refCpu.runCycles(2000, false);
    jit.runCycles(2000, true);
    expect(jit.guardRecompileCount).toBe(1);
    expect(jitViews.ram[10000]).toBe(refViews.ram[10000]);

    // Phase 3: Pointer flips BACK to 500 (lower half [0..8192)) -> triggers adaptive recompile #2!
    refViews.ram[8192] = 500;
    jitViews.ram[8192] = 500;
    refCpu.runCycles(2000, false);
    jit.runCycles(2000, true);
    expect(jit.guardRecompileCount).toBe(2);
    expect(jitViews.ram[500]).toBe(refViews.ram[500]);
    expect(jitCpu.regA).toBe(refCpu.regA);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
  });

  it('specializes arbitrary custom virtual PCs (!== entryPc) via profile-guided GuardEq and jump tables via PicSwitch loops', () => {
    // 1. Custom virtual PC stored at RAM[16383] holding `AFTER_PC - 3` (not equal to entryPc!),
    // jumping via `@16383; AM=D+M; 0;JMP` (D=3).
    const customVpcSource = `
      (DRIVER)
      @AFTER_PC
      D=A
      @3
      D=D-A
      @16383
      M=D
      @BODY
      0;JMP
      (BODY)
      @3
      D=A
      @16383
      AM=D+M
      0;JMP
      (AFTER_PC)
      @R5
      M=M+1
      @R6
      M=M+1
      @DRIVER
      0;JMP
    `;
    const vpcRom = assembleHackAsm(customVpcSource);
    const vpcAnalysis = analyzeRom(vpcRom.instructions, vpcRom.instructions.length);
    const bodyPc = [...vpcRom.labelByPc.entries()].find(([, n]) => n === 'BODY')?.[0] ?? -1;
    const afterPc = [...vpcRom.labelByPc.entries()].find(([, n]) => n === 'AFTER_PC')?.[0] ?? -1;
    expect(bodyPc).toBeGreaterThan(0);
    expect(afterPc).toBeGreaterThan(bodyPc);

    // Direct compileRegion with observed target specializes `ram[16383] === afterPc - 3` (NOT bodyPc!).
    const liveRam = new Int16Array(65536);
    liveRam[16383] = afterPc - 3;
    const vpcCompiled = compileRegion(
      vpcRom.instructions,
      vpcRom.instructions.length,
      vpcAnalysis,
      bodyPc,
      IGNORE_PROFILE,
      { liveRam, observedIndirectTargets: [afterPc] },
    );
    const eqGuard = vpcCompiled.guards.find((g) => g.kind === 'Eq');
    expect(eqGuard).toEqual({ kind: 'Eq', ramAddr: 16383, expectedValue: afterPc - 3 });

    // Runtime execution discovers and specializes via profile-guided PIC with exact parity.
    verifyAgainstInterpreter(customVpcSource, 4000);

    // 2. Computed RAM jump table (`ram[1000 + state]`): closes indirect self-loop + inlines ALT.
    const jumpTableSource = `
      (STEP)
      @R5
      M=M+1
      @R2
      D=M
      @1000
      A=D+A
      A=M
      0;JMP
      (ALT)
      @R6
      M=M+1
      @STEP
      0;JMP
    `;
    const jtRom = assembleHackAsm(jumpTableSource);
    const jtAnalysis = analyzeRom(jtRom.instructions, jtRom.instructions.length);
    const stepPc = [...jtRom.labelByPc.entries()].find(([, n]) => n === 'STEP')?.[0] ?? -1;
    const altPc = [...jtRom.labelByPc.entries()].find(([, n]) => n === 'ALT')?.[0] ?? -1;
    const jtCompiled = compileRegion(
      jtRom.instructions,
      jtRom.instructions.length,
      jtAnalysis,
      stepPc,
      IGNORE_PROFILE,
      { observedIndirectTargets: [stepPc, altPc] },
    );
    expect(jtCompiled.structured.hasLoop).toBe(true);
    const jtJs = emitJsRegion(jtCompiled.structured, jtAnalysis, IGNORE_PROFILE).source;
    expect(jtJs).toContain(`=== ${stepPc}`);
    expect(jtJs).toContain(`=== ${altPc}`);

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(jumpTableSource, 3000, {
        illegalMode: mode,
        initRam: [
          [2, 0],
          [1000, stepPc],
          [1001, altPc],
        ],
      });
      verifyAgainstInterpreter(jumpTableSource, 3000, {
        illegalMode: mode,
        initRam: [
          [2, 1],
          [1000, stepPc],
          [1001, altPc],
        ],
      });
    }
  });

  it('handles PIC phase shifts, rare surprising targets, zero-recompile flip-backs, and megamorphic bailout', () => {
    const picLifecycleSource = `
      (DISPATCH)
      @R5
      M=M+1
      @R2
      D=M
      @1000
      A=D+A
      A=M
      0;JMP
      (TARGET_A)
      @R6
      M=M+1
      @R7
      M=M+1
      @DISPATCH
      0;JMP
      (TARGET_B)
      @R8
      M=M+1
      @R9
      M=M+1
      @DISPATCH
      0;JMP
      (TARGET_C)
      @R10
      M=M+1
      @DISPATCH
      0;JMP
    `;
    const rom = assembleHackAsm(picLifecycleSource);
    const pcA = [...rom.labelByPc.entries()].find(([, n]) => n === 'TARGET_A')?.[0] ?? -1;
    const pcB = [...rom.labelByPc.entries()].find(([, n]) => n === 'TARGET_B')?.[0] ?? -1;
    const pcC = [...rom.labelByPc.entries()].find(([, n]) => n === 'TARGET_C')?.[0] ?? -1;

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);

    for (const v of [refViews, jitViews]) {
      v.ram[1000] = pcA;
      v.ram[1001] = pcB;
      v.ram[1002] = pcC;
      v.ram[2] = 0; // Phase 1: target A
    }

    // Phase 1: 64+ iterations on TARGET_A -> specializes PIC [A].
    refCpu.runCycles(2000, false);
    jit.runCycles(2000, true);
    expect(jit.picRecompileCount).toBe(1);
    expect(jitViews.ram[6]).toBe(refViews.ram[6]);
    expect(jitCpu.regPc).toBe(refCpu.regPc);

    // Rare surprising blip: switch to TARGET_C for just 30 cycles (< 16 misses) -> exact parity, no recompile!
    refViews.ram[2] = 2;
    jitViews.ram[2] = 2;
    refCpu.runCycles(30, false);
    jit.runCycles(30, true);
    expect(jit.picRecompileCount).toBe(1);
    expect(jitViews.ram[10]).toBe(refViews.ram[10]);

    // Phase 2: Sustained shift to TARGET_B -> triggers re-profile & merges PIC [B, A]!
    refViews.ram[2] = 1;
    jitViews.ram[2] = 1;
    refCpu.runCycles(4000, false);
    jit.runCycles(4000, true);
    expect(jit.picRecompileCount).toBe(2);
    expect(jitViews.ram[8]).toBe(refViews.ram[8]);

    // Phase 3: Flip BACK to TARGET_A -> already present in merged 2-way PIC [B, A], ZERO new recompiles!
    refViews.ram[2] = 0;
    jitViews.ram[2] = 0;
    refCpu.runCycles(4000, false);
    jit.runCycles(4000, true);
    expect(jit.picRecompileCount).toBe(2);
    expect(jitViews.ram[6]).toBe(refViews.ram[6]);
    expect(jitCpu.regA).toBe(refCpu.regA);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);

    // Megamorphic site (6 distinct rotating targets): transitions to MEGAMORPHIC with picRecompileCount === 0.
    const megaSource = `
      (MEGA)
      @R2
      DM=M+1
      @5
      D=D-A
      @NO_WRAP
      D;JLE
      @R2
      M=0
      (NO_WRAP)
      @R2
      D=M
      @1000
      A=D+A
      A=M
      0;JMP
      (T0)
      @R5
      M=M+1
      @MEGA
      0;JMP
      (T1)
      @R6
      M=M+1
      @MEGA
      0;JMP
      (T2)
      @R7
      M=M+1
      @MEGA
      0;JMP
      (T3)
      @R8
      M=M+1
      @MEGA
      0;JMP
      (T4)
      @R9
      M=M+1
      @MEGA
      0;JMP
      (T5)
      @R10
      M=M+1
      @MEGA
      0;JMP
    `;
    const megaRom = assembleHackAsm(megaSource);
    const tPcs = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5'].map(
      (lbl) => [...megaRom.labelByPc.entries()].find(([, n]) => n === lbl)?.[0] ?? 0,
    );
    const mRefAlloc = createSharedMemory(false);
    const mRefViews = attachMemoryViews(mRefAlloc.buffer, mRefAlloc.isShared);
    const mJitAlloc = createSharedMemory(false);
    const mJitViews = attachMemoryViews(mJitAlloc.buffer, mJitAlloc.isShared);
    mRefViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    mJitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const mRefCpu = new HackInterpreter(mRefViews);
    const mJitCpu = new HackInterpreter(mJitViews);
    const mJit = new JsJitRuntime(mJitViews, mJitCpu);
    mRefCpu.loadRom(megaRom.instructions);
    mJitCpu.loadRom(megaRom.instructions);
    mJit.onRomLoaded(megaRom.instructions.length);
    for (let i = 0; i < tPcs.length; i++) {
      mRefViews.ram[1000 + i] = tPcs[i] ?? 0;
      mJitViews.ram[1000 + i] = tPcs[i] ?? 0;
    }
    mRefCpu.runCycles(5000, false);
    mJit.runCycles(5000, true);
    expect(mJit.picRecompileCount).toBe(0);
    for (let r = 5; r <= 10; r++) {
      expect(mJitViews.ram[r]).toBe(mRefViews.ram[r]);
    }
    expect(mJitCpu.regPc).toBe(mRefCpu.regPc);

    // Direct miss-extension: alternating 2-way jump table where ALT inlines STEP during initial
    // profiling, hiding STEP's own self-target until after the first PIC specialization.
    const alternatingJtSource = `
      (STEP)
      @R5
      DM=M+1
      @1
      D=D&A
      @1000
      A=D+A
      A=M
      0;JMP
      (ALT)
      @R6
      M=M+1
      @STEP
      0;JMP
    `;
    const altRom = assembleHackAsm(alternatingJtSource);
    const stepPc = [...altRom.labelByPc.entries()].find(([, n]) => n === 'STEP')?.[0] ?? 0;
    const altPc = [...altRom.labelByPc.entries()].find(([, n]) => n === 'ALT')?.[0] ?? 0;
    const aRefAlloc = createSharedMemory(false);
    const aRefViews = attachMemoryViews(aRefAlloc.buffer, aRefAlloc.isShared);
    const aJitAlloc = createSharedMemory(false);
    const aJitViews = attachMemoryViews(aJitAlloc.buffer, aJitAlloc.isShared);
    aRefViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    aJitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const aRefCpu = new HackInterpreter(aRefViews);
    const aJitCpu = new HackInterpreter(aJitViews);
    const aJit = new JsJitRuntime(aJitViews, aJitCpu);
    aRefCpu.loadRom(altRom.instructions);
    aJitCpu.loadRom(altRom.instructions);
    aJit.onRomLoaded(altRom.instructions.length);
    for (const v of [aRefViews, aJitViews]) {
      v.ram[1000] = stepPc;
      v.ram[1001] = altPc;
    }
    aRefCpu.runCycles(5000, false);
    aJit.runCycles(5000, true);
    // 1st compile specializes [altPc]; direct miss-extension promotes to [stepPc, altPc] with zero further recompiles.
    expect(aJit.picRecompileCount).toBe(2);
    aRefCpu.runCycles(5000, false);
    aJit.runCycles(5000, true);
    expect(aJit.picRecompileCount).toBe(2);
    expect(aJitViews.ram[5]).toBe(aRefViews.ram[5]);
    expect(aJitViews.ram[6]).toBe(aRefViews.ram[6]);
    expect(aJitCpu.regPc).toBe(aRefCpu.regPc);
  });

  it('hoists loop-invariant guards and eliminates GetGuardBase no-op stores on net-zero-SP loops', () => {
    const netZeroLoopAsm = `
      (LOOP)
      @LCL
      A=M+1
      D=M
      @SP
      AM=M+1
      A=A-1
      M=D
      @LCL
      D=M
      @2
      A=D+A
      D=M
      @SP
      AM=M+1
      A=A-1
      M=D
      @SP
      AM=M-1
      D=M
      A=A-1
      M=D+M
      @LCL
      D=M
      @3
      D=D+A
      @R13
      M=D
      @SP
      AM=M-1
      D=M
      @R13
      A=M
      M=D
      @LOOP
      0;JMP
    `;
    const rom = assembleHackAsm(netZeroLoopAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.length).toBeGreaterThan(0);
    expect(areGuardsLoopInvariant(compiled.optimizedIr, compiled.guards)).toBe(true);
    expect(compiled.structured.body.kind).toBe('Guard');
    if (compiled.structured.body.kind === 'Guard') {
      expect(compiled.structured.body.fastBranch.kind).toBe('Loop');
    }

    const emitted = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE);
    const guardLine = emitted.source.indexOf('if (__g0 >=');
    const loopLine = emitted.source.indexOf('L0: for (;;)');
    expect(guardLine).toBeGreaterThan(0);
    expect(loopLine).toBeGreaterThan(guardLine);
    const fastBody = emitted.source.slice(loopLine, emitted.source.indexOf('} else {'));
    expect(fastBody).not.toContain('ram[0] = __g0;');

    // Verify bit- and cycle-exact parity on both guard hit and overlapping fallback.
    verifyAgainstInterpreter(netZeroLoopAsm, 250, {
      initRam: [
        [0, 300],
        [1, 280],
        [281, 11],
        [282, 22],
      ],
    });
    verifyAgainstInterpreter(netZeroLoopAsm, 250, {
      initRam: [
        [0, 281],
        [1, 280],
        [281, 11],
        [282, 22],
      ],
    });
  });

  it('hoists multi-block loops where SP is modified in block 0 and restored before the back-edge', () => {
    const multiBlockRestoredSpAsm = `
      (LOOP)
      @R7
      D=M
      @SP
      AM=M+1
      A=A-1
      M=D
      @R8
      D=M
      @SP
      AM=M+1
      A=A-1
      M=D
      @R6
      D=M
      @SKIP_INC
      D;JEQ
      @R7
      M=M+1
      (SKIP_INC)
      @SP
      AM=M-1
      D=M
      A=A-1
      M=D+M
      @SP
      AM=M-1
      D=M
      @R5
      M=D
      @LOOP
      0;JMP
    `;
    const rom = assembleHackAsm(multiBlockRestoredSpAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.length).toBeGreaterThan(0);
    expect(areGuardsLoopInvariant(compiled.optimizedIr, compiled.guards)).toBe(true);
    expect(compiled.structured.body.kind).toBe('Guard');
    if (compiled.structured.body.kind === 'Guard') {
      expect(compiled.structured.body.fastBranch.kind).toBe('Loop');
    }

    // Must not falsely drop restoration store in later block (`SKIP_INC`); verify exact parity across branches.
    for (const r6 of [0, 1]) {
      verifyAgainstInterpreter(multiBlockRestoredSpAsm, 250, {
        initRam: [
          [0, 300],
          [6, r6],
          [7, 10],
          [8, 5],
        ],
      });
    }
    // Also verify overlapping / low-SP guard fallback parity.
    verifyAgainstInterpreter(multiBlockRestoredSpAsm, 250, {
      initRam: [
        [0, 2],
        [6, 1],
        [7, 10],
        [8, 5],
      ],
    });
  });

  it('keeps guards inside L0: for (;;) when a loop mutates its guarded pointer per iteration', () => {
    const growingSpLoopAsm = `
      (LOOP)
      @SP
      AM=M+1
      A=A-1
      M=D
      @SP
      AM=M+1
      A=A-1
      M=D+1
      @SP
      AM=M-1
      D=M
      A=A-1
      M=D+M
      @SP
      A=M-1
      D=M+1
      @LOOP
      0;JMP
    `;
    const rom = assembleHackAsm(growingSpLoopAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.length).toBeGreaterThan(0);
    expect(areGuardsLoopInvariant(compiled.optimizedIr, compiled.guards)).toBe(false);
    expect(compiled.structured.body.kind).toBe('Loop');

    // Start SP near 16380 so it enters fast branch and crosses the guard ceiling mid-loop.
    verifyAgainstInterpreter(growingSpLoopAsm, 250, {
      initialD: 5,
      initRam: [[0, 16375]],
    });
  });

  it('hoists threaded GuardEq + Range guards outside L0 when R15 and SP are loop-invariant', () => {
    const threadedInvariantAsm = `
      @START
      0;JMP
      (HELPER_PUSH)
      @SP
      AM=M+1
      A=A-1
      M=D
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (HELPER_POP)
      @SP
      AM=M-1
      D=M
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (START)
      @300
      D=A
      @SP
      M=D
      @THREAD_LOOP
      D=A
      @R15
      M=D
      A=D
      0;JMP
      (THREAD_LOOP)
      @HELPER_PUSH
      0;JMP
      @HELPER_PUSH
      0;JMP
      @HELPER_POP
      0;JMP
      @HELPER_POP
      0;JMP
      @R5
      M=D+1
      @THREAD_LOOP
      D=A
      @R15
      M=D
      A=D
      0;JMP
    `;
    const rom = assembleHackAsm(threadedInvariantAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'THREAD_LOOP')?.[0] ?? -1;
    expect(loopPc).toBeGreaterThan(0);

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Eq')).toBe(true);
    expect(areGuardsLoopInvariant(compiled.optimizedIr, compiled.guards)).toBe(true);
    expect(compiled.structured.body.kind).toBe('Guard');
    if (compiled.structured.body.kind === 'Guard') {
      expect(compiled.structured.body.fastBranch.kind).toBe('Loop');
    }

    // Check parity starting inside THREAD_LOOP on guard hit and guard miss (`R15 !== loopPc`).
    verifyAgainstInterpreter(threadedInvariantAsm, 300, {
      initialPc: loopPc,
      initialD: 9,
      initRam: [
        [0, 300],
        [15, loopPc],
      ],
    });
    verifyAgainstInterpreter(threadedInvariantAsm, 300, {
      initialPc: loopPc,
      initialD: 9,
      initRam: [
        [0, 2],
        [15, loopPc],
      ],
    });
  });

  it('guards live VRAM cursors ([16384..24576)) without Disjoint while skipping OOB/KBD pointers', () => {
    const vramCursorAsm = `
      (DRAW)
      @SP
      AM=M+1
      A=A-1
      M=1
      @SP
      AM=M+1
      A=A-1
      M=D
      @SP
      AM=M-1
      D=M
      A=A-1
      M=D+M
      @SP
      AM=M-1
      D=M
      @24
      A=M
      M=D
      @24
      A=M+1
      M=D+1
      @DRAW
      0;JMP
    `;
    const rom = assembleHackAsm(vramCursorAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    // Without liveRam (static): guards both SP (ram[0]) and cursor (ram[24]) inside pure RAM.
    const staticCompiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(staticCompiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);
    expect(staticCompiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 24)).toBe(true);

    // With liveRam[24] = 16384 (VRAM): guards ram[24] as VRAM [16384..24575) with zero Disjoint vs SP!
    const liveRam = new Int16Array(65536);
    liveRam[0] = 300;
    liveRam[24] = 16384;
    const guidedCompiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { liveRam },
    );
    const spRange = guidedCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 0);
    const vramRange = guidedCompiled.guards.find((g) => g.kind === 'Range' && g.ramAddr === 24);
    expect(spRange?.kind === 'Range' && spRange.maxExclusive <= 16384).toBe(true);
    expect(
      vramRange?.kind === 'Range' &&
        vramRange.minInclusive === 16384 &&
        vramRange.maxExclusive === 24575,
    ).toBe(true);
    expect(guidedCompiled.guards.some((g) => g.kind === 'Disjoint')).toBe(false);

    // Genuinely invalid/MMIO liveRam[24] (KBD 24576 or negative -1) still skips ram[24] cleanly.
    for (const nonVram of [24576, -1]) {
      const oobRam = new Int16Array(65536);
      oobRam[0] = 300;
      oobRam[24] = nonVram;
      const oobCompiled = compileRegion(
        rom.instructions,
        rom.instructions.length,
        analysis,
        0,
        IGNORE_PROFILE,
        { liveRam: oobRam },
      );
      expect(oobCompiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);
      expect(oobCompiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 24)).toBe(false);
    }

    // Adaptive recompile after background compile upgrades ram[24] to VRAM and keeps exact parity.
    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);
    while (jit.compileBackgroundBatch(64) > 0) {
      // Pre-compile before live pointers are set.
    }
    for (const v of [refViews, jitViews]) {
      v.ram[0] = 300;
      v.ram[24] = 16384;
    }
    refCpu.regD = 7;
    jitCpu.regD = 7;
    refCpu.runCycles(1000, false);
    jit.runCycles(1000, true);
    expect(jit.guardRecompileCount).toBe(1);
    expect(jitViews.ram[16384]).toBe(refViews.ram[16384]);
    expect(jitViews.ram[16385]).toBe(refViews.ram[16385]);
    expect(jitCpu.regA).toBe(refCpu.regA);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
  });

  it('silences permanent GUARD_FALLBACK returns once Disjoint retries are exhausted', () => {
    // Models overlapping pointers (e.g., 0-arg VM return where ARG == LCL - 1 overlaps LCL[-1..0]).
    const overlapRetAsm = `
      (WORK)
      @ARG
      A=M
      M=D
      @LCL
      A=M-1
      M=D+1
      @ARG
      A=M+1
      M=D
      @LCL
      A=M-1
      D=M
      @ARG
      A=M
      D=D+M
      @ARG
      A=M+1
      D=D+M
      @R5
      M=D
      @WORK
      0;JMP
    `;
    const rom = assembleHackAsm(overlapRetAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Disjoint')).toBe(true);
    expect(emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source).toContain(
      'return 4; }',
    );
    expect(
      emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE, { reportGuardFallback: false })
        .source,
    ).not.toContain('return 4; }');

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);
    for (const v of [refViews, jitViews]) {
      v.ram[1] = 305; // LCL
      v.ram[2] = 304; // ARG == LCL - 1 (overlaps)
      v.ram[304] = 42;
    }

    for (let i = 0; i < 24; i++) {
      refCpu.runCycles(250, false);
      jit.runCycles(250, true);
    }
    expect(jit.guardRecompileCount).toBe(0);
    expect(jitViews.ram[5]).toBe(refViews.ram[5]);
    expect(jitViews.ram[304]).toBe(refViews.ram[304]);
    expect(jitViews.ram[305]).toBe(refViews.ram[305]);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
  });

  it('guards up to 3 pure-RAM base pointers (SP + LCL + ARG) and read-only/DSE-unblocking pointers', () => {
    const threePtrAsm = `
      (LOOP)
      @SP
      A=M
      M=D
      @LCL
      A=M
      D=M
      @LCL
      A=M+1
      D=D+M
      @ARG
      A=M
      D=D+M
      @ARG
      A=M+1
      M=D
      @ARG
      AM=M+1
      D=M
      @SP
      AM=M+1
      M=D
      @R5
      DM=M-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const threeRom = assembleHackAsm(threePtrAsm);
    const threeAnalysis = analyzeRom(threeRom.instructions, threeRom.instructions.length);
    const threeCompiled = compileRegion(
      threeRom.instructions,
      threeRom.instructions.length,
      threeAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const guardedRangeAddrs = threeCompiled.guards
      .filter((g) => g.kind === 'Range')
      .map((g) => g.ramAddr)
      .sort((a, b) => a - b);
    expect(guardedRangeAddrs).toEqual([0, 1, 2]);
    expect(threeCompiled.guards.filter((g) => g.kind === 'Disjoint').length).toBe(3);

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      verifyAgainstInterpreter(threePtrAsm, 500, {
        illegalMode: mode,
        initRam: [
          [0, 300],
          [1, 500],
          [2, 700],
          [5, 4],
          [500, 3],
          [501, 4],
          [700, 5],
        ],
      });
    }

    // Read-only 2nd pointer with repeated loads (`loadCount >= 2`, `storeCount === 0`, `unblocksDse === false`).
    const readOnlyRepeatAsm = `
      (LOOP)
      @LCL
      A=M
      D=M
      @LCL
      A=M+1
      D=D+M
      @SP
      A=M
      M=1
      @SP
      A=M+1
      M=D
      @SP
      A=M
      D=D+M
      @SP
      A=M+1
      D=D+M
      @SP
      AM=M+1
      M=D
      @R5
      DM=M-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const repRom = assembleHackAsm(readOnlyRepeatAsm);
    const repAnalysis = analyzeRom(repRom.instructions, repRom.instructions.length);
    const repCompiled = compileRegion(
      repRom.instructions,
      repRom.instructions.length,
      repAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const repRanges = repCompiled.guards
      .filter((g) => g.kind === 'Range')
      .map((g) => g.ramAddr)
      .sort((a, b) => a - b);
    expect(repRanges).toEqual([0, 1]);
    expect(repCompiled.guards.some((g) => g.kind === 'Disjoint')).toBe(true);
    verifyAgainstInterpreter(readOnlyRepeatAsm, 400, {
      initRam: [
        [0, 300],
        [1, 500],
        [5, 4],
        [500, 7],
        [501, 9],
      ],
    });

    // Single read-only LCL load between SP stores (`unblocksDse === true`) unlocks SP DSE.
    const dseUnblockAsm = `
      (LOOP)
      @SP
      A=M
      M=D
      @LCL
      A=M
      D=M
      @SP
      A=M
      M=D
      @SP
      A=M+1
      M=D+1
      @SP
      A=M+1
      D=D+M
      @SP
      AM=M+1
      M=D
      @R5
      DM=M-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const dseRom = assembleHackAsm(dseUnblockAsm);
    const dseAnalysis = analyzeRom(dseRom.instructions, dseRom.instructions.length);
    const dseCompiled = compileRegion(
      dseRom.instructions,
      dseRom.instructions.length,
      dseAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const dseRanges = dseCompiled.guards
      .filter((g) => g.kind === 'Range')
      .map((g) => g.ramAddr)
      .sort((a, b) => a - b);
    expect(dseRanges).toEqual([0, 1]);
    const irText = inspectRegion(
      dseRom.instructions,
      dseRom.instructions.length,
      dseAnalysis,
      0,
      IGNORE_PROFILE,
    ).optimizedIr;
    const storeMatches = irText.match(/StoreRam\(/g) ?? [];
    // Dead first `ram[SP] = D` and redundant `ram[SP+1]` reload are eliminated, leaving only 3 stores (two `ram[SP..]` + `AM=M+1`).
    expect(storeMatches.length).toBe(4);
    verifyAgainstInterpreter(dseUnblockAsm, 400, {
      initialD: 99,
      initRam: [
        [0, 300],
        [1, 500],
        [5, 3],
        [500, 11],
      ],
    });
  });

  it('prunes conflicting overlapping or out-of-range pointers using liveRam at compile time', () => {
    const overlapAsm = `
      (LOOP)
      @SP
      A=M
      M=D
      @LCL
      A=M
      D=D+M
      @THIS
      A=M
      D=D+M
      @SP
      A=M+1
      M=D
      @SP
      A=M+1
      M=D+1
      @SP
      AM=M+1
      M=D
      @R5
      DM=M-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(overlapAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    // liveRam[0] === liveRam[1] === 300 (overlaps SP write vs LCL read) and liveRam[3] === 0 (excluded by @0):
    // prunes LCL and THIS, keeping SP guarded with zero Disjoint guards and zero runtime fallbacks.
    const liveRam = new Int16Array(65536);
    liveRam[0] = 300;
    liveRam[1] = 300;
    liveRam[3] = 0;
    liveRam[5] = 4;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { liveRam },
    );
    expect(compiled.guards.filter((g) => g.kind === 'Range').map((g) => g.ramAddr)).toEqual([0]);
    expect(compiled.guards.some((g) => g.kind === 'Disjoint')).toBe(false);

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);
    for (const v of [refViews, jitViews]) {
      v.ram[0] = 300;
      v.ram[1] = 300;
      v.ram[3] = 0;
      v.ram[5] = 4;
    }
    refCpu.regD = 12;
    jitCpu.regD = 12;
    refCpu.runCycles(500, false);
    jit.runCycles(500, true);
    expect(jit.guardRecompileCount).toBe(0);
    expect(jitViews.ram[300]).toBe(refViews.ram[300]);
    expect(jitViews.ram[301]).toBe(refViews.ram[301]);
    expect(jitCpu.regA).toBe(refCpu.regA);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
  });

  it('guards 4 VRAM cursors + 1 pure-RAM source cursor with 0 Disjoint, dead cursor store DSE, and exact parity', () => {
    // Models Life-128 multi-cursor row blit: pure-RAM source ram[10863] + 4 VRAM cursors ram[10859..10862].
    const blit4Asm = `
      (BLIT)
      @10863
      A=M
      D=M
      @10859
      A=M
      M=D
      @10859
      AM=M+1
      M=D+1
      @10859
      AM=M+1
      M=D
      @10860
      A=M
      M=D
      @10860
      AM=M+1
      M=D+1
      @10861
      A=M
      M=D
      @10861
      AM=M+1
      M=D+1
      @10862
      A=M
      M=D
      @10862
      AM=M+1
      M=D+1
      @10863
      M=M+1
      @R5
      DM=M-1
      @BLIT
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(blit4Asm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const liveRam = new Int16Array(65536);
    liveRam[10863] = 4000;
    liveRam[10859] = 16384;
    liveRam[10860] = 16416;
    liveRam[10861] = 16448;
    liveRam[10862] = 16480;
    liveRam[5] = 4;

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { liveRam },
    );
    const rangeAddrs = compiled.guards
      .filter((g) => g.kind === 'Range')
      .map((g) => g.ramAddr)
      .sort((a, b) => a - b);
    expect(rangeAddrs).toEqual([10859, 10860, 10861, 10862, 10863]);
    expect(compiled.guards.some((g) => g.kind === 'Disjoint')).toBe(false);

    const emitted = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    const fastSection = emitted.split('} else {')[0] ?? emitted;
    // All intermediate overwritten updates to ram[10859] (A=M+1 before AM=M+1) are DSE'd in fast path.
    expect((fastSection.match(/ram\[10859\] = /g) ?? []).length).toBe(1);
    expect(fastSection).not.toContain('& 0xffff');

    expect(
      compiled.optimizedIr.blocks.some((b) =>
        b.ops.some(
          (op) => (op.kind === 'StoreRam' || op.kind === 'LoadRam') && op.vramGuardSafe === true,
        ),
      ),
    ).toBe(true);

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
      const jitAlloc = createSharedMemory(false);
      const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
      for (const v of [refViews, jitViews]) {
        v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
        v.ctrl[CtrlIndex.TELEMETRY_FLAGS] = TelemetryFlag.COUNT_VRAM_WRITES;
      }
      const refCpu = new HackInterpreter(refViews);
      const jitCpu = new HackInterpreter(jitViews);
      const jit = new JsJitRuntime(jitViews, jitCpu);
      refCpu.loadRom(rom.instructions);
      jitCpu.loadRom(rom.instructions);
      jit.onRomLoaded(rom.instructions.length);
      for (const v of [refViews, jitViews]) {
        v.ram[10863] = 4000;
        v.ram[10859] = 16384;
        v.ram[10860] = 16416;
        v.ram[10861] = 16448;
        v.ram[10862] = 16480;
        v.ram[5] = 4;
        v.ram[4000] = 11;
        v.ram[4001] = 22;
        v.ram[4002] = 33;
        v.ram[4003] = 44;
      }

      const refRes = refCpu.runCycles(600, false);
      const jitRes = jit.runCycles(600, true);
      expect(jitRes.fault).toEqual(refRes.fault);
      expect(jitRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
      expect(refCpu.vramWrites).toBeGreaterThan(0n);
      expect(jitCpu.vramWrites).toBe(refCpu.vramWrites);
      expect(jitCpu.warningCount).toBe(refCpu.warningCount);
      for (let i = 16384; i < 16500; i++) {
        expect(jitViews.ram[i]).toBe(refViews.ram[i]);
      }
    }
  });

  it('bulk-counts consecutive VRAM writes and flushes exact state[4] before STOP faults', () => {
    const vramFaultAsm = `
      (GO)
      @24
      A=M
      M=1
      @24
      A=M+1
      M=D
      @16386
      M=1
      @R1
      A=M
      D=M
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(vramFaultAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const liveRam = new Int16Array(65536);
    liveRam[24] = 16384;
    liveRam[1] = 24577;

    const stopCountProfile = makeCompileProfile(IllegalAccessMode.STOP, true, false, false);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      stopCountProfile,
      { liveRam },
    );
    const emitted = emitJsRegion(compiled.structured, analysis, stopCountProfile).source;
    expect(emitted).toContain('state[4] = (state[4] + 3) | 0;');

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    for (const v of [refViews, jitViews]) {
      v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
      v.ctrl[CtrlIndex.TELEMETRY_FLAGS] = TelemetryFlag.COUNT_VRAM_WRITES;
    }
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);
    for (const v of [refViews, jitViews]) {
      v.ram[24] = 16384;
      v.ram[1] = 24577; // Triggers ILLEGAL_RAM_READ fault right after 3 VRAM writes.
    }
    refCpu.regD = 42;
    jitCpu.regD = 42;

    const refRes = refCpu.runCycles(200, false);
    const jitRes = jit.runCycles(200, true);
    expect(jitRes.fault).toEqual(refRes.fault);
    expect(jitCpu.vramWrites).toBe(3n);
    expect(jitCpu.vramWrites).toBe(refCpu.vramWrites);
    expect(jitViews.ram[16384]).toBe(1);
    expect(jitViews.ram[16385]).toBe(42);
    expect(jitViews.ram[16386]).toBe(1);
  });

  it('preserves exact parity for overlapping VRAM cursors and invalidates cached VRAM_CONST reads on dynamic VRAM writes', () => {
    const overlapAndConstVramAsm = `
      (WORK)
      @16384
      D=M
      @24
      A=M
      M=D+1
      @25
      A=M
      M=D+1
      @16384
      D=D+M
      @24
      A=M
      M=D+1
      @25
      A=M+1
      M=D
      @R5
      M=D
      @WORK
      0;JMP
    `;
    const rom = assembleHackAsm(overlapAndConstVramAsm);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const liveRam = new Int16Array(65536);
    liveRam[24] = 16384;
    liveRam[25] = 16384;

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { liveRam },
    );
    expect(compiled.guards.some((g) => g.kind === 'Disjoint')).toBe(false);

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    for (const v of [refViews, jitViews]) {
      v.ctrl[CtrlIndex.TELEMETRY_FLAGS] = TelemetryFlag.COUNT_VRAM_WRITES;
    }
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);
    for (const v of [refViews, jitViews]) {
      v.ram[24] = 16384;
      v.ram[25] = 16384; // Identical screen address: both overwrite 16384 in order!
      v.ram[16384] = 10;
    }

    refCpu.runCycles(500, false);
    jit.runCycles(500, true);
    expect(jitViews.ram[16384]).toBe(refViews.ram[16384]);
    expect(jitViews.ram[16385]).toBe(refViews.ram[16385]);
    expect(jitViews.ram[5]).toBe(refViews.ram[5]);
    expect(refCpu.vramWrites).toBeGreaterThan(0n);
    expect(jitCpu.vramWrites).toBe(refCpu.vramWrites);
    expect(jitCpu.regD).toBe(refCpu.regD);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
  });

  it('specializes indirect entry A=0 via RegEq to unlock Stack SSA and direct exit with safe fallback', () => {
    const src = `
      @0
      D=A
      @R15
      M=D
      @DISPATCH
      0;JMP
      (RET_ENTRY)
      AM=M-1
      D=M
      @LCL
      A=M+1
      M=D
      @LCL
      A=M+1
      D=M
      @SP
      A=M
      M=D
      @AFTER
      D=A
      @R15
      M=D
      @R15
      A=M
      0;JMP
      (AFTER)
      @AFTER
      0;JMP
      (DISPATCH)
      @RET_ENTRY
      D=A
      @R13
      M=D
      @R13
      A=M
      A=0;JMP
      @R14
      A=M
      AD=0;JMP
    `;
    const rom = assembleHackAsm(src);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const retEntryPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'RET_ENTRY')?.[0] ?? -1;
    const afterPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'AFTER')?.[0] ?? -1;
    expect(retEntryPc).toBeGreaterThan(0);

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      retEntryPc,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.A)).toBe(true);
    expect(compiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);
    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    expect(js).toContain('a === 0');
    expect(js).toContain(`state[2] = ${afterPc};`);

    // Exact parity when entered with A === 0 (fast path) AND adversarially with A !== 0 (fallback).
    verifyAgainstInterpreter(src, 120, {
      initRam: [
        [0, 300],
        [1, 280],
        [299, 77],
      ],
      initialA: 0,
      initialPc: retEntryPc,
    });
    verifyAgainstInterpreter(src, 120, {
      initRam: [
        [0, 300],
        [1, 280],
        [100, 42],
        [99, 17],
      ],
      initialA: 100,
      initialPc: retEntryPc,
    });

    // Repeated fallback misses (16+) cleanly demote RegEq(A) without reading stale exit A.
    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const jitAlloc = createSharedMemory(false);
    const jitViews = attachMemoryViews(jitAlloc.buffer, false);
    const refCpu = new HackInterpreter(refViews);
    const jitCpu = new HackInterpreter(jitViews);
    const jit = new JsJitRuntime(jitViews, jitCpu);
    refCpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);

    // First enter once with A === 0 so the region specializes on RegEq(A === 0).
    for (const [cpu, views] of [
      [refCpu, refViews],
      [jitCpu, jitViews],
    ] as const) {
      views.ram[0] = 300;
      views.ram[1] = 280;
      views.ram[299] = 77;
      cpu.regA = 0;
      cpu.regPc = retEntryPc;
    }
    refCpu.runCycles(40, false);
    jit.runCycles(40, false);
    expect(jitCpu.regPc).toBe(refCpu.regPc);
    expect(jitViews.ram[281]).toBe(refViews.ram[281]);

    // Then enter repeatedly with A === 100 to trigger >= 16 GUARD_FALLBACK misses and demotion.
    for (let i = 0; i < 20; i++) {
      for (const [cpu, views] of [
        [refCpu, refViews],
        [jitCpu, jitViews],
      ] as const) {
        views.ram[0] = 300;
        views.ram[1] = 280;
        views.ram[100] = 40;
        views.ram[99] = 15 + i;
        cpu.regA = 100;
        cpu.regPc = retEntryPc;
      }
      refCpu.runCycles(40, false);
      jit.runCycles(40, false);
      expect(jitCpu.regA).toBe(refCpu.regA);
      expect(jitCpu.regD).toBe(refCpu.regD);
      expect(jitCpu.regPc).toBe(refCpu.regPc);
      expect(jitViews.ram[99]).toBe(refViews.ram[99]);
      expect(jitViews.ram[281]).toBe(refViews.ram[281]);
    }
    expect(jit.guardRecompileCount).toBeGreaterThanOrEqual(1);
  });

  it('hoists RegEq(A=0) and Range(ram[0]) outside back-edge-preserving loops and rejects clobbering loops', () => {
    const loopSrc = `
      @0
      0;JMP
      (LOOP_HDR)
      A=M-1
      D=M
      @LOOP_EXIT
      D;JEQ
      @R14
      D=D&M
      @LOOP_TAIL
      D;JEQ
      @SP
      A=M-1
      M=M-D
      (LOOP_TAIL)
      @R14
      D=M
      M=D+M
      @SP
      A=M
      D=M
      MD=D+M
      @LOOP_HDR
      A=0;JMP
      (LOOP_EXIT)
      @LOOP_EXIT
      0;JMP
    `;
    const rom = assembleHackAsm(loopSrc);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'LOOP_HDR')?.[0] ?? -1;
    expect(analysis.entryConstA[loopPc]).toBe(0);

    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.A)).toBe(true);
    expect(compiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);
    expect(compiled.structured.hasLoop).toBe(true);

    const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
    const guardIdx = js.indexOf('a === 0');
    const loopIdx = js.indexOf('L0: for (;;)');
    expect(guardIdx).toBeGreaterThanOrEqual(0);
    expect(loopIdx).toBeGreaterThan(guardIdx);

    verifyAgainstInterpreter(loopSrc, 400, {
      initRam: [
        [0, 300],
        [14, 1],
        [299, 13],
        [300, 7],
      ],
      initialA: 0,
      initialPc: loopPc,
    });

    // Negative check: loop that overwrites A to 5 on back-edge must NOT preserve RegEq(A === 0).
    const clobberRom = assembleHackAsm(`
      (CLOB)
      A=M-1
      D=M
      @DONE
      D;JEQ
      @5
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `);
    const clobberAnalysis = analyzeRom(clobberRom.instructions, clobberRom.instructions.length);
    const clobberPlan = {
      entryPc: 0,
      blocks: [{ id: 0, startPc: 0, endPc: 6, staticBlockId: 0 }],
      pcToLocalBlock: new Map([[0, 0]]),
      isLoopRegion: true,
      loopHeaderLocalId: 0,
    };
    const clobberIr = liftRegion(
      clobberRom.instructions,
      clobberRom.instructions.length,
      clobberPlan,
      IGNORE_PROFILE,
    );
    const b0 = clobberIr.blocks[0];
    expect(b0).toBeDefined();
    if (b0) {
      b0.term = { kind: 'Jump', targetBlock: 0 };
    }
    expect(checkBackEdgePreservesRegConst(clobberIr, LocalSlot.A, 0)).toBe(false);
    expect(clobberAnalysis.blocks.length).toBeGreaterThan(0);
  });

  it('accepts guarded RETURN-style LCL restore via Proposal B profitability gate across IGNORE/WARN/STOP', () => {
    const returnSrc = `
      @LCL
      AM=M-1
      D=M
      @THAT
      M=D
      @LCL
      AM=M-1
      D=M
      @THIS
      M=D
      @LCL
      AM=M-1
      D=M
      @ARG
      M=D
      @LCL
      AM=M-1
      A=A-1
      D=M
      @R15
      M=D
      @LCL
      A=M
      D=M
      @LCL
      M=D
      @R15
      A=M
      AD=0;JMP
    `;
    const rom = assembleHackAsm(returnSrc);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    expect(compiled.guards.some((g) => g.kind === 'Range' && g.ramAddr === 1)).toBe(true);

    const initRam: readonly [number, number][] = [
      [1, 305],
      [300, 0],
      [301, 200],
      [302, 210],
      [303, 220],
      [304, 230],
    ];
    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(returnSrc, 26, { illegalMode, initRam });
    }
  });

  it('unlocks RegEq(A=0) and hoisted loop guards on local roms/Raytracer_max.asm PC 5669 and PC 13081', () => {
    const rMaxPath = path.resolve(process.cwd(), 'roms/Raytracer_max.asm');
    if (!fs.existsSync(rMaxPath)) {
      return;
    }
    const src = fs.readFileSync(rMaxPath, 'utf8');
    const rom = assembleHackAsm(src, 'Raytracer_max.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    const c5669 = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      5669,
      IGNORE_PROFILE,
    );
    expect(c5669.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.A)).toBe(true);
    expect(c5669.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);

    const c13081 = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      13081,
      IGNORE_PROFILE,
    );
    expect(c13081.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.A)).toBe(true);
    expect(c13081.guards.some((g) => g.kind === 'Range' && g.ramAddr === 0)).toBe(true);
    expect(c13081.structured.hasLoop).toBe(true);
    const js13081 = emitJsRegion(c13081.structured, analysis, IGNORE_PROFILE).source;
    expect(js13081.indexOf('a === 0')).toBeGreaterThanOrEqual(0);
    expect(js13081.indexOf('L0: for (;;)')).toBeGreaterThan(js13081.indexOf('a === 0'));

    verifyAgainstInterpreter(src, 200_000, {});
  });

  it('specializes static entryConstD and dominantIndirectExitD with exact parity across IGNORE/WARN/STOP', () => {
    // Static unanimous entryConstD (D = 2 from both predecessors) folding dynamic ram[d + 20].
    const staticDSrc = `
      @R1
      D=M
      @CALL_B
      D;JGT
      @2
      D=A
      @HELPER
      0;JMP
      (CALL_B)
      @2
      D=A
      @HELPER
      0;JMP
      (HELPER)
      @20
      A=D+A
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      @R2
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      (DONE)
      @DONE
      0;JMP
    `;
    const staticRom = assembleHackAsm(staticDSrc);
    const staticAnalysis = analyzeRom(staticRom.instructions, staticRom.instructions.length);
    const helperPc = [...staticRom.labelByPc.entries()].find(([, n]) => n === 'HELPER')?.[0] ?? -1;
    expect(staticAnalysis.entryConstD[helperPc]).toBe(2);
    const helperCompiled = compileRegion(
      staticRom.instructions,
      staticRom.instructions.length,
      staticAnalysis,
      helperPc,
      IGNORE_PROFILE,
    );
    expect(
      helperCompiled.guards.some(
        (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 2,
      ),
    ).toBe(true);
    const helperJs = emitJsRegion(helperCompiled.structured, staticAnalysis, IGNORE_PROFILE).source;
    expect(helperJs).toContain('d === 2');
    expect(helperJs).toContain('ram[22]');

    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(staticDSrc, 40, {
        illegalMode,
        initRam: [
          [0, 300],
          [1, 0],
          [2, 77],
          [22, 42],
        ],
      });
      verifyAgainstInterpreter(staticDSrc, 40, {
        illegalMode,
        initRam: [
          [0, 300],
          [1, 1],
          [2, -5],
          [22, 99],
        ],
      });
    }

    // M3b threaded root with dominantIndirectExitD = 2 (matches Raytracer_mina / PongTiny1 pattern).
    const threadedDSrc = `
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (ALT_CALL)
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (THREAD_BODY)
      @8
      A=D+A
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      @2
      D=A
      @R15
      AM=D+M
      0;JMP
      (THREAD_ENTRY)
      @THREAD_BODY
      0;JMP
      (THREAD_CONT)
      @R2
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      @R3
      D=M
      @R0
      A=M
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    const threadedRom = assembleHackAsm(threadedDSrc);
    const threadedAnalysis = analyzeRom(threadedRom.instructions, threadedRom.instructions.length);
    const threadPc =
      [...threadedRom.labelByPc.entries()].find(([, n]) => n === 'THREAD_ENTRY')?.[0] ?? -1;
    expect(threadedAnalysis.dominantIndirectExitDByRamAddr.get(15)).toBe(2);
    const threadedCompiled = compileRegion(
      threadedRom.instructions,
      threadedRom.instructions.length,
      threadedAnalysis,
      threadPc,
      IGNORE_PROFILE,
    );
    expect(
      threadedCompiled.guards.some(
        (g) => g.kind === 'Eq' && g.ramAddr === 15 && g.expectedValue === threadPc,
      ),
    ).toBe(true);
    expect(
      threadedCompiled.guards.some(
        (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 2,
      ),
    ).toBe(true);
    verifyAgainstInterpreter(threadedDSrc, 100, {
      initRam: [
        [0, 256],
        [2, 33],
        [3, 44],
        [10, 55],
        [15, threadPc],
      ],
    });
  });

  it('isolates dominantIndirectExitDByRamAddr per jump cell and supports custom virtual-PC cells', () => {
    // Mix 100% D=0 @15 exits with unrelated @13 and jump-table indirect exits (Hackenstein3d shape).
    const mixedSrc = `
      @R15
      AM=D+M
      D=0;JMP
      (T2)
      @R13
      D=M-1
      @R15
      AM=D+M
      D=0;JMP
      (T3)
      @R13
      D=M
      @R15
      AM=D
      D=0;JMP
      (T4)
      @R15
      AM=D
      D=0;JMP
      (R13_A)
      @R0
      A=M-1
      D=M
      @R13
      A=M
      A=D;JMP
      (R13_B)
      @R14
      D=M
      @R13
      A=M
      0;JMP
      (JTBL)
      @100
      A=D+A
      AD=1;JMP
    `;
    const mixedRom = assembleHackAsm(mixedSrc);
    const mixedAnalysis = analyzeRom(mixedRom.instructions, mixedRom.instructions.length);
    expect(mixedAnalysis.dominantIndirectExitDByRamAddr.get(15)).toBe(0);
    expect(mixedAnalysis.dominantIndirectExitDByRamAddr.get(13)).toBeUndefined();

    // Non-R15 D=0 exits (StarHack / Calculator shape) must not falsely qualify R15.
    const falsePosSrc = `
      @R15
      A=M
      0;JMP
      (J1)
      A=A+1
      D=0;JMP
      (J2)
      A=A+1
      D=0;JMP
      (J3)
      A=A+1
      D=0;JMP
    `;
    const falsePosRom = assembleHackAsm(falsePosSrc);
    const falsePosAnalysis = analyzeRom(falsePosRom.instructions, falsePosRom.instructions.length);
    expect(falsePosAnalysis.dominantIndirectExitDByRamAddr.get(15)).toBeUndefined();

    // Layout-agnostic custom virtual-PC cell (@100) gets M3b Eq(ram[100]) + RegEq(D=2).
    const customCellSrc = `
      @2
      D=A
      @100
      AM=D+M
      0;JMP
      (ALT_CALL)
      @2
      D=A
      @100
      AM=D+M
      0;JMP
      (THREAD_BODY)
      @8
      A=D+A
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      @2
      D=A
      @100
      AM=D+M
      0;JMP
      (THREAD_ENTRY)
      @THREAD_BODY
      0;JMP
      (THREAD_CONT)
      @R2
      D=M
      @R0
      A=M
      M=D
      @R0
      M=M+1
      @R3
      D=M
      @R0
      A=M
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    const customRom = assembleHackAsm(customCellSrc);
    const customAnalysis = analyzeRom(customRom.instructions, customRom.instructions.length);
    const customEntryPc =
      [...customRom.labelByPc.entries()].find(([, n]) => n === 'THREAD_ENTRY')?.[0] ?? -1;
    expect(customAnalysis.dominantIndirectExitDByRamAddr.get(100)).toBe(2);
    expect(customAnalysis.dominantIndirectExitDByRamAddr.get(15)).toBeUndefined();
    const customCompiled = compileRegion(
      customRom.instructions,
      customRom.instructions.length,
      customAnalysis,
      customEntryPc,
      IGNORE_PROFILE,
    );
    expect(
      customCompiled.guards.some(
        (g) => g.kind === 'Eq' && g.ramAddr === 100 && g.expectedValue === customEntryPc,
      ),
    ).toBe(true);
    expect(
      customCompiled.guards.some(
        (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 2,
      ),
    ).toBe(true);
    verifyAgainstInterpreter(customCellSrc, 100, {
      initRam: [
        [0, 256],
        [2, 33],
        [3, 44],
        [10, 55],
        [100, customEntryPc],
      ],
    });
  });

  it('specializes runtime liveD on indirect-exit regions and demotes cleanly on mismatch', () => {
    const liveDSrc = `
      @TARGET
      D=A
      @R2
      M=0
      (DISPATCH)
      @R3
      M=M+1
      @R4
      M=M+1
      A=D
      0;JMP
      (TARGET)
      @R5
      M=M+1
      @R2
      D=M
      @END
      D;JGT
      @R2
      M=1
      @ALT
      D=A
      @DISPATCH
      0;JMP
      (ALT)
      @R6
      M=M+1
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(liveDSrc);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const dispatchPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'DISPATCH')?.[0] ?? -1;
    const targetPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'TARGET')?.[0] ?? -1;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      dispatchPc,
      IGNORE_PROFILE,
      { liveD: targetPc },
    );
    expect(
      compiled.guards.some(
        (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === targetPc,
      ),
    ).toBe(true);
    verifyAgainstInterpreter(liveDSrc, 200, {});

    // Verify sticky runtime demotion on dynamic D mismatches.
    const churnSrc = `
      @R1
      D=M
      (LOOP_ENTRY)
      @20
      A=D+A
      D=M
      @R5
      M=D
      @R2
      DM=M+1
      @60
      D=D-A
      @DONE
      D;JGT
      @R2
      D=M
      @3
      D=D&A
      @LOOP_ENTRY
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    verifyAgainstInterpreter(churnSrc, 2000, {
      initRam: [
        [1, 0],
        [2, 0],
        [20, 10],
        [21, 11],
        [22, 12],
        [23, 13],
      ],
    });
  });

  it('hoists RegEq(D) only when loop back-edges preserve D', () => {
    const mutatingLoopSrc = `
      @5
      D=A
      (MUT)
      @R0
      A=M
      M=D
      @R0
      M=M+1
      D=D-1
      @MUT
      D;JGT
      (END)
      @END
      0;JMP
    `;
    const mutRom = assembleHackAsm(mutatingLoopSrc);
    const mutAnalysis = analyzeRom(mutRom.instructions, mutRom.instructions.length);
    const mutPc = [...mutRom.labelByPc.entries()].find(([, n]) => n === 'MUT')?.[0] ?? -1;
    const mutCompiled = compileRegion(
      mutRom.instructions,
      mutRom.instructions.length,
      mutAnalysis,
      mutPc,
      IGNORE_PROFILE,
      { liveD: 5 },
    );
    expect(mutCompiled.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.D)).toBe(
      false,
    );

    const preservingLoopSrc = `
      @2
      D=A
      (PRES)
      @20
      A=D+A
      D=M
      @R0
      A=M
      M=D
      @R1
      M=M-1
      D=M
      @END
      D;JLE
      @2
      D=A
      @PRES
      0;JMP
      (END)
      @END
      0;JMP
    `;
    const presRom = assembleHackAsm(preservingLoopSrc);
    const presAnalysis = analyzeRom(presRom.instructions, presRom.instructions.length);
    const presPc = [...presRom.labelByPc.entries()].find(([, n]) => n === 'PRES')?.[0] ?? -1;
    const presCompiled = compileRegion(
      presRom.instructions,
      presRom.instructions.length,
      presAnalysis,
      presPc,
      IGNORE_PROFILE,
    );
    expect(
      presCompiled.guards.some(
        (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 2,
      ),
    ).toBe(true);
    expect(presCompiled.structured.hasLoop).toBe(true);
    const presJs = emitJsRegion(presCompiled.structured, presAnalysis, IGNORE_PROFILE).source;
    expect(presJs.indexOf('d === 2')).toBeGreaterThanOrEqual(0);
    expect(presJs.indexOf('L0: for (;;)')).toBeGreaterThan(presJs.indexOf('d === 2'));
    verifyAgainstInterpreter(preservingLoopSrc, 300, {
      initRam: [
        [0, 300],
        [1, 10],
        [22, 88],
      ],
    });
  });

  it('specializes RegEq(D) on local roms/Raytracer_mina.asm PC 2284 and roms/PongTiny1Endless.asm PC 2457', () => {
    const rMinaPath = path.resolve(process.cwd(), 'roms/Raytracer_mina.asm');
    if (fs.existsSync(rMinaPath)) {
      const src = fs.readFileSync(rMinaPath, 'utf8');
      const rom = assembleHackAsm(src, 'Raytracer_mina.asm');
      const analysis = analyzeRom(rom.instructions, rom.instructions.length);
      const compiled = compileRegion(
        rom.instructions,
        rom.instructions.length,
        analysis,
        2284,
        IGNORE_PROFILE,
      );
      expect(
        compiled.guards.some(
          (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 1,
        ),
      ).toBe(true);
    }

    const pongTinyPath = path.resolve(process.cwd(), 'roms/PongTiny1Endless.asm');
    if (fs.existsSync(pongTinyPath)) {
      const src = fs.readFileSync(pongTinyPath, 'utf8');
      const rom = assembleHackAsm(src, 'PongTiny1Endless.asm');
      const analysis = analyzeRom(rom.instructions, rom.instructions.length);
      const compiled = compileRegion(
        rom.instructions,
        rom.instructions.length,
        analysis,
        2457,
        IGNORE_PROFILE,
      );
      expect(
        compiled.guards.some(
          (g) => g.kind === 'RegEq' && g.slot === LocalSlot.D && g.expectedValue === 2,
        ),
      ).toBe(true);
      const js = emitJsRegion(compiled.structured, analysis, IGNORE_PROFILE).source;
      expect(js).toContain('ram[22]');
    }
  });

  it('inlines P3 #11a small indirect-return helper inside static loop with exact parity', () => {
    const src = `
      @3
      D=A
      @R2
      M=D
      (LOOP)
      @RET
      D=A
      @R13
      M=D
      @HELPER
      0;JMP
      (RET)
      @R2
      MD=M-1
      @LOOP
      D;JGT
      (DONE)
      @DONE
      0;JMP
      (HELPER)
      @R1
      M=M+1
      @R13
      A=M
      0;JMP
    `;
    const rom = assembleHackAsm(src);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'LOOP')?.[0] ?? -1;
    const helperPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'HELPER')?.[0] ?? -1;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      IGNORE_PROFILE,
    );
    expect(compiled.optimizedIr.isLoopRegion).toBe(true);
    expect(compiled.plan.blocks.some((b) => b.startPc === helperPc)).toBe(true);
    expect(compiled.structured.body.kind).not.toBe('DispatchLoop');

    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(src, 100, { illegalMode, initRam: [[1, 0]] });
    }
  });

  it('inlines P3 #11a post-loop exit epilogue without adding extra pointer guards', () => {
    // Hoisted invariant pointer (R0 untouched inside LOOP): epilogue stays inlined cleanly.
    const hoistedSrc = `
      @4
      D=A
      @R2
      M=D
      @256
      D=A
      @R0
      M=D
      (LOOP)
      @R0
      A=M-1
      M=M+1
      @R2
      MD=M-1
      @LOOP
      D;JGT
      @EPILOGUE
      0;JMP
      (EPILOGUE)
      @R13
      D=M
      @R0
      A=M-1
      M=D
      @DONE
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(hoistedSrc);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'LOOP')?.[0] ?? -1;
    const epiloguePc = [...rom.labelByPc.entries()].find(([, n]) => n === 'EPILOGUE')?.[0] ?? -1;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      IGNORE_PROFILE,
    );
    expect(compiled.optimizedIr.isLoopRegion).toBe(true);
    expect(compiled.plan.blocks.some((b) => b.startPc === epiloguePc)).toBe(true);
    expect(compiled.guards.filter((g) => g.kind === 'Range').map((g) => g.ramAddr)).toEqual([0]);

    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(hoistedSrc, 120, {
        illegalMode,
        initRam: [
          [0, 256],
          [13, 77],
          [255, 5],
        ],
      });
    }

    // Non-hoisted loop (R0 mutated inside LOOP): cleanly falls back to guarded loop without DispatchLoop.
    const mutatingSrc = `
      @4
      D=A
      @R2
      M=D
      @256
      D=A
      @R0
      M=D
      (LOOP)
      @R0
      A=M
      M=1
      @R0
      M=M+1
      @R2
      MD=M-1
      @LOOP
      D;JGT
      @EPILOGUE
      0;JMP
      (EPILOGUE)
      @R13
      D=M
      @R0
      A=M-1
      M=D
      @DONE
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const mRom = assembleHackAsm(mutatingSrc);
    const mAnalysis = analyzeRom(mRom.instructions, mRom.instructions.length);
    const mLoopPc = [...mRom.labelByPc.entries()].find(([, n]) => n === 'LOOP')?.[0] ?? -1;
    const mCompiled = compileRegion(
      mRom.instructions,
      mRom.instructions.length,
      mAnalysis,
      mLoopPc,
      IGNORE_PROFILE,
    );
    expect(mCompiled.optimizedIr.isLoopRegion).toBe(true);
    expect(mCompiled.structured.body.kind).not.toBe('DispatchLoop');
    expect(mCompiled.guards.filter((g) => g.kind === 'Range').map((g) => g.ramAddr)).toEqual([0]);
    verifyAgainstInterpreter(mutatingSrc, 120, {
      illegalMode: IllegalAccessMode.IGNORE,
      initRam: [
        [0, 256],
        [13, 77],
      ],
    });
  });

  it('re-inlines P3 #11a shared indirect-return helper called twice in an acyclic caller', () => {
    const src = `
      @R13
      M=0
      (CALLER)
      @RET1
      D=A
      @R13
      M=D
      @ADD_ONE
      0;JMP
      (RET1)
      @RET2
      D=A
      @R13
      M=D
      @ADD_ONE
      0;JMP
      (RET2)
      @R2
      M=1
      (DONE)
      @DONE
      0;JMP
      (ADD_ONE)
      @R1
      M=M+1
      @R13
      A=M
      0;JMP
    `;
    const rom = assembleHackAsm(src);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const callerPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'CALLER')?.[0] ?? -1;
    const helperPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'ADD_ONE')?.[0] ?? -1;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      callerPc,
      IGNORE_PROFILE,
    );
    expect(
      compiled.plan.blocks.filter((b) => b.startPc === helperPc).length,
    ).toBeGreaterThanOrEqual(2);

    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(src, 80, { illegalMode, initRam: [[1, 5]] });
    }
  });

  it('unrolls P3 #11b tiny constant-trip 1-block loop (RT$$LOCALS$LOOP) with exact parity', () => {
    const src = `
      @256
      D=A
      @SP
      M=D
      (CALLER)
      @3
      D=A
      @LOCALS_LOOP
      0;JMP
      (LOCALS_LOOP)
      @SP
      AM=M+1
      A=A-1
      M=0
      @LOCALS_LOOP
      D=D-1;JGT
      (AFTER_LOCALS)
      @R1
      M=1
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(src);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const callerPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'CALLER')?.[0] ?? -1;
    const localsPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'LOCALS_LOOP')?.[0] ?? -1;
    const afterPc = [...rom.labelByPc.entries()].find(([, n]) => n === 'AFTER_LOCALS')?.[0] ?? -1;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      callerPc,
      IGNORE_PROFILE,
    );
    expect(compiled.plan.blocks.filter((b) => b.startPc === localsPc)).toHaveLength(3);
    expect(compiled.structured.hasLoop).toBe(false);
    expect(
      compiled.optimizedIr.blocks.some(
        (b) =>
          b.term.kind === 'Exit' &&
          b.term.target.kind === 'Direct' &&
          b.term.target.nextPc === afterPc,
      ),
    ).toBe(true);

    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      verifyAgainstInterpreter(src, 80, { illegalMode, initRam: [[0, 256]] });
    }

    // Threaded return-tail fallthrough: continues straight through the small indirect-return tail.
    const retTailSrc = `
      @256
      D=A
      @SP
      M=D
      (CALLER)
      @3
      D=A
      @LOCALS_LOOP
      0;JMP
      (LOCALS_LOOP)
      @SP
      AM=M+1
      A=A-1
      M=0
      @LOCALS_LOOP
      D=D-1;JGT
      (RET_TAIL)
      @R15
      A=M
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const retRom = assembleHackAsm(retTailSrc);
    const retAnalysis = analyzeRom(retRom.instructions, retRom.instructions.length);
    const retCallerPc = [...retRom.labelByPc.entries()].find(([, n]) => n === 'CALLER')?.[0] ?? -1;
    const retLocalsPc =
      [...retRom.labelByPc.entries()].find(([, n]) => n === 'LOCALS_LOOP')?.[0] ?? -1;
    const retTailPc = [...retRom.labelByPc.entries()].find(([, n]) => n === 'RET_TAIL')?.[0] ?? -1;
    const donePc = [...retRom.labelByPc.entries()].find(([, n]) => n === 'DONE')?.[0] ?? -1;
    const retCompiled = compileRegion(
      retRom.instructions,
      retRom.instructions.length,
      retAnalysis,
      retCallerPc,
      IGNORE_PROFILE,
    );
    expect(retCompiled.plan.blocks.filter((b) => b.startPc === retLocalsPc)).toHaveLength(3);
    expect(retCompiled.plan.blocks.some((b) => b.startPc === retTailPc)).toBe(true);
    expect(retCompiled.structured.hasLoop).toBe(false);
    verifyAgainstInterpreter(retTailSrc, 80, {
      illegalMode: IllegalAccessMode.IGNORE,
      initRam: [
        [0, 256],
        [15, donePc],
      ],
    });
  });
});
