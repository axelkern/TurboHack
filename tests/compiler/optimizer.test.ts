/**
 * Purpose: Unit tests for Shared SSA lifting, optimization passes (constant propagation,
 * associative re-association, doubling-to-shift folding, KBD MMIO volatility, DCE), and structurer.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom, planRegionAt } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { liftRegion } from '../../src/compiler/ir/lifter.js';
import {
  optimizeRegion,
  runConstRamForwardingPass,
  runCrossBlockConstPropPass,
  runLinearChainFusionPass,
} from '../../src/compiler/ir/optimizer.js';
import type { IrRegion } from '../../src/compiler/ir/ssaIr.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { structureRegion } from '../../src/compiler/structurer/structurer.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  type IllegalAccessModeValue,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

const IGNORE_PROFILE = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);

function verifyJitMatchesInterp(
  source: string,
  cycles: number,
  cases: readonly {
    readonly a?: number;
    readonly d?: number;
    readonly ram?: Record<number, number>;
  }[],
  illegalMode: IllegalAccessModeValue = IllegalAccessMode.IGNORE,
): void {
  const rom = assembleHackAsm(source, 'test.asm');
  for (const init of cases) {
    const aAlloc = createSharedMemory(false);
    const aViews = attachMemoryViews(aAlloc.buffer, aAlloc.isShared);
    const bAlloc = createSharedMemory(false);
    const bViews = attachMemoryViews(bAlloc.buffer, bAlloc.isShared);
    aViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;
    bViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;

    const cpu = new HackInterpreter(aViews);
    const jitCpu = new HackInterpreter(bViews);
    const jit = new JsJitRuntime(bViews, jitCpu);
    cpu.loadRom(rom.instructions);
    jitCpu.loadRom(rom.instructions);
    jit.onRomLoaded(rom.instructions.length);

    for (const views of [aViews, bViews]) {
      if (init.ram) {
        for (const [addr, val] of Object.entries(init.ram)) {
          views.ram[Number(addr)] = val;
        }
      }
    }
    if (init.a !== undefined) {
      cpu.regA = init.a;
      jitCpu.regA = init.a;
    }
    if (init.d !== undefined) {
      cpu.regD = init.d;
      jitCpu.regD = init.d;
    }

    const rRef = cpu.runCycles(cycles);
    const rJit = jit.runCycles(cycles, true);
    expect(jitCpu.regA).toBe(cpu.regA);
    expect(jitCpu.regD).toBe(cpu.regD);
    expect(jitCpu.regPc).toBe(cpu.regPc);
    expect(jitCpu.cycles).toBe(cpu.cycles);
    expect(rJit.fault).toEqual(rRef.fault);
    for (let addr = 0; addr < 256; addr++) {
      expect(bViews.ram[addr]).toBe(aViews.ram[addr]);
    }
  }
}

describe('optimizer & structurer', () => {
  it('promotes registers, folds @123; D=A; @245 and A+1 chains, and accumulates exact cycles', () => {
    const rom = assembleHackAsm(`
      @123
      D=A
      @245
      A=A+1
      A=A+1
      A=A+1
      D=D+A
      @R0
      M=D
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const plan = planRegionAt(rom.instructions, analysis, 0);
    const ir = optimizeRegion(
      liftRegion(rom.instructions, rom.instructions.length, plan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );

    const b0 = ir.blocks[0];
    expect(b0).toBeDefined();
    // 9 instructions folded into a single AddCycles(9) plus folded Const16(371) write to RAM[0]!
    const cycleOps = b0?.ops.filter((op) => op.kind === 'AddCycles') ?? [];
    expect(cycleOps).toEqual([{ kind: 'AddCycles', count: 9 }]);

    const stores = b0?.ops.filter((op) => op.kind === 'StoreRam') ?? [];
    expect(stores).toHaveLength(1);
    const storeVal = stores[0]?.kind === 'StoreRam' ? stores[0].val : -1;
    const storeConst = b0?.ops.find((op) => op.kind === 'Const16' && op.dst === storeVal);
    // D = 123, A = 248 -> D+A = 371
    expect(storeConst?.kind === 'Const16' ? storeConst.value : null).toBe(371);
  });

  it('folds consecutive AD=D+A doublings into Shl while preserving exact AddCycles', () => {
    const rom = assembleHackAsm(`
      @R0
      D=M
      A=D
      AD=D+A
      AD=D+A
      AD=D+A
      AD=D+A
      @R1
      M=D
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const plan = planRegionAt(rom.instructions, analysis, 0);
    const ir = optimizeRegion(
      liftRegion(rom.instructions, rom.instructions.length, plan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );

    const b0 = ir.blocks[0];
    const shlOps = b0?.ops.filter((op) => op.kind === 'AluBinary' && op.op === 'Shl') ?? [];
    expect(shlOps.length).toBe(1);
    const shl = shlOps[0];
    if (shl?.kind === 'AluBinary') {
      const kOp = b0?.ops.find((op) => op.kind === 'Const16' && op.dst === shl.rhs);
      expect(kOp?.kind === 'Const16' ? kOp.value : null).toBe(4);
    }
    const cycleOps = b0?.ops.filter((op) => op.kind === 'AddCycles') ?? [];
    expect(cycleOps).toEqual([{ kind: 'AddCycles', count: 9 }]);
  });

  it('forwards pure constant RAM loads while never eliminating volatile KBD (24576) loads', () => {
    const rom = assembleHackAsm(`
      @R2
      M=D
      D=M
      @KBD
      D=M
      D=M
      @END
      D;JNE
      @KBD
      0;JMP
      (END)
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const plan = planRegionAt(rom.instructions, analysis, 0);
    const ir = optimizeRegion(
      liftRegion(rom.instructions, rom.instructions.length, plan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );

    const allLoads = ir.blocks.flatMap((b) => b.ops.filter((op) => op.kind === 'LoadRam'));
    // Pure read from RAM[2] after M=D is eliminated, whereas both KBD reads remain intact!
    expect(allLoads.some((op) => op.constAddr === 2)).toBe(false);
    const kbdLoads = allLoads.filter((op) => op.constAddr === 24576);
    expect(kbdLoads).toHaveLength(2);
  });

  it('structures single-block self-loops as Loop and acyclic inverted-if as If/Else', () => {
    const loopRom = assembleHackAsm(`
      (LOOP)
      D=D-1
      @LOOP
      D;JGT
    `);
    const loopAnalysis = analyzeRom(loopRom.instructions, loopRom.instructions.length);
    const loopPlan = planRegionAt(loopRom.instructions, loopAnalysis, 0);
    const loopStructured = structureRegion(
      optimizeRegion(
        liftRegion(loopRom.instructions, loopRom.instructions.length, loopPlan, IGNORE_PROFILE),
        IGNORE_PROFILE,
      ),
    );
    expect(loopStructured.hasLoop).toBe(true);
    expect(loopStructured.body.kind).toBe('Loop');

    const ifRom = assembleHackAsm(`
      @ELSE
      D;JEQ
      @10
      D=A
      @JOIN
      0;JMP
      (ELSE)
      @20
      D=A
      (JOIN)
      @R0
      M=D
      @HALT
      (HALT)
      0;JMP
    `);
    const ifAnalysis = analyzeRom(ifRom.instructions, ifRom.instructions.length);
    const ifPlan = planRegionAt(ifRom.instructions, ifAnalysis, 0);
    const ifStructured = structureRegion(
      optimizeRegion(
        liftRegion(ifRom.instructions, ifRom.instructions.length, ifPlan, IGNORE_PROFILE),
        IGNORE_PROFILE,
      ),
    );
    expect(ifStructured.hasLoop).toBe(false);
    expect(JSON.stringify(ifStructured.body)).toContain('"kind":"If"');
  });

  it('folds M=-M; M=M-1 into Not + single StoreRam and structures nested loops without switch(__bb)', () => {
    const foldRom = assembleHackAsm(`
      @R2
      M=-M
      M=M-1
    `);
    const foldAnalysis = analyzeRom(foldRom.instructions, foldRom.instructions.length);
    const foldPlan = planRegionAt(foldRom.instructions, foldAnalysis, 0);
    const foldIr = optimizeRegion(
      liftRegion(foldRom.instructions, foldRom.instructions.length, foldPlan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );
    const stores = foldIr.blocks[0]?.ops.filter((op) => op.kind === 'StoreRam') ?? [];
    const nots =
      foldIr.blocks[0]?.ops.filter((op) => op.kind === 'AluUnary' && op.op === 'Not') ?? [];
    const consts = foldIr.blocks[0]?.ops.filter((op) => op.kind === 'Const16') ?? [];
    expect(stores).toHaveLength(1);
    expect(nots).toHaveLength(1);
    // Address constant `2` for `@R2` is no longer pinned as an unused Const16 op.
    expect(consts).toHaveLength(0);

    for (const demoId of ['alu-bench', 'screen-wave'] as const) {
      const demo = assembleHackAsm(getBuiltinDemo(demoId).source);
      const analysis = analyzeRom(demo.instructions, demo.instructions.length);
      const plan = planRegionAt(demo.instructions, analysis, 2);
      const structured = structureRegion(
        optimizeRegion(
          liftRegion(demo.instructions, demo.instructions.length, plan, IGNORE_PROFILE),
          IGNORE_PROFILE,
        ),
      );
      expect(structured.body.kind).toBe('Loop');
      expect(structured.writesA).toBe(false);

      const js = emitJsRegion(structured, analysis, IGNORE_PROFILE).source;
      expect(js).not.toContain('switch (__bb)');
      expect(js).not.toContain('let a =');
    }
  });

  it('fuses linear block chains, forwards SetLocal->GetLocal constants, and preserves partial exit snapshots', () => {
    // Pattern: B0 (@BOOT; 0;JMP) -> BOOT (@TARGET; D=A; @TRAMP; 0;JMP) -> TRAMP (@15; AM=D; D=1; D=D+1;JMP)
    const rom = assembleHackAsm(`
      @BOOT
      0;JMP
      (DEAD_GAP)
      @99
      0;JMP
      (BOOT)
      @256
      D=A
      @R0
      M=D
      @500
      D=A
      @TRAMP
      0;JMP
      (TRAMP)
      @15
      AM=D
      D=1
      D=D+1;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const plan = planRegionAt(rom.instructions, analysis, 0);
    const ir = optimizeRegion(
      liftRegion(rom.instructions, rom.instructions.length, plan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );

    expect(ir.blocks).toHaveLength(1);
    const b0 = ir.blocks[0];
    expect(b0?.pcRanges?.length).toBe(3);
    expect(b0?.term).toEqual({ kind: 'Exit', target: { kind: 'Direct', nextPc: 500 } });
    // TRAMP sets D=2 (`D=1; D=D+1;JMP`) and A=500 (`AM=D` with D=500 forwarded from BOOT).
    expect(b0?.exitConstA).toBe(500);
    expect(b0?.exitConstD).toBe(2);
    // Cycle accumulation across all three blocks: 2 + 8 + 4 = 14.
    const cycleOps = b0?.ops.filter((op) => op.kind === 'AddCycles') ?? [];
    expect(cycleOps).toEqual([{ kind: 'AddCycles', count: 14 }]);

    // Partial exit snapshot preservation: block Y writes only A (`@77`), leaving X's exitConstD (42) intact.
    const partialRom = assembleHackAsm(`
      @42
      D=A
      @STEP2
      0;JMP
      (PAD)
      @1
      (STEP2)
      @77
      @999
      0;JMP
    `);
    const pAnalysis = analyzeRom(partialRom.instructions, partialRom.instructions.length);
    const pPlan = planRegionAt(partialRom.instructions, pAnalysis, 0);
    const pLifted = liftRegion(
      partialRom.instructions,
      partialRom.instructions.length,
      pPlan,
      IGNORE_PROFILE,
    );
    expect(runLinearChainFusionPass(pLifted)).toBe(true);
    optimizeRegion(pLifted, IGNORE_PROFILE);
    expect(pLifted.blocks[0]?.exitConstA).toBe(999);
    expect(pLifted.blocks[0]?.exitConstD).toBe(42);
  });

  it('fuses linear chains inside loop bodies without absorbing loop header 0', () => {
    const loopRom = assembleHackAsm(`
      (LOOP)
      @R0
      D=M-1
      @CONT
      D;JGT
      @DONE
      0;JMP
      (PAD)
      M=0
      0;JMP
      (CONT)
      @R0
      M=D
      @CONT2
      0;JMP
      (CONT2)
      @R1
      M=D
      @LOOP
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `);
    const analysis = analyzeRom(loopRom.instructions, loopRom.instructions.length);
    const plan = planRegionAt(loopRom.instructions, analysis, 0);
    expect(plan.isLoopRegion).toBe(true);
    const ir = optimizeRegion(
      liftRegion(loopRom.instructions, loopRom.instructions.length, plan, IGNORE_PROFILE),
      IGNORE_PROFILE,
    );
    // CONT and CONT2 merge into one loop-body block, while LOOP (block 0) stays header 0.
    expect(ir.blocks).toHaveLength(2);
    expect(ir.blocks[0]?.startPc).toBe(0);
    expect(ir.blocks[1]?.pcRanges).toHaveLength(2);
  });

  it('re-associates Sub(Inc(x), 2), applies intra-block CSE, drops redundant RAM_CONST stores (preserving VRAM), and inverts empty-then loop branches', () => {
    // 1. Sub(Inc(x), 2) -> Dec(x) + intra-block pure CSE (v1+1 computed once, shared by R4 & R5).
    const cseRom = assembleHackAsm(`
      @R2
      D=M
      D=D+1
      @2
      D=D-A
      @R3
      M=D
      @R2
      D=M+1
      @R4
      M=D
      @R2
      D=M+1
      @R5
      M=D
    `);
    const cseAnalysis = analyzeRom(cseRom.instructions, cseRom.instructions.length);
    const csePlan = planRegionAt(cseRom.instructions, cseAnalysis, 0);
    const cseStructured = structureRegion(
      optimizeRegion(
        liftRegion(cseRom.instructions, cseRom.instructions.length, csePlan, IGNORE_PROFILE),
        IGNORE_PROFILE,
      ),
    );
    const cseJs = emitJsRegion(cseStructured, cseAnalysis, IGNORE_PROFILE).source;
    // (R2 + 1) - 2 folded to Dec(R2), and duplicate (R2 + 1) CSE'd to one computation (2 total shifts):
    expect(cseJs.match(/<< 16\) >> 16/g)?.length ?? 0).toBe(2);
    expect(cseJs).toContain('ram[4] = v');
    expect(cseJs).toContain('ram[5] = v');

    // 2. Redundant same-value RAM_CONST store dropped, VRAM_CONST store preserved.
    const ramStoreRom = assembleHackAsm(`
      @R2
      M=D
      M=D
      @16384
      M=D
      M=D
    `);
    const ramAnalysis = analyzeRom(ramStoreRom.instructions, ramStoreRom.instructions.length);
    const ramPlan = planRegionAt(ramStoreRom.instructions, ramAnalysis, 0);
    const ramIr = optimizeRegion(
      liftRegion(
        ramStoreRom.instructions,
        ramStoreRom.instructions.length,
        ramPlan,
        IGNORE_PROFILE,
      ),
      IGNORE_PROFILE,
    );
    const stores = ramIr.blocks[0]?.ops.filter((op) => op.kind === 'StoreRam') ?? [];
    expect(stores.filter((op) => op.constAddr === 2)).toHaveLength(1);
    expect(stores.filter((op) => op.constAddr === 16384)).toHaveLength(2);

    // 3. Empty-then inversion inside natural loop (no empty `if (...) {} else`).
    const emptyThenLoopRom = assembleHackAsm(`
      (LOOP)
      @R2
      D=M
      @SKIP
      D;JLE
      @R3
      M=M+1
      (SKIP)
      @R4
      DM=M-1
      @LOOP
      D;JGT
      @DONE
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `);
    const loopAnalysis = analyzeRom(
      emptyThenLoopRom.instructions,
      emptyThenLoopRom.instructions.length,
    );
    const loopPlan = planRegionAt(emptyThenLoopRom.instructions, loopAnalysis, 0);
    const loopStructured = structureRegion(
      optimizeRegion(
        liftRegion(
          emptyThenLoopRom.instructions,
          emptyThenLoopRom.instructions.length,
          loopPlan,
          IGNORE_PROFILE,
        ),
        IGNORE_PROFILE,
      ),
    );
    const loopJs = emitJsRegion(loopStructured, loopAnalysis, IGNORE_PROFILE).source;
    expect(loopJs).toContain('if (v1 > 0) {');
    expect(loopJs).not.toContain('v1 <= 0');
  });

  it('propagates branch-implied JEQ/JNE zero constants and single-pred constant A (RT$IFN idiom)', () => {
    const src = `
      @2
      A=A
      @ZERO_BR
      D;JEQ
      @R15
      D=M+1
      @R15
      M=D
      @HALT
      0;JMP
      (ZERO_BR)
      D=D+A
      @R15
      M=D+M
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'rt_ifn.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const zeroBlock = comp.optimizedIr.blocks.find((b) => b.startPc === 10);
    expect(zeroBlock).toBeDefined();
    // On the JEQ edge to PC 10 (ZERO_BR), D === 0 and A === 10 (@ZERO_BR) are both constant-folded!
    expect(zeroBlock?.ops.some((op) => op.kind === 'GetLocal')).toBe(false);
    const js = emitJsRegion(comp.structured, analysis, IGNORE_PROFILE).source;
    expect(js).toContain('+ 10');

    verifyJitMatchesInterp(src, 30, [
      { d: 0, ram: { 15: 100 } },
      { d: 1, ram: { 15: 100 } },
      { d: -1, ram: { 15: 500 } },
    ]);
  });

  it('inverts exact 16-bit affine bijections (D-1;JEQ, !D;JEQ) only on zero-implied edge', () => {
    const validSrc = `
      @R0
      D=M
      @IS_ONE
      D-1;JEQ
      @R1
      M=D
      @HALT
      0;JMP
      (IS_ONE)
      @R1
      M=D
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(validSrc, 'affine.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const isOneBlk = comp.optimizedIr.blocks.find((b) => b.startPc === 8);
    expect(isOneBlk).toBeDefined();
    // On taken edge (D-1 === 0), D must be folded to Const16(1)! On fallthrough (D-1 !== 0), D stays dynamic.
    expect(isOneBlk?.ops.some((op) => op.kind === 'Const16' && op.value === 1)).toBe(true);
    expect(isOneBlk?.ops.some((op) => op.kind === 'GetLocal')).toBe(false);

    verifyJitMatchesInterp(validSrc, 30, [
      { ram: { 0: -32768 } },
      { ram: { 0: -1 } },
      { ram: { 0: 0 } },
      { ram: { 0: 1 } },
      { ram: { 0: 32767 } },
    ]);

    // Also verify Not (`!D;JEQ` -> D === -1):
    const notSrc = `
      @R0
      D=M
      @IS_NEG1
      !D;JEQ
      @R1
      M=D
      @HALT
      0;JMP
      (IS_NEG1)
      @R1
      M=D
      (HALT)
      @HALT
      0;JMP
    `;
    const notRom = assembleHackAsm(notSrc, 'not_eq.asm');
    const notAnalysis = analyzeRom(notRom.instructions, notRom.instructions.length);
    const notComp = compileRegion(
      notRom.instructions,
      notRom.instructions.length,
      notAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const neg1Blk = notComp.optimizedIr.blocks.find((b) => b.startPc === 8);
    expect(neg1Blk?.ops.some((op) => op.kind === 'Const16' && op.value === -1)).toBe(true);
    verifyJitMatchesInterp(notSrc, 30, [
      { ram: { 0: -1 } },
      { ram: { 0: 0 } },
      { ram: { 0: -32768 } },
    ]);
  });

  it('joins identical constant A/D across diamonds (Float316.gt idiom) and keeps mismatched joins NAC', () => {
    // 1. Positive diamond join (exact Float316.gt idiom):
    //    `A=D+1; JEQ` jumps on `alu === 0` (so A=0 on jump) vs fallthrough `AM=0` (sets A=0).
    //    At merge `(ENDIF)`, `M=M+1` sees A === 0 on both paths!
    const posSrc = `
      @256
      D=A
      @SP
      M=D
      @R1
      D=M
      @ENDIF
      A=D+1;JEQ
      @SP
      A=M
      AM=0
      (ENDIF)
      M=M+1
      (HALT)
      @HALT
      0;JMP
    `;
    const posRom = assembleHackAsm(posSrc, 'diamond_pos.asm');
    const posAnalysis = analyzeRom(posRom.instructions, posRom.instructions.length);
    const posComp = compileRegion(
      posRom.instructions,
      posRom.instructions.length,
      posAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const posJs = emitJsRegion(posComp.structured, posAnalysis, IGNORE_PROFILE).source;
    expect(posJs).not.toContain('ram[a & 0xffff]');
    expect(posJs).not.toContain('let a = state[0]');
    expect(posJs).toContain('ram[0] = ');

    verifyJitMatchesInterp(posSrc, 20, [
      { ram: { 1: -1 } }, // taken JEQ: A=D+1=0 -> ENDIF increments RAM[0]
      { ram: { 1: 5 } }, // fallthrough: RAM[256]=0, A=0 -> ENDIF increments RAM[0]
    ]);

    // 2. Negative soundness test: fallthrough sets A = 1 instead of A = 0 -> A=1 vs A=0 MUST remain NAC!
    const negSrc = `
      @R2
      D=M
      @ELSE_Z
      A=D+1;JEQ
      @1
      (ELSE_Z)
      M=1
      (HALT)
      @HALT
      0;JMP
    `;
    const negRom = assembleHackAsm(negSrc, 'diamond_neg.asm');
    const negAnalysis = analyzeRom(negRom.instructions, negRom.instructions.length);
    const negComp = compileRegion(
      negRom.instructions,
      negRom.instructions.length,
      negAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const negJs = emitJsRegion(negComp.structured, negAnalysis, IGNORE_PROFILE).source;
    expect(negJs).not.toContain('ram[0] = 1;');
    expect(negJs).not.toContain('ram[1] = 1;');
    verifyJitMatchesInterp(negSrc, 20, [{ ram: { 2: -1 } }, { ram: { 2: 5 } }]);
  });

  it('respects loop-carried NAC when back-edge mutates D and keeps loop entry B0 dynamic', () => {
    // Inner loop starts with D = 5, stores D to RAM[16], and mutates D = D + 1 on the back-edge.
    // Must converge to NAC for D so M=D does NOT constant-fold to 5!
    const innerSrc = `
      @R2
      D=M
      @OUTER_DONE
      D;JEQ
      @5
      D=A
      (INNER)
      @16
      M=D
      @R0
      MD=M-1
      @HALT
      D;JLE
      @16
      D=M+1
      @INNER
      0;JMP
      (OUTER_DONE)
      (HALT)
      @HALT
      0;JMP
    `;
    verifyJitMatchesInterp(innerSrc, 100, [{ ram: { 0: 4, 2: 1 } }, { ram: { 0: 3, 2: 0 } }]);

    // Loop entry B0 with A=0 on back-edge must still treat B0's entry A as NAC:
    const entryLoopSrc = `
      (LOOP_HDR)
      M=1
      @R0
      MD=M-1
      @DONE
      D;JLE
      @0
      @LOOP_HDR
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const entryRom = assembleHackAsm(entryLoopSrc, 'entry_b0.asm');
    const entryAnalysis = analyzeRom(entryRom.instructions, entryRom.instructions.length);
    const entryComp = compileRegion(
      entryRom.instructions,
      entryRom.instructions.length,
      entryAnalysis,
      0,
      IGNORE_PROFILE,
    );
    expect(entryComp.optimizedIr.blocks[0]?.ops[0]?.kind).toBe('GetLocal');
    verifyJitMatchesInterp(entryLoopSrc, 40, [
      { a: 10, ram: { 0: 3 } },
      { a: 0, ram: { 0: 2 } },
    ]);
  });

  it('prevents stale constant leakage after LocalDce and preserves STOP-mode FaultMeta', () => {
    // Test unit-level IR safeguard: B1 writes a dead A (subsequently deleted by LocalDce) before jumping to B2.
    // Even if LocalDce removed SetLocal(A), exitA on B1 forces wroteA = true -> B2 sees NAC, NOT 7!
    const region = {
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
            { kind: 'Const16' as const, dst: 0, value: 7 },
            { kind: 'SetLocal' as const, slot: 0 as const, val: 0 },
            { kind: 'GetLocal' as const, dst: 1, slot: 1 as const },
          ],
          term: {
            kind: 'Branch' as const,
            condVal: 1,
            cond: 'JEQ' as const,
            trueBlock: 1,
            falseBlock: 2,
          },
          exitA: null,
          exitD: null,
          exitConstA: 7,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 2,
          endPc: 3,
          ops: [], // simulate SetLocal(A, 2) deleted in an earlier pass, leaving exitA = 2
          term: { kind: 'Jump' as const, targetBlock: 2 },
          exitA: 2,
          exitD: 9,
          exitConstA: null,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 3,
          endPc: 4,
          ops: [
            { kind: 'GetLocal' as const, dst: 3, slot: 0 as const },
            {
              kind: 'StoreRam' as const,
              addr: 3,
              val: 3,
              regionTag: 'DYNAMIC' as const,
              effect: 'VOLATILE_MMIO' as const,
              constAddr: null,
            },
          ],
          term: { kind: 'Exit' as const, target: { kind: 'Direct' as const, nextPc: 4 } },
          exitA: null,
          exitD: null,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };
    expect(runCrossBlockConstPropPass(region)).toBe(false);
    expect(region.blocks[2]?.ops[0]?.kind).toBe('GetLocal');

    // STOP-mode FaultMeta preserves preD = -1 after `!D;JEQ` branch-zero propagation + OOB write:
    const faultSrc = `
      @R0
      D=M
      @BAD_WRITE
      !D;JEQ
      @HALT
      0;JMP
      (BAD_WRITE)
      @30000
      M=D
      (HALT)
      @HALT
      0;JMP
    `;
    verifyJitMatchesInterp(
      faultSrc,
      20,
      [{ ram: { 0: -1 } }, { ram: { 0: 0 } }],
      IllegalAccessMode.STOP,
    );
  });

  it('folds Float316.gt in Raytracer_max.asm and RT$IFN$RELATIVE in Raytracer_min.asm when local roms exist', () => {
    const rMaxPath = path.resolve(process.cwd(), 'roms', 'Raytracer_max.asm');
    if (fs.existsSync(rMaxPath)) {
      const rMaxRom = assembleHackAsm(fs.readFileSync(rMaxPath, 'utf8'), 'Raytracer_max.asm');
      const rMaxAnalysis = analyzeRom(rMaxRom.instructions, rMaxRom.instructions.length);
      const floatGt = compileRegion(
        rMaxRom.instructions,
        rMaxRom.instructions.length,
        rMaxAnalysis,
        4443,
        IGNORE_PROFILE,
      );
      const floatGtJs = emitJsRegion(floatGt.structured, rMaxAnalysis, IGNORE_PROFILE).source;
      expect(floatGtJs).not.toContain('ram[a & 0xffff]');
      expect(floatGtJs).not.toContain('let a = state[0]');
    }

    const rMinPath = path.resolve(process.cwd(), 'roms', 'Raytracer_min.asm');
    if (fs.existsSync(rMinPath)) {
      const rMinRom = assembleHackAsm(fs.readFileSync(rMinPath, 'utf8'), 'Raytracer_min.asm');
      const rMinAnalysis = analyzeRom(rMinRom.instructions, rMinRom.instructions.length);
      const rtIfn = compileRegion(
        rMinRom.instructions,
        rMinRom.instructions.length,
        rMinAnalysis,
        6,
        IGNORE_PROFILE,
      );
      const rtIfnJs = emitJsRegion(rtIfn.structured, rMinAnalysis, IGNORE_PROFILE).source;
      expect(rtIfnJs).toContain('ram[15]');
      expect(rtIfnJs).toContain('+ 2');
      expect(rtIfnJs).not.toContain('let a = state[0]');
    }
  });

  it('caches repeated guarded loads, forwards stack stores, keeps VRAM stores, and skips unguarded loads', () => {
    const region: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 100,
      guardSafeRanges: [{ lo: 256, hi: 2048 }],
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 10,
          ops: [
            { kind: 'GetGuardBase', dst: 1, ramAddr: 0 },
            // 1. Repeated pureRamGuardSafe loads of same addr -> deduplicated.
            {
              kind: 'LoadRam',
              dst: 2,
              addr: 1,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
            {
              kind: 'LoadRam',
              dst: 3,
              addr: 1,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
            // 2. Redundant pureRamGuardSafe store of same value -> elided.
            {
              kind: 'StoreRam',
              addr: 1,
              val: 3,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              pureRamGuardSafe: true,
            },
            // 3. Repeated vramGuardSafe loads deduplicated, stores NEVER elided.
            { kind: 'Const16', dst: 10, value: 16384 },
            { kind: 'GetGuardBase', dst: 11, ramAddr: 10 },
            {
              kind: 'LoadRam',
              dst: 12,
              addr: 11,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              vramGuardSafe: true,
            },
            {
              kind: 'LoadRam',
              dst: 13,
              addr: 11,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              vramGuardSafe: true,
            },
            {
              kind: 'StoreRam',
              addr: 11,
              val: 13,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
              vramGuardSafe: true,
            },
            // 4. Unguarded dynamic loads (may be KBD 24576 or OOB) MUST NOT be deduplicated.
            { kind: 'GetLocal', dst: 20, slot: 0 },
            {
              kind: 'LoadRam',
              dst: 21,
              addr: 20,
              regionTag: 'DYNAMIC',
              effect: 'VOLATILE_MMIO',
              constAddr: null,
            },
            {
              kind: 'LoadRam',
              dst: 22,
              addr: 20,
              regionTag: 'DYNAMIC',
              effect: 'VOLATILE_MMIO',
              constAddr: null,
            },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
          exitA: null,
          exitD: 22,
          exitConstA: null,
          exitConstD: null,
        },
      ],
    };

    expect(runConstRamForwardingPass(region)).toBe(true);
    const ops = region.blocks[0]?.ops ?? [];
    const stackLoads = ops.filter((op) => op.kind === 'LoadRam' && op.pureRamGuardSafe);
    const stackStores = ops.filter((op) => op.kind === 'StoreRam' && op.pureRamGuardSafe);
    const vramLoads = ops.filter((op) => op.kind === 'LoadRam' && op.vramGuardSafe);
    const vramStores = ops.filter((op) => op.kind === 'StoreRam' && op.vramGuardSafe);
    const unguardedLoads = ops.filter(
      (op) => op.kind === 'LoadRam' && !op.pureRamGuardSafe && !op.vramGuardSafe,
    );

    expect(stackLoads).toHaveLength(1);
    expect(stackStores).toHaveLength(0);
    expect(vramLoads).toHaveLength(1);
    expect(vramStores).toHaveLength(1);
    expect(unguardedLoads).toHaveLength(2);
  });
});
