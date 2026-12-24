/**
 * Purpose: Unit and differential tests for target-agnostic bit-exact loop scalar promotion
 * (`promoteLoopScalars` + `jsEmitter` preloads/flushes across exits, breaks, outer continues,
 * safepoint yields, and `STOP`-mode faults).
 * Public API: Vitest suite covering src/compiler/structurer/loopScalarPromotion.ts.
 * Usage: `npm test -- tests/compiler/loopScalarPromotion.test.ts`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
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
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

interface InitialState {
  readonly a?: number;
  readonly d?: number;
  readonly pc?: number;
  readonly ram?: Record<number, number>;
}

function compareJitVsInterpreter(
  source: string,
  cycles: number,
  initial: InitialState = {},
  illegalMode: IllegalAccessModeValue = IllegalAccessMode.IGNORE,
  countVramWrites = false,
): {
  readonly jitRam: Int16Array;
  readonly interpRam: Int16Array;
  readonly jitFault: number;
  readonly interpFault: number;
  readonly jitWarnings: number;
  readonly interpWarnings: number;
  readonly jitVramWrites: bigint;
  readonly interpVramWrites: bigint;
} {
  const rom = assembleHackAsm(source, 'promo_test.asm');
  const setup = (): {
    views: ReturnType<typeof attachMemoryViews>;
    cpu: HackInterpreter;
  } => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;
    views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;
    const cpu = new HackInterpreter(views);
    cpu.loadRom(rom.instructions);
    cpu.regA = initial.a ?? 0;
    cpu.regD = initial.d ?? 0;
    cpu.regPc = initial.pc ?? 0;
    if (initial.ram) {
      for (const [k, v] of Object.entries(initial.ram)) {
        views.ram[Number(k)] = v;
      }
    }
    return { views, cpu };
  };

  const interpRun = setup();
  const interpRes = interpRun.cpu.runCycles(cycles, false);

  const jitRun = setup();
  const jit = new JsJitRuntime(jitRun.views, jitRun.cpu);
  jit.onRomLoaded(rom.instructions.length);
  const jitRes = jit.runCycles(cycles, true);

  expect(jitRun.cpu.cycles).toBe(interpRun.cpu.cycles);
  expect(jitRun.cpu.regA).toBe(interpRun.cpu.regA);
  expect(jitRun.cpu.regD).toBe(interpRun.cpu.regD);
  expect(jitRun.cpu.regPc).toBe(interpRun.cpu.regPc);
  expect(jitRun.cpu.warningCount).toBe(interpRun.cpu.warningCount);
  expect(jitRun.cpu.vramWrites).toBe(interpRun.cpu.vramWrites);
  expect(jitRes.fault?.code ?? 0).toBe(interpRes.fault?.code ?? 0);
  expect(jitRun.views.ram).toEqual(interpRun.views.ram);

  return {
    jitRam: jitRun.views.ram,
    interpRam: interpRun.views.ram,
    jitFault: jitRes.fault?.code ?? 0,
    interpFault: interpRes.fault?.code ?? 0,
    jitWarnings: jitRun.cpu.warningCount,
    interpWarnings: interpRun.cpu.warningCount,
    jitVramWrites: jitRun.cpu.vramWrites,
    interpVramWrites: interpRun.cpu.vramWrites,
  };
}

describe('loopScalarPromotion (Proposal C / P4 #13)', () => {
  it('promotes pure-RAM counters in builtin:alu-bench out of both nested loops with exact parity', () => {
    const demo = getBuiltinDemo('alu-bench');
    const rom = assembleHackAsm(demo.source, 'alu-bench.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 2, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;

    expect(js).toContain('let __m0 = ram[1];');
    expect(js).toContain('let __m1 = ram[0];');
    const loopStart = js.indexOf('L0: for (;;) {');
    expect(loopStart).toBeGreaterThan(0);
    const loopBody = js.slice(loopStart);
    // Only the safepoint yield path should touch ram[...] inside L0/L1.
    const nonYieldRamLines = loopBody
      .split('\n')
      .filter((line) => line.includes('ram[') && !line.includes('if (b <= 0)'));
    expect(nonYieldRamLines).toHaveLength(0);

    // Mid-loop budget yields across inner & outer loop counts match Interpreter bit-exactly.
    compareJitVsInterpreter(demo.source, 5_000, {});
    compareJitVsInterpreter(demo.source, 50_000, {});
  });

  it('promotes both constant RAM and hoisted guarded pointer slots in Math.multiply-style loop', () => {
    const src = `
      @256
      D=A
      @SP
      M=D
      @19
      D=A
      @255
      M=D
      @23
      D=A
      @256
      M=D
      @14
      M=1
      @13
      M=0
      (LOOP)
      @SP
      A=M-1
      D=M
      @END
      D;JEQ
      @14
      D=D&M
      @SKIP
      D;JEQ
      @SP
      A=M-1
      M=M-D
      @SP
      A=M
      D=M
      @13
      M=D+M
      (SKIP)
      @14
      D=M
      M=D+M
      @SP
      A=M
      D=M
      M=D+M
      @LOOP
      0;JMP
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'mul_loop.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopPc = rom.symbols.get('LOOP') ?? 0;
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      profile,
    );
    const js = emitJsRegion(comp.structured, analysis, profile).source;

    // Fast path should hoist all 4 read-write slots outside L0.
    const guardThenStart = js.indexOf('if (');
    const elseStart = js.indexOf('} else {');
    const fastBranch = js.slice(guardThenStart, elseStart);
    expect(fastBranch).toContain('let __m');
    const fastLoopBody = fastBranch.slice(fastBranch.indexOf('L0: for (;;) {'));
    const hotRamAccesses = fastLoopBody
      .split('\n')
      .filter(
        (line) =>
          line.includes('ram[') && !line.includes('if (ex >= 0)') && !line.includes('state[2] ='),
      );
    // Exactly one flush block before exit inside the loop (when D === 0 exits).
    expect(hotRamAccesses.every((line) => line.includes(' = __m'))).toBe(true);

    // Exact parity on normal exit and mid-loop safepoint yields.
    const done = compareJitVsInterpreter(src, 400, {});
    expect(done.jitRam[13]).toBe(19 * 23);
    compareJitVsInterpreter(src, 45, {});
    compareJitVsInterpreter(src, 120, {});
  });

  it('promotes only read-only constants when loop has an unguarded dynamic load', () => {
    const src = `
      (LOOP)
      @R2
      A=M
      D=M
      @R3
      M=D+M
      @R1
      D=M
      @R0
      MD=M-D
      @LOOP
      D;JGT
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'dyn_load.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;

    // R1 (ram[1]) and R2 (ram[2]) are read-only inside the loop so they are promoted as `const`;
    // R0 (ram[0]) and R3 (ram[3]) are written and must NOT be promoted because @R2 A=M D=M can read them.
    expect(js).toMatch(/const __m\d+ = ram\[1\];/);
    expect(js).toMatch(/const __m\d+ = ram\[2\];/);
    expect(js).not.toContain('let __m');

    // Dynamic load reads ram[3] while ram[3] is mutated each iteration!
    compareJitVsInterpreter(src, 200, { ram: { 0: 10, 1: 1, 2: 3, 3: 5 } });
    compareJitVsInterpreter(src, 200, { ram: { 0: 10, 1: 1, 2: 0, 3: 5 } });
  });

  it('refuses promotion on loops containing an unguarded dynamic store', () => {
    const src = `
      (LOOP)
      @R2
      A=M
      M=M+1
      @R0
      DM=M-1
      @LOOP
      D;JGT
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'dyn_store.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;
    expect(js).not.toContain('__m0');

    // Dynamic store points straight at R0 (aliasing counter)!
    compareJitVsInterpreter(src, 80, { ram: { 0: 5, 2: 0 } });
  });

  it('flushes inner-loop promoted slots on break, outer continue, and exit when outer loop has unguarded store', () => {
    const src = `
      (OUTER)
      @R4
      A=M
      M=M+1
      @R2
      M=0
      (INNER)
      @R1
      DM=M-1
      @INNER_DONE
      D;JLE
      @R2
      M=M+1
      @R3
      D=M
      @OUTER
      D;JEQ
      @INNER
      0;JMP
      (INNER_DONE)
      @R5
      M=M+1
      @OUTER
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'nested_promo.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;
    expect(js).toContain('__m');

    compareJitVsInterpreter(src, 300, { ram: { 1: 12, 3: 0, 4: 2 } });
    compareJitVsInterpreter(src, 300, { ram: { 1: 12, 3: 1, 4: 50 } });
  });

  it('flushes promoted slots before STOP-mode mid-loop faults and never promotes VRAM writes', () => {
    const faultSrc = `
      (LOOP)
      @R0
      DM=M+1
      @3
      D=D-A
      @BAD
      D;JEQ
      @LOOP
      0;JMP
      (BAD)
      @30000
      D=M
      @LOOP
      0;JMP
    `;
    const faultRes = compareJitVsInterpreter(
      faultSrc,
      100,
      { ram: { 0: 0 } },
      IllegalAccessMode.STOP,
    );
    expect(faultRes.jitFault).not.toBe(0);
    expect(faultRes.jitRam[0]).toBe(3);

    const warnRes = compareJitVsInterpreter(
      faultSrc,
      120,
      { ram: { 0: 0 } },
      IllegalAccessMode.WARN,
    );
    expect(warnRes.jitWarnings).toBe(warnRes.interpWarnings);
    expect(warnRes.jitWarnings).toBeGreaterThan(0);

    const vramSrc = `
      (LOOP)
      @16384
      M=M+1
      @R0
      DM=M-1
      @LOOP
      D;JGT
      (END)
      @END
      0;JMP
    `;
    const vramRom = assembleHackAsm(vramSrc, 'vram_loop.asm');
    const vramProfile = makeCompileProfile(IllegalAccessMode.IGNORE, false, true, true);
    const vramAnalysis = analyzeRom(vramRom.instructions, vramRom.instructions.length);
    const vramComp = compileRegion(
      vramRom.instructions,
      vramRom.instructions.length,
      vramAnalysis,
      0,
      vramProfile,
    );
    const vramJs = emitJsRegion(vramComp.structured, vramAnalysis, vramProfile).source;
    expect(vramJs).toContain('ram[16384]');
    const vramRes = compareJitVsInterpreter(
      vramSrc,
      200,
      { ram: { 0: 10 } },
      IllegalAccessMode.IGNORE,
      true,
    );
    expect(vramRes.jitVramWrites).toBe(10n);
  });

  it('promotes Math.multiply$$LOOP cleanly in local roms/Raytracer_max.asm when present', () => {
    const rMaxPath = path.resolve(process.cwd(), 'roms', 'Raytracer_max.asm');
    if (!fs.existsSync(rMaxPath)) return;
    const rom = assembleHackAsm(fs.readFileSync(rMaxPath, 'utf8'), 'Raytracer_max.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 13081, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;
    const fastBranch = js.slice(js.indexOf('if ('), js.indexOf('} else {'));
    expect(fastBranch).toContain('let __m');
    expect(fastBranch).toContain('ram[13]');
    expect(fastBranch).toContain('ram[14]');
    const loopBody = fastBranch.slice(fastBranch.indexOf('L0: for (;;) {'));
    const bodyRamReads = loopBody
      .split('\n')
      .filter((line) => line.includes('= ram[') && !line.includes('if (ex >= 0)'));
    expect(bodyRamReads).toHaveLength(0);
  });

  it('hoists read-only invariants from continuing branch of while(cond){body} else {exit} loops', () => {
    const src = `
      (LOOP)
      @R0
      MD=M-1
      @EXIT
      D;JLT
      @R1
      D=M
      @R2
      M=D+M
      @LOOP
      0;JMP
      (EXIT)
      @EXIT
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'while_ro.asm');
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, true);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    const js = emitJsRegion(comp.structured, analysis, profile).source;

    expect(js).toMatch(/const __m\d+ = ram\[1\];/);
    const loopBody = js.slice(js.indexOf('L0: for (;;) {'));
    const bodyRamReads = loopBody
      .split('\n')
      .filter((line) => line.includes('= ram[') && !line.includes('if (ex >= 0)'));
    expect(bodyRamReads).toHaveLength(0);

    compareJitVsInterpreter(src, 200, { ram: { 0: 8, 1: 7, 2: 1 } });

    const pongTinyPath = path.resolve(process.cwd(), 'roms', 'PongTiny1.asm');
    if (fs.existsSync(pongTinyPath)) {
      const tinyRom = assembleHackAsm(fs.readFileSync(pongTinyPath, 'utf8'), 'PongTiny1.asm');
      const tinyAnalysis = analyzeRom(tinyRom.instructions, tinyRom.instructions.length);
      const divComp = compileRegion(
        tinyRom.instructions,
        tinyRom.instructions.length,
        tinyAnalysis,
        2906,
        profile,
      );
      const divJs = emitJsRegion(divComp.structured, tinyAnalysis, profile).source;
      const fastBranch = divJs.slice(divJs.indexOf('if ('), divJs.indexOf('} else {'));
      expect(fastBranch).toContain('const __m');
      const fastLoopBody = fastBranch.slice(fastBranch.indexOf('L0: for (;;) {'));
      const fastRamReads = fastLoopBody
        .split('\n')
        .filter((line) => line.includes('= ram[') && !line.includes('if (ex >= 0)'));
      expect(fastRamReads).toHaveLength(0);
    }
  });
});
