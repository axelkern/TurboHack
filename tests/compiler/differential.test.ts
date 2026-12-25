/**
 * Purpose: 3-way differential verification suite asserting 100% bit- and cycle-exact equivalence
 * between `HackInterpreter`, `JsJitRuntime`, and `WasmJitRuntime` across `Ignore`/`Warn`/`Stop`
 * safety profiles, edge cases, 64-pattern ALU, safepoint interrupts & register edits, built-in
 * demos, seeded random programs, and local `roms/*`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  prepareLiveSnapshot,
  restoreLiveSnapshot,
  sampleWorkloadActivity,
} from '../../benchmarks/romWorkloads.js';
import { computeExactSafetyMargin, JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import { enqueuePasteSlice, isPasteActive } from '../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  InputIndex,
  TelemetryFlag,
  type IllegalAccessModeValue,
} from '../../src/engine/memory/memoryLayout.js';
import { readWarningLog } from '../../src/engine/memory/warningLog.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { HACK_INSTR_C_BIT, HACK_KBD_ADDR } from '../../src/platforms/hack/isa.js';
import { parsePasteScript } from '../../src/platforms/hack/keyboard.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';
import { BUILTIN_DEMOS, getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';
import {
  buildDiagnosticsRom,
  buildHardwareAluAutoRom,
} from '../../tools/generateDiagnosticRoms.js';

interface DifferentialOptions {
  readonly illegalMode?: IllegalAccessModeValue;
  readonly hardwareAlu?: boolean;
  readonly allowHighBitJump?: boolean;
  readonly countVramWrites?: boolean;
  readonly initialA?: number;
  readonly initialD?: number;
  readonly kbdCode?: number;
  readonly requireJitProgress?: boolean;
}

function createHarness(
  romInstructions: Uint16Array,
  opts: DifferentialOptions = {},
): {
  readonly cpu: HackInterpreter;
  readonly jitCpu: HackInterpreter;
  readonly jit: JsJitRuntime;
  readonly wasmCpu?: HackInterpreter;
  readonly wasmJit?: WasmJitRuntime;
} {
  const refAlloc = createSharedMemory(false);
  const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
  const jitAlloc = createSharedMemory(false);
  const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);

  const illegalMode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;
  const features =
    (opts.hardwareAlu ? CpuFeatureFlag.HARDWARE_ALU : 0) |
    (opts.allowHighBitJump ? CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP : 0);

  const initViews = (views: typeof refViews): void => {
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;
    views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
    views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = features;
    views.input[InputIndex.KBD_KEYCODE] = opts.kbdCode ?? 0;
  };
  initViews(refViews);
  initViews(jitViews);

  const cpu = new HackInterpreter(refViews);
  const jitCpu = new HackInterpreter(jitViews);
  const jit = new JsJitRuntime(jitViews, jitCpu);

  cpu.loadRom(romInstructions);
  jitCpu.loadRom(romInstructions);
  jit.onRomLoaded(romInstructions.length);

  if (opts.initialA !== undefined) {
    cpu.regA = opts.initialA;
    jitCpu.regA = opts.initialA;
  }
  if (opts.initialD !== undefined) {
    cpu.regD = opts.initialD;
    jitCpu.regD = opts.initialD;
  }

  let wasmCpu: HackInterpreter | undefined;
  let wasmJit: WasmJitRuntime | undefined;
  const wasmAlloc = createSharedMemory(false);
  if (wasmAlloc.wasmMemory) {
    const wasmViews = attachMemoryViews(wasmAlloc.buffer, wasmAlloc.isShared);
    initViews(wasmViews);
    wasmCpu = new HackInterpreter(wasmViews);
    wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory);
    wasmCpu.loadRom(romInstructions);
    wasmJit.onRomLoaded(romInstructions.length);
    if (opts.initialA !== undefined) wasmCpu.regA = opts.initialA;
    if (opts.initialD !== undefined) wasmCpu.regD = opts.initialD;
  }

  return {
    cpu,
    jitCpu,
    jit,
    ...(wasmCpu ? { wasmCpu } : {}),
    ...(wasmJit ? { wasmJit } : {}),
  };
}

function assertExactMatch(cpu: HackInterpreter, jitCpu: HackInterpreter, label: string): void {
  expect(jitCpu.regA, `${label}: regA`).toBe(cpu.regA);
  expect(jitCpu.regD, `${label}: regD`).toBe(cpu.regD);
  expect(jitCpu.regPc, `${label}: regPc`).toBe(cpu.regPc);
  expect(jitCpu.cycles, `${label}: cycles`).toBe(cpu.cycles);
  expect(jitCpu.vramWrites, `${label}: vramWrites`).toBe(cpu.vramWrites);
  expect(jitCpu.warningCount, `${label}: warningCount`).toBe(cpu.warningCount);
  expect(jitCpu.lastFault, `${label}: lastFault`).toEqual(cpu.lastFault);

  const refRam = cpu.views.ram;
  const jitRam = jitCpu.views.ram;
  for (let addr = 0; addr <= HACK_KBD_ADDR; addr++) {
    if (refRam[addr] !== jitRam[addr]) {
      throw new Error(
        `${label}: RAM mismatch at ${addr}: ref=${refRam[addr]} vs jit=${jitRam[addr]}`,
      );
    }
  }
}

function runDifferential(
  instructions: Uint16Array,
  cycles: number,
  label: string,
  opts: DifferentialOptions = {},
): {
  readonly cpu: HackInterpreter;
  readonly jitCpu: HackInterpreter;
  readonly jit: JsJitRuntime;
  readonly wasmCpu?: HackInterpreter;
  readonly wasmJit?: WasmJitRuntime;
} {
  const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(instructions, opts);
  const refRes = cpu.runCycles(cycles, false);
  const jitRes = jit.runCycles(cycles, true);

  expect(jitRes.fault, `${label}: return fault`).toEqual(refRes.fault);
  expect(jitRes.cyclesExecuted, `${label}: return cyclesExecuted`).toBe(refRes.cyclesExecuted);
  assertExactMatch(cpu, jitCpu, label);

  if (opts.requireJitProgress && cycles > 512) {
    expect(jit.jitCyclesExecuted, `${label}: jitCyclesExecuted`).toBeGreaterThan(0n);
  }
  if (wasmCpu && wasmJit) {
    const wasmRes = wasmJit.runCycles(cycles, true);
    expect(wasmRes.fault, `${label} [WASM]: return fault`).toEqual(refRes.fault);
    expect(wasmRes.cyclesExecuted, `${label} [WASM]: return cyclesExecuted`).toBe(
      refRes.cyclesExecuted,
    );
    assertExactMatch(cpu, wasmCpu, `${label} [WASM]`);
    if (opts.requireJitProgress && cycles > 512) {
      expect(wasmJit.jitCyclesExecuted, `${label} [WASM]: jitCyclesExecuted`).toBeGreaterThan(0n);
    }
  }
  return {
    cpu,
    jitCpu,
    jit,
    ...(wasmCpu ? { wasmCpu } : {}),
    ...(wasmJit ? { wasmJit } : {}),
  };
}

describe('JS-JIT differential verification', () => {
  it('matches simultaneous clock-edge idioms (A=A+1;JMP, AD=1;JMP, AM=M+1;JGT)', () => {
    const rom = assembleHackAsm(`
      @5
      A=A+1;JMP
      @999
      D=A
      @0
      D=A
      @100
      M=A
      @100
      AM=M+1;JGT
      (INF)
      @INF
      0;JMP
    `);
    runDifferential(rom.instructions, 1000, 'clock-edge-idioms', { requireJitProgress: true });
  });

  it('matches illegal read/write/pc and invalid opcode handling across IGNORE, WARN, and STOP', () => {
    const oobReadRom = assembleHackAsm(`
      @100
      D=A
      @30000
      D=A
      @30000
      D=M
      @LOOP
      (LOOP)
      0;JMP
    `);
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      runDifferential(oobReadRom.instructions, 800, `oob-read-mode-${mode}`, {
        illegalMode: mode,
      });
    }

    const oobWriteRom = assembleHackAsm(`
      @24576
      M=1
      @30000
      M=D
      @1
      M=A
    `);
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      runDifferential(oobWriteRom.instructions, 600, `oob-write-mode-${mode}`, {
        illegalMode: mode,
      });
    }

    // Undocumented ALU opcode with HARDWARE_ALU on & off.
    const undoc = Uint16Array.from([
      0b0000000000001100, // @12
      0b111_0_110000_010_000, // D=A
      0b0000000000001010, // @10
      0b111_0_000001_010_000, // D = ~(D & A)
      0b0000000000000100, // @4
      0b111_0_101010_000_111, // 0;JMP
    ]);
    runDifferential(undoc, 1000, 'hw-alu-on', {
      illegalMode: IllegalAccessMode.STOP,
      hardwareAlu: true,
      requireJitProgress: true,
    });
    runDifferential(undoc, 1000, 'hw-alu-off-warn', {
      illegalMode: IllegalAccessMode.WARN,
      hardwareAlu: false,
    });
    runDifferential(undoc, 1000, 'hw-alu-off-stop', {
      illegalMode: IllegalAccessMode.STOP,
      hardwareAlu: false,
    });
  });

  it('compiles dynamic mid-block shift ladders and matches Interpreter bit-exactly', () => {
    const lines = [
      '@R1',
      'M=1',
      '@R5',
      'D=M',
      'D=D+M', // D = 2 * shiftAmount (bytes in 2-word steps)
      '@LADDER_END',
      'D=A-D',
      '@R6',
      'M=D',
      'D=1',
      '@R6',
      'A=M',
      '0;JMP',
    ];
    for (let i = 0; i < 16; i++) {
      lines.push('@R1');
      lines.push('MD=D+M');
    }
    lines.push('(LADDER_END)');
    lines.push('(DONE)');
    lines.push('@DONE');
    lines.push('0;JMP');

    const rom = assembleHackAsm(lines.join('\n'));

    for (const shiftAmount of [0, 1, 5, 11, 15]) {
      const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom.instructions);
      cpu.views.ram[5] = shiftAmount;
      jitCpu.views.ram[5] = shiftAmount;
      if (wasmCpu) wasmCpu.views.ram[5] = shiftAmount;
      cpu.runCycles(1000);
      jit.runCycles(1000, true);
      assertExactMatch(cpu, jitCpu, `shift-ladder-${shiftAmount}`);
      expect(jitCpu.views.ram[1]).toBe(((1 << shiftAmount) << 16) >> 16);
      if (wasmCpu && wasmJit) {
        wasmJit.runCycles(1000, true);
        assertExactMatch(cpu, wasmCpu, `shift-ladder-${shiftAmount} [WASM]`);
        expect(wasmCpu.views.ram[1]).toBe(((1 << shiftAmount) << 16) >> 16);
      }
    }
  });

  it('handles safepoint interruption, mid-run register/RAM edits, VRAM telemetry, and SPSC paste', () => {
    const wave = assembleHackAsm(getBuiltinDemo('screen-wave').source);
    const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(wave.instructions, {
      countVramWrites: true,
    });

    // Bump epoch after 1,000 cycles vs uninterrupted run, edit D, and resume.
    cpu.runCycles(10_000);
    jit.runCycles(10_000, true);
    assertExactMatch(cpu, jitCpu, 'wave-pre-edit');
    if (wasmCpu && wasmJit) {
      wasmJit.runCycles(10_000, true);
      assertExactMatch(cpu, wasmCpu, 'wave-pre-edit [WASM]');
    }

    cpu.regD = 1234;
    jitCpu.regD = 1234;
    cpu.views.ram[2] = 77;
    jitCpu.views.ram[2] = 77;

    // Signal an external event epoch bump before entering JIT loop; safepoint yields cleanly.
    jitCpu.views.ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] = 9;
    cpu.runCycles(12_000);
    jit.runCycles(12_000, true);
    assertExactMatch(cpu, jitCpu, 'wave-post-edit');
    if (wasmCpu && wasmJit) {
      wasmCpu.regD = 1234;
      wasmCpu.views.ram[2] = 77;
      wasmCpu.views.ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] = 9;
      wasmJit.runCycles(12_000, true);
      assertExactMatch(cpu, wasmCpu, 'wave-post-edit [WASM]');
    }

    // Verify dynamic safepoint poll stride (`setSafepointPollCycles`) preserves bit-/cycle-exact
    // parity across multiple quanta and clamps cleanly to [MIN, MAX].
    const loopAsm = assembleHackAsm(`
      @R0
      M=0
      (LOOP)
      @R0
      M=M+1
      @LOOP
      0;JMP
    `);
    const loopHarness = createHarness(loopAsm.instructions);
    loopHarness.jit.setSafepointPollCycles(1);
    expect(loopHarness.jit.getSafepointPollCycles()).toBe(4096);
    loopHarness.jit.setSafepointPollCycles(10_000_000);
    expect(loopHarness.jit.getSafepointPollCycles()).toBe(1_048_576);
    loopHarness.jit.setSafepointPollCycles(4096);
    expect(loopHarness.jit.getSafepointPollCycles()).toBe(4096);

    loopHarness.cpu.runCycles(15_000);
    const exactRes = loopHarness.jit.runCycles(15_000, true);
    expect(exactRes.cyclesExecuted).toBe(15_000);
    assertExactMatch(loopHarness.cpu, loopHarness.jitCpu, 'dynamic-poll-exact-15k');

    // Change stride without recompiling and verify exact parity over multiple new quanta.
    loopHarness.jit.setSafepointPollCycles(8192);
    loopHarness.cpu.runCycles(25_000);
    const exactRes2 = loopHarness.jit.runCycles(25_000, true);
    expect(exactRes2.cyclesExecuted).toBe(25_000);
    assertExactMatch(loopHarness.cpu, loopHarness.jitCpu, 'dynamic-poll-exact-25k');

    // Verify SPSC Paste fallback parity with kbd-sketch demo.
    const kbdDemo = assembleHackAsm(getBuiltinDemo('kbd-sketch').source);
    const kbdHarness = createHarness(kbdDemo.instructions);
    enqueuePasteSlice(kbdHarness.cpu.views, [65, 0, 66, 0], 0);
    enqueuePasteSlice(kbdHarness.jitCpu.views, [65, 0, 66, 0], 0);
    kbdHarness.cpu.runCycles(1000);
    kbdHarness.jit.runCycles(1000, true);
    assertExactMatch(kbdHarness.cpu, kbdHarness.jitCpu, 'kbd-paste-fallback');
  });

  it('handles SPSC keystroke paste via Interpreter fallback and resumes JS JIT cleanly (static, dynamic, and real ROMs)', () => {
    // 1. Static @KBD read, unused dynamic @R0 indirect KBD read (pinned DCE test), and live handoff after drain.
    const pasteAsm = `
      @24576
      D=M
      @10
      M=D
      @20
      D=A
      @0
      A=D
      @24576
      D=A
      @0
      M=D
      A=M
      D=M
      @11
      M=D
      A=0
      A=M
      M         // Unused dynamic read of 24576 in STOP/WARN/IGNORE — must still pop FIFO (67)!
      @24576
      D=M
      @12
      M=D
      (WAIT_SYNC)
      @14
      D=M
      @WAIT_SYNC
      D;JEQ     // Loop until host sets RAM[14]=1 for post-paste slice
      @24576
      D=M
      @13
      M=D
      (END)
      @END
      0;JMP
    `;
    const synth = assembleHackAsm(pasteAsm, 'paste-synth.asm');
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      const { cpu, jitCpu, jit } = createHarness(synth.instructions, { illegalMode: mode });
      const seq = [65, 66, 67, 68]; // Pop 3 (`67`) must be consumed by unused dynamic `M`
      cpu.views.input[InputIndex.KBD_KEYCODE] = 90;
      jitCpu.views.input[InputIndex.KBD_KEYCODE] = 90;
      enqueuePasteSlice(cpu.views, seq, 0);
      enqueuePasteSlice(jitCpu.views, seq, 0);

      cpu.runCycles(600);
      jit.runCycles(600, true);
      assertExactMatch(cpu, jitCpu, `synth-paste-slice1-mode-${mode}`);
      expect(jit.interpreterFallbackCycles).toBeGreaterThan(0n);
      expect(jitCpu.views.ram[10]).toBe(65);
      expect(jitCpu.views.ram[11]).toBe(66);
      expect(jitCpu.views.ram[12]).toBe(68);
      expect(isPasteActive(jitCpu.views)).toBe(false);

      // Next slice transitions cleanly back to fast non-paste JIT and live KBD_KEYCODE (90).
      cpu.views.ram[14] = 1;
      jitCpu.views.ram[14] = 1;
      cpu.runCycles(600);
      jit.runCycles(600, true);
      assertExactMatch(cpu, jitCpu, `synth-paste-slice2-mode-${mode}`);
      expect(jit.jitCyclesExecuted).toBeGreaterThan(0n);
      expect(jitCpu.views.ram[13]).toBe(90);
    }

    // 2. Real ROM fixtures (HackBasic10.hack + Chess.asm) booting via JIT and receiving real paste scripts.
    const syncRefFromJit = (ref: HackInterpreter, jCpu: HackInterpreter): void => {
      ref.views.ram.set(jCpu.views.ram);
      ref.regA = jCpu.regA;
      ref.regD = jCpu.regD;
      ref.regPc = jCpu.regPc;
      ref.cycles = jCpu.cycles;
      ref.vramWrites = jCpu.vramWrites;
    };

    const romsDir = path.resolve(process.cwd(), 'roms');
    const basicPath = path.join(romsDir, 'HackBasic10.hack');
    if (fs.existsSync(basicPath)) {
      const basic = parseHackBinary(fs.readFileSync(basicPath, 'utf8'), 'HackBasic10.hack');
      const { cpu, jitCpu, jit } = createHarness(basic.instructions);
      jit.runCycles(12_000_000, false);
      syncRefFromJit(cpu, jitCpu);

      const keys = parsePasteScript('10 PRINT 42\nRUN\n', true);
      enqueuePasteSlice(cpu.views, keys, 0);
      enqueuePasteSlice(jitCpu.views, keys, 0);

      const preFallback = jit.interpreterFallbackCycles;
      for (let step = 0; step < 25; step++) {
        cpu.runCycles(500_000);
        jit.runCycles(500_000, true);
        assertExactMatch(cpu, jitCpu, `HackBasic10-paste-step-${step}`);
        if (step >= 9 && !isPasteActive(jitCpu.views)) {
          break;
        }
      }
      expect(jit.interpreterFallbackCycles - preFallback).toBeGreaterThan(0n);
      expect(isPasteActive(jitCpu.views)).toBe(false);

      const postPasteJit = jit.jitCyclesExecuted;
      cpu.runCycles(500_000);
      jit.runCycles(500_000, true);
      assertExactMatch(cpu, jitCpu, 'HackBasic10-post-paste-jit');
      expect(jit.jitCyclesExecuted - postPasteJit).toBeGreaterThan(400_000n);
    }

    const chessPath = path.join(romsDir, 'Chess.asm');
    if (fs.existsSync(chessPath)) {
      const chess = assembleHackAsm(fs.readFileSync(chessPath, 'utf8'), 'Chess.asm');
      const { cpu, jitCpu, jit } = createHarness(chess.instructions);
      jit.runCycles(35_000_000, false);
      syncRefFromJit(cpu, jitCpu);

      const chessKeys = parsePasteScript('W4 A2A3\n', true);
      enqueuePasteSlice(cpu.views, chessKeys, 0);
      enqueuePasteSlice(jitCpu.views, chessKeys, 0);

      const preFallback = jit.interpreterFallbackCycles;
      for (let step = 0; step < 20; step++) {
        cpu.runCycles(1_000_000);
        jit.runCycles(1_000_000, true);
        assertExactMatch(cpu, jitCpu, `Chess.asm-paste-step-${step}`);
        if (step >= 5 && !isPasteActive(jitCpu.views)) {
          break;
        }
      }
      expect(jit.interpreterFallbackCycles - preFallback).toBeGreaterThan(0n);
      expect(isPasteActive(jitCpu.views)).toBe(false);

      const postPasteJit = jit.jitCyclesExecuted;
      cpu.runCycles(1_000_000);
      jit.runCycles(1_000_000, true);
      assertExactMatch(cpu, jitCpu, 'Chess.asm-post-paste-jit');
      expect(jit.jitCyclesExecuted - postPasteJit).toBeGreaterThan(900_000n);
    }
  }, 30_000);

  it('matches Interpreter bit- and cycle-exactly on all built-in demos', () => {
    for (const demo of BUILTIN_DEMOS) {
      const rom = assembleHackAsm(demo.source, `${demo.id}.asm`);
      runDifferential(rom.instructions, 50_000, `demo:${demo.id}`, {
        countVramWrites: demo.id === 'screen-wave',
        kbdCode: demo.id === 'kbd-sketch' ? 72 : 0,
        requireJitProgress: true,
      });
    }
  });

  it('maintains exact OOB and VRAM write parity with COUNT_VRAM_WRITES across IGNORE, WARN, and STOP', () => {
    const oobAsm = `
      @42
      D=A
      @16384
      M=D       // valid VRAM write
      @25000
      M=D       // constant OOB write
      @24576
      M=D       // constant KBD write
      @R0
      A=M
      M=D       // dynamic -1 -> 65535 OOB write
      (HALT)
      @HALT
      0;JMP
    `;
    const rom = assembleHackAsm(oobAsm, 'oob-vram.asm');

    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      const { cpu, jitCpu, jit } = createHarness(rom.instructions, {
        illegalMode: mode,
        countVramWrites: true,
      });
      cpu.views.ram[0] = -1;
      jitCpu.views.ram[0] = -1;

      const refRes = cpu.runCycles(500, false);
      const jitRes = jit.runCycles(500, true);
      expect(jitRes.fault, `mode=${mode} fault`).toEqual(refRes.fault);
      expect(jitRes.cyclesExecuted, `mode=${mode} cycles`).toBe(refRes.cyclesExecuted);
      assertExactMatch(cpu, jitCpu, `oob-vram-mode-${mode}`);
      expect(jitCpu.views.ram[25000], `mode=${mode} ram[25000]`).toBe(cpu.views.ram[25000]);
      expect(jitCpu.views.ram[65535], `mode=${mode} ram[65535]`).toBe(cpu.views.ram[65535]);
    }
  });

  it('computes EXACT_SAFETY_MARGIN dynamically from custom RegionPlanOptions without overshooting exactBudget', () => {
    expect(computeExactSafetyMargin()).toBe(300);
    expect(computeExactSafetyMargin({ maxAcyclicInstrs: 128 })).toBe(300);
    expect(computeExactSafetyMargin({ maxAcyclicInstrs: 600 })).toBe(644);

    // 400-instruction straight-line acyclic chain (200 `@R0; M=M+1` pairs) followed by HALT.
    const lines: string[] = [];
    for (let i = 0; i < 200; i++) {
      lines.push('@R0', 'M=M+1');
    }
    lines.push('(HALT)', '@HALT', '0;JMP');
    const rom = assembleHackAsm(lines.join('\n'), 'long-acyclic.asm');

    for (const budget of [500, 700]) {
      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
      const jitAlloc = createSharedMemory(false);
      const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
      refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
      jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

      const cpu = new HackInterpreter(refViews);
      const jitCpu = new HackInterpreter(jitViews);
      const jit = new JsJitRuntime(jitViews, jitCpu, { maxAcyclicInstrs: 600 });
      expect(jit.getExactSafetyMargin()).toBe(644);

      cpu.loadRom(rom.instructions);
      jitCpu.loadRom(rom.instructions);
      jit.onRomLoaded(rom.instructions.length);

      const refRes = cpu.runCycles(budget, false);
      const jitRes = jit.runCycles(budget, true);
      expect(jitRes.cyclesExecuted).toBe(budget);
      expect(jitRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
      assertExactMatch(cpu, jitCpu, `dynamic-safety-margin-${budget}`);
    }
  });

  it('matches Interpreter across seeded randomized Hack programs in IGNORE, WARN, and STOP modes', () => {
    let seed = 0x1357_2468;
    const nextRand = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed;
    };

    const stdComp6 = [
      0b101010, 0b111111, 0b111010, 0b001100, 0b110000, 0b001101, 0b110001, 0b001111, 0b110011,
      0b011111, 0b110111, 0b001110, 0b110010, 0b000010, 0b010011, 0b000111, 0b000000, 0b010101,
    ];

    for (let progIdx = 0; progIdx < 30; progIdx++) {
      const len = 48 + (nextRand() % 80);
      const instrs = new Uint16Array(len);
      for (let i = 0; i < len; i++) {
        const r = nextRand();
        if (r % 3 === 0) {
          // A-instruction: keep within small RAM or ROM bounds most of the time, plus occasional larger addr.
          instrs[i] = r % 9 === 0 ? r & 0x7fff : r % 256;
        } else {
          const aBit = r % 5 === 0 ? 1 : 0;
          const aluControl = stdComp6[nextRand() % stdComp6.length] ?? 0b101010;
          const dest = (nextRand() % 8) & 7;
          const jmp = nextRand() % 4 === 0 ? (nextRand() % 8) & 7 : 0;
          instrs[i] = HACK_INSTR_C_BIT | (aBit << 12) | (aluControl << 6) | (dest << 3) | jmp;
        }
      }

      const mode: IllegalAccessModeValue =
        progIdx % 3 === 0
          ? IllegalAccessMode.IGNORE
          : progIdx % 3 === 1
            ? IllegalAccessMode.WARN
            : IllegalAccessMode.STOP;

      runDifferential(instrs, 5000, `fuzz-${progIdx}-mode-${mode}`, {
        illegalMode: mode,
        countVramWrites: progIdx % 2 === 0,
      });
    }
  });

  it('matches Interpreter bit- and cycle-exactly on all local roms/* fixtures when present', () => {
    const romsDir = path.resolve(process.cwd(), 'roms');
    if (!fs.existsSync(romsDir)) {
      return;
    }

    for (const file of fs.readdirSync(romsDir).sort()) {
      const full = path.join(romsDir, file);
      let rom;
      if (file.endsWith('.asm')) {
        rom = assembleHackAsm(fs.readFileSync(full, 'utf8'), file);
      } else if (file.endsWith('.hack')) {
        rom = parseHackBinary(fs.readFileSync(full, 'utf8'), file);
      } else {
        continue;
      }

      const { jit, wasmJit } = runDifferential(rom.instructions, 200_000, `local:${file}`, {
        illegalMode: IllegalAccessMode.IGNORE,
        requireJitProgress: true,
      });
      expect(jit.jitCyclesExecuted, `local:${file}: JIT executed`).toBeGreaterThan(190_000n);
      if (wasmJit) {
        expect(wasmJit.jitCyclesExecuted, `local:${file} [WASM]: JIT executed`).toBeGreaterThan(
          190_000n,
        );
      }
    }
  }, 30_000);

  it('matches Interpreter bit- and cycle-exactly during active real-life workloads on local roms/*', () => {
    const romsDir = path.resolve(process.cwd(), 'roms');
    if (!fs.existsSync(romsDir)) {
      return;
    }

    for (const file of fs.readdirSync(romsDir).sort()) {
      if (file === 'TestDiagnostics.hack' || file === 'TestHwAluAuto.hack') continue;
      const full = path.join(romsDir, file);
      let rom;
      if (file.endsWith('.asm')) {
        rom = assembleHackAsm(fs.readFileSync(full, 'utf8'), file);
      } else if (file.endsWith('.hack')) {
        rom = parseHackBinary(fs.readFileSync(full, 'utf8'), file);
      } else {
        continue;
      }

      const snapshot = prepareLiveSnapshot(rom.instructions, file);
      const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom.instructions, {
        illegalMode: IllegalAccessMode.IGNORE,
      });
      restoreLiveSnapshot(cpu, cpu.views, snapshot);
      restoreLiveSnapshot(jitCpu, jitCpu.views, snapshot);

      const refRes = cpu.runCycles(200_000, false);
      const jitRes = jit.runCycles(200_000, true);
      expect(jitRes.fault, `active:${file}: fault`).toEqual(refRes.fault);
      expect(jitRes.cyclesExecuted, `active:${file}: cycles`).toBe(refRes.cyclesExecuted);
      assertExactMatch(cpu, jitCpu, `active:${file}`);
      expect(jit.jitCyclesExecuted, `active:${file}: JIT executed`).toBeGreaterThan(190_000n);

      if (wasmCpu && wasmJit) {
        restoreLiveSnapshot(wasmCpu, wasmCpu.views, snapshot);
        const wasmRes = wasmJit.runCycles(200_000, true);
        expect(wasmRes.fault, `active:${file} [WASM]: fault`).toEqual(refRes.fault);
        expect(wasmRes.cyclesExecuted, `active:${file} [WASM]: cycles`).toBe(refRes.cyclesExecuted);
        assertExactMatch(cpu, wasmCpu, `active:${file} [WASM]`);
        expect(wasmJit.jitCyclesExecuted, `active:${file} [WASM]: JIT executed`).toBeGreaterThan(
          190_000n,
        );
      }

      const activity = sampleWorkloadActivity(cpu, rom.instructions, 2000);
      expect(activity.uniquePcs, `active:${file}: uniquePcs`).toBeGreaterThanOrEqual(
        snapshot.spec.minUniquePcs ?? 20,
      );
    }
  }, 60_000);

  it('matches Interpreter bit- and cycle-exactly across all 64 Hardware ALU patterns (a=0 and a=1)', () => {
    const instrs: number[] = [];
    for (let aluControl = 0; aluControl < 64; aluControl++) {
      // Test a=0: D = ALU(D, A) and a=1: D = ALU(D, M)
      instrs.push(0xe000 | (aluControl << 6) | 0x0010);
      instrs.push(0xf000 | (aluControl << 6) | 0x0010);
    }
    const rom = Uint16Array.from(instrs);
    for (const hardwareAlu of [true, false] as const) {
      for (const illegalMode of [
        IllegalAccessMode.IGNORE,
        IllegalAccessMode.WARN,
        IllegalAccessMode.STOP,
      ] as const) {
        const { cpu, jitCpu } = runDifferential(
          rom,
          instrs.length,
          `hwAlu=${hardwareAlu}:m=${illegalMode}`,
          {
            hardwareAlu,
            illegalMode,
            initialA: 100,
            initialD: 0x0f0f,
          },
        );
        if (illegalMode === IllegalAccessMode.WARN) {
          expect(readWarningLog(jitCpu.views).entries).toEqual(readWarningLog(cpu.views).entries);
        }
      }
    }
  });

  it('passes TestHwAluAuto.hack identically across Interpreter and JS-JIT in all modes', () => {
    const rom = buildHardwareAluAutoRom();
    expect(rom.length).toBeLessThan(8192);

    // hardwareAlu: true -> PASS (RAM[1] === 0, RAM[2] === -1, warningCount === 0).
    const ok = runDifferential(rom, 300_000, 'TestHwAluAuto:hwOn', {
      hardwareAlu: true,
      illegalMode: IllegalAccessMode.STOP,
    });
    expect(ok.cpu.views.ram[0]).toBe(64 * 4 + 14);
    expect(ok.cpu.views.ram[1]).toBe(0);
    expect(ok.cpu.views.ram[2]).toBe(-1);
    expect(ok.cpu.warningCount).toBe(0);

    // hardwareAlu: false in WARN -> identical warning counts and warning log entries.
    const warn = runDifferential(rom, 300_000, 'TestHwAluAuto:hwOff:WARN', {
      hardwareAlu: false,
      illegalMode: IllegalAccessMode.WARN,
    });
    expect(warn.cpu.warningCount).toBeGreaterThan(0);
    expect(readWarningLog(warn.jitCpu.views).entries).toEqual(
      readWarningLog(warn.cpu.views).entries,
    );

    // hardwareAlu: false in STOP -> identical ILLEGAL_OPCODE fault.
    const stop = runDifferential(rom, 300_000, 'TestHwAluAuto:hwOff:STOP', {
      hardwareAlu: false,
      illegalMode: IllegalAccessMode.STOP,
    });
    expect(stop.cpu.lastFault?.code).toBe(4);
  });

  it('matches Interpreter and warning log across TestDiagnostics.hack keys 1-6', () => {
    const rom = buildDiagnosticsRom();
    expect(rom.length).toBeLessThan(12288);

    // Run each key ('1'..'6') in WARN mode with hardwareAlu=false, allowHighBitJump=false.
    for (const key of ['1', '2', '3', '4', '5', '6'] as const) {
      const code = key.charCodeAt(0);
      const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom, {
        illegalMode: IllegalAccessMode.WARN,
        hardwareAlu: false,
      });

      // Boot into menu & press key & release key.
      const runBoth = (cycles: number, kbd: number): void => {
        cpu.views.input[InputIndex.KBD_KEYCODE] = kbd;
        jitCpu.views.input[InputIndex.KBD_KEYCODE] = kbd;
        cpu.syncKeyboardRegister();
        jitCpu.syncKeyboardRegister();
        const r = cpu.runCycles(cycles, false);
        const j = jit.runCycles(cycles, true);
        expect(j.fault, `diag key=${key}: fault`).toEqual(r.fault);
        expect(j.cyclesExecuted, `diag key=${key}: cycles`).toBe(r.cyclesExecuted);
        assertExactMatch(cpu, jitCpu, `diag key=${key}`);
        if (wasmCpu && wasmJit) {
          wasmCpu.views.input[InputIndex.KBD_KEYCODE] = kbd;
          wasmCpu.syncKeyboardRegister();
          const w = wasmJit.runCycles(cycles, true);
          expect(w.fault, `diag key=${key} [WASM]: fault`).toEqual(r.fault);
          expect(w.cyclesExecuted, `diag key=${key} [WASM]: cycles`).toBe(r.cyclesExecuted);
          assertExactMatch(cpu, wasmCpu, `diag key=${key} [WASM]`);
        }
      };

      runBoth(300_000, 0);
      runBoth(50_000, code);
      runBoth(100_000, 0);

      expect(cpu.warningCount, `diag key=${key}: warningCount > 0`).toBeGreaterThan(0);
      expect(readWarningLog(jitCpu.views).entries, `diag key=${key}: warnLog`).toEqual(
        readWarningLog(cpu.views).entries,
      );
      if (wasmCpu) {
        expect(readWarningLog(wasmCpu.views).entries, `diag key=${key} [WASM]: warnLog`).toEqual(
          readWarningLog(cpu.views).entries,
        );
      }
    }

    // STOP mode check for keys 1..4 produces exact expected ErrorCode.
    const expectedStopCode: readonly [string, number][] = [
      ['1', 1], // ILLEGAL_RAM_READ
      ['2', 2], // ILLEGAL_RAM_WRITE
      ['3', 3], // ILLEGAL_PC
      ['4', 4], // ILLEGAL_OPCODE
    ];
    for (const [key, errCode] of expectedStopCode) {
      const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom, {
        illegalMode: IllegalAccessMode.STOP,
        hardwareAlu: false,
      });
      cpu.runCycles(300_000, false);
      jit.runCycles(300_000, true);
      cpu.views.input[InputIndex.KBD_KEYCODE] = key.charCodeAt(0);
      jitCpu.views.input[InputIndex.KBD_KEYCODE] = key.charCodeAt(0);
      cpu.syncKeyboardRegister();
      jitCpu.syncKeyboardRegister();
      const r = cpu.runCycles(100_000, false);
      const j = jit.runCycles(100_000, true);
      expect(j.fault, `diag STOP key=${key}`).toEqual(r.fault);
      expect(r.fault?.code, `diag STOP key=${key}: code`).toBe(errCode);
      assertExactMatch(cpu, jitCpu, `diag STOP key=${key}`);
      if (wasmCpu && wasmJit) {
        wasmJit.runCycles(300_000, true);
        wasmCpu.views.input[InputIndex.KBD_KEYCODE] = key.charCodeAt(0);
        wasmCpu.syncKeyboardRegister();
        const w = wasmJit.runCycles(100_000, true);
        expect(w.fault, `diag STOP key=${key} [WASM]`).toEqual(r.fault);
        assertExactMatch(cpu, wasmCpu, `diag STOP key=${key} [WASM]`);
      }
    }

    // Key 5 with hardwareAlu: true -> PASS (RAM[11] === 131, RAM[12] === 0, RAM[13] === -1).
    const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom, {
      illegalMode: IllegalAccessMode.STOP,
      hardwareAlu: true,
    });
    cpu.runCycles(300_000, false);
    jit.runCycles(300_000, true);
    cpu.views.input[InputIndex.KBD_KEYCODE] = '5'.charCodeAt(0);
    jitCpu.views.input[InputIndex.KBD_KEYCODE] = '5'.charCodeAt(0);
    cpu.syncKeyboardRegister();
    jitCpu.syncKeyboardRegister();
    const r5 = cpu.runCycles(100_000, false);
    const j5 = jit.runCycles(100_000, true);
    expect(j5.fault).toBeNull();
    expect(r5.fault).toBeNull();
    assertExactMatch(cpu, jitCpu, 'diag key=5 hwOn');
    if (wasmCpu && wasmJit) {
      wasmJit.runCycles(300_000, true);
      wasmCpu.views.input[InputIndex.KBD_KEYCODE] = '5'.charCodeAt(0);
      wasmCpu.syncKeyboardRegister();
      const w5 = wasmJit.runCycles(100_000, true);
      expect(w5.fault).toBeNull();
      assertExactMatch(cpu, wasmCpu, 'diag key=5 hwOn [WASM]');
    }
    expect(cpu.views.ram[11]).toBe(64 * 2 + 3);
    expect(cpu.views.ram[12]).toBe(0);
    expect(cpu.views.ram[13]).toBe(-1);

    // Key 6 in STOP mode: faults with ILLEGAL_PC (bit-15 address) when disallowed, passes when allowed.
    for (const allowHighBitJump of [false, true] as const) {
      const h6 = createHarness(rom, {
        illegalMode: IllegalAccessMode.STOP,
        allowHighBitJump,
      });
      h6.cpu.runCycles(300_000, false);
      h6.jit.runCycles(300_000, true);
      h6.cpu.views.input[InputIndex.KBD_KEYCODE] = '6'.charCodeAt(0);
      h6.jitCpu.views.input[InputIndex.KBD_KEYCODE] = '6'.charCodeAt(0);
      h6.cpu.syncKeyboardRegister();
      h6.jitCpu.syncKeyboardRegister();
      const r6 = h6.cpu.runCycles(100_000, false);
      const j6 = h6.jit.runCycles(100_000, true);
      expect(j6.fault, `diag key=6 allow=${allowHighBitJump}: fault`).toEqual(r6.fault);
      expect(j6.cyclesExecuted, `diag key=6 allow=${allowHighBitJump}: cycles`).toBe(
        r6.cyclesExecuted,
      );
      if (allowHighBitJump) {
        expect(r6.fault).toBeNull();
      } else {
        expect(r6.fault?.code).toBe(3);
        expect((r6.fault?.address ?? 0) & 0x8000).toBe(0x8000);
      }
      assertExactMatch(h6.cpu, h6.jitCpu, `diag key=6 allow=${allowHighBitJump}`);
      if (h6.wasmCpu && h6.wasmJit) {
        h6.wasmJit.runCycles(300_000, true);
        h6.wasmCpu.views.input[InputIndex.KBD_KEYCODE] = '6'.charCodeAt(0);
        h6.wasmCpu.syncKeyboardRegister();
        const w6 = h6.wasmJit.runCycles(100_000, true);
        expect(w6.fault, `diag key=6 allow=${allowHighBitJump} [WASM]: fault`).toEqual(r6.fault);
        expect(w6.cyclesExecuted, `diag key=6 allow=${allowHighBitJump} [WASM]: cycles`).toBe(
          r6.cyclesExecuted,
        );
        assertExactMatch(h6.cpu, h6.wasmCpu, `diag key=6 allow=${allowHighBitJump} [WASM]`);
      }
    }
  }, 60_000);

  it('matches Interpreter on adversarial high-bit jump edge cases across modes', () => {
    const cases: readonly { readonly name: string; readonly asm: string; readonly r0?: number }[] =
      [
        {
          name: 'untaken-neg-A',
          asm: `
          D=0
          A=-1
          D;JGT
          @DONE
          (DONE)
          0;JMP
        `,
        },
        {
          name: 'const-min-int16-jmp',
          asm: `
          @32767
          A=!A
          0;JMP
        `,
        },
        {
          name: 'const-minus-one-jmp',
          asm: `
          @0
          A=A-1
          0;JMP
        `,
        },
        {
          name: 'dynamic-ram-ptr-jmp',
          r0: -32764, // 0x8004 -> lands at PC 4
          asm: `
          @R0
          A=M
          0;JMP
          @3
          (LANDED)
          @1
          D=A
          @R1
          M=D
          @LANDED
          0;JMP
        `,
        },
        {
          name: 'atomic-ad-cond-jmp',
          asm: `
          @5
          D=A
          @32765
          A=!A
          AD=D+1;JGT
        `,
        },
        {
          name: 'mem-write-precedence-jmp',
          asm: `
          @32767
          A=!A
          M=D;JMP
        `,
        },
      ];

    for (const c of cases) {
      const rom = assembleHackAsm(c.asm, c.name).instructions;
      for (const illegalMode of [
        IllegalAccessMode.IGNORE,
        IllegalAccessMode.WARN,
        IllegalAccessMode.STOP,
      ] as const) {
        for (const allowHighBitJump of [false, true] as const) {
          const { cpu, jitCpu, jit, wasmCpu, wasmJit } = createHarness(rom, {
            illegalMode,
            allowHighBitJump,
          });
          if (c.r0 !== undefined) {
            cpu.views.ram[0] = c.r0;
            jitCpu.views.ram[0] = c.r0;
            if (wasmCpu) wasmCpu.views.ram[0] = c.r0;
          }
          const r = cpu.runCycles(12, false);
          const j = jit.runCycles(12, true);
          const tag = `${c.name} mode=${illegalMode} allow=${allowHighBitJump}`;
          expect(j.fault, `${tag}: fault`).toEqual(r.fault);
          expect(j.cyclesExecuted, `${tag}: cycles`).toBe(r.cyclesExecuted);
          expect(readWarningLog(jitCpu.views).entries, `${tag}: warnLog`).toEqual(
            readWarningLog(cpu.views).entries,
          );
          assertExactMatch(cpu, jitCpu, tag);
          if (wasmCpu && wasmJit) {
            const w = wasmJit.runCycles(12, true);
            expect(w.fault, `${tag} [WASM]: fault`).toEqual(r.fault);
            expect(w.cyclesExecuted, `${tag} [WASM]: cycles`).toBe(r.cyclesExecuted);
            expect(readWarningLog(wasmCpu.views).entries, `${tag} [WASM]: warnLog`).toEqual(
              readWarningLog(cpu.views).entries,
            );
            assertExactMatch(cpu, wasmCpu, `${tag} [WASM]`);
          }
        }
      }
    }
  });
});
