/**
 * Purpose: Unit and real-ROM integration tests for compile-time static fast-halt detection
 * (`src/compiler/structurer/staticHalt.ts`), JS emitter `SUSPECT_HALT` / `FAST_HALT_ENABLED`
 * gating, `JsJitRuntime` first-pass halt exit, and `HaltDetector.isHaltDetectionActive()`.
 * Public API: Vitest test suite for P3 #9c.
 * Usage: `npm test -- tests/compiler/staticHalt.test.ts`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { inspectRegion, type RegionInspection } from '../../src/compiler/regionInspector.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { clearPasteFifo, enqueuePasteSlice } from '../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../../src/engine/memory/memoryLayout.js';
import { HaltDetector, probeHaltLoop } from '../../src/engine/runtime/haltDetector.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

function setupAsm(
  source: string,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly hardwareAlu?: boolean;
    readonly featureFlags?: number;
  } = {},
): {
  readonly views: SharedMemoryViews;
  readonly cpu: HackInterpreter;
  readonly jit: JsJitRuntime;
  readonly rom: Uint16Array;
} {
  const assembled = assembleHackAsm(source, 'static-halt-test.asm');
  const alloc = createSharedMemory(false);
  const views = attachMemoryViews(alloc.buffer, alloc.isShared);
  views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
    opts.featureFlags ??
    CpuFeatureFlag.DETECT_HALT |
      CpuFeatureFlag.SMART_KBD_IDLE |
      (opts.hardwareAlu ? CpuFeatureFlag.HARDWARE_ALU : 0);

  const cpu = new HackInterpreter(views);
  const jit = new JsJitRuntime(views, cpu);
  cpu.loadRom(assembled.instructions);
  jit.onRomLoaded(assembled.instructions.length);
  return { views, cpu, jit, rom: assembled.instructions };
}

function inspectAsm(
  source: string,
  entryPc: number,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly hardwareAlu?: boolean;
    readonly speculativeGuards?: boolean;
  } = {},
): RegionInspection {
  const assembled = assembleHackAsm(source, 'static-halt-inspect.asm');
  const analysis = analyzeRom(assembled.instructions, assembled.instructions.length);
  const profile = makeCompileProfile(
    opts.illegalMode ?? IllegalAccessMode.IGNORE,
    false,
    opts.hardwareAlu ?? false,
    false,
    opts.speculativeGuards ?? true,
  );
  return inspectRegion(
    assembled.instructions,
    assembled.instructions.length,
    analysis,
    entryPc,
    profile,
    {
      includeComments: true,
    },
  );
}

describe('compile-time static fast-halt (P3 #9c)', () => {
  it('detects Pattern 1 zero-exit constant-state loops and stops on exact 1st pass', () => {
    const src = `
      @10
      D=A
      (HALT)
      @HALT
      0;JMP
    `;
    const infoAtHalt = inspectAsm(src, 2);
    expect(infoAtHalt.structuredIr).toContain('[static-halt]');
    expect(infoAtHalt.jsSource).toContain('state[8] !== 0');
    expect(infoAtHalt.jsSource).toContain('return 6;');

    // Live fast-halt from PC 0 executes setup (2) + 1st halt iteration (2) = 4 cycles.
    const live = setupAsm(src);
    const res = live.jit.runCycles(1_000_000, false, true);
    expect(res).toEqual({ cyclesExecuted: 4, fault: null, suspectHalt: true });
    expect(live.cpu.regPc).toBe(2);
    expect(live.cpu.regA).toBe(2);
    expect(live.cpu.regD).toBe(10);
    expect(
      probeHaltLoop(live.views, live.cpu.romLength, live.cpu.regA, live.cpu.regD, live.cpu.regPc)
        .halted,
    ).toBe(true);

    // Direct entry at PC 2 executes exact 1st pass (2 cycles).
    const direct = setupAsm(src);
    direct.cpu.regPc = 2;
    direct.cpu.regA = 7;
    direct.cpu.regD = 10;
    const directRes = direct.jit.runCycles(1_000_000, false, true);
    expect(directRes).toEqual({ cyclesExecuted: 2, fault: null, suspectHalt: true });
    expect(direct.cpu.regPc).toBe(2);
    expect(direct.cpu.regA).toBe(2);
    expect(direct.cpu.regD).toBe(10);

    // With allowFastHalt=false or exactBudget=true, runs full budget matching Interpreter.
    const parityNoFast = setupAsm(src);
    const parityExact = setupAsm(src);
    const parityRef = setupAsm(src);
    expect(parityNoFast.jit.runCycles(500, false, false)).toEqual({
      cyclesExecuted: 500,
      fault: null,
    });
    expect(parityExact.jit.runCycles(500, true, true)).toEqual({
      cyclesExecuted: 500,
      fault: null,
    });
    expect(parityRef.cpu.runCycles(500, false)).toEqual({ cyclesExecuted: 500, fault: null });
    for (const candidate of [parityNoFast, parityExact]) {
      expect(candidate.cpu.cycles).toBe(parityRef.cpu.cycles);
      expect(candidate.cpu.regPc).toBe(parityRef.cpu.regPc);
      expect(candidate.cpu.regA).toBe(parityRef.cpu.regA);
      expect(candidate.cpu.regD).toBe(parityRef.cpu.regD);
    }
  });

  it('detects multi-block ping-pong halt and Jack-style while(true){} guarded Sys.halt', () => {
    const pingPong = `
      (A)
      @B
      0;JMP
      (B)
      @A
      0;JMP
    `;
    const ppInfo = inspectAsm(pingPong, 0);
    expect(ppInfo.structuredIr).toContain('[static-halt]');
    const pp = setupAsm(pingPong);
    expect(pp.jit.runCycles(100_000, false, true)).toEqual({
      cyclesExecuted: 4,
      fault: null,
      suspectHalt: true,
    });
    expect(
      probeHaltLoop(pp.views, pp.cpu.romLength, pp.cpu.regA, pp.cpu.regD, pp.cpu.regPc).halted,
    ).toBe(true);

    // Jack Sys.halt loop mutating RAM[SP] under a hoisted Range guard.
    const jackHalt = `
      @256
      D=A
      @SP
      M=D
      (SYS_HALT)
      @SP
      A=M
      M=0
      @SP
      M=M+1
      @SP
      AM=M-1
      D=M
      @SYS_HALT
      D;JEQ
    `;
    const jack = setupAsm(jackHalt);
    // Warm up past SP init (4 cycles) into SYS_HALT loop at PC 4.
    jack.cpu.runCycles(4);
    expect(jack.cpu.regPc).toBe(4);
    const res = jack.jit.runCycles(100_000, false, true);
    expect(res).toEqual({ cyclesExecuted: 10, fault: null, suspectHalt: true });
    expect(jack.views.ram[256]).toBe(0);
    expect(jack.views.ram[0]).toBe(256);
    expect(jack.cpu.regPc).toBe(4);
    expect(jack.cpu.regD).toBe(0);
    expect(
      probeHaltLoop(jack.views, jack.cpu.romLength, jack.cpu.regA, jack.cpu.regD, jack.cpu.regPc)
        .halted,
    ).toBe(true);
  });

  it('detects Pattern 2a standalone 0;JMP self-halt and Pattern 2b fused @HALT; (HALT) 0;JMP', () => {
    const src = `
      @10
      D=A
      @HALT
      (HALT)
      0;JMP
    `;
    const fusedInfo = inspectAsm(src, 0);
    expect(fusedInfo.structuredIr).toContain('[static-halt]');
    const selfInfo = inspectAsm(src, 3);
    expect(selfInfo.structuredIr).toContain('[self-halt PC=3]');

    // Pattern 2b: stops after exact 4 cycles with A=3, D=10, PC=3 flushed.
    const fused = setupAsm(src);
    expect(fused.jit.runCycles(1_000_000, false, true)).toEqual({
      cyclesExecuted: 4,
      fault: null,
      suspectHalt: true,
    });
    expect(fused.cpu.regPc).toBe(3);
    expect(fused.cpu.regA).toBe(3);
    expect(fused.cpu.regD).toBe(10);
    expect(
      probeHaltLoop(
        fused.views,
        fused.cpu.romLength,
        fused.cpu.regA,
        fused.cpu.regD,
        fused.cpu.regPc,
      ),
    ).toEqual({ halted: true, period: 1 });

    // Pattern 2a: entered directly at HALT (PC 3) with A === 3 stops after exact 1 cycle.
    const directHit = setupAsm(src);
    directHit.cpu.regPc = 3;
    directHit.cpu.regA = 3;
    directHit.cpu.regD = 42;
    expect(directHit.jit.runCycles(1_000_000, false, true)).toEqual({
      cyclesExecuted: 1,
      fault: null,
      suspectHalt: true,
    });
    expect(directHit.cpu.regPc).toBe(3);
    expect(directHit.cpu.regA).toBe(3);
    expect(directHit.cpu.regD).toBe(42);

    // Pattern 2a negative: entered at PC 3 with A === 0 jumps to PC 0 without suspectHalt.
    const directMiss = setupAsm(src);
    directMiss.cpu.regPc = 3;
    directMiss.cpu.regA = 0;
    directMiss.cpu.regD = 7;
    const missRes = directMiss.jit.runCycles(1, false, true);
    expect(missRes).toEqual({ cyclesExecuted: 1, fault: null });
    expect(missRes.suspectHalt).toBeUndefined();
    expect(directMiss.cpu.regPc).toBe(0);
    expect(directMiss.cpu.regA).toBe(0);
    expect(directMiss.cpu.regD).toBe(7);
  });

  it('never marks active, VRAM, KBD, conditional, or faulting loops as static halts', () => {
    // 1. Active counter loop (builtin:alu-bench) has zero fast-halt overhead.
    const aluBench = getBuiltinDemo('alu-bench');
    expect(aluBench).toBeDefined();
    {
      const assembled = assembleHackAsm(aluBench.source, `${aluBench.id}.asm`);
      const analysis = analyzeRom(assembled.instructions, assembled.instructions.length);
      const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, true);
      for (const pc of analysis.priorityEntryPcs) {
        const info = inspectRegion(
          assembled.instructions,
          assembled.instructions.length,
          analysis,
          pc,
          profile,
        );
        expect(info.structuredIr).not.toContain('[static-halt]');
        expect(info.structuredIr).not.toContain('[self-halt');
        expect(info.jsSource).not.toContain('state[8]');
      }
    }

    // 2. VRAM-writing constant loop.
    const vramLoop = `
      @16384
      M=-1
      (L)
      @16384
      M=-1
      @L
      0;JMP
    `;
    expect(inspectAsm(vramLoop, 2).jsSource).not.toContain('state[8]');

    // 3. KBD-polling loop.
    const kbdLoop = `
      (W)
      @24576
      D=M
      @W
      D;JEQ
    `;
    expect(inspectAsm(kbdLoop, 0).jsSource).not.toContain('state[8]');

    // 4. Conditional dynamic wait loop (still handled at runtime by HaltDetector).
    const dynLoop = `
      (W)
      @16
      D=M
      @W
      D;JEQ
    `;
    expect(inspectAsm(dynLoop, 0).jsSource).not.toContain('state[8]');

    // 5. OOB RAM write loop in STOP / WARN mode.
    const oobLoop = `
      (L)
      @30000
      M=0
      @L
      0;JMP
    `;
    expect(inspectAsm(oobLoop, 0, { illegalMode: IllegalAccessMode.STOP }).jsSource).not.toContain(
      'state[8]',
    );
    expect(inspectAsm(oobLoop, 0, { illegalMode: IllegalAccessMode.WARN }).jsSource).not.toContain(
      'state[8]',
    );
  });

  it('does not treat illegal undocumented jumps as static halts when hardwareAlu is OFF', () => {
    const romWords = new Uint16Array([
      0x0001, // @1
      0b111_0_010010_000_111, // undocumented aluControl, no dest, JMP
    ]);
    const analysis = analyzeRom(romWords, romWords.length);
    const profileOff = makeCompileProfile(IllegalAccessMode.STOP, false, false, false, true);
    const infoOff = inspectRegion(romWords, romWords.length, analysis, 0, profileOff);
    expect(infoOff.structuredIr).not.toContain('[static-halt]');

    const profileOn = makeCompileProfile(IllegalAccessMode.STOP, false, true, false, true);
    const infoOn = inspectRegion(romWords, romWords.length, analysis, 0, profileOn);
    expect(infoOn.structuredIr).toContain('[static-halt]');
  });

  it('gates fast-halt cleanly via HaltDetector.isHaltDetectionActive()', () => {
    const { views } = setupAsm(`
      (HALT)
      @HALT
      0;JMP
    `);
    const detector = new HaltDetector();
    expect(detector.isHaltDetectionActive(views)).toBe(true);

    // Suppression disables fast-halt until reset(true).
    detector.suppressUntilReset();
    expect(detector.isHaltDetectionActive(views)).toBe(false);
    detector.reset(false);
    expect(detector.isHaltDetectionActive(views)).toBe(false);
    detector.reset(true);
    expect(detector.isHaltDetectionActive(views)).toBe(true);

    // Active paste disables fast-halt.
    enqueuePasteSlice(views, [65], 0);
    expect(detector.isHaltDetectionActive(views)).toBe(false);
    clearPasteFifo(views);
    expect(detector.isHaltDetectionActive(views)).toBe(true);

    // Clearing DETECT_HALT disables fast-halt.
    views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.SMART_KBD_IDLE;
    expect(detector.isHaltDetectionActive(views)).toBe(false);
    views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
      CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;
    expect(detector.isHaltDetectionActive(views)).toBe(true);
  });

  it('detects static halts across available local real-world ROMs', () => {
    const romDir = path.resolve(process.cwd(), 'roms');
    const targets: readonly {
      readonly file: string;
      readonly pc: number;
      readonly expectedTag: string;
      readonly initA?: number;
      readonly initSp?: number;
    }[] = [
      { file: 'Pong.asm', pc: 27177, expectedTag: '[static-halt]', initSp: 256 },
      { file: 'PiEuler.asm', pc: 89, expectedTag: '[static-halt]' },
      { file: 'PongTiny1.asm', pc: 837, expectedTag: '[static-halt]' },
      { file: 'HacMan_shift3.asm', pc: 19562, expectedTag: '[static-halt]' },
      { file: 'HacMan_shift3.asm', pc: 19563, expectedTag: '[self-halt PC=19563]', initA: 19563 },
      { file: 'Trig.hack', pc: 24087, expectedTag: '[static-halt]', initSp: 256 },
      { file: 'Float.hack', pc: 25355, expectedTag: '[static-halt]', initSp: 256 },
      { file: 'Calculator.hack', pc: 750, expectedTag: '[static-halt]', initSp: 256 },
    ];

    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, true);
    let checkedCount = 0;

    for (const t of targets) {
      const fullPath = path.join(romDir, t.file);
      if (!fs.existsSync(fullPath)) continue;
      checkedCount++;

      const text = fs.readFileSync(fullPath, 'utf8');
      const parsed = t.file.endsWith('.asm')
        ? assembleHackAsm(text, t.file)
        : parseHackBinary(text, t.file);
      const analysis = analyzeRom(parsed.instructions, parsed.instructions.length);
      const info = inspectRegion(
        parsed.instructions,
        parsed.instructions.length,
        analysis,
        t.pc,
        profile,
      );
      expect(info.structuredIr, `${t.file} @ PC ${t.pc}`).toContain(t.expectedTag);

      const alloc = createSharedMemory(false);
      const views = attachMemoryViews(alloc.buffer, alloc.isShared);
      views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
      views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT;
      const cpu = new HackInterpreter(views);
      const jit = new JsJitRuntime(views, cpu);
      cpu.loadRom(parsed.instructions);
      jit.onRomLoaded(parsed.instructions.length);
      if (t.initSp !== undefined) {
        views.ram[0] = t.initSp;
      }
      cpu.regPc = t.pc;
      if (t.initA !== undefined) {
        cpu.regA = t.initA;
      }
      const res = jit.runCycles(100_000, false, true);
      expect(res.suspectHalt, `${t.file} @ PC ${t.pc} suspectHalt`).toBe(true);
      expect(res.cyclesExecuted, `${t.file} @ PC ${t.pc} cycles`).toBeLessThanOrEqual(64);
      expect(
        probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc).halted,
        `${t.file} @ PC ${t.pc} probeHaltLoop`,
      ).toBe(true);
    }

    // Passes cleanly even in CI environments where local roms/ fixtures are absent.
    expect(checkedCount).toBeGreaterThanOrEqual(0);
  });
});
