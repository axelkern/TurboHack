/**
 * Purpose: Unit & integration tests for `src/engine/runtime/haltDetector.ts`, covering generic halt
 * loop detection (`@HALT/(HALT)/0;JMP`, Jack `Sys.halt`, multi-block/toggling halts), negative cases
 * (KBD polling, VRAM updates, infinite counters, non-IGNORE faults), zero RAM side effects, state
 * machine gating/suppression/backoff, and local real-world ROM `Sys.halt` verification.
 * Public API: Vitest suite covering haltDetector.ts.
 * Usage: `npm test -- tests/engine/haltDetector.test.ts`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import { clearPasteFifo, enqueuePasteSlice } from '../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  InputIndex,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../../src/engine/memory/memoryLayout.js';
import {
  HaltDetector,
  probeHaltLoop,
  probeLoopState,
} from '../../src/engine/runtime/haltDetector.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { HACK_KBD_ADDR } from '../../src/platforms/hack/isa.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

function setupAsm(
  source: string,
  opts: { readonly illegalMode?: IllegalAccessModeValue; readonly featureFlags?: number } = {},
): {
  readonly views: SharedMemoryViews;
  readonly cpu: HackInterpreter;
  readonly jit: JsJitRuntime;
} {
  const rom = assembleHackAsm(source, 'test.asm');
  const alloc = createSharedMemory(false);
  const views = attachMemoryViews(alloc.buffer, alloc.isShared);
  views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
    opts.featureFlags ?? CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;

  const cpu = new HackInterpreter(views);
  const jit = new JsJitRuntime(views, cpu);
  cpu.loadRom(rom.instructions);
  jit.onRomLoaded(rom.instructions.length);
  return { views, cpu, jit };
}

describe('haltDetector', () => {
  it('detects 1-instruction @HALT; (HALT) 0;JMP and 2-instruction (HALT) @HALT; 0;JMP idioms', () => {
    const oneInstr = setupAsm(`
      @42
      D=A
      @HALT
      (HALT)
      0;JMP
    `);
    oneInstr.cpu.runCycles(5);
    expect(
      probeHaltLoop(
        oneInstr.views,
        oneInstr.cpu.romLength,
        oneInstr.cpu.regA,
        oneInstr.cpu.regD,
        oneInstr.cpu.regPc,
      ),
    ).toEqual({ halted: true, period: 1 });

    const twoInstr = setupAsm(`
      @123
      D=A
      (HALT)
      @HALT
      0;JMP
    `);
    twoInstr.cpu.runCycles(10);
    expect(
      probeHaltLoop(
        twoInstr.views,
        twoInstr.cpu.romLength,
        twoInstr.cpu.regA,
        twoInstr.cpu.regD,
        twoInstr.cpu.regPc,
      ),
    ).toEqual({ halted: true, period: 2 });
  });

  it('detects Jack-style Sys.halt loops, transient scratch writes, and 2-pass toggling halts', () => {
    // Emulates Sys.halt calling while(true){ temp = 0; } via SP frame after initial warmup.
    const jackHalt = setupAsm(`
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
    `);
    jackHalt.cpu.runCycles(30);
    const jackRes = probeHaltLoop(
      jackHalt.views,
      jackHalt.cpu.romLength,
      jackHalt.cpu.regA,
      jackHalt.cpu.regD,
      jackHalt.cpu.regPc,
    );
    expect(jackRes.halted).toBe(true);
    expect(jackRes.period).toBe(10);

    // Toggling RAM[16] every iteration takes 2 iterations to return to identical RAM.
    const toggleHalt = setupAsm(`
      @16
      M=0
      (TOGGLE)
      D=1
      @16
      M=D-M
      @TOGGLE
      0;JMP
    `);
    toggleHalt.cpu.runCycles(8);
    const toggleRes = probeHaltLoop(
      toggleHalt.views,
      toggleHalt.cpu.romLength,
      toggleHalt.cpu.regA,
      toggleHalt.cpu.regD,
      toggleHalt.cpu.regPc,
    );
    expect(toggleRes).toEqual({ halted: true, period: 10 });
  });

  it('detects halt loops using undocumented 64-pattern ALU when HARDWARE_ALU is enabled', () => {
    // PC 0: @1 (A=1)
    // PC 1: @2 (A=2)
    // PC 2: C-instr aluControl=010010 (x1=D=0 -> ~0=-1, y1=A=2, f=+ -> -1+2 = 1 != 0 -> JGT back to A=1)
    // When HARDWARE_ALU is OFF in STOP mode, undocumented aluControl aborts probe instead of halting.
    const romWords = new Uint16Array([
      0x0001, // @1
      0x0001, // @1
      0b111_0_010010_000_001, // D=0, A=1 => alu=(-1)+1=0? Wait: ~0 + 1 = 0 -> use JEQ (010) to jump to @1!
    ]);

    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
      CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.HARDWARE_ALU;
    const cpu = new HackInterpreter(views);
    cpu.loadRom(romWords);
    cpu.runCycles(5);

    const resHwOn = probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc);
    expect(resHwOn).toEqual({ halted: false, period: 0 });

    // Use JEQ (jump bits 010) because alu = (~0) + 1 = -1 + 1 = 0:
    romWords[2] = 0b111_0_010010_000_010;
    cpu.loadRom(romWords);
    cpu.runCycles(5);
    expect(probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc)).toEqual({
      halted: true,
      period: 2,
    });

    // With HARDWARE_ALU OFF and IllegalAccessMode.STOP, probe must abort rather than swallow fault.
    views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT;
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    expect(probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc).halted).toBe(false);
  });

  it('rejects KBD polling, VRAM mutations, finite countdowns, active demos, and faults without mutating RAM', () => {
    // 1. KBD wait loop must never be treated as halted, even if RAM isn't touched.
    const kbdWait = setupAsm(`
      (WAIT_KEY)
      @24576
      D=M
      @WAIT_KEY
      D;JEQ
      @DONE
      (DONE)
      0;JMP
    `);
    kbdWait.cpu.runCycles(20);
    expect(
      probeHaltLoop(
        kbdWait.views,
        kbdWait.cpu.romLength,
        kbdWait.cpu.regA,
        kbdWait.cpu.regD,
        kbdWait.cpu.regPc,
      ).halted,
    ).toBe(false);

    // 2. Blinking/mutating VRAM loop with scratch RAM write -> must abort and leave RAM untouched.
    const vramWriter = setupAsm(`
      @7
      D=A
      @20
      M=D
      (BLINK)
      @20
      M=M+1
      @16384
      M=!M
      @BLINK
      0;JMP
    `);
    vramWriter.cpu.runCycles(5);
    const ramBefore = new Int16Array(vramWriter.views.ram);
    expect(
      probeHaltLoop(
        vramWriter.views,
        vramWriter.cpu.romLength,
        vramWriter.cpu.regA,
        vramWriter.cpu.regD,
        vramWriter.cpu.regPc,
      ).halted,
    ).toBe(false);
    expect(vramWriter.views.ram).toEqual(ramBefore);

    // 3. Built-in active benchmark demos must NOT trigger halt detection under Interpreter or JS-JIT.
    for (const demoId of ['alu-bench', 'screen-wave', 'stack-call', 'kbd-sketch']) {
      const demo = getBuiltinDemo(demoId);
      const interpHarness = setupAsm(demo.source);
      interpHarness.cpu.runCycles(2000);
      expect(
        probeHaltLoop(
          interpHarness.views,
          interpHarness.cpu.romLength,
          interpHarness.cpu.regA,
          interpHarness.cpu.regD,
          interpHarness.cpu.regPc,
        ).halted,
        demoId,
      ).toBe(false);

      const jitHarness = setupAsm(demo.source);
      jitHarness.jit.runCycles(20_000, false);
      expect(
        probeHaltLoop(
          jitHarness.views,
          jitHarness.cpu.romLength,
          jitHarness.cpu.regA,
          jitHarness.cpu.regD,
          jitHarness.cpu.regPc,
        ).halted,
        `${demoId} jit`,
      ).toBe(false);
    }

    // 4. Out-of-bounds write in STOP / WARN modes must abort probe so faults/warnings are not hidden.
    const oobLoop = setupAsm(
      `
      @25000
      D=A
      (OOB)
      A=D
      M=1
      @OOB
      0;JMP
    `,
      { illegalMode: IllegalAccessMode.STOP },
    );
    expect(probeHaltLoop(oobLoop.views, oobLoop.cpu.romLength, 0, 25000, 2).halted).toBe(false);

    // 5. High-bit self-jump (A = 0x8000) aborts probe in WARN/STOP unless ALLOW_HIGH_BIT_JUMP is set.
    const hiJump = setupAsm(`
      @32767
      A=!A
      0;JMP
    `);
    hiJump.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    expect(probeHaltLoop(hiJump.views, hiJump.cpu.romLength, -32768, 0, 2).halted).toBe(false);
    hiJump.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
    expect(probeHaltLoop(hiJump.views, hiJump.cpu.romLength, -32768, 0, 2).halted).toBe(false);
    hiJump.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
      (hiJump.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0) | CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP;
    expect(probeHaltLoop(hiJump.views, hiJump.cpu.romLength, -32768, 0, 2).halted).toBe(true);
    hiJump.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    hiJump.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT;
    expect(probeHaltLoop(hiJump.views, hiJump.cpu.romLength, -32768, 0, 2).halted).toBe(true);
  });

  it('gating, near-PC interpreter detection, paste suppression, Run override, and backoff work cleanly', () => {
    // 17-cycle loop tests Interpreter near-PC phase mismatch across 50ms samples.
    const longHalt = setupAsm(`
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
      A=M
      M=0
      @SP
      M=M+1
      @SP
      AM=M-1
      D=M
      @SP
      AM=M-1
      D=D|M
      @SYS_HALT
      D;JEQ
    `);

    const detector = new HaltDetector();
    longHalt.cpu.runCycles(25);
    expect(detector.maybeDetectHalt(longHalt.views, longHalt.cpu, 100)?.halted).toBe(true);

    // Test nearPcStreak path in a distinct 64-word PC bucket after an earlier failed fallback probe:
    const padOps = new Array<string>(70).fill('@0').join('\n');
    const longHalt2 = setupAsm(`
      @256
      D=A
      @SP
      M=D
      (WORK)
      @16
      M=M+1
      @16
      D=M
      @2
      D=D-A
      @WORK
      D;JLT
      @SYS_HALT
      0;JMP
      ${padOps}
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
    `);
    const streakDetector = new HaltDetector();
    // Sample while still in WORK loop (bucket 0 -> failed probe sets failedPcBucket = 0, backoff = 500ms).
    longHalt2.cpu.runCycles(5);
    expect(streakDetector.maybeDetectHalt(longHalt2.views, longHalt2.cpu, 100)).toBeNull();
    // Advance into SYS_HALT (bucket 1). Non-multiple steps avoid exact (PC, A, D) repeat:
    longHalt2.cpu.runCycles(100);
    expect(streakDetector.maybeDetectHalt(longHalt2.views, longHalt2.cpu, 160)).toBeNull();
    longHalt2.cpu.runCycles(23);
    expect(streakDetector.maybeDetectHalt(longHalt2.views, longHalt2.cpu, 220)).toBeNull();
    longHalt2.cpu.runCycles(23);
    const streakHit = streakDetector.maybeDetectHalt(longHalt2.views, longHalt2.cpu, 280);
    expect(streakHit?.halted).toBe(true);
    expect(streakHit?.period).toBe(10);

    // Reset with clearSuppression and test 50ms pacing gate + active paste + suppressUntilReset.
    const detector2 = new HaltDetector();
    longHalt.cpu.runCycles(5);
    // First call at t=100 samples initial state (and probes -> immediately detects if already in loop);
    // test active paste blocks detection:
    enqueuePasteSlice(longHalt.views, [65], 0);
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 100)).toBeNull();
    // Clear paste and advance < 50ms -> fast-path clock gate skips until t=150.
    clearPasteFifo(longHalt.views);
    longHalt.cpu.runCycles(7);
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 120)).toBeNull();
    const detected = detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 160);
    expect(detected?.halted).toBe(true);

    // Clicking Run suppresses halt for rest of run until Reset or toggle Disable -> Enable.
    detector2.suppressUntilReset();
    longHalt.cpu.runCycles(7);
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 300)).toBeNull();
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 3000)).toBeNull();

    // Toggling flag off and back on clears sticky suppression cleanly.
    longHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = 0;
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 3100)).toBeNull();
    longHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT;
    longHalt.cpu.runCycles(7);
    expect(detector2.maybeDetectHalt(longHalt.views, longHalt.cpu, 3200)?.halted).toBe(true);
  });

  it('detects Sys.halt cleanly in local Pong.asm when present after hitting halt PC', () => {
    const pongPath = path.resolve(process.cwd(), 'roms', 'Pong.asm');
    if (!fs.existsSync(pongPath)) {
      return;
    }
    const source = fs.readFileSync(pongPath, 'utf8');
    const harness = setupAsm(source);
    // Run Pong until the ball falls past the paddle into Sys.halt (~18M-20M cycles).
    harness.jit.runCycles(25_000_000, false);

    const detector = new HaltDetector();
    const res = detector.maybeDetectHalt(harness.views, harness.cpu, 100);
    expect(res?.halted).toBe(true);
    expect(res?.period).toBeGreaterThan(0);
    expect(res?.period).toBeLessThanOrEqual(64);
  });

  it('detects wait-for-press, wait-for-release, concatenated KBD polls, readChar, and Chess-style retry loops', () => {
    // 1. Wait for key press (key === 0) and wait for release (key === 87) + allowKbdReads: false guard.
    const pressWait = setupAsm(`
      (WAIT_PRESS)
      @24576
      D=M
      @WAIT_PRESS
      D;JEQ
      (WAIT_REL)
      @24576
      D=M
      @WAIT_REL
      D;JNE
      (DONE)
      @DONE
      0;JMP
    `);
    pressWait.cpu.runCycles(20);
    expect(
      probeLoopState(
        pressWait.views,
        pressWait.cpu.romLength,
        pressWait.cpu.regA,
        pressWait.cpu.regD,
        pressWait.cpu.regPc,
      ),
    ).toEqual({ kind: 'kbd_idle', period: 4, kbdReads: 1 });
    expect(
      probeLoopState(
        pressWait.views,
        pressWait.cpu.romLength,
        pressWait.cpu.regA,
        pressWait.cpu.regD,
        pressWait.cpu.regPc,
        { allowKbdReads: false },
      ),
    ).toEqual({ kind: 'none', period: 0, kbdReads: 0 });

    // Press 'A' (65): exits WAIT_PRESS, enters WAIT_REL, and idles waiting for release.
    pressWait.views.input[InputIndex.KBD_KEYCODE] = 65;
    pressWait.cpu.syncKeyboardRegister();
    pressWait.cpu.runCycles(20);
    expect(
      probeLoopState(
        pressWait.views,
        pressWait.cpu.romLength,
        pressWait.cpu.regA,
        pressWait.cpu.regD,
        pressWait.cpu.regPc,
      ),
    ).toEqual({ kind: 'kbd_idle', period: 4, kbdReads: 1 });

    // Release key -> exits WAIT_REL into (DONE) halt loop!
    pressWait.views.input[InputIndex.KBD_KEYCODE] = 0;
    pressWait.cpu.syncKeyboardRegister();
    pressWait.cpu.runCycles(20);
    expect(
      probeLoopState(
        pressWait.views,
        pressWait.cpu.romLength,
        pressWait.cpu.regA,
        pressWait.cpu.regD,
        pressWait.cpu.regPc,
      ),
    ).toEqual({ kind: 'halt', period: 2, kbdReads: 0 });

    // 2. Concatenated multi-read KBD polling inside a single wait loop -> kbdReads: 2.
    const concatPoll = setupAsm(`
      (POLL)
      @24576
      D=M
      @POLL
      D;JEQ
      @24576
      D=D-M
      @POLL
      D;JEQ
      (END)
      @END
      0;JMP
    `);
    // Hold 'W' (87): first KBD read != 0, second D-M == 0 -> loops cleanly with 2 KBD reads/pass.
    concatPoll.views.input[InputIndex.KBD_KEYCODE] = 87;
    concatPoll.cpu.syncKeyboardRegister();
    concatPoll.cpu.runCycles(20);
    expect(
      probeLoopState(
        concatPoll.views,
        concatPoll.cpu.romLength,
        concatPoll.cpu.regA,
        concatPoll.cpu.regD,
        concatPoll.cpu.regPc,
      ),
    ).toEqual({ kind: 'kbd_idle', period: 8, kbdReads: 2 });

    // 3. Chess-style invalid-key retry loop: only 'W' (87) advances to DONE; other keys ('X'=88) re-enter wait!
    const chessRetry = setupAsm(`
      (WAIT_CMD)
      @24576
      D=M
      @WAIT_CMD
      D;JEQ
      @87
      D=D-A
      @WAIT_CMD
      D;JNE
      (ACCEPTED)
      @ACCEPTED
      0;JMP
    `);
    chessRetry.views.input[InputIndex.KBD_KEYCODE] = 88; // 'X' -> rejected, stays kbd_idle
    chessRetry.cpu.syncKeyboardRegister();
    chessRetry.cpu.runCycles(30);
    expect(
      probeLoopState(
        chessRetry.views,
        chessRetry.cpu.romLength,
        chessRetry.cpu.regA,
        chessRetry.cpu.regD,
        chessRetry.cpu.regPc,
      ).kind,
    ).toBe('kbd_idle');

    chessRetry.views.input[InputIndex.KBD_KEYCODE] = 0; // release 'X' -> still kbd_idle waiting for W
    chessRetry.cpu.syncKeyboardRegister();
    chessRetry.cpu.runCycles(30);
    expect(
      probeLoopState(
        chessRetry.views,
        chessRetry.cpu.romLength,
        chessRetry.cpu.regA,
        chessRetry.cpu.regD,
        chessRetry.cpu.regPc,
      ).kind,
    ).toBe('kbd_idle');

    chessRetry.views.input[InputIndex.KBD_KEYCODE] = 87; // 'W' -> exits retry loop into ACCEPTED halt
    chessRetry.cpu.syncKeyboardRegister();
    chessRetry.cpu.runCycles(30);
    expect(
      probeLoopState(
        chessRetry.views,
        chessRetry.cpu.romLength,
        chessRetry.cpu.regA,
        chessRetry.cpu.regD,
        chessRetry.cpu.regPc,
      ),
    ).toEqual({ kind: 'halt', period: 2, kbdReads: 0 });
  });

  it('rejects PRNG-mutating or VRAM-mutating KBD loops and enforces feature-flag & suppression matrix', () => {
    // PRNG-seeding KBD wait loop mutates RAM[16] every iteration -> must stay active (kind: 'none').
    const prngWait = setupAsm(`
      @16
      M=0
      (WAIT_SEED)
      @16
      M=M+1
      @24576
      D=M
      @WAIT_SEED
      D;JEQ
    `);
    prngWait.cpu.runCycles(20);
    const ramBefore = new Int16Array(prngWait.views.ram);
    expect(
      probeLoopState(
        prngWait.views,
        prngWait.cpu.romLength,
        prngWait.cpu.regA,
        prngWait.cpu.regD,
        prngWait.cpu.regPc,
      ),
    ).toEqual({ kind: 'none', period: 0, kbdReads: 0 });
    expect(prngWait.views.ram).toEqual(ramBefore);

    // VRAM-mutating KBD loop -> must return kind: 'none'.
    const vramKbd = setupAsm(`
      (BLINK_WAIT)
      @16384
      M=!M
      @24576
      D=M
      @BLINK_WAIT
      D;JEQ
    `);
    vramKbd.cpu.runCycles(10);
    expect(
      probeLoopState(
        vramKbd.views,
        vramKbd.cpu.romLength,
        vramKbd.cpu.regA,
        vramKbd.cpu.regD,
        vramKbd.cpu.regPc,
      ).kind,
    ).toBe('none');

    // Feature flag matrix + suppressUntilReset suppresses 'halt' while preserving 'kbd_idle'.
    const kbdOrHalt = setupAsm(`
      @24576
      D=M
      @5
      D;JNE
      @0
      0;JMP
      (HALT)
      @HALT
      0;JMP
    `);
    const det = new HaltDetector();
    kbdOrHalt.cpu.runCycles(20); // spinning on PC 0..4 with KBD=0

    // DETECT_HALT only (SMART_KBD_IDLE off) -> returns null for KBD wait.
    kbdOrHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT;
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 100)).toBeNull();

    // Both OFF -> returns null.
    kbdOrHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = 0;
    kbdOrHalt.cpu.runCycles(10);
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 200)).toBeNull();

    // SMART_KBD_IDLE only -> detects kbd_idle cleanly even when DETECT_HALT is off.
    kbdOrHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.SMART_KBD_IDLE;
    kbdOrHalt.cpu.runCycles(10);
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 300)?.kind).toBe('kbd_idle');

    // With both flags enabled and haltSuppressed=true, 'kbd_idle' still triggers while 'halt' is suppressed.
    kbdOrHalt.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
      CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;
    det.suppressUntilReset();
    kbdOrHalt.cpu.runCycles(10);
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 360)?.kind).toBe('kbd_idle');

    // Press key -> transitions to HALT; with haltSuppressed=true, halt stays suppressed!
    kbdOrHalt.views.input[InputIndex.KBD_KEYCODE] = 65;
    kbdOrHalt.cpu.syncKeyboardRegister();
    kbdOrHalt.cpu.runCycles(20);
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 420)).toBeNull();

    // After Reset (clearSuppression=true), halt detects cleanly.
    det.reset(true);
    kbdOrHalt.cpu.runCycles(10);
    expect(det.maybeDetectIdle(kbdOrHalt.views, kbdOrHalt.cpu, 500)?.kind).toBe('halt');
  });

  it(
    'classifies real local ROM idle vs active vs halt states accurately when roms/* exist',
    { timeout: 15_000 },
    () => {
      const specs: readonly {
        readonly file: string;
        readonly cycles: number;
        readonly kbdChecks: readonly {
          readonly kbd: number;
          readonly expected: 'halt' | 'kbd_idle' | 'none';
        }[];
      }[] = [
        {
          file: 'Chess.asm',
          cycles: 30_000_000,
          kbdChecks: [
            { kbd: 0, expected: 'kbd_idle' },
            { kbd: 87, expected: 'kbd_idle' },
          ],
        },
        {
          file: 'HackBasic.asm',
          cycles: 30_000_000,
          kbdChecks: [
            { kbd: 0, expected: 'kbd_idle' },
            { kbd: 87, expected: 'kbd_idle' },
          ],
        },
        {
          file: 'Hackenstein3d_asmlib.hack',
          cycles: 30_000_000,
          kbdChecks: [{ kbd: 0, expected: 'kbd_idle' }],
        },
        {
          file: 'Life-128.hack',
          cycles: 30_000_000,
          kbdChecks: [
            { kbd: 0, expected: 'none' },
            { kbd: 87, expected: 'kbd_idle' },
          ],
        },
        {
          file: 'HacMan.asm',
          cycles: 30_000_000,
          kbdChecks: [{ kbd: 0, expected: 'none' }],
        },
        {
          file: 'Pong.asm',
          cycles: 25_000_000,
          kbdChecks: [{ kbd: 0, expected: 'halt' }],
        },
      ];

      for (const spec of specs) {
        const romPath = path.resolve(process.cwd(), 'roms', spec.file);
        if (!fs.existsSync(romPath)) {
          continue;
        }
        const txt = fs.readFileSync(romPath, 'utf8');
        const rom = spec.file.endsWith('.hack')
          ? parseHackBinary(txt, spec.file)
          : assembleHackAsm(txt, spec.file);
        const alloc = createSharedMemory(false);
        const views = attachMemoryViews(alloc.buffer, alloc.isShared);
        views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
          CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;
        const cpu = new HackInterpreter(views);
        const jit = new JsJitRuntime(views, cpu);
        cpu.loadRom(rom.instructions);
        jit.onRomLoaded(rom.instructions.length);
        jit.runCycles(spec.cycles, false);

        for (const chk of spec.kbdChecks) {
          if (chk.kbd !== 0) {
            views.input[InputIndex.KBD_KEYCODE] = chk.kbd;
            views.ram[HACK_KBD_ADDR] = chk.kbd;
            jit.runCycles(5_000_000, false);
          }
          const res = probeLoopState(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc, {
            maxSteps: 8192,
            allowKbdReads: true,
          });
          expect(res.kind, `${spec.file} kbd=${chk.kbd}`).toBe(chk.expected);
        }
      }
    },
  );

  it('remembers multiple active failed PC buckets without re-probing on alternation, still detects halts in new buckets, and clears on external activity', () => {
    const pad = new Array<string>(75).fill('@0').join('\n');
    const prog = setupAsm(`
      (WORK_A)
      @18
      D=M
      @WORK_A_HALT
      D;JLT
      @WORK_B
      D;JGT
      @16
      M=M+1
      @WORK_A
      0;JMP
      (WORK_A_HALT)
      @WORK_A_HALT
      0;JMP
      ${pad}
      (WORK_B)
      @18
      D=M
      @WORK_A
      D;JEQ
      D=D-1
      @SYS_HALT
      D;JGT
      @17
      M=M+1
      @WORK_B
      0;JMP
      ${pad}
      (SYS_HALT)
      @0
      D=0
      @SYS_HALT
      0;JMP
    `);

    const detector = new HaltDetector();

    // 1. Initial sample in WORK_A (bucket 0) triggers fallback probe and fails -> remembers bucket 0.
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 100)).toBeNull();
    expect(detector.getProbeCount()).toBe(1);

    // 2. Move into WORK_B (bucket >= 1); nearPcStreak >= 2 triggers 1 probe in bucket 1 -> fails & remembered.
    prog.views.ram[18] = 1;
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 160)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 220)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 280)).toBeNull();
    expect(detector.getProbeCount()).toBe(2);

    // 3. Alternate WORK_B -> WORK_A -> WORK_B within the 1000ms fallback backoff window:
    // both buckets are remembered, so nearPcStreak >= 2 must NOT re-probe either active bucket.
    prog.views.ram[18] = 0;
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 340)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 400)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 460)).toBeNull();

    prog.views.ram[18] = 1;
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 520)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 580)).toBeNull();
    prog.cpu.runCycles(23);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 640)).toBeNull();
    expect(detector.getProbeCount()).toBe(2);

    // 4. Entering an unseen bucket containing SYS_HALT still detects immediately via nearPcStreak >= 2.
    prog.views.ram[18] = 2;
    prog.cpu.runCycles(19);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 700)).toBeNull();
    prog.cpu.runCycles(19);
    expect(detector.maybeDetectHalt(prog.views, prog.cpu, 760)).toBeNull();
    prog.cpu.runCycles(19);
    const haltHit = detector.maybeDetectHalt(prog.views, prog.cpu, 820);
    expect(haltHit?.halted).toBe(true);
    expect(detector.getProbeCount()).toBe(3);

    // 5. External activity clears failedPcBuckets so a previously active bucket turning into a halt
    // inside the same 64-word PC bucket is detected rapidly via nearPcStreak.
    const sameBucketSrc = `
      (WORK_A)
      @18
      D=M
      @WORK_A_HALT
      D;JLT
      @16
      M=M+1
      @WORK_A
      0;JMP
      (WORK_A_HALT)
      @0
      D=0
      @WORK_A_HALT
      0;JMP
    `;
    const prog2 = setupAsm(sameBucketSrc);
    const det2 = new HaltDetector();
    prog2.cpu.runCycles(17);
    expect(det2.maybeDetectHalt(prog2.views, prog2.cpu, 100)).toBeNull();
    expect(det2.getProbeCount()).toBe(1);

    // Transition into WORK_A_HALT (still bucket 0); before onExternalActivity, bucket 0 stays suppressed.
    prog2.views.ram[18] = -1;
    prog2.cpu.runCycles(17);
    expect(det2.maybeDetectHalt(prog2.views, prog2.cpu, 160)).toBeNull();
    prog2.cpu.runCycles(17);
    expect(det2.maybeDetectHalt(prog2.views, prog2.cpu, 220)).toBeNull();
    prog2.cpu.runCycles(17);
    expect(det2.maybeDetectHalt(prog2.views, prog2.cpu, 280)).toBeNull();
    expect(det2.getProbeCount()).toBe(1);

    // onExternalActivity clears failedPcBuckets -> next near-PC burst in bucket 0 detects
    // within 3 samples before the 250ms fallback window (t=253 - 100 = 153 < 250).
    const prog3 = setupAsm(sameBucketSrc);
    const det3 = new HaltDetector();
    prog3.cpu.runCycles(17);
    expect(det3.maybeDetectHalt(prog3.views, prog3.cpu, 100)).toBeNull();
    expect(det3.getProbeCount()).toBe(1);

    prog3.views.ram[18] = -1;
    det3.onExternalActivity();
    prog3.cpu.runCycles(17);
    expect(det3.maybeDetectHalt(prog3.views, prog3.cpu, 151)).toBeNull();
    prog3.cpu.runCycles(17);
    expect(det3.maybeDetectHalt(prog3.views, prog3.cpu, 202)).toBeNull();
    prog3.cpu.runCycles(17);
    expect(det3.maybeDetectHalt(prog3.views, prog3.cpu, 253)?.halted).toBe(true);
    expect(det3.getProbeCount()).toBe(2);
  });

  it('halts on the exact same cycle across Interpreter, JS-JIT, WASM-JIT, and mid-run switches', () => {
    const runWithEngine = (
      instructions: Uint16Array,
      engine: 'interp' | 'js' | 'wasm' | 'wasm-to-interp' | 'interp-to-wasm',
      switchAfterCycles = 0,
    ): {
      cycles: bigint;
      pc: number;
      a: number;
      d: number;
      suspectHalt: boolean;
      halted: boolean;
    } => {
      const alloc = createSharedMemory(false);
      const views = attachMemoryViews(alloc.buffer, alloc.isShared);
      views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
      views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] =
        CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;
      const cpu = new HackInterpreter(views);
      const jit = new JsJitRuntime(views, cpu);
      const wasm = alloc.wasmMemory ? new WasmJitRuntime(views, cpu, alloc.wasmMemory) : null;
      cpu.loadRom(instructions);
      jit.onRomLoaded(instructions.length);
      wasm?.onRomLoaded(instructions.length);

      let suspectHalt = false;
      if (engine === 'interp') {
        suspectHalt = cpu.runCycles(200_000_000, false, true).suspectHalt === true;
      } else if (engine === 'js') {
        suspectHalt = jit.runCycles(200_000_000, false, true).suspectHalt === true;
      } else if (engine === 'wasm' && wasm) {
        suspectHalt = wasm.runCycles(200_000_000, false, true).suspectHalt === true;
      } else if (engine === 'wasm-to-interp' && wasm) {
        const first = wasm.runCycles(switchAfterCycles, false, true);
        suspectHalt =
          first.suspectHalt === true ||
          cpu.runCycles(200_000_000, false, true).suspectHalt === true;
      } else if (engine === 'interp-to-wasm' && wasm) {
        const first = cpu.runCycles(switchAfterCycles, false, true);
        suspectHalt =
          first.suspectHalt === true ||
          wasm.runCycles(200_000_000, false, true).suspectHalt === true;
      }

      const probe = probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc);
      return {
        cycles: cpu.cycles,
        pc: cpu.regPc,
        a: cpu.regA,
        d: cpu.regD,
        suspectHalt,
        halted: probe.halted,
      };
    };

    const oneInstr = assembleHackAsm(`
      @7
      D=A
      @HALT
      (HALT)
      0;JMP
    `).instructions;
    const twoInstr = assembleHackAsm(`
      @10
      D=A
      (LOOP)
      D=D-1
      @LOOP
      D;JGT
      (HALT)
      @HALT
      0;JMP
    `).instructions;
    const jackHalt = assembleHackAsm(`
      @8
      D=A
      (WORK)
      D=D-1
      @WORK
      D;JGT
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
    `).instructions;

    for (const [rom, switchAt] of [
      [oneInstr, 2],
      [twoInstr, 12],
      [jackHalt, 12],
    ] as const) {
      const ref = runWithEngine(rom, 'interp');
      expect(ref.suspectHalt).toBe(true);
      expect(ref.halted).toBe(true);
      for (const engine of ['js', 'wasm', 'wasm-to-interp', 'interp-to-wasm'] as const) {
        const got = runWithEngine(rom, engine, switchAt);
        expect(got).toEqual(ref);
      }
    }

    const localHaltCases: readonly (readonly [string, boolean, bigint, number])[] = [
      ['roms/Float.hack', true, 65_730_868n, 25_000_000],
      ['roms/Pong.asm', false, 19_761_462n, 8_000_000],
      ['roms/Float_asmlib.asm', false, 78_106_081n, 30_000_000],
    ];
    for (const [relPath, isHack, expectedCycles, switchAt] of localHaltCases) {
      const fullPath = path.resolve(relPath);
      if (!fs.existsSync(fullPath)) continue;
      const raw = fs.readFileSync(fullPath, 'utf8');
      const instructions = isHack
        ? parseHackBinary(raw).instructions
        : assembleHackAsm(raw, relPath).instructions;
      const interp = runWithEngine(instructions, 'interp');
      expect(interp.suspectHalt).toBe(true);
      expect(interp.halted).toBe(true);
      expect(interp.cycles).toBe(expectedCycles);
      for (const engine of ['js', 'wasm', 'wasm-to-interp', 'interp-to-wasm'] as const) {
        const got = runWithEngine(instructions, engine, switchAt);
        expect(got).toEqual(interp);
      }
    }
  }, 60_000);
});
