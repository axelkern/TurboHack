/**
 * Purpose: Comprehensive unit & hardware-semantics tests for HackInterpreter,
 * including simultaneous C-instruction PC -> M -> A/D edge cases, 64-pattern ALU,
 * illegal access modes, SPSC paste FIFO, built-in demos, and local roms/ smoke execution.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { enqueuePasteSlice, isPasteActive } from '../../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  InputIndex,
  ResetRamMode,
  StatusIndex,
  TelemetryFlag,
} from '../../../src/engine/memory/memoryLayout.js';
import { readWarningLog } from '../../../src/engine/memory/warningLog.js';
import { assembleHackAsm } from '../../../src/platforms/hack/assembler.js';
import { fillRandomRam, HackInterpreter } from '../../../src/platforms/hack/interpreter.js';
import { parseHackBinary, type InitialRamSegment } from '../../../src/platforms/hack/loader.js';
import { getBuiltinDemo } from '../../../src/platforms/hack/samples/index.js';

function makeCpu(): HackInterpreter {
  const alloc = createSharedMemory(false);
  const views = attachMemoryViews(alloc.buffer, alloc.isShared);
  return new HackInterpreter(views);
}

describe('interpreter', () => {
  it('uses old A for jump target and M write before committing new A (A=A+1;JMP, AM=M+1;JGT)', () => {
    const cpu = makeCpu();
    const rom = assembleHackAsm(`
      @5      // PC=0: A=5
      A=A+1;JMP // PC=1: jumps to old A=5 while setting A=6
      @999    // PC=2 (skipped)
      D=A     // PC=3 (skipped)
      @0      // PC=4 (skipped)
      D=A     // PC=5: A must be 6 here!
      @100    // PC=6: set RAM[100] = 7
      M=A
      @100    // PC=8: A=100
      AM=M+1;JGT // PC=9: RAM[100]=8, A=8, jumps to old A=100
    `);
    cpu.loadRom(rom.instructions);

    // Step through PC=0, PC=1
    cpu.stepOne();
    cpu.stepOne();
    expect(cpu.regPc).toBe(5);
    expect(cpu.regA).toBe(6);

    // Execute PC=5..9
    cpu.runCycles(5);
    expect(cpu.regD).toBe(6); // from PC=5 (D=A where A=6) -> wait: PC=5 sets D=6, PC=6 sets A=100, PC=7 sets M=100, PC=8 sets A=100, PC=9 AM=M+1;JGT
    expect(cpu.views.ram[100]).toBe(101);
    expect(cpu.regA).toBe(101);
    expect(cpu.regPc).toBe(100);
  });

  it('does not fault on D=A when A is out of bounds (a-bit == 0)', () => {
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    const rom = assembleHackAsm(`
      @30000
      D=A
      @30000
      D=M // This one SHOULD fault in STOP mode
    `);
    cpu.loadRom(rom.instructions);

    const r1 = cpu.runCycles(2);
    expect(r1.fault).toBeNull();
    expect(cpu.regD).toBe(30000);

    const r2 = cpu.runCycles(2);
    expect(r2.fault?.code).toBe(ErrorCode.ILLEGAL_RAM_READ);
    expect(r2.fault?.pc).toBe(3);
    expect(r2.fault?.address).toBe(30000);
  });

  it('enforces STOP and WARN on KBD writes and out-of-ROM execution', () => {
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    const rom = assembleHackAsm(`
      @24576
      M=1
    `);
    cpu.loadRom(rom.instructions);
    const res = cpu.runCycles(5);
    expect(res.fault?.code).toBe(ErrorCode.ILLEGAL_RAM_WRITE);

    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
    cpu.reset(true);
    cpu.runCycles(4); // PC=0 (@24576), PC=1 (M=1 warn), PC=2 (OOB warn), PC=3 (OOB warn)
    expect(cpu.warningCount).toBe(3);
  });

  it('supports optional hardware-compatible 64-pattern ALU toggle', () => {
    const cpu = makeCpu();
    // 0b111_0_000001_010_000 -> D = ~(D & A) (undocumented aluControl=0b000001)
    const undocInstr = 0b111_0_000001_010_000;
    const rom = Uint16Array.from([
      0b0000000000001100, // @12
      0b111_0_110000_010_000, // D=A (D=12)
      0b0000000000001010, // @10
      undocInstr, // D = ~(12 & 10) = ~(8) = -9
    ]);

    // With HARDWARE_ALU off and STOP mode -> halts with ILLEGAL_OPCODE.
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    cpu.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = 0;
    cpu.loadRom(rom);
    const stopRes = cpu.runCycles(10);
    expect(stopRes.fault?.code).toBe(ErrorCode.ILLEGAL_OPCODE);

    // With HARDWARE_ALU on -> evaluates exact ALU.hdl truth table!
    cpu.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.HARDWARE_ALU;
    cpu.reset(true);
    const okRes = cpu.runCycles(4);
    expect(okRes.fault).toBeNull();
    expect(cpu.regD).toBe(-9);
  });

  it('consumes SPSC Paste FIFO on KBD reads while keeping inspectM side-effect-free', () => {
    const cpu = makeCpu();
    const rom = assembleHackAsm(`
      @KBD
      D=M
      @R0
      M=D
      @KBD
      D=M
      @R1
      M=D
    `);
    cpu.loadRom(rom.instructions);
    cpu.views.input[InputIndex.KBD_KEYCODE] = 0;
    enqueuePasteSlice(cpu.views, [65, 66], 0);

    // inspectM while A=24576 must NOT pop from paste FIFO.
    cpu.stepOne(); // @KBD
    expect(cpu.regA).toBe(24576);
    expect(cpu.inspectM().value).toBe(0);

    cpu.runCycles(7);
    expect(cpu.views.ram[0]).toBe(65);
    expect(cpu.views.ram[1]).toBe(66);
    expect(isPasteActive(cpu.views)).toBe(false);
  });

  it('bails out at the exact KBD read PC when paste streaming needs refill without leaking live keys', () => {
    const cpu = makeCpu();
    const rom = assembleHackAsm(`
      @KBD
      D=M
      @R0
      M=D
      @KBD
      D=M
      @R1
      M=D
      @KBD
      D=M
      @R2
      M=D
      @KBD
      D=M
      @R3
      M=D
    `);
    cpu.loadRom(rom.instructions);
    cpu.views.input[InputIndex.KBD_KEYCODE] = 99;
    enqueuePasteSlice(cpu.views, [65, 66], 0, true);

    const first = cpu.runCycles(100, true);
    expect(first.pasteNeedsRefill).toBe(true);
    expect(first.fault).toBeNull();
    // Stops right on the 3rd `D=M` (PC 9) before touching R2 or reading live key 99.
    expect(cpu.regPc).toBe(9);
    expect(first.cyclesExecuted).toBe(9);
    expect(cpu.cycles).toBe(9n);
    expect(cpu.views.ram[0]).toBe(65);
    expect(cpu.views.ram[1]).toBe(66);
    expect(cpu.views.ram[2]).toBe(0);
    expect(cpu.views.hitCounters[9]).toBe(0);

    // Supply final chunk and resume; R2 receives 67 and R3 sees live key 99 afterwards.
    enqueuePasteSlice(cpu.views, [67], 0, false);
    const second = cpu.runCycles(7, true);
    expect(second.pasteNeedsRefill).toBeUndefined();
    expect(second.fault).toBeNull();
    expect(cpu.views.ram[2]).toBe(67);
    expect(cpu.views.ram[3]).toBe(99);
    expect(cpu.views.hitCounters[9]).toBe(1);
    expect(cpu.cycles).toBe(16n);
    expect(isPasteActive(cpu.views)).toBe(false);
  });

  it('aligns IGNORE mode OOB and VRAM writes across runFastIgnore, COUNT_VRAM_WRITES, and HARDWARE_ALU', () => {
    // Tests constant OOB (25000), KBD (24576), dynamic negative (-1 -> 65535), and VRAM (16384).
    const rom = assembleHackAsm(`
      @77
      D=A
      @25000
      M=D
      @88
      D=A
      @24576
      M=D
      @R0
      A=M
      M=D
      @16384
      M=D
      @25000
      D=M
      @R1
      M=D
      @R0
      A=M
      D=M
      @R2
      M=D
    `);

    const runWithFlags = (telemetry: number, features: number): HackInterpreter => {
      const cpu = makeCpu();
      cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
      cpu.views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
      cpu.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = features;
      cpu.loadRom(rom.instructions);
      cpu.views.ram[0] = -1;
      const res = cpu.runCycles(rom.instructions.length);
      expect(res.fault).toBeNull();
      return cpu;
    };

    const fast = runWithFlags(0, 0);
    expect(fast.views.ram[25000]).toBe(77);
    expect(fast.views.ram[65535]).toBe(88);
    expect(fast.views.ram[16384]).toBe(88);
    const vramChecked = runWithFlags(TelemetryFlag.COUNT_VRAM_WRITES, 0);
    const hwChecked = runWithFlags(TelemetryFlag.COUNT_VRAM_WRITES, CpuFeatureFlag.HARDWARE_ALU);

    for (const checked of [vramChecked, hwChecked]) {
      expect(checked.views.ram[25000]).toBe(fast.views.ram[25000]);
      expect(checked.views.ram[65535]).toBe(fast.views.ram[65535]);
      expect(checked.views.ram[16384]).toBe(fast.views.ram[16384]);
      expect(checked.views.ram[1]).toBe(77);
      expect(checked.views.ram[2]).toBe(88);
      // Only the write to 16384 (VRAM) is counted; OOB writes (25000, 24576, 65535) are excluded.
      expect(checked.vramWrites).toBe(1n);
    }
  });

  it('executes built-in demos and counts VRAM writes accurately when telemetry is enabled', () => {
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = TelemetryFlag.COUNT_VRAM_WRITES;
    const wave = assembleHackAsm(getBuiltinDemo('screen-wave').source);
    cpu.loadRom(wave.instructions);
    cpu.runCycles(5000);
    expect(cpu.vramWrites).toBeGreaterThan(0n);

    const stackDemo = assembleHackAsm(getBuiltinDemo('stack-call').source);
    cpu.loadRom(stackDemo.instructions);
    cpu.runCycles(2000);
    expect(cpu.views.ram[1]).toBeGreaterThan(100);
    expect(cpu.views.ram[0]).toBeGreaterThanOrEqual(256);
    expect(cpu.views.ram[0]).toBeLessThanOrEqual(258);
  });

  it('executes all local roms/* fixtures cleanly in IGNORE mode without faults', () => {
    const romsDir = path.resolve(process.cwd(), 'roms');
    if (!fs.existsSync(romsDir)) {
      return;
    }
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

    for (const file of fs.readdirSync(romsDir)) {
      const full = path.join(romsDir, file);
      if (file.endsWith('.asm')) {
        const rom = assembleHackAsm(fs.readFileSync(full, 'utf8'), file);
        cpu.loadRom(rom.instructions);
        const res = cpu.runCycles(50_000);
        expect(res.fault).toBeNull();
        expect(cpu.cycles).toBe(50_000n);
      } else if (file.endsWith('.hack')) {
        const rom = parseHackBinary(fs.readFileSync(full, 'utf8'), file);
        cpu.loadRom(rom.instructions);
        const res = cpu.runCycles(50_000);
        expect(res.fault).toBeNull();
        expect(cpu.cycles).toBe(50_000n);
      }
    }
  });

  it('supports CLEAR, KEEP, and RANDOM resets with deterministic seeding and KBD/OOB safety', () => {
    const cpu = makeCpu();
    const rom = assembleHackAsm('@1\nD=A\n@0\n0;JMP');
    cpu.loadRom(rom.instructions);
    cpu.views.input[InputIndex.KBD_KEYCODE] = 65;

    cpu.views.ram[10] = 1234;
    cpu.views.ram[20000] = -4321;
    cpu.views.ram[25000] = 999;
    cpu.regA = 7;
    cpu.regD = 8;
    cpu.regPc = 9;
    cpu.cycles = 55n;

    // KEEP preserves free RAM while clearing registers/cycles and syncing KBD.
    cpu.reset(ResetRamMode.KEEP);
    expect(cpu.regA).toBe(0);
    expect(cpu.regD).toBe(0);
    expect(cpu.regPc).toBe(0);
    expect(cpu.cycles).toBe(0n);
    expect(cpu.views.ram[10]).toBe(1234);
    expect(cpu.views.ram[20000]).toBe(-4321);
    expect(cpu.views.ram[24576]).toBe(65);

    // CLEAR zeroes all RAM/VRAM/OOB and re-syncs KBD.
    cpu.reset(ResetRamMode.CLEAR);
    expect(cpu.views.ram[10]).toBe(0);
    expect(cpu.views.ram[20000]).toBe(0);
    expect(cpu.views.ram[25000]).toBe(0);
    expect(cpu.views.ram[24576]).toBe(65);

    // RANDOM is deterministic for a fixed seed, zeroes trailing OOB padding, and refreshes KBD.
    cpu.views.ram[25000] = 777;
    cpu.reset(ResetRamMode.RANDOM, 0x12345678);
    const sample1 = Array.from(cpu.views.ram.subarray(0, 64));
    expect(sample1.some((v) => v !== 0)).toBe(true);
    expect(cpu.views.ram[25000]).toBe(0);
    expect(cpu.views.ram[24576]).toBe(65);

    cpu.reset(ResetRamMode.RANDOM, 0x12345678);
    expect(Array.from(cpu.views.ram.subarray(0, 64))).toEqual(sample1);

    cpu.reset(ResetRamMode.RANDOM, 0x87654321);
    expect(Array.from(cpu.views.ram.subarray(0, 64))).not.toEqual(sample1);

    // Direct fillRandomRam handles zero seed cleanly via non-zero state guard.
    const zeroSeedBuf = new Int16Array(25000);
    fillRandomRam(zeroSeedBuf, 0);
    expect(zeroSeedBuf.subarray(0, 64).some((v) => v !== 0)).toBe(true);
    expect(zeroSeedBuf[24577]).toBe(0);
  });

  it('always restores preloaded initialRam segments across CLEAR, KEEP, and RANDOM resets', () => {
    const cpu = makeCpu();
    const rom = assembleHackAsm('@0\n0;JMP');
    const sourceWords = Uint16Array.from([0x0100, 0xffff, 0x1234]);
    const segments: InitialRamSegment[] = [
      { startAddr: 16, words: sourceWords },
      // Segment spilling past KBD_ADDR (24576) must be clamped to [0..24575].
      { startAddr: 24575, words: Uint16Array.from([42, 999]) },
    ];
    cpu.loadRom(rom.instructions, segments);
    // Mutating caller's buffer must not affect defensive copy inside interpreter.
    sourceWords[0] = 0;

    // Initial load applies preloaded segments cleanly.
    expect(cpu.views.ram[16]).toBe(256);
    expect(cpu.views.ram[17]).toBe(-1);
    expect(cpu.views.ram[18]).toBe(0x1234);
    expect(cpu.views.ram[24575]).toBe(42);
    expect(cpu.views.ram[24576]).toBe(0);

    // Mutate both preloaded and free RAM, then test KEEP, CLEAR, and RANDOM.
    for (const mode of [ResetRamMode.KEEP, ResetRamMode.CLEAR, ResetRamMode.RANDOM]) {
      cpu.views.ram[16] = 9999;
      cpu.views.ram[17] = 8888;
      cpu.views.ram[200] = 555;
      cpu.views.input[InputIndex.KBD_KEYCODE] = 66;
      cpu.reset(mode, 0xabcdef01);

      expect(cpu.views.ram[16]).toBe(256);
      expect(cpu.views.ram[17]).toBe(-1);
      expect(cpu.views.ram[18]).toBe(0x1234);
      expect(cpu.views.ram[24575]).toBe(42);
      expect(cpu.views.ram[24576]).toBe(66);

      if (mode === ResetRamMode.KEEP) {
        expect(cpu.views.ram[200]).toBe(555);
      } else if (mode === ResetRamMode.CLEAR) {
        expect(cpu.views.ram[200]).toBe(0);
      }
    }
  });

  it('evaluates all 8 jump conditions across signed 16-bit boundary values in fast and checked paths', () => {
    const boundaryValues = [-32768, -1, 0, 1, 32767] as const;
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN] as const) {
      for (let jmp = 0; jmp <= 7; jmp++) {
        // C-instruction: comp=D (001100), dest=none (000), jump=jmp.
        const cInstr = 0b111_0_001100_000_000 | jmp;
        const rom = Uint16Array.from([cInstr]);
        for (const val of boundaryValues) {
          const cpu = makeCpu();
          cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
          cpu.loadRom(rom);
          cpu.regA = 42;
          cpu.regD = val;
          cpu.regPc = 0;

          const res = cpu.runCycles(1, false);
          expect(res.fault).toBeNull();
          expect(res.cyclesExecuted).toBe(1);

          const shouldJump =
            ((jmp & 0b001) !== 0 && val > 0) ||
            ((jmp & 0b010) !== 0 && val === 0) ||
            ((jmp & 0b100) !== 0 && val < 0);
          expect(cpu.regPc, `mode=${mode} jmp=${jmp} val=${val}`).toBe(shouldJump ? 42 : 1);
        }
      }
    }
  });

  it('records deduplicated warning log entries for all 4 fault codes in WARN mode and clears on reset', () => {
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
    // PC 0: @24577; 1: D=M (read); 2: M=1 (write); 3: raw D=!(D&A) (opcode); 4: @32767; 5: 0;JMP (PC)
    const illegalOpc = 0xe000 | (0x01 << 6) | 0x0010;
    const rom = Uint16Array.from([24577, 0xfc10, 0xe3e8, illegalOpc, 32767, 0xea87]);
    cpu.loadRom(rom);

    const res = cpu.runCycles(8, false);
    expect(res.fault).toBeNull();
    const log = readWarningLog(cpu.views);
    // Cycles: 0(@24577), 1(read), 2(write), 3(opcode), 4(@32767), 5(jump->32767), 6(oob PC 32767->0), 7(@24577)
    expect(cpu.warningCount).toBe(4);
    expect(log.entries).toEqual([
      { code: ErrorCode.ILLEGAL_RAM_READ, pc: 1, addr: 24577, count: 1 },
      { code: ErrorCode.ILLEGAL_RAM_WRITE, pc: 2, addr: 24577, count: 1 },
      { code: ErrorCode.ILLEGAL_OPCODE, pc: 3, addr: illegalOpc, count: 1 },
      { code: ErrorCode.ILLEGAL_PC, pc: 32767, addr: 32767, count: 1 },
    ]);

    cpu.reset(ResetRamMode.CLEAR);
    expect(cpu.warningCount).toBe(0);
    expect(readWarningLog(cpu.views).entries).toEqual([]);
  });

  it('saturates StatusIndex.WARNING_COUNT at Int32 max without wrapping negative', () => {
    const cpu = makeCpu();
    cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
    const rom = Uint16Array.from([24577, 0xfc10]); // @24577; D=M
    cpu.loadRom(rom);
    cpu.warningCount = 0x7ffffffe;

    cpu.runCycles(2, false);
    expect(cpu.warningCount).toBe(0x7fffffff);
    expect(cpu.views.status[StatusIndex.WARNING_COUNT]).toBe(0x7fffffff);

    // Executing another warning keeps shared Int32 status saturated instead of wrapping negative.
    cpu.regPc = 0;
    cpu.runCycles(2, false);
    expect(cpu.views.status[StatusIndex.WARNING_COUNT]).toBe(0x7fffffff);
  });

  it('enforces high-bit (A > 32767) jump checks in WARN/STOP unless ALLOW_HIGH_BIT_JUMP is set', () => {
    // PC 0: D=0; PC 1: A=-1; PC 2: D;JGT (untaken); PC 3: @32767; PC 4: A=!A (0x8000); PC 5: 0;JMP (-> 0)
    const takenRom = assembleHackAsm(`
      D=0
      A=-1
      D;JGT
      @32767
      A=!A
      0;JMP
    `);

    for (const mode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      for (const allow of [false, true] as const) {
        const cpu = makeCpu();
        cpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
        cpu.views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = allow
          ? CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP
          : 0;
        cpu.loadRom(takenRom.instructions);

        const res = cpu.runCycles(6, false);
        if (mode === IllegalAccessMode.STOP && !allow) {
          expect(res.fault).toEqual({ code: ErrorCode.ILLEGAL_PC, pc: 5, address: 0x8000 });
          expect(res.cyclesExecuted).toBe(5);
          expect(cpu.regPc).toBe(5);
          expect(cpu.regA).toBe(-32768);
        } else {
          expect(res.fault).toBeNull();
          expect(res.cyclesExecuted).toBe(6);
          expect(cpu.regPc).toBe(0);
          expect(cpu.warningCount).toBe(mode === IllegalAccessMode.WARN && !allow ? 1 : 0);
          if (mode === IllegalAccessMode.WARN && !allow) {
            expect(readWarningLog(cpu.views).entries).toEqual([
              { code: ErrorCode.ILLEGAL_PC, pc: 5, addr: 0x8000, count: 1 },
            ]);
          }
        }
      }
    }

    // Atomic pre-jump state on AD=D+1;JGT when A = 0x8002 (-32766) and D = 5.
    const atomicRom = assembleHackAsm(`
      @5
      D=A
      @32765
      A=!A
      AD=D+1;JGT
    `);
    const atomicCpu = makeCpu();
    atomicCpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    atomicCpu.loadRom(atomicRom.instructions);
    const atomicRes = atomicCpu.runCycles(10, false);
    expect(atomicRes.fault).toEqual({ code: ErrorCode.ILLEGAL_PC, pc: 4, address: 0x8002 });
    expect(atomicRes.cyclesExecuted).toBe(4);
    expect(atomicCpu.regPc).toBe(4);
    expect(atomicCpu.regA).toBe(-32766);
    expect(atomicCpu.regD).toBe(5);

    // M=D;JMP with A = 0x8000 must report ILLEGAL_RAM_WRITE before ILLEGAL_PC.
    const memPrecedenceRom = assembleHackAsm(`
      @32767
      A=!A
      M=D;JMP
    `);
    const memCpu = makeCpu();
    memCpu.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    memCpu.loadRom(memPrecedenceRom.instructions);
    const memRes = memCpu.runCycles(10, false);
    expect(memRes.fault).toEqual({ code: ErrorCode.ILLEGAL_RAM_WRITE, pc: 2, address: -32768 });
  });

  it('supports opt-in exact first-pass allowFastHalt without affecting default exact-budget runs', () => {
    // 1-instruction self-jump: PC=0 (@1), PC=1 (0;JMP).
    const selfJumpRom = assembleHackAsm(`
      @1
      0;JMP
    `);
    const cpuDefault = makeCpu();
    cpuDefault.loadRom(selfJumpRom.instructions);
    const defaultRes = cpuDefault.runCycles(50, false);
    expect(defaultRes).toEqual({ cyclesExecuted: 50, fault: null });

    const cpuFastSelf = makeCpu();
    cpuFastSelf.loadRom(selfJumpRom.instructions);
    const fastSelfRes = cpuFastSelf.runCycles(50, false, true);
    expect(fastSelfRes).toEqual({ cyclesExecuted: 2, fault: null, suspectHalt: true });
    expect(cpuFastSelf.regPc).toBe(1);
    expect(cpuFastSelf.regA).toBe(1);
    expect(cpuFastSelf.cycles).toBe(2n);

    // 2-instruction @HALT; 0;JMP after warmup, including a slice boundary between @HALT and 0;JMP.
    const twoInstrRom = assembleHackAsm(`
      @42
      D=A
      (HALT)
      @HALT
      0;JMP
    `);
    const cpuFastTwo = makeCpu();
    cpuFastTwo.loadRom(twoInstrRom.instructions);
    const fastTwoRes = cpuFastTwo.runCycles(50, false, true);
    expect(fastTwoRes).toEqual({ cyclesExecuted: 4, fault: null, suspectHalt: true });
    expect(cpuFastTwo.regPc).toBe(2);
    expect(cpuFastTwo.regA).toBe(2);
    expect(cpuFastTwo.regD).toBe(42);
    expect(cpuFastTwo.cycles).toBe(4n);

    const cpuSliced = makeCpu();
    cpuSliced.loadRom(twoInstrRom.instructions);
    expect(cpuSliced.runCycles(3, false, true)).toEqual({ cyclesExecuted: 3, fault: null });
    expect(cpuSliced.regPc).toBe(3);
    expect(cpuSliced.runCycles(50, false, true)).toEqual({
      cyclesExecuted: 1,
      fault: null,
      suspectHalt: true,
    });
    expect(cpuSliced.regPc).toBe(2);
    expect(cpuSliced.regA).toBe(2);
    expect(cpuSliced.cycles).toBe(4n);

    // Checked path (WARN + hit counting) preserves exact first-pass halt cycle.
    const cpuChecked = makeCpu();
    cpuChecked.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
    cpuChecked.loadRom(twoInstrRom.instructions);
    const checkedRes = cpuChecked.runCycles(50, true, true);
    expect(checkedRes).toEqual({ cyclesExecuted: 4, fault: null, suspectHalt: true });
    expect(cpuChecked.regPc).toBe(2);
    expect(cpuChecked.cycles).toBe(4n);

    // True non-halt loops (counter increment & keyboard wait) must not trigger suspectHalt.
    const counterLoopRom = assembleHackAsm(`
      (LOOP)
      @16
      M=M+1
      @LOOP
      0;JMP
    `);
    const cpuCounter = makeCpu();
    cpuCounter.loadRom(counterLoopRom.instructions);
    expect(cpuCounter.runCycles(50, false, true).suspectHalt).toBeUndefined();

    const kbdWaitRom = assembleHackAsm(`
      (WAIT)
      @24576
      D=M
      @WAIT
      D;JEQ
    `);
    const cpuKbd = makeCpu();
    cpuKbd.loadRom(kbdWaitRom.instructions);
    expect(cpuKbd.runCycles(50, false, true).suspectHalt).toBeUndefined();

    // Multi-instruction Jack-style Sys.halt loop (period = 10) halts on exact first pass
    // and halts cleanly again after reset().
    const jackHaltRom = assembleHackAsm(`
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
    const cpuJack = makeCpu();
    cpuJack.loadRom(jackHaltRom.instructions);
    const jackRes1 = cpuJack.runCycles(100, false, true);
    expect(jackRes1).toEqual({ cyclesExecuted: 14, fault: null, suspectHalt: true });
    expect(cpuJack.regPc).toBe(4);
    cpuJack.reset(true);
    const jackRes2 = cpuJack.runCycles(100, false, true);
    expect(jackRes2).toEqual({ cyclesExecuted: 14, fault: null, suspectHalt: true });
    expect(cpuJack.regPc).toBe(4);

    // STOP-mode illegal opcode and high-bit jump faults take precedence over suspectHalt.
    const stopOpcodeRom = Uint16Array.from([
      0b0000000000000001, // @1
      0b111_0_000001_000_111, // undocumented comp=0b000001;JMP (no dest, no mem read)
    ]);
    const cpuStopOpcode = makeCpu();
    cpuStopOpcode.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    cpuStopOpcode.loadRom(stopOpcodeRom);
    const stopOpcodeRes = cpuStopOpcode.runCycles(10, false, true);
    expect(stopOpcodeRes.fault?.code).toBe(ErrorCode.ILLEGAL_OPCODE);
    expect(stopOpcodeRes.suspectHalt).toBeUndefined();

    const stopHighBitRom = assembleHackAsm(`
      @32767
      A=!A
      0;JMP
    `);
    const cpuStopHighBit = makeCpu();
    cpuStopHighBit.views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    cpuStopHighBit.loadRom(stopHighBitRom.instructions);
    const stopHighBitRes = cpuStopHighBit.runCycles(10, false, true);
    expect(stopHighBitRes.fault).toEqual({ code: ErrorCode.ILLEGAL_PC, pc: 2, address: 0x8000 });
    expect(stopHighBitRes.suspectHalt).toBeUndefined();
  });
});
