/**
 * Purpose: Cycle- and bit-exact Reference Hack Interpreter executing directly against
 * SharedMemoryViews using hardware-exact ordered C-instruction updates (alu -> PC -> M -> A -> D).
 * Public API: HackInterpreter, InterpreterFault, StepRunResult, fillRandomRam().
 * Usage: const cpu = new HackInterpreter(views); cpu.loadRom(rom.instructions); cpu.runCycles(1000);
 */

import {
  isPasteActive,
  loadInt32,
  PASTE_POP_WAIT_REFILL,
  tryPopPasteKey,
} from '../../engine/memory/controlProtocol.js';
import { clearWarningLog, recordWarningEvent } from '../../engine/memory/warningLog.js';
import type { MmioBus } from '../../engine/plugins/mmioBus.js';
import { MMIO_UNMAPPED, MmioWriteResult } from '../../engine/plugins/types.js';
import { probeHaltLoop } from '../../engine/runtime/haltDetector.js';
import {
  CpuFeatureFlag,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  InputIndex,
  MAX_ROM_WORDS,
  ResetRamMode,
  StatusIndex,
  TelemetryFlag,
  type ErrorCodeValue,
  type IllegalAccessModeValue,
  type ResetRamModeValue,
  type SharedMemoryViews,
} from '../../engine/memory/memoryLayout.js';
import {
  computeHardwareAluSigned16,
  HACK_ALU_CTRL_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_A,
  HACK_DEST_D,
  HACK_DEST_M,
  HACK_DEST_MASK,
  HACK_INSTR_C_BIT,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_MASK,
  HACK_KBD_ADDR,
  HACK_VRAM_END,
  HACK_VRAM_START,
  isStandardAluControl,
} from './isa.js';
import type { InitialRamSegment } from './loader.js';

const PURE_UNCOND_JUMP_MASK = HACK_INSTR_MEM_READ_BIT | HACK_DEST_MASK | HACK_JUMP_MASK;
const FAST_HALT_PROBE_MAX_STEPS = 256;

/**
 * Fills addressable Hack RAM and screen memory (`0..HACK_KBD_ADDR-1`) with pseudorandom
 * signed 16-bit values using xorshift32 and zeroes trailing padded words past the keyboard register.
 */
export function fillRandomRam(ram: Int16Array, seed?: number): void {
  let state: number;
  if (seed !== undefined) {
    state = seed >>> 0;
  } else {
    const cryptoObj = (
      globalThis as { crypto?: { getRandomValues?: (arr: Uint32Array) => Uint32Array } }
    ).crypto;
    if (cryptoObj && typeof cryptoObj.getRandomValues === 'function') {
      const buf = new Uint32Array(1);
      cryptoObj.getRandomValues(buf);
      state = buf[0] ?? 0;
    } else {
      state = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
    }
  }
  if (state === 0) {
    state = 0x9e3779b9;
  }

  for (let i = 0; i < HACK_KBD_ADDR; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    ram[i] = (state << 16) >> 16;
  }
  if (ram.length > HACK_KBD_ADDR + 1) {
    ram.fill(0, HACK_KBD_ADDR + 1);
  }
}

/** Fault metadata captured when an illegal access stops execution. */
export interface InterpreterFault {
  readonly code: ErrorCodeValue;
  readonly pc: number;
  readonly address: number;
}

/** Result returned by `runCycles`. */
export interface StepRunResult {
  readonly cyclesExecuted: number;
  readonly fault: InterpreterFault | null;
  readonly suspectHalt?: boolean;
  readonly pasteNeedsRefill?: boolean;
}

/**
 * Hardware-exact Nand2Tetris Hack interpreter backed by `SharedMemoryViews`.
 */
export class HackInterpreter {
  readonly views: SharedMemoryViews;

  regA = 0;
  regD = 0;
  regPc = 0;
  cycles = 0n;
  vramWrites = 0n;
  romLength = 0;
  warningCount = 0;
  lastFault: InterpreterFault | null = null;
  private initialRamSegments: InitialRamSegment[] = [];
  private mmioBus: MmioBus | null = null;
  private readonly seenBackEdge = new Uint8Array(MAX_ROM_WORDS);

  /**
   * Constructs an interpreter bound to an existing `SharedMemoryViews` instance.
   */
  constructor(views: SharedMemoryViews, mmioBus?: MmioBus | null) {
    this.views = views;
    this.mmioBus = mmioBus ?? null;
  }

  /** Attaches or detaches the live MMIO plugin dispatch bus. */
  setMmioBus(bus: MmioBus | null): void {
    this.mmioBus = bus;
  }

  /**
   * Stores a defensive copy of preloaded RAM initialization segments that are re-applied on every
   * reset mode (`KEEP`, `CLEAR`, and `RANDOM`).
   */
  setInitialRamSegments(segments?: readonly InitialRamSegment[]): void {
    if (!segments || segments.length === 0) {
      this.initialRamSegments = [];
      return;
    }
    this.initialRamSegments = segments.map((seg) => ({
      startAddr: seg.startAddr | 0,
      words: new Uint16Array(seg.words),
    }));
  }

  private applyInitialRamSegments(): void {
    const ram = this.views.ram;
    for (const seg of this.initialRamSegments) {
      const start = seg.startAddr;
      const words = seg.words;
      for (let i = 0; i < words.length; i++) {
        const addr = start + i;
        if (addr >= 0 && addr < HACK_KBD_ADDR) {
          ram[addr] = ((words[i] ?? 0) << 16) >> 16;
        }
      }
    }
  }

  /**
   * Loads `instructions` into shared ROM (`0..32767`), zeroes trailing ROM words, stores any
   * preloaded RAM segments, and performs a full `CLEAR` reset.
   */
  loadRom(instructions: Uint16Array, initialRam?: readonly InitialRamSegment[]): void {
    const len = Math.min(instructions.length, MAX_ROM_WORDS);
    this.views.rom.set(instructions.subarray(0, len), 0);
    if (len < MAX_ROM_WORDS) {
      this.views.rom.fill(0, len);
    }
    this.romLength = len;
    this.seenBackEdge.fill(0);
    this.views.status[StatusIndex.TOTAL_ROM_WORDS] = len;
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = 0;
    this.setInitialRamSegments(initialRam);
    this.reset(ResetRamMode.CLEAR);
  }

  /**
   * Resets CPU registers, cycle counters, hit counters, and fault state, applies the free-RAM mode
   * (`KEEP`, `CLEAR`, or `RANDOM`), and always re-applies any preloaded RAM segments.
   */
  reset(mode: boolean | ResetRamModeValue = ResetRamMode.KEEP, randomSeed?: number): void {
    const resetMode: ResetRamModeValue =
      typeof mode === 'boolean' ? (mode ? ResetRamMode.CLEAR : ResetRamMode.KEEP) : mode;
    this.regA = 0;
    this.regD = 0;
    this.regPc = 0;
    this.cycles = 0n;
    this.vramWrites = 0n;
    this.warningCount = 0;
    this.lastFault = null;
    this.seenBackEdge.fill(0);
    this.views.hitCounters.fill(0);
    this.views.status[StatusIndex.ERROR_CODE] = ErrorCode.NONE;
    this.views.status[StatusIndex.ERROR_PC] = 0;
    this.views.status[StatusIndex.ERROR_ADDR] = 0;
    this.views.status[StatusIndex.WARNING_COUNT] = 0;
    clearWarningLog(this.views);
    if (resetMode === ResetRamMode.CLEAR) {
      this.views.ram.fill(0);
    } else if (resetMode === ResetRamMode.RANDOM) {
      fillRandomRam(this.views.ram, randomSeed);
    }
    this.applyInitialRamSegments();
    this.mmioBus?.resetAll();
    this.syncKeyboardRegister();
  }

  /**
   * Refreshes `RAM[24576]` from the host `KBD_KEYCODE` word when no paste is active.
   */
  syncKeyboardRegister(): void {
    if (!isPasteActive(this.views)) {
      this.views.ram[HACK_KBD_ADDR] =
        loadInt32(this.views.input, InputIndex.KBD_KEYCODE, this.views.isShared) & 0xffff;
    }
  }

  /**
   * Side-effect-free inspection of `RAM[A]` for UI/debugger display (never pops from paste FIFO).
   */
  inspectM(): { readonly value: number; readonly valid: boolean } {
    const a = this.regA;
    if (a < 0) {
      return { value: 0, valid: false };
    }
    if (a > HACK_KBD_ADDR) {
      if (this.mmioBus?.isActive()) {
        const peek = this.mmioBus.inspect(a);
        if (peek.handled) {
          return { value: peek.value, valid: true };
        }
      }
      return { value: 0, valid: false };
    }
    if (a === HACK_KBD_ADDR) {
      return { value: (this.views.input[InputIndex.KBD_KEYCODE] ?? 0) & 0xffff, valid: true };
    }
    return { value: this.views.ram[a] ?? 0, valid: true };
  }

  /**
   * Executes a single instruction cycle using the full checked interpreter path.
   */
  stepOne(): InterpreterFault | null {
    const res = this.runCycles(1, false);
    return res.fault;
  }

  /**
   * Executes up to `budget` cycles, choosing the zero-overhead fast loop when safe or the
   * checked loop when bounds checking, telemetry, profiler hit counting, hardware ALU, or paste is active.
   * When `allowFastHalt` is true, catches first-pass static/periodic halt loops (1-instruction
   * `0;JMP`, 2-instruction `@HALT; 0;JMP`, and multi-instruction loops such as Jack `Sys.halt`)
   * via first-seen back-edge probing (disabled by default for zero overhead in tests, benchmarks,
   * and exact-budget runs).
   */
  runCycles(budget: number, recordHits = false, allowFastHalt = false): StepRunResult {
    if (budget <= 0) {
      return { cyclesExecuted: 0, fault: null };
    }

    const ctrl = this.views.ctrl;
    const illegalAccessMode = (ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] ??
      IllegalAccessMode.IGNORE) as IllegalAccessModeValue;
    const telemetryFlags = ctrl[CtrlIndex.TELEMETRY_FLAGS] ?? 0;
    const featureFlags = ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0;
    const countVramWrites = (telemetryFlags & TelemetryFlag.COUNT_VRAM_WRITES) !== 0;
    const hardwareAlu = (featureFlags & CpuFeatureFlag.HARDWARE_ALU) !== 0;
    const allowHighBitJump = (featureFlags & CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP) !== 0;
    const pasteActive = isPasteActive(this.views);
    const activeBus = this.mmioBus?.isActive() ? this.mmioBus : null;

    if (
      illegalAccessMode === IllegalAccessMode.IGNORE &&
      !countVramWrites &&
      !hardwareAlu &&
      !pasteActive &&
      !recordHits &&
      activeBus === null
    ) {
      return this.runFastIgnore(budget, allowFastHalt);
    }

    return this.runChecked(
      budget,
      illegalAccessMode,
      countVramWrites,
      hardwareAlu,
      allowHighBitJump,
      recordHits,
      pasteActive,
      activeBus,
      allowFastHalt,
    );
  }

  private runFastIgnore(budget: number, allowFastHalt: boolean): StepRunResult {
    const rom = this.views.rom;
    const ram = this.views.ram;
    const romLength = this.romLength;
    const seenBackEdge = this.seenBackEdge;

    let a = this.regA;
    let d = this.regD;
    let pc = this.regPc;
    let remaining = budget;

    while (remaining > 0) {
      const instr = pc < romLength ? (rom[pc] ?? 0) : 0;
      if ((instr & HACK_INSTR_C_BIT) === 0) {
        a = instr;
        pc = (pc + 1) & 0x7fff;
      } else {
        let y = a;
        if ((instr & HACK_INSTR_MEM_READ_BIT) !== 0) {
          y = ram[a & 0xffff] ?? 0;
        }

        let alu: number;
        switch ((instr >>> 6) & 0x3f) {
          case 0b000000:
            alu = d & y;
            break;
          case 0b000010:
            alu = ((d + y) << 16) >> 16;
            break;
          case 0b000111:
            alu = ((y - d) << 16) >> 16;
            break;
          case 0b001100:
            alu = d;
            break;
          case 0b001101:
            alu = ~d;
            break;
          case 0b001110:
            alu = ((d - 1) << 16) >> 16;
            break;
          case 0b001111:
            alu = (-d << 16) >> 16;
            break;
          case 0b010101:
            alu = d | y;
            break;
          case 0b010011:
            alu = ((d - y) << 16) >> 16;
            break;
          case 0b011111:
            alu = ((d + 1) << 16) >> 16;
            break;
          case 0b101010:
            alu = 0;
            break;
          case 0b110000:
            alu = y;
            break;
          case 0b110001:
            alu = ~y;
            break;
          case 0b110010:
            alu = ((y - 1) << 16) >> 16;
            break;
          case 0b110011:
            alu = (-y << 16) >> 16;
            break;
          case 0b110111:
            alu = ((y + 1) << 16) >> 16;
            break;
          case 0b111010:
            alu = -1;
            break;
          case 0b111111:
            alu = 1;
            break;
          default:
            alu = 0;
            break;
        }

        // Ordered state commit: PC (using current A) -> M -> A -> D.
        // Branchless 1-hot Hack jump mask (4=LT, 2=EQ, 1=GT); uses `(0 - alu)` and signed `>> 31`
        // to stay pure signed Int32 without JS `-0.0` or Uint32 deopts.
        const condBit = (2 - ((alu >> 31) << 1) + ((0 - alu) >> 31)) | 0;
        const prevPc = pc;
        const jumpTaken = (instr & condBit) !== 0;
        pc = jumpTaken ? a & 0x7fff : (pc + 1) & 0x7fff;

        if ((instr & HACK_DEST_M) !== 0) {
          ram[a & 0xffff] = alu;
        }
        if ((instr & HACK_DEST_A) !== 0) {
          a = (alu << 16) >> 16;
        }
        if ((instr & HACK_DEST_D) !== 0) {
          d = (alu << 16) >> 16;
        }
        if (allowFastHalt && jumpTaken && pc <= prevPc) {
          if (seenBackEdge[prevPc] === 0) {
            if (
              probeHaltLoop(
                this.views,
                romLength,
                a,
                d,
                pc,
                FAST_HALT_PROBE_MAX_STEPS,
                this.mmioBus,
              ).halted
            ) {
              const executed = budget - remaining + 1;
              this.regA = a;
              this.regD = d;
              this.regPc = pc;
              this.cycles += BigInt(executed);
              this.syncKeyboardRegister();
              return { cyclesExecuted: executed, fault: null, suspectHalt: true };
            }
            seenBackEdge[prevPc] = 1;
          } else if (pc === prevPc && (instr & PURE_UNCOND_JUMP_MASK) === HACK_JUMP_MASK) {
            const executed = budget - remaining + 1;
            this.regA = a;
            this.regD = d;
            this.regPc = pc;
            this.cycles += BigInt(executed);
            this.syncKeyboardRegister();
            return { cyclesExecuted: executed, fault: null, suspectHalt: true };
          }
        }
      }
      remaining--;
    }

    this.regA = a;
    this.regD = d;
    this.regPc = pc;
    this.cycles += BigInt(budget);
    // Re-sync KBD register in case stray guest writes touched 24576 in IGNORE mode.
    this.syncKeyboardRegister();
    return { cyclesExecuted: budget, fault: null };
  }

  private recordWarning(code: ErrorCodeValue, pc: number, addr: number): void {
    this.warningCount++;
    this.views.status[StatusIndex.WARNING_COUNT] =
      this.warningCount >= 0x7fffffff ? 0x7fffffff : this.warningCount;
    recordWarningEvent(this.views, code, pc, addr);
  }

  private raiseStopFault(code: ErrorCodeValue, pc: number, address: number): InterpreterFault {
    const fault: InterpreterFault = { code, pc, address };
    this.lastFault = fault;
    this.views.status[StatusIndex.ERROR_CODE] = code;
    this.views.status[StatusIndex.ERROR_PC] = pc;
    this.views.status[StatusIndex.ERROR_ADDR] = address;
    return fault;
  }

  private runChecked(
    budget: number,
    illegalAccessMode: IllegalAccessModeValue,
    countVramWrites: boolean,
    hardwareAlu: boolean,
    allowHighBitJump: boolean,
    recordHits: boolean,
    initialPasteActive: boolean,
    mmioBus: MmioBus | null,
    allowFastHalt: boolean,
  ): StepRunResult {
    const rom = this.views.rom;
    const ram = this.views.ram;
    const hitCounters = this.views.hitCounters;
    const romLength = this.romLength;
    const seenBackEdge = this.seenBackEdge;
    const checkHighBitJump = illegalAccessMode !== IllegalAccessMode.IGNORE && !allowHighBitJump;

    let a = this.regA;
    let d = this.regD;
    let pc = this.regPc;
    let executed = 0;
    let localVramWrites = 0;
    let pasteActive = initialPasteActive;

    while (executed < budget) {
      let instr = 0;
      if (pc >= romLength) {
        if (illegalAccessMode === IllegalAccessMode.STOP) {
          this.regA = a;
          this.regD = d;
          this.regPc = pc;
          this.cycles += BigInt(executed);
          this.vramWrites += BigInt(localVramWrites);
          return {
            cyclesExecuted: executed,
            fault: this.raiseStopFault(ErrorCode.ILLEGAL_PC, pc, pc),
          };
        }
        if (illegalAccessMode === IllegalAccessMode.WARN) {
          this.recordWarning(ErrorCode.ILLEGAL_PC, pc, pc);
        }
      } else {
        instr = rom[pc] ?? 0;
      }

      if (recordHits) {
        hitCounters[pc] = ((hitCounters[pc] ?? 0) + 1) >>> 0;
      }

      if ((instr & HACK_INSTR_C_BIT) === 0) {
        a = instr;
        pc = (pc + 1) & 0x7fff;
      } else {
        let y = a;
        if ((instr & HACK_INSTR_MEM_READ_BIT) !== 0) {
          if (a >>> 0 > HACK_KBD_ADDR) {
            const mmioVal = mmioBus !== null ? mmioBus.readFast(a) : MMIO_UNMAPPED;
            if (mmioVal !== MMIO_UNMAPPED) {
              y = mmioVal;
            } else {
              if (illegalAccessMode === IllegalAccessMode.STOP) {
                this.regA = a;
                this.regD = d;
                this.regPc = pc;
                this.cycles += BigInt(executed);
                this.vramWrites += BigInt(localVramWrites);
                return {
                  cyclesExecuted: executed,
                  fault: this.raiseStopFault(ErrorCode.ILLEGAL_RAM_READ, pc, a),
                };
              }
              if (illegalAccessMode === IllegalAccessMode.WARN) {
                this.recordWarning(ErrorCode.ILLEGAL_RAM_READ, pc, a);
              }
              y = ram[a & 0xffff] ?? 0;
            }
          } else if (a === HACK_KBD_ADDR && (pasteActive || isPasteActive(this.views))) {
            const pasted = tryPopPasteKey(this.views);
            if (pasted >= 0) {
              pasteActive = true;
              y = (pasted << 16) >> 16;
              ram[HACK_KBD_ADDR] = y;
            } else if (pasted === PASTE_POP_WAIT_REFILL) {
              if (recordHits) {
                hitCounters[pc] = ((hitCounters[pc] ?? 0) - 1) >>> 0;
              }
              this.regA = a;
              this.regD = d;
              this.regPc = pc;
              this.cycles += BigInt(executed);
              this.vramWrites += BigInt(localVramWrites);
              return { cyclesExecuted: executed, fault: null, pasteNeedsRefill: true };
            } else {
              pasteActive = false;
              this.syncKeyboardRegister();
              y = ram[HACK_KBD_ADDR] ?? 0;
            }
          } else {
            y = ram[a] ?? 0;
          }
        }

        const aluControl = (instr >>> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
        let alu: number;
        switch (aluControl) {
          case 0b000000:
            alu = d & y;
            break;
          case 0b000010:
            alu = ((d + y) << 16) >> 16;
            break;
          case 0b000111:
            alu = ((y - d) << 16) >> 16;
            break;
          case 0b001100:
            alu = d;
            break;
          case 0b001101:
            alu = ~d;
            break;
          case 0b001110:
            alu = ((d - 1) << 16) >> 16;
            break;
          case 0b001111:
            alu = (-d << 16) >> 16;
            break;
          case 0b010101:
            alu = d | y;
            break;
          case 0b010011:
            alu = ((d - y) << 16) >> 16;
            break;
          case 0b011111:
            alu = ((d + 1) << 16) >> 16;
            break;
          case 0b101010:
            alu = 0;
            break;
          case 0b110000:
            alu = y;
            break;
          case 0b110001:
            alu = ~y;
            break;
          case 0b110010:
            alu = ((y - 1) << 16) >> 16;
            break;
          case 0b110011:
            alu = (-y << 16) >> 16;
            break;
          case 0b110111:
            alu = ((y + 1) << 16) >> 16;
            break;
          case 0b111010:
            alu = -1;
            break;
          case 0b111111:
            alu = 1;
            break;
          default:
            if (hardwareAlu) {
              alu = computeHardwareAluSigned16(d, y, aluControl);
            } else if (illegalAccessMode === IllegalAccessMode.STOP) {
              this.regA = a;
              this.regD = d;
              this.regPc = pc;
              this.cycles += BigInt(executed);
              this.vramWrites += BigInt(localVramWrites);
              return {
                cyclesExecuted: executed,
                fault: this.raiseStopFault(ErrorCode.ILLEGAL_OPCODE, pc, instr),
              };
            } else {
              if (illegalAccessMode === IllegalAccessMode.WARN) {
                this.recordWarning(ErrorCode.ILLEGAL_OPCODE, pc, instr);
              }
              alu = 0;
            }
            break;
        }

        if ((instr & HACK_DEST_M) !== 0) {
          if (a >>> 0 >= HACK_KBD_ADDR) {
            const writeRes =
              mmioBus !== null && a >>> 0 > HACK_KBD_ADDR
                ? mmioBus.writeFast(a, alu)
                : MmioWriteResult.UNMAPPED;
            if (writeRes === MmioWriteResult.HANDLED) {
              // Plugin handled the MMIO write directly.
            } else if (illegalAccessMode === IllegalAccessMode.STOP) {
              this.regA = a;
              this.regD = d;
              this.regPc = pc;
              this.cycles += BigInt(executed);
              this.vramWrites += BigInt(localVramWrites);
              return {
                cyclesExecuted: executed,
                fault: this.raiseStopFault(ErrorCode.ILLEGAL_RAM_WRITE, pc, a),
              };
            } else if (illegalAccessMode === IllegalAccessMode.WARN) {
              this.recordWarning(ErrorCode.ILLEGAL_RAM_WRITE, pc, a);
            } else if (writeRes === MmioWriteResult.UNMAPPED) {
              ram[a & 0xffff] = alu;
            }
          } else {
            ram[a] = alu;
            if (countVramWrites && a >= HACK_VRAM_START && a <= HACK_VRAM_END) {
              localVramWrites++;
            }
          }
        }

        // Update PC (using current A) after M bounds check, then commit A -> D.
        // Branchless 1-hot Hack jump mask (4=LT, 2=EQ, 1=GT); uses `(0 - alu)` and signed `>> 31`
        // to stay pure signed Int32 without JS `-0.0` or Uint32 deopts.
        const condBit = (2 - ((alu >> 31) << 1) + ((0 - alu) >> 31)) | 0;
        const jumpTaken = (instr & condBit) !== 0;
        if (checkHighBitJump && jumpTaken && a < 0) {
          const target16 = a & 0xffff;
          if (illegalAccessMode === IllegalAccessMode.STOP) {
            this.regA = a;
            this.regD = d;
            this.regPc = pc;
            this.cycles += BigInt(executed);
            this.vramWrites += BigInt(localVramWrites);
            return {
              cyclesExecuted: executed,
              fault: this.raiseStopFault(ErrorCode.ILLEGAL_PC, pc, target16),
            };
          }
          this.recordWarning(ErrorCode.ILLEGAL_PC, pc, target16);
        }
        const prevPc = pc;
        pc = jumpTaken ? a & 0x7fff : (pc + 1) & 0x7fff;

        if ((instr & HACK_DEST_A) !== 0) {
          a = (alu << 16) >> 16;
        }
        if ((instr & HACK_DEST_D) !== 0) {
          d = (alu << 16) >> 16;
        }
        if (allowFastHalt && jumpTaken && pc <= prevPc) {
          if (seenBackEdge[prevPc] === 0) {
            if (
              probeHaltLoop(this.views, romLength, a, d, pc, FAST_HALT_PROBE_MAX_STEPS, mmioBus)
                .halted
            ) {
              executed++;
              this.regA = a;
              this.regD = d;
              this.regPc = pc;
              this.cycles += BigInt(executed);
              this.vramWrites += BigInt(localVramWrites);
              this.syncKeyboardRegister();
              return { cyclesExecuted: executed, fault: null, suspectHalt: true };
            }
            seenBackEdge[prevPc] = 1;
          } else if (
            pc === prevPc &&
            (instr & PURE_UNCOND_JUMP_MASK) === HACK_JUMP_MASK &&
            (hardwareAlu || isStandardAluControl(aluControl)) &&
            !(checkHighBitJump && a < 0)
          ) {
            executed++;
            this.regA = a;
            this.regD = d;
            this.regPc = pc;
            this.cycles += BigInt(executed);
            this.vramWrites += BigInt(localVramWrites);
            this.syncKeyboardRegister();
            return { cyclesExecuted: executed, fault: null, suspectHalt: true };
          }
        }
      }

      executed++;
    }

    this.regA = a;
    this.regD = d;
    this.regPc = pc;
    this.cycles += BigInt(executed);
    this.vramWrites += BigInt(localVramWrites);
    this.syncKeyboardRegister();
    return { cyclesExecuted: executed, fault: null };
  }
}
