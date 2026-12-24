/**
 * Purpose: Zero-overhead, side-effect-free generic halt and keyboard-idle loop detection for Hack
 * programs via periodic slice sampling and copy-on-write 1-period Interpreter equivalence probing.
 * Public API: LoopIdleKind, LoopProbeResult, LoopProbeOptions, HaltProbeResult, HaltDetector,
 * probeLoopState(), probeHaltLoop(), halt detector timing constants.
 * Usage: const hit = detector.maybeDetectIdle(views, cpu, performance.now());
 */

import type { HackInterpreter } from '../../platforms/hack/interpreter.js';
import {
  computeHardwareAlu,
  HACK_ALU_CTRL_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_A,
  HACK_DEST_D,
  HACK_DEST_M,
  HACK_INSTR_C_BIT,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_EQ,
  HACK_JUMP_GT,
  HACK_JUMP_LT,
  HACK_JUMP_MASK,
  HACK_KBD_ADDR,
  HACK_VRAM_END,
  HACK_VRAM_START,
} from '../../platforms/hack/isa.js';
import { isPasteActive } from '../memory/controlProtocol.js';
import type { MmioBus } from '../plugins/mmioBus.js';
import {
  CpuFeatureFlag,
  CtrlIndex,
  IllegalAccessMode,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../memory/memoryLayout.js';

/** Default maximum cycles inspected by a single shadow halt/idle-proof probe. */
export const DEFAULT_HALT_PROBE_MAX_STEPS = 4096;

/** Minimum wall-clock interval (ms) between CPU sample checks in `HaltDetector`. */
export const HALT_SAMPLE_INTERVAL_MS = 50;

/** Initial backoff delay (ms) after a non-idle probe on an active loop. */
export const HALT_FALLBACK_INITIAL_BACKOFF_MS = 250;

/** Maximum backoff delay (ms) between fallback probes on long-running active programs. */
export const HALT_FALLBACK_MAX_BACKOFF_MS = 2000;

/** Maximum distinct active 64-word PC buckets remembered to suppress redundant near-PC probes. */
export const HALT_MAX_FAILED_BUCKETS = 32;

/** Classification of a proven deterministic zero-VRAM periodic loop. */
export type LoopIdleKind = 'none' | 'halt' | 'kbd_idle';

/** Detailed result returned by `probeLoopState` and `HaltDetector.maybeDetectIdle`. */
export interface LoopProbeResult {
  readonly kind: LoopIdleKind;
  readonly period: number;
  readonly kbdReads: number;
}

/** Optional parameters controlling `probeLoopState` behavior. */
export interface LoopProbeOptions {
  readonly maxSteps?: number;
  readonly allowKbdReads?: boolean;
  readonly mmioBus?: MmioBus | null;
}

/** Legacy boolean halt probe result returned by `probeHaltLoop` and `HaltDetector.maybeDetectHalt`. */
export interface HaltProbeResult {
  readonly halted: boolean;
  readonly period: number;
}

const NOT_IDLE: LoopProbeResult = { kind: 'none', period: 0, kbdReads: 0 };

function evaluateAluControl(
  aluControl: number,
  d: number,
  y: number,
  hardwareAlu: boolean,
): number | null {
  switch (aluControl) {
    case 0b000000:
      return d & y;
    case 0b000010:
      return ((d + y) << 16) >> 16;
    case 0b000111:
      return ((y - d) << 16) >> 16;
    case 0b001100:
      return d;
    case 0b001101:
      return (~d << 16) >> 16;
    case 0b001110:
      return ((d - 1) << 16) >> 16;
    case 0b001111:
      return (-d << 16) >> 16;
    case 0b010101:
      return d | y;
    case 0b010011:
      return ((d - y) << 16) >> 16;
    case 0b011111:
      return ((d + 1) << 16) >> 16;
    case 0b101010:
      return 0;
    case 0b110000:
      return y;
    case 0b110001:
      return (~y << 16) >> 16;
    case 0b110010:
      return ((y - 1) << 16) >> 16;
    case 0b110011:
      return (-y << 16) >> 16;
    case 0b110111:
      return ((y + 1) << 16) >> 16;
    case 0b111010:
      return -1;
    case 0b111111:
      return 1;
    default:
      return hardwareAlu ? computeHardwareAlu(d, y, aluControl) : null;
  }
}

/**
 * Side-effect-free, copy-on-write Interpreter probe checking whether `(startPc, startA, startD)`
 * is on a deterministic periodic halt (`kbdReads === 0`) or pure keyboard-wait (`kbdReads > 0`) loop
 * within `maxSteps` cycles. Aborts immediately on observable VRAM writes, non-IGNORE faults/warnings,
 * KBD (`24576`) reads when `allowKbdReads === false`, or failure to return to identical `(PC, A, D, RAM)`.
 */
export function probeLoopState(
  views: SharedMemoryViews,
  romLength: number,
  startA: number,
  startD: number,
  startPc: number,
  options: LoopProbeOptions = {},
): LoopProbeResult {
  const maxSteps = options.maxSteps ?? DEFAULT_HALT_PROBE_MAX_STEPS;
  const allowKbdReads = options.allowKbdReads ?? true;
  const mmioBus = options.mmioBus?.isActive() ? options.mmioBus : null;
  if (maxSteps <= 0) {
    return NOT_IDLE;
  }

  const { rom, ram, ctrl } = views;
  const illegalAccessMode = (ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] ??
    IllegalAccessMode.IGNORE) as IllegalAccessModeValue;
  const featureFlags = ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0;
  const hardwareAlu = (featureFlags & CpuFeatureFlag.HARDWARE_ALU) !== 0;
  const allowHighBitJump = (featureFlags & CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP) !== 0;

  const normStartA = (startA << 16) >> 16;
  const normStartD = (startD << 16) >> 16;
  const normStartPc = startPc & 0x7fff;
  const startKbd = ram[HACK_KBD_ADDR] ?? 0;

  let a = normStartA;
  let d = normStartD;
  let pc = normStartPc;
  let kbdReads = 0;

  const shadowRam = new Map<number, number>();
  const readShadow = (addr: number): number => shadowRam.get(addr) ?? ram[addr] ?? 0;

  for (let step = 1; step <= maxSteps; step++) {
    let instr = 0;
    if (pc >= romLength) {
      if (illegalAccessMode !== IllegalAccessMode.IGNORE) {
        return NOT_IDLE;
      }
    } else {
      instr = rom[pc] ?? 0;
    }

    if ((instr & HACK_INSTR_C_BIT) === 0) {
      a = instr;
      pc = (pc + 1) & 0x7fff;
    } else {
      let y = a;
      if ((instr & HACK_INSTR_MEM_READ_BIT) !== 0) {
        if ((a & 0xffff) === HACK_KBD_ADDR) {
          if (!allowKbdReads) {
            return NOT_IDLE;
          }
          kbdReads++;
          y = startKbd;
        } else if (a >>> 0 > HACK_KBD_ADDR) {
          if (mmioBus?.hasAddress(a)) {
            return NOT_IDLE;
          }
          if (illegalAccessMode !== IllegalAccessMode.IGNORE) {
            return NOT_IDLE;
          }
          y = readShadow(a & 0xffff);
        } else {
          y = readShadow(a);
        }
      }

      const aluControl = (instr >>> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
      let alu = evaluateAluControl(aluControl, d, y, hardwareAlu);
      if (alu === null) {
        if (illegalAccessMode !== IllegalAccessMode.IGNORE) {
          return NOT_IDLE;
        }
        alu = 0;
      }

      if ((instr & HACK_DEST_M) !== 0) {
        if (a >>> 0 >= HACK_KBD_ADDR) {
          if (mmioBus !== null && a >>> 0 > HACK_KBD_ADDR && mmioBus.hasAddress(a)) {
            return NOT_IDLE;
          }
          if (illegalAccessMode !== IllegalAccessMode.IGNORE) {
            return NOT_IDLE;
          }
          const addr16 = a & 0xffff;
          if (addr16 !== HACK_KBD_ADDR) {
            shadowRam.set(addr16, alu);
          }
        } else {
          if (a >= HACK_VRAM_START && a <= HACK_VRAM_END && alu !== readShadow(a)) {
            return NOT_IDLE;
          }
          shadowRam.set(a, alu);
        }
      }

      // Ordered Hack commit: PC (using pre-update A) -> A -> D.
      const jmp = instr & HACK_JUMP_MASK;
      if (
        jmp !== 0 &&
        (((jmp & HACK_JUMP_EQ) !== 0 && alu === 0) ||
          ((jmp & HACK_JUMP_LT) !== 0 && alu < 0) ||
          ((jmp & HACK_JUMP_GT) !== 0 && alu > 0))
      ) {
        if (a < 0 && illegalAccessMode !== IllegalAccessMode.IGNORE && !allowHighBitJump) {
          return NOT_IDLE;
        }
        pc = a & 0x7fff;
      } else {
        pc = (pc + 1) & 0x7fff;
      }

      if ((instr & HACK_DEST_A) !== 0) {
        a = (alu << 16) >> 16;
      }
      if ((instr & HACK_DEST_D) !== 0) {
        d = (alu << 16) >> 16;
      }
    }

    if (pc === normStartPc && a === normStartA && d === normStartD) {
      let ramMatches = true;
      for (const [addr, val] of shadowRam) {
        if (val !== (ram[addr] ?? 0)) {
          ramMatches = false;
          break;
        }
      }
      if (ramMatches) {
        return { kind: kbdReads === 0 ? 'halt' : 'kbd_idle', period: step, kbdReads };
      }
    }
  }

  return NOT_IDLE;
}

/**
 * Backward-compatible wrapper probing only pure non-I/O halt loops (rejects any `KBD` reads).
 */
export function probeHaltLoop(
  views: SharedMemoryViews,
  romLength: number,
  startA: number,
  startD: number,
  startPc: number,
  maxSteps = DEFAULT_HALT_PROBE_MAX_STEPS,
  mmioBus?: MmioBus | null,
): HaltProbeResult {
  const res = probeLoopState(views, romLength, startA, startD, startPc, {
    maxSteps,
    allowKbdReads: false,
    ...(mmioBus ? { mmioBus } : {}),
  });
  return res.kind === 'halt' ? { halted: true, period: res.period } : { halted: false, period: 0 };
}

/**
 * Low-overhead coordinator deciding when to run `probeLoopState` across Worker slices.
 * Uses a local timestamp gate so hot MAX-speed loops execute zero Atomics on 99%+ of slices.
 */
export class HaltDetector {
  private detectHaltEnabled = true;
  private smartKbdIdleEnabled = true;
  private haltSuppressed = false;
  private hasPrevSample = false;
  private prevPc = -1;
  private prevA = 0;
  private prevD = 0;
  private prevCycles = 0n;
  private nearPcStreak = 0;
  private lastSampleMs = Number.NEGATIVE_INFINITY;
  private lastProbeMs = Number.NEGATIVE_INFINITY;
  private repeatBackoffMs = 0;
  private fallbackBackoffMs = HALT_FALLBACK_INITIAL_BACKOFF_MS;
  private readonly failedPcBuckets = new Set<number>();
  private probeCount = 0;

  /** Total number of `probeLoopState` invocations executed by this detector instance. */
  getProbeCount(): number {
    return this.probeCount;
  }

  /** Synchronizes both `DETECT_HALT` and `SMART_KBD_IDLE` feature flags. */
  syncFlags(detectHalt: boolean, smartKbdIdle: boolean): void {
    if (detectHalt === this.detectHaltEnabled && smartKbdIdle === this.smartKbdIdleEnabled) {
      return;
    }
    if (detectHalt && !this.detectHaltEnabled) {
      this.haltSuppressed = false;
    }
    this.detectHaltEnabled = detectHalt;
    this.smartKbdIdleEnabled = smartKbdIdle;
    this.resetSampling();
  }

  /** Updates halt detection enabled state; re-enabling after disable clears sticky suppression. */
  syncEnabled(enabled: boolean): void {
    this.syncFlags(enabled, this.smartKbdIdleEnabled);
  }

  /** Suppresses further auto-halts for the remainder of this run (after user resumes a halted CPU). */
  suppressUntilReset(): void {
    this.haltSuppressed = true;
    this.resetSampling();
  }

  /** Clears stale repeat streaks and probe backoffs after external input or configuration changes. */
  onExternalActivity(): void {
    this.hasPrevSample = false;
    this.prevPc = -1;
    this.prevA = 0;
    this.prevD = 0;
    this.nearPcStreak = 0;
    this.failedPcBuckets.clear();
    this.repeatBackoffMs = 0;
    this.fallbackBackoffMs = HALT_FALLBACK_INITIAL_BACKOFF_MS;
  }

  /** Resets detector state (`clearSuppression = true` on ROM load or Reset). */
  reset(clearSuppression: boolean): void {
    if (clearSuppression) {
      this.haltSuppressed = false;
    }
    this.resetSampling();
  }

  /**
   * Syncs feature flags from shared control memory and returns whether compile-time static
   * fast-halt exits should be enabled for the current run slice.
   */
  isHaltDetectionActive(views: SharedMemoryViews): boolean {
    const flags = views.isShared
      ? Atomics.load(views.ctrl, CtrlIndex.CPU_FEATURE_FLAGS)
      : (views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0);
    this.syncFlags(
      (flags & CpuFeatureFlag.DETECT_HALT) !== 0,
      (flags & CpuFeatureFlag.SMART_KBD_IDLE) !== 0,
    );
    return this.detectHaltEnabled && !this.haltSuppressed && !isPasteActive(views);
  }

  /**
   * Periodically inspects CPU registers and invokes `probeLoopState` when execution looks idle or halted.
   */
  maybeDetectIdle(
    views: SharedMemoryViews,
    cpu: HackInterpreter,
    nowMs: number,
    maxSteps = DEFAULT_HALT_PROBE_MAX_STEPS,
    mmioBus?: MmioBus | null,
  ): LoopProbeResult | null {
    // Fast-path wall-clock gate: avoids Atomics on almost all high-frequency slices.
    if (nowMs - this.lastSampleMs < HALT_SAMPLE_INTERVAL_MS) {
      return null;
    }
    this.lastSampleMs = nowMs;

    const flags = views.isShared
      ? Atomics.load(views.ctrl, CtrlIndex.CPU_FEATURE_FLAGS)
      : (views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0);
    this.syncFlags(
      (flags & CpuFeatureFlag.DETECT_HALT) !== 0,
      (flags & CpuFeatureFlag.SMART_KBD_IDLE) !== 0,
    );

    const wantHalt = this.detectHaltEnabled && !this.haltSuppressed;
    const wantKbdIdle = this.smartKbdIdleEnabled;
    if (!wantHalt && !wantKbdIdle) {
      return null;
    }

    if (isPasteActive(views)) {
      this.hasPrevSample = false;
      this.nearPcStreak = 0;
      return null;
    }

    if (cpu.cycles === this.prevCycles) {
      return null;
    }

    const pc = cpu.regPc;
    const a = cpu.regA;
    const d = cpu.regD;
    const bucket = pc >>> 6;

    const stateRepeated =
      this.hasPrevSample && pc === this.prevPc && a === this.prevA && d === this.prevD;
    const sameBucket = this.hasPrevSample && bucket === this.prevPc >>> 6;
    this.nearPcStreak = sameBucket ? this.nearPcStreak + 1 : 0;

    this.prevPc = pc;
    this.prevA = a;
    this.prevD = d;
    this.prevCycles = cpu.cycles;
    this.hasPrevSample = true;

    const triggerRepeat = stateRepeated && nowMs - this.lastProbeMs >= this.repeatBackoffMs;
    const triggerNearPc = this.nearPcStreak >= 2 && !this.failedPcBuckets.has(bucket);
    const triggerFallback = nowMs - this.lastProbeMs >= this.fallbackBackoffMs;

    if (!triggerRepeat && !triggerNearPc && !triggerFallback) {
      return null;
    }

    this.lastProbeMs = nowMs;
    this.probeCount++;
    const res = probeLoopState(views, cpu.romLength, a, d, pc, {
      maxSteps,
      allowKbdReads: wantKbdIdle,
      ...(mmioBus ? { mmioBus } : {}),
    });
    if ((res.kind === 'halt' && wantHalt) || (res.kind === 'kbd_idle' && wantKbdIdle)) {
      return res;
    }

    this.rememberFailedBucket(bucket);
    if (triggerRepeat) {
      this.repeatBackoffMs =
        this.repeatBackoffMs === 0
          ? HALT_FALLBACK_INITIAL_BACKOFF_MS
          : Math.min(HALT_FALLBACK_MAX_BACKOFF_MS, this.repeatBackoffMs * 2);
    }
    this.fallbackBackoffMs = Math.min(HALT_FALLBACK_MAX_BACKOFF_MS, this.fallbackBackoffMs * 2);
    return null;
  }

  /** Backward-compatible helper returning only pure non-I/O halts. */
  maybeDetectHalt(
    views: SharedMemoryViews,
    cpu: HackInterpreter,
    nowMs: number,
    maxSteps = DEFAULT_HALT_PROBE_MAX_STEPS,
  ): HaltProbeResult | null {
    const res = this.maybeDetectIdle(views, cpu, nowMs, maxSteps);
    return res?.kind === 'halt' ? { halted: true, period: res.period } : null;
  }

  private resetSampling(): void {
    this.hasPrevSample = false;
    this.prevPc = -1;
    this.prevA = 0;
    this.prevD = 0;
    this.prevCycles = 0n;
    this.nearPcStreak = 0;
    this.lastSampleMs = Number.NEGATIVE_INFINITY;
    this.lastProbeMs = Number.NEGATIVE_INFINITY;
    this.repeatBackoffMs = 0;
    this.fallbackBackoffMs = HALT_FALLBACK_INITIAL_BACKOFF_MS;
    this.failedPcBuckets.clear();
  }

  private rememberFailedBucket(bucket: number): void {
    if (this.failedPcBuckets.has(bucket)) {
      this.failedPcBuckets.delete(bucket);
    } else if (this.failedPcBuckets.size >= HALT_MAX_FAILED_BUCKETS) {
      const oldest = this.failedPcBuckets.values().next().value;
      if (oldest !== undefined) {
        this.failedPcBuckets.delete(oldest);
      }
    }
    this.failedPcBuckets.add(bucket);
  }
}
