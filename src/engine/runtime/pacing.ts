/**
 * Purpose: Manages CPU slice pacing (16 ms slices aligned with 60 Hz display refresh, overload chunk
 * caps, cycle-accurate deadline advance, debt-capped re-anchoring, and timed Atomics.wait sleep),
 * runtime-adaptive power-of-2 safepoint poll cadence, and sliding-window active-time telemetry.
 * Public API: PacingController, SafepointPollController, ActiveBurstRateTracker, RollingClockMeter,
 * safepoint poll constants.
 * Usage: const poll = new SafepointPollController(); const stride = poll.recordBurst(cycles, elapsedMs);
 */

/** Default slice duration in milliseconds for paced execution (~62.5 Hz wakeup rate). */
export const DEFAULT_SLICE_MS = 16.0;

/** Maximum accumulated catch-up debt in milliseconds (prevents post-suspend turbo bursts). */
export const MAX_CATCHUP_DEBT_MS = 50.0;

/** Minimum remaining sleep time in milliseconds worth entering an OS wait for. */
export const MIN_SLEEP_MS = 1.0;

/** Deterministic power-of-2 default safepoint poll stride (`2^16`) for cold start, CLI, and tests. */
export const DEFAULT_SAFEPOINT_POLL_CYCLES = 65_536;

/** Lower clamp (`2^12`) for runtime-adaptive safepoint poll stride. */
export const MIN_SAFEPOINT_POLL_CYCLES = 4_096;

/** Upper clamp (`2^20`) for runtime-adaptive safepoint poll stride. */
export const MAX_SAFEPOINT_POLL_CYCLES = 1_048_576;

/** Target interval per external-event safepoint poll (2x headroom under 1 ms worst-case latency). */
export const TARGET_SAFEPOINT_POLL_MS = 0.5;

const POLL_MIN_WINDOW_MS = 2.0;
const POLL_MIN_WINDOW_CYCLES = 16_384;
const POLL_EMA_ALPHA = 0.25;
const POLL_STEP_UP_FACTOR = 2.25;
const POLL_STEP_DOWN_FACTOR = 0.85;

const BURST_MIN_WINDOW_MS = 1.0;
const BURST_MIN_WINDOW_CYCLES = 1_024;
const BURST_EMA_ALPHA = 0.25;

const RING_CAPACITY = 32;

/**
 * Computes cycle slice quotas and low-power sleep durations for synchronized emulation speeds.
 */
export class PacingController {
  private nextSliceDeadlineMs = 0;
  private anchored = false;
  private readonly sliceMs: number;
  private readonly maxDebtMs: number;

  /**
   * Creates a pacing controller with configurable slice length and catch-up debt cap.
   */
  constructor(sliceMs = DEFAULT_SLICE_MS, maxDebtMs = MAX_CATCHUP_DEBT_MS) {
    this.sliceMs = sliceMs;
    this.maxDebtMs = maxDebtMs;
  }

  /**
   * Re-anchors the wall-clock timeline (must be called on pause, resume, reset, or speed change).
   */
  reanchor(nowMs: number): void {
    this.nextSliceDeadlineMs = nowMs;
    this.anchored = true;
  }

  /**
   * Returns remaining sleep time in milliseconds before the current slice deadline arrives (`0` in Max mode).
   * Prevents early wakeups (e.g. keystrokes) from executing extra bursts back-to-back ahead of schedule.
   */
  getPendingSleepMs(targetHz: number, nowMs: number): number {
    if (targetHz <= 0) {
      return 0;
    }
    if (!this.anchored) {
      this.reanchor(nowMs);
      return 0;
    }
    const remainingMs = this.nextSliceDeadlineMs - nowMs;
    return remainingMs > MIN_SLEEP_MS ? remainingMs : 0;
  }

  /**
   * Computes the cycle budget for the next burst at `targetHz` (`0` = unrestricted), bounded by `maxChunkCycles`
   * so overloaded hosts remain responsive.
   */
  computeSliceCycles(targetHz: number, nowMs: number, maxChunkCycles = 100_000): number {
    if (targetHz <= 0) {
      return maxChunkCycles;
    }
    if (!this.anchored) {
      this.reanchor(nowMs);
    }
    const stepMs = Math.max(this.sliceMs, 1000 / targetHz);
    const debtCap = Math.max(this.maxDebtMs, stepMs);
    // Cap drift if the tab was suspended or host overloaded.
    if (nowMs - this.nextSliceDeadlineMs > debtCap) {
      this.nextSliceDeadlineMs = nowMs;
    }
    const cycles = Math.max(1, Math.round((targetHz / 1000) * this.sliceMs));
    return Math.min(cycles, maxChunkCycles);
  }

  /**
   * Advances the slice deadline by `actualCycles` (compensating JIT overshoot) and returns how many ms
   * to sleep (`0` if behind or in Max mode).
   */
  finishSlice(targetHz: number, nowMs: number, actualCycles?: number): number {
    if (targetHz <= 0) {
      return 0;
    }
    if (!this.anchored) {
      this.reanchor(nowMs);
    }
    const minStepMs = Math.max(this.sliceMs, 1000 / targetHz);
    const stepMs =
      actualCycles !== undefined && actualCycles > 0 ? (actualCycles * 1000) / targetHz : minStepMs;
    const debtCap = Math.max(this.maxDebtMs, stepMs);
    this.nextSliceDeadlineMs += stepMs;
    const remainingMs = this.nextSliceDeadlineMs - nowMs;
    if (remainingMs < -debtCap) {
      this.nextSliceDeadlineMs = nowMs;
      return 0;
    }
    return remainingMs > MIN_SLEEP_MS ? remainingMs : 0;
  }
}

/**
 * Adapts the external-event safepoint poll stride in power-of-2 steps from measured active
 * execution bursts so worst-case interrupt latency stays under ~1 ms across slow and fast ROMs.
 */
export class SafepointPollController {
  private readonly targetMs: number;
  private readonly minCycles: number;
  private readonly maxCycles: number;
  private readonly initialCycles: number;

  private currentCycles: number;
  private smoothedCyclesPerMs: number | null = null;
  private accumCycles = 0;
  private accumMs = 0;

  /**
   * Creates an adaptive poll controller clamped to power-of-2 steps in `[minCycles, maxCycles]`.
   */
  constructor(
    targetMs = TARGET_SAFEPOINT_POLL_MS,
    minCycles = MIN_SAFEPOINT_POLL_CYCLES,
    maxCycles = MAX_SAFEPOINT_POLL_CYCLES,
    initialCycles = DEFAULT_SAFEPOINT_POLL_CYCLES,
  ) {
    this.targetMs = targetMs;
    this.minCycles = Math.max(1, minCycles | 0);
    this.maxCycles = Math.max(this.minCycles, maxCycles | 0);
    this.initialCycles = Math.max(this.minCycles, Math.min(this.maxCycles, initialCycles | 0));
    this.currentCycles = this.initialCycles;
  }

  /** Returns the current power-of-2 safepoint poll stride in cycles. */
  getCycles(): number {
    return this.currentCycles;
  }

  /** Resets smoothed throughput history and restores the deterministic initial poll stride. */
  reset(): number {
    this.accumCycles = 0;
    this.accumMs = 0;
    this.smoothedCyclesPerMs = null;
    this.currentCycles = this.initialCycles;
    return this.currentCycles;
  }

  /**
   * Records a pure active execution burst (`cyclesExecuted` in `elapsedMs`), accumulating short
   * bursts until >= 2 ms and >= 16,384 cycles have elapsed to filter timer quantization noise.
   * Returns the updated safepoint poll stride.
   */
  recordBurst(cyclesExecuted: number, elapsedMs: number): number {
    if (cyclesExecuted <= 0 || !Number.isFinite(elapsedMs) || elapsedMs < 0) {
      return this.currentCycles;
    }
    this.accumCycles += cyclesExecuted;
    this.accumMs += elapsedMs;
    if (this.accumMs < POLL_MIN_WINDOW_MS || this.accumCycles < POLL_MIN_WINDOW_CYCLES) {
      return this.currentCycles;
    }

    const rate = this.accumCycles / this.accumMs;
    this.accumCycles = 0;
    this.accumMs = 0;
    this.smoothedCyclesPerMs =
      this.smoothedCyclesPerMs === null
        ? rate
        : this.smoothedCyclesPerMs * (1 - POLL_EMA_ALPHA) + rate * POLL_EMA_ALPHA;

    const ideal = this.smoothedCyclesPerMs * this.targetMs;
    while (
      this.currentCycles < this.maxCycles &&
      ideal >= this.currentCycles * POLL_STEP_UP_FACTOR
    ) {
      this.currentCycles <<= 1;
    }
    while (
      this.currentCycles > this.minCycles &&
      ideal <= this.currentCycles * POLL_STEP_DOWN_FACTOR
    ) {
      this.currentCycles >>>= 1;
    }
    if (this.currentCycles < this.minCycles) {
      this.currentCycles = this.minCycles;
    } else if (this.currentCycles > this.maxCycles) {
      this.currentCycles = this.maxCycles;
    }
    return this.currentCycles;
  }
}

/**
 * Tracks smoothed active guest execution rate (cycles/sec excluding pacing sleeps, idle waits,
 * and host-clock probe overhead) so `Host / Guest` reflects true emulator efficiency when throttled.
 */
export class ActiveBurstRateTracker {
  private accumCycles = 0;
  private accumMs = 0;
  private smoothedHz = 0;

  /** Returns the smoothed active burst speed in Hz (`0` until a valid burst window completes). */
  getHz(): number {
    return this.smoothedHz;
  }

  /** Clears accumulated burst samples and resets the smoothed active speed to `0`. */
  reset(): void {
    this.accumCycles = 0;
    this.accumMs = 0;
    this.smoothedHz = 0;
  }

  /**
   * Records a pure active execution burst (`cyclesExecuted` in `elapsedMs`), accumulating short
   * bursts until >= 1 ms and >= 1,024 cycles have elapsed to filter timer quantization noise.
   * Returns the updated smoothed active burst rate in Hz.
   */
  recordBurst(cyclesExecuted: number, elapsedMs: number): number {
    if (cyclesExecuted <= 0 || !Number.isFinite(elapsedMs) || elapsedMs < 0) {
      return this.smoothedHz;
    }
    this.accumCycles += cyclesExecuted;
    this.accumMs += elapsedMs;
    if (this.accumMs < BURST_MIN_WINDOW_MS || this.accumCycles < BURST_MIN_WINDOW_CYCLES) {
      return this.smoothedHz;
    }
    const rateHz = (this.accumCycles * 1000) / this.accumMs;
    this.accumCycles = 0;
    this.accumMs = 0;
    this.smoothedHz =
      this.smoothedHz <= 0
        ? rateHz
        : this.smoothedHz * (1 - BURST_EMA_ALPHA) + rateHz * BURST_EMA_ALPHA;
    return this.smoothedHz;
  }
}

/**
 * Tracks active emulation duration (excluding paused time), average Hz, and sliding-window instant Hz and VRAM writes/s.
 */
export class RollingClockMeter {
  private activeElapsedMs = 0;
  private runSegmentStartMs = 0;
  private running = false;

  private segmentStartElapsedMs = 0;
  private segmentStartCycles = 0n;

  private readonly histElapsedMs = new Float64Array(RING_CAPACITY);
  private readonly histCycles: bigint[] = new Array<bigint>(RING_CAPACITY).fill(0n);
  private readonly histVramWrites: bigint[] = new Array<bigint>(RING_CAPACITY).fill(0n);
  private histHead = 0;
  private histCount = 0;

  private lastInstantHz = 0;
  private lastInstantVramWritesPerSec = 0;
  private readonly windowMs: number;
  private readonly vramWindowMs: number;
  private readonly minSampleSpacingMs: number;

  /**
   * Creates a clock meter with configurable sliding-window horizons (1,024 ms = 64 × 16 ms slices
   * and 512 ms = 32 × 16 ms slices by default to avoid slice-edge beat aliasing).
   */
  constructor(windowMs = 1024, vramWindowMs = Math.min(windowMs, 512)) {
    this.windowMs = windowMs;
    this.vramWindowMs = vramWindowMs;
    this.minSampleSpacingMs = Math.max(1, windowMs / 24);
  }

  /** Resets accumulated active time, segment tracking, and sliding-window rate history. */
  reset(nowMs: number, cycles = 0n, vramWrites = 0n): void {
    this.activeElapsedMs = 0;
    this.runSegmentStartMs = nowMs;
    this.segmentStartElapsedMs = 0;
    this.segmentStartCycles = cycles;
    this.clearHistory(0, cycles, vramWrites);
  }

  /**
   * Clears sliding-window rate history and restarts the segment average baseline (e.g. on speed or
   * execution-mode change) without resetting total active elapsed time.
   */
  resetWindow(nowMs: number, cycles: bigint, vramWrites = 0n): void {
    const elapsedMs = this.running
      ? this.activeElapsedMs + Math.max(0, nowMs - this.runSegmentStartMs)
      : this.activeElapsedMs;
    this.segmentStartElapsedMs = elapsedMs;
    this.segmentStartCycles = cycles;
    this.clearHistory(elapsedMs, cycles, vramWrites);
  }

  /** Marks transition into active execution. */
  start(nowMs: number, cycles: bigint, vramWrites = 0n): void {
    if (!this.running) {
      this.running = true;
      this.runSegmentStartMs = nowMs;
      if (this.histCount === 0) {
        this.pushSample(this.activeElapsedMs, cycles, vramWrites);
      }
    }
  }

  /** Marks transition into paused/stopped state, freezing active elapsed time. */
  pause(nowMs: number): void {
    if (this.running) {
      this.activeElapsedMs += Math.max(0, nowMs - this.runSegmentStartMs);
      this.running = false;
      this.lastInstantHz = 0;
      this.lastInstantVramWritesPerSec = 0;
    }
  }

  /**
   * Excludes brief in-band overhead (e.g. a host-clock probe) from active elapsed time
   * without clearing live rolling throughput rates.
   */
  excludeOverhead(overheadMs: number): void {
    if (this.running && Number.isFinite(overheadMs) && overheadMs > 0) {
      this.runSegmentStartMs += overheadMs;
    }
  }

  /**
   * Samples current active elapsed ms, windowed instant Hz, cumulative avg Hz, rolling VRAM write
   * rate, and segment avg Hz (since the last reset or speed/mode change).
   */
  sample(
    nowMs: number,
    cycles: bigint,
    vramWrites = 0n,
  ): {
    readonly elapsedMs: number;
    readonly instantHz: number;
    readonly avgHz: number;
    readonly instantVramWritesPerSec: number;
    readonly segmentAvgHz: number;
  } {
    const elapsedMs = this.running
      ? this.activeElapsedMs + Math.max(0, nowMs - this.runSegmentStartMs)
      : this.activeElapsedMs;

    if (this.running) {
      const clockRefIdx = this.findWindowRef(elapsedMs, this.windowMs);
      if (clockRefIdx >= 0) {
        const dtMs = elapsedMs - (this.histElapsedMs[clockRefIdx] ?? elapsedMs);
        if (dtMs > 0) {
          const prevCycles = this.histCycles[clockRefIdx] ?? cycles;
          const dCycles = cycles >= prevCycles ? Number(cycles - prevCycles) : 0;
          this.lastInstantHz = (dCycles * 1000) / dtMs;
        }
      }

      const vramRefIdx = this.findWindowRef(elapsedMs, this.vramWindowMs);
      if (vramRefIdx >= 0) {
        const dtVramMs = elapsedMs - (this.histElapsedMs[vramRefIdx] ?? elapsedMs);
        if (dtVramMs > 0) {
          const prevVram = this.histVramWrites[vramRefIdx] ?? vramWrites;
          const dVram = vramWrites >= prevVram ? Number(vramWrites - prevVram) : 0;
          this.lastInstantVramWritesPerSec = (dVram * 1000) / dtVramMs;
        }
      }

      this.maybePushSample(elapsedMs, cycles, vramWrites);
    }

    const avgHz = elapsedMs > 0 ? (Number(cycles) * 1000) / elapsedMs : 0;
    const segmentElapsedMs = Math.max(0, elapsedMs - this.segmentStartElapsedMs);
    const segmentCycles =
      cycles >= this.segmentStartCycles ? Number(cycles - this.segmentStartCycles) : 0;
    const segmentAvgHz = segmentElapsedMs > 0 ? (segmentCycles * 1000) / segmentElapsedMs : 0;

    return {
      elapsedMs,
      instantHz: this.running ? this.lastInstantHz : 0,
      avgHz,
      instantVramWritesPerSec: this.running ? this.lastInstantVramWritesPerSec : 0,
      segmentAvgHz,
    };
  }

  private clearHistory(elapsedMs: number, cycles: bigint, vramWrites: bigint): void {
    this.histHead = 0;
    this.histCount = 0;
    this.lastInstantHz = 0;
    this.lastInstantVramWritesPerSec = 0;
    this.pushSample(elapsedMs, cycles, vramWrites);
  }

  private maybePushSample(elapsedMs: number, cycles: bigint, vramWrites: bigint): void {
    if (this.histCount === 0) {
      this.pushSample(elapsedMs, cycles, vramWrites);
      return;
    }
    const newestIdx = (this.histHead + this.histCount - 1) % RING_CAPACITY;
    const newestElapsed = this.histElapsedMs[newestIdx] ?? -Infinity;
    if (elapsedMs - newestElapsed >= this.minSampleSpacingMs) {
      this.pushSample(elapsedMs, cycles, vramWrites);
    }
  }

  private pushSample(elapsedMs: number, cycles: bigint, vramWrites: bigint): void {
    let writeIdx: number;
    if (this.histCount < RING_CAPACITY) {
      writeIdx = (this.histHead + this.histCount) % RING_CAPACITY;
      this.histCount++;
    } else {
      writeIdx = this.histHead;
      this.histHead = (this.histHead + 1) % RING_CAPACITY;
    }
    this.histElapsedMs[writeIdx] = elapsedMs;
    this.histCycles[writeIdx] = cycles;
    this.histVramWrites[writeIdx] = vramWrites;
  }

  /**
   * Returns the ring slot index closest to `elapsedMs - targetWindowMs` (preferring the newest entry
   * at least `targetWindowMs` old, falling back to the oldest entry during warmup).
   */
  private findWindowRef(elapsedMs: number, targetWindowMs: number): number {
    if (this.histCount === 0) {
      return -1;
    }
    let bestIdx = this.histHead;
    for (let i = 0; i < this.histCount; i++) {
      const idx = (this.histHead + i) % RING_CAPACITY;
      const age = elapsedMs - (this.histElapsedMs[idx] ?? elapsedMs);
      if (age >= targetWindowMs) {
        bestIdx = idx;
      } else {
        break;
      }
    }
    return bestIdx;
  }
}
