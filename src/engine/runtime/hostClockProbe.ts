/**
 * Purpose: Estimates live host CPU clock frequency (~GHz) using a zero-dependency WebAssembly
 * 1-cycle-latency ALU dependency chain (`add+xor`) with a one-time `mul+xor` sanity cross-check.
 * Public API: HostClockSample, HOST_CLOCK_PROBE_INTERVAL_MS, HostClockProbe.
 * Usage: const probe = new HostClockProbe(); const sample = probe.sample();
 */

/** Interval in milliseconds between automatic live browser host-clock probe samples. */
export const HOST_CLOCK_PROBE_INTERVAL_MS = 5_000;

/** Result of a host CPU clock estimation sample. */
export interface HostClockSample {
  /** Smoothed (or unsmoothed when `smooth=false` / `sampleDeep()`) estimated host clock in Hz. */
  readonly estHostHz: number;
  /** Raw probe estimated host clock in Hz before EMA smoothing. */
  readonly rawHz: number;
  /** True when the `mul+xor` vs `add+xor` cross-check diverged by >20%. */
  readonly lowConfidence: boolean;
  /** Median `mulXorHz / addXorHz` ratio captured during calibration. */
  readonly crossCheckRatio: number;
}

interface HostClockWasmExports {
  readonly addXor: (iters: number, y: number, z: number) => number;
  readonly mulXor: (iters: number, k: number, z: number) => number;
}

interface BurstMeasurement {
  readonly hz: number;
  readonly dtMs: number;
  readonly iters: number;
}

const UNROLLED_PAIRS = 64;
const ADD_XOR_CYCLES_PER_ITER = UNROLLED_PAIRS * 2; // 1 cyc add + 1 cyc xor = 128
const MUL_XOR_CYCLES_PER_ITER = UNROLLED_PAIRS * 4; // 3 cyc imul + 1 cyc xor = 256

const ADD_Y = 1_234_567;
const XOR_Z = 89_012_345;
const MUL_K = 1_664_525;

const INITIAL_ITERS = 30_000;
const MIN_ITERS = 2_000;
const MAX_ITERS = 1_500_000;
const BASE_TARGET_SAMPLE_MS = 2.2;
const MAX_TARGET_SAMPLE_MS = 10.0;
const DEEP_MIN_SAMPLE_MS = 3.5;
const TIMER_STEP_MULTIPLIER = 40;
const MIN_VALID_SAMPLE_MS = 0.05;
const AUTO_SUB_BURSTS = 5;
const DEEP_SUB_BURSTS = 9;
const CROSS_CHECK_PAIRS = 5;
const WARMUP_ADD_TARGET_MS = 12;
const WARMUP_ADD_MAX_ROUNDS = 12;
const WARMUP_MUL_TARGET_MS = 4;
const WARMUP_MUL_MAX_ROUNDS = 4;
const EMA_ALPHA = 0.35;
const CROSS_CHECK_MIN_RATIO = 0.8;
const CROSS_CHECK_MAX_RATIO = 1.25;

const WASM_I32 = 0x7f;
const WASM_OP_ADD = 0x6a;
const WASM_OP_SUB = 0x6b;
const WASM_OP_MUL = 0x6c;
const WASM_OP_XOR = 0x73;

function encodeUleb128(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    out.push(byte);
  } while (v !== 0);
  return out;
}

function encodeSection(id: number, body: readonly number[]): number[] {
  return [id, ...encodeUleb128(body.length), ...body];
}

function encodeString(text: string): number[] {
  const bytes: number[] = [];
  for (let i = 0; i < text.length; i++) {
    bytes.push(text.charCodeAt(i) & 0x7f);
  }
  return [...encodeUleb128(bytes.length), ...bytes];
}

function buildChainBody(op1: number, op2: number): number[] {
  // Params: 0 = iters, 1 = y/k, 2 = z; Local 3 = x.
  const code: number[] = [
    0x01,
    0x01,
    WASM_I32, // 1 local group: 1x i32 (index 3)
    0x41,
    0x01,
    0x21,
    0x03, // x = 1
    0x03,
    0x40, // loop (void)
    0x20,
    0x03, // local.get x
  ];
  for (let i = 0; i < UNROLLED_PAIRS; i++) {
    // Alternating op1/op2 with runtime params prevents constant folding or reassociation.
    code.push(0x20, 0x01, op1, 0x20, 0x02, op2);
  }
  code.push(
    0x21,
    0x03, // local.set x
    0x20,
    0x00, // local.get iters
    0x41,
    0x01,
    WASM_OP_SUB, // iters - 1
    0x22,
    0x00, // local.tee iters
    0x0d,
    0x00, // br_if 0 (continue loop if non-zero)
    0x0b, // end loop
    0x20,
    0x03, // return x
    0x0b, // end function
  );
  return [...encodeUleb128(code.length), ...code];
}

function buildHostClockWasmBytes(): Uint8Array<ArrayBuffer> {
  return new Uint8Array([
    0x00,
    0x61,
    0x73,
    0x6d, // \0asm
    0x01,
    0x00,
    0x00,
    0x00, // version 1
    ...encodeSection(1, [0x01, 0x60, 0x03, WASM_I32, WASM_I32, WASM_I32, 0x01, WASM_I32]),
    ...encodeSection(3, [0x02, 0x00, 0x00]),
    ...encodeSection(7, [
      0x02,
      ...encodeString('addXor'),
      0x00,
      0x00,
      ...encodeString('mulXor'),
      0x00,
      0x01,
    ]),
    ...encodeSection(10, [
      0x02,
      ...buildChainBody(WASM_OP_ADD, WASM_OP_XOR),
      ...buildChainBody(WASM_OP_MUL, WASM_OP_XOR),
    ]),
  ]);
}

function clampIters(iters: number): number {
  if (!Number.isFinite(iters)) return INITIAL_ITERS;
  return Math.max(MIN_ITERS, Math.min(MAX_ITERS, Math.round(iters)));
}

function medianOf(values: readonly number[]): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >>> 1;
  return sorted.length % 2 === 1
    ? (sorted[mid] ?? Number.NaN)
    : ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2;
}

function measureTimerResolutionMs(): number {
  let minStep = Number.POSITIVE_INFINITY;
  for (let sample = 0; sample < 5; sample++) {
    const start = performance.now();
    for (let spin = 0; spin < 5_000; spin++) {
      const next = performance.now();
      const diff = next - start;
      if (diff > 0) {
        if (diff < minStep) minStep = diff;
        break;
      }
    }
  }
  return Number.isFinite(minStep) ? minStep : 0;
}

function computeTargetSampleMs(timerStepMs: number): number {
  if (!(timerStepMs > 0) || !Number.isFinite(timerStepMs)) {
    return BASE_TARGET_SAMPLE_MS;
  }
  return Math.max(
    BASE_TARGET_SAMPLE_MS,
    Math.min(MAX_TARGET_SAMPLE_MS, timerStepMs * TIMER_STEP_MULTIPLIER),
  );
}

/**
 * Selects the 2nd-fastest burst (`p80` when >= 3 bursts) to reject both asymmetric OS
 * preemption slowdowns and single-tick timer-rounding highs.
 */
function selectP80Burst(bursts: readonly BurstMeasurement[]): BurstMeasurement | null {
  if (bursts.length === 0) return null;
  const sortedDesc = [...bursts].sort((a, b) => b.hz - a.hz);
  return (sortedDesc.length >= 3 ? sortedDesc[1] : sortedDesc[0]) ?? null;
}

/**
 * Self-calibrating WebAssembly latency-chain probe estimating the active CPU core's clock rate.
 * Compiles lazily on first use and gracefully disables itself if WebAssembly is unavailable.
 */
export class HostClockProbe {
  private wasmExports: HostClockWasmExports | null = null;
  private initFailed = false;
  private calibrated = false;
  private targetSampleMs = BASE_TARGET_SAMPLE_MS;
  private iters = INITIAL_ITERS;
  private smoothedHz: number | null = null;
  private crossCheckRatio = 1;
  private lowConfidence = false;
  private sink = 0;

  /** Returns `true` if WebAssembly is supported and the probe module compiles successfully. */
  isAvailable(): boolean {
    return this.ensureInitialized();
  }

  /** Clears the EMA smoothing history while preserving the compiled module and calibration. */
  reset(): void {
    this.smoothedHz = null;
  }

  /**
   * Executes a multi-burst `add+xor` latency-chain probe (5 sub-bursts, 2nd-fastest selected)
   * to reject OS preemption dips and timer quantization. Returns `null` if WebAssembly is
   * unavailable or the timer failed to advance.
   */
  sample(smooth = true): HostClockSample | null {
    if (!this.ensureInitialized() || !this.wasmExports) {
      return null;
    }
    if (!this.calibrated) {
      this.calibrate(this.wasmExports);
    }

    const exports = this.wasmExports;
    const bursts: BurstMeasurement[] = [];
    let currentIters = this.iters;
    for (let i = 0; i < AUTO_SUB_BURSTS; i++) {
      const m = this.measureSingleBurst(exports, currentIters);
      if (m !== null) {
        bursts.push(m);
        currentIters = m.iters;
      }
    }

    const chosen = selectP80Burst(bursts);
    if (chosen === null) {
      return null;
    }

    this.iters = clampIters(chosen.iters * (this.targetSampleMs / chosen.dtMs));
    const rawHz = chosen.hz;
    let estHostHz = rawHz;
    if (smooth) {
      this.smoothedHz =
        this.smoothedHz === null ? rawHz : this.smoothedHz * (1 - EMA_ALPHA) + rawHz * EMA_ALPHA;
      estHostHz = this.smoothedHz;
    }

    return {
      estHostHz,
      rawHz,
      lowConfidence: this.lowConfidence,
      crossCheckRatio: this.crossCheckRatio,
    };
  }

  /**
   * Runs a high-precision on-demand calibration burst (9 longer sub-bursts with `p80` rejection
   * plus a fresh 5-pair `mul+xor` cross-check). Directly anchors EMA state with zero lag.
   */
  sampleDeep(): HostClockSample | null {
    if (!this.ensureInitialized() || !this.wasmExports) {
      return null;
    }
    if (!this.calibrated) {
      this.calibrate(this.wasmExports);
    }

    const exports = this.wasmExports;
    const deepTargetMs = Math.max(DEEP_MIN_SAMPLE_MS, this.targetSampleMs);
    let deepIters = clampIters(this.iters * (deepTargetMs / this.targetSampleMs));
    const bursts: BurstMeasurement[] = [];
    for (let i = 0; i < DEEP_SUB_BURSTS; i++) {
      const m = this.measureSingleBurst(exports, deepIters);
      if (m !== null) {
        bursts.push(m);
        deepIters = m.iters;
      }
    }

    const chosen = selectP80Burst(bursts);
    if (chosen === null) {
      return null;
    }

    this.iters = clampIters(chosen.iters * (this.targetSampleMs / chosen.dtMs));
    this.runCrossCheck(exports, CROSS_CHECK_PAIRS);
    this.smoothedHz = chosen.hz;

    return {
      estHostHz: chosen.hz,
      rawHz: chosen.hz,
      lowConfidence: this.lowConfidence,
      crossCheckRatio: this.crossCheckRatio,
    };
  }

  /**
   * Takes `count` back-to-back unsmoothed samples and returns the median by `estHostHz`.
   * Ideal for CLI benchmarks to capture each workload's live thermal/DVFS clock without carryover.
   */
  sampleMedian(count = 3): HostClockSample | null {
    const samples: HostClockSample[] = [];
    const safeCount = Math.max(1, Math.round(count));
    for (let i = 0; i < safeCount; i++) {
      const s = this.sample(false);
      if (s !== null) {
        samples.push(s);
      }
    }
    if (samples.length === 0) {
      return null;
    }
    samples.sort((a, b) => a.estHostHz - b.estHostHz);
    return samples[samples.length >>> 1] ?? null;
  }

  private measureSingleBurst(
    exports: HostClockWasmExports,
    startIters: number,
  ): BurstMeasurement | null {
    let iters = clampIters(startIters);
    let dtMs = 0;
    for (let attempt = 0; attempt < 2; attempt++) {
      const t0 = performance.now();
      this.sink ^= exports.addXor(iters, ADD_Y, XOR_Z);
      dtMs = performance.now() - t0;
      if (dtMs >= MIN_VALID_SAMPLE_MS || iters >= MAX_ITERS) {
        break;
      }
      iters = clampIters(iters * 2);
    }

    if (!(dtMs > 0) || !Number.isFinite(dtMs)) {
      return null;
    }
    const hz = (iters * ADD_XOR_CYCLES_PER_ITER * 1000) / dtMs;
    if (!(hz > 0) || !Number.isFinite(hz)) {
      return null;
    }
    return { hz, dtMs, iters };
  }

  private ensureInitialized(): boolean {
    if (this.wasmExports !== null) return true;
    if (this.initFailed) return false;
    if (typeof WebAssembly === 'undefined') {
      this.initFailed = true;
      return false;
    }
    try {
      const mod = new WebAssembly.Module(buildHostClockWasmBytes());
      const inst = new WebAssembly.Instance(mod);
      const addXor = inst.exports.addXor;
      const mulXor = inst.exports.mulXor;
      if (typeof addXor !== 'function' || typeof mulXor !== 'function') {
        this.initFailed = true;
        return false;
      }
      this.wasmExports = {
        addXor: addXor as HostClockWasmExports['addXor'],
        mulXor: mulXor as HostClockWasmExports['mulXor'],
      };
      return true;
    } catch {
      this.initFailed = true;
      return false;
    }
  }

  private calibrate(exports: HostClockWasmExports): void {
    this.calibrated = true;
    this.targetSampleMs = computeTargetSampleMs(measureTimerResolutionMs());

    // Tier-up warmup so optimizing WASM compilation (e.g. TurboFan) completes before timing.
    const addWarmStart = performance.now();
    for (let i = 0; i < WARMUP_ADD_MAX_ROUNDS; i++) {
      this.sink ^= exports.addXor(INITIAL_ITERS, ADD_Y, XOR_Z);
      if (performance.now() - addWarmStart >= WARMUP_ADD_TARGET_MS) {
        break;
      }
    }
    const mulWarmStart = performance.now();
    for (let i = 0; i < WARMUP_MUL_MAX_ROUNDS; i++) {
      this.sink ^= exports.mulXor(INITIAL_ITERS >>> 1, MUL_K, XOR_Z);
      if (performance.now() - mulWarmStart >= WARMUP_MUL_TARGET_MS) {
        break;
      }
    }

    // Tune iteration count toward targetSampleMs.
    const warmStart = performance.now();
    this.sink ^= exports.addXor(INITIAL_ITERS, ADD_Y, XOR_Z);
    const warmDtMs = performance.now() - warmStart;
    if (warmDtMs >= MIN_VALID_SAMPLE_MS) {
      this.iters = clampIters(INITIAL_ITERS * (this.targetSampleMs / warmDtMs));
    } else {
      this.iters = MAX_ITERS;
    }

    this.runCrossCheck(exports, CROSS_CHECK_PAIRS);
    // Prevent dead-field warnings while keeping the sink observable.
    if (this.sink === 0x7fffffff) {
      this.sink = 1;
    }
  }

  private runCrossCheck(exports: HostClockWasmExports, pairs: number): void {
    const checkAddIters = clampIters(Math.round(this.iters * 0.5));
    const checkMulIters = Math.max(1_000, checkAddIters >>> 1);
    const ratios: number[] = [];
    for (let i = 0; i < pairs; i++) {
      const t0 = performance.now();
      this.sink ^= exports.addXor(checkAddIters, ADD_Y, XOR_Z);
      const addDt = performance.now() - t0;

      const t1 = performance.now();
      this.sink ^= exports.mulXor(checkMulIters, MUL_K, XOR_Z);
      const mulDt = performance.now() - t1;

      if (addDt >= MIN_VALID_SAMPLE_MS && mulDt >= MIN_VALID_SAMPLE_MS) {
        const addHz = (checkAddIters * ADD_XOR_CYCLES_PER_ITER * 1000) / addDt;
        const mulHz = (checkMulIters * MUL_XOR_CYCLES_PER_ITER * 1000) / mulDt;
        if (addHz > 0 && Number.isFinite(mulHz)) {
          ratios.push(mulHz / addHz);
        }
      }
    }

    const medianRatio = medianOf(ratios);
    this.crossCheckRatio = Number.isFinite(medianRatio) ? medianRatio : Number.NaN;
    this.lowConfidence =
      !Number.isFinite(this.crossCheckRatio) ||
      this.crossCheckRatio < CROSS_CHECK_MIN_RATIO ||
      this.crossCheckRatio > CROSS_CHECK_MAX_RATIO;
  }
}
