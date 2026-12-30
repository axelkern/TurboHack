/**
 * Purpose: Unified DOM-free emulation statistics engine providing exact 500 ms sub-buckets
 * combined into a 2 Hz sliding 1.0 s window (single source of truth for Status Bar, Frequency
 * Overlay, and `Peak Freq >= Overlay`) and disjoint 1.0 s buckets (1 Hz `Last 1s`, `5s Trim`,
 * 60-second charts, and paired `Since Change` host telemetry), plus fixed 6-scope accumulation
 * (`Last 1s` / `5s Trim` / `Since Change` / `Since Reset` / `ROM` / `Manual`), pre-start `Ready`
 * gating, and CSV export formatting.
 * Public API: StatsScopeId, StatsScopeSummary, StatsHistoryPoint, StatsViewSnapshot,
 * UnifiedPeakFrequencyState, LiveSlidingSpeedState, LiveSlidingVramState,
 * UnifiedPeakVramState, LiveVramHudState, STATS_SUB_BUCKET_MS, STATS_BUCKET_MS,
 * STATS_MIN_PEAK_MS, STATS_TRIM_WINDOW, STATS_HISTORY_CAPACITY, computeTrimmedMean(),
 * formatStatsDuration(), formatStatsHostCycles(), formatStatsCsv(), StatsCollector.
 * Usage: const stats = new StatsCollector(); stats.onSnapshot(snap, performance.now(), isThrottled);
 */

import type { CpuSnapshot } from '../memory/controlProtocol.js';
import { ActualRunState, HostClockFlag, type ActualRunStateValue } from '../memory/memoryLayout.js';

/** Fixed 6 time-window scope identifiers displayed as columns in the Statistics table. */
export type StatsScopeId = 'last1s' | 'trim5s' | 'sinceChange' | 'sinceReset' | 'rom' | 'manual';

/** Aggregated performance and state-time summary for a single statistics column. */
export interface StatsScopeSummary {
  readonly effectiveHz: number;
  readonly peakHz: number;
  readonly hostClockHz: number;
  readonly hostClockLowConfidence: boolean;
  readonly hostClockRatioMilli: number;
  readonly hostCyclesPerGuest: number;
  readonly isMaxMode: boolean;
  readonly cycles: bigint;
  readonly activeExecMs: number;
  readonly throttledSleepMs: number;
  readonly kbdIdleMs: number;
  readonly runTimeMs: number;
  readonly vramWrites: bigint;
  readonly vramWritesPerSec: number;
  readonly peakVramWritesPerSec: number;
  readonly vramRunTimeMs: number;
  readonly vramCycles: bigint;
  readonly vramWritesPerMcyc: number;
}

/** One 1-second sample plotted in the Task-Manager-style 60 s history charts. */
export interface StatsHistoryPoint {
  readonly effectiveHz: number;
  readonly isThrottled: boolean;
  readonly hostClockGhz: number;
  readonly hostCyclesPerGuest: number;
  readonly hostLowConfidence: boolean;
  readonly activePct: number;
  readonly throttledPct: number;
  readonly kbdIdlePct: number;
}

/** Immutable snapshot returned by `StatsCollector.getSnapshot()` for table & chart rendering. */
export interface StatsViewSnapshot {
  readonly scopes: Record<StatsScopeId, StatsScopeSummary>;
  readonly history: readonly StatsHistoryPoint[];
  readonly chartPaused: boolean;
  readonly chartAutoFrozen: boolean;
  readonly ready: boolean;
  readonly isThrottled: boolean;
  readonly autoHostProbe: boolean;
  readonly hostClockLive: boolean;
  readonly canCalibrateHost: boolean;
  readonly vramEnabled: boolean;
  readonly runState: ActualRunStateValue;
}

/** Highest unified sliding 1.0 s speeds observed since reset and across resets for the ROM. */
export interface UnifiedPeakFrequencyState {
  readonly peakSinceResetHz: number;
  readonly peakForRomHz: number;
}

/** Exact 2 Hz sliding 1.0 s speed shared by the Status Bar and Frequency Overlay. */
export interface LiveSlidingSpeedState {
  readonly hz: number;
  readonly seq: number;
}

/** Exact 2 Hz sliding 1.0 s VRAM write rate (16-bit words/s). */
export interface LiveSlidingVramState {
  readonly wordsPerSec: number;
  readonly seq: number;
}

/** Highest unified sliding 1.0 s VRAM write rates observed since reset and for the ROM. */
export interface UnifiedPeakVramState {
  readonly peakSinceResetWordsPerSec: number;
  readonly peakForRomWordsPerSec: number;
}

/** Unified opt-in VRAM telemetry snapshot consumed by Details HUD and FPS tooltip. */
export interface LiveVramHudState {
  readonly enabled: boolean;
  readonly hasData: boolean;
  readonly liveWordsPerSec: number;
  readonly seq: number;
  readonly peakSinceResetWordsPerSec: number;
  readonly peakForRomWordsPerSec: number;
  readonly sinceResetAvgWordsPerSec: number;
  readonly sinceResetWrites: bigint;
  readonly sinceResetWritesPerMcyc: number;
  readonly sinceResetVramCycles: bigint;
}

const DISABLED_VRAM_HUD_STATE: LiveVramHudState = Object.freeze({
  enabled: false,
  hasData: false,
  liveWordsPerSec: 0,
  seq: 0,
  peakSinceResetWordsPerSec: 0,
  peakForRomWordsPerSec: 0,
  sinceResetAvgWordsPerSec: 0,
  sinceResetWrites: 0n,
  sinceResetWritesPerMcyc: 0,
  sinceResetVramCycles: 0n,
});

/** Sub-bucket duration in milliseconds (`2 Hz` sliding `1.0 s` window resolution). */
export const STATS_SUB_BUCKET_MS = 500;

/** Unified statistics bucket duration in milliseconds (`1 Hz` = two `500 ms` sub-buckets). */
export const STATS_BUCKET_MS = 1_000;

/** Minimum active+throttled execution duration (ms) to latch Peak Freq, held overlay, or chart point. */
export const STATS_MIN_PEAK_MS = 50;

/** Number of recent 1-second buckets used for the outlier-filtered trimmed average. */
export const STATS_TRIM_WINDOW = 5;

/** Maximum number of 1-second points retained in the chart rolling history. */
export const STATS_HISTORY_CAPACITY = 60;

interface SubBucket {
  readonly cycles: bigint;
  readonly activeExecMs: number;
  readonly throttledSleepMs: number;
  readonly kbdIdleMs: number;
  readonly totalWallMs: number;
  readonly vramWrites: bigint;
  readonly vramActiveMs: number;
  readonly vramSleepMs: number;
  readonly vramKbdMs: number;
  readonly vramTotalWallMs: number;
  readonly vramCycles: bigint;
  readonly maxActiveMs: number;
  readonly maxCycles: bigint;
  readonly changeMaxActiveMs: number;
  readonly changeMaxCycles: bigint;
  readonly pureSinceChangeGen: number | null;
  readonly pureManualGen: number | null;
  readonly hostClockHz: number;
}

interface CompletedBucket {
  readonly cycles: bigint;
  readonly activeExecMs: number;
  readonly throttledSleepMs: number;
  readonly kbdIdleMs: number;
  readonly totalWallMs: number;
  readonly effectiveHz: number;
  readonly vramWrites: bigint;
  readonly vramActiveMs: number;
  readonly vramSleepMs: number;
  readonly vramKbdMs: number;
  readonly vramTotalWallMs: number;
  readonly vramWritesPerSec: number;
  readonly vramCycles: bigint;
  readonly vramWritesPerMcyc: number;
  readonly hostClockHz: number;
  readonly hostClockLowConfidence: boolean;
  readonly hostClockRatioMilli: number;
  readonly hostCyclesPerGuest: number;
  readonly isMaxMode: boolean;
}

interface OpenBucketSlice {
  cycles: bigint;
  activeMs: number;
  sleepMs: number;
  kbdMs: number;
  vramWrites: bigint;
  vramCycles: bigint;
  vramActiveMs: number;
  vramSleepMs: number;
  vramKbdMs: number;
  readonly vramEnabled: boolean;
  isMaxMode: boolean;
  readonly sinceChangeGen: number;
  readonly manualGen: number;
}

interface ScopeAccumulator {
  cycles: bigint;
  activeExecMs: number;
  throttledSleepMs: number;
  kbdIdleMs: number;
  vramWrites: bigint;
  vramCycles: bigint;
  vramActiveMs: number;
  vramSleepMs: number;
  vramKbdMs: number;
  peakVramWritesPerSec: number;
  pairedHostCycles: number;
  pairedActiveMs: number;
  pairedGuestCycles: bigint;
  peakBucketHz: number;
  hostClockLowConfidence: boolean;
  hostClockLastRatioMilli: number;
}

const CUMULATIVE_SCOPES = ['sinceChange', 'sinceReset', 'rom', 'manual'] as const;
type CumulativeScopeId = (typeof CUMULATIVE_SCOPES)[number];

function createEmptyAccumulator(): ScopeAccumulator {
  return {
    cycles: 0n,
    activeExecMs: 0,
    throttledSleepMs: 0,
    kbdIdleMs: 0,
    vramWrites: 0n,
    vramCycles: 0n,
    vramActiveMs: 0,
    vramSleepMs: 0,
    vramKbdMs: 0,
    peakVramWritesPerSec: 0,
    pairedHostCycles: 0,
    pairedActiveMs: 0,
    pairedGuestCycles: 0n,
    peakBucketHz: 0,
    hostClockLowConfidence: false,
    hostClockLastRatioMilli: 0,
  };
}

function resetAccumulator(acc: ScopeAccumulator): void {
  acc.cycles = 0n;
  acc.activeExecMs = 0;
  acc.throttledSleepMs = 0;
  acc.kbdIdleMs = 0;
  acc.vramWrites = 0n;
  acc.vramCycles = 0n;
  acc.vramActiveMs = 0;
  acc.vramSleepMs = 0;
  acc.vramKbdMs = 0;
  acc.peakVramWritesPerSec = 0;
  acc.pairedHostCycles = 0;
  acc.pairedActiveMs = 0;
  acc.pairedGuestCycles = 0n;
  acc.peakBucketHz = 0;
  acc.hostClockLowConfidence = false;
  acc.hostClockLastRatioMilli = 0;
}

function createEmptySummary(): StatsScopeSummary {
  return {
    effectiveHz: 0,
    peakHz: 0,
    hostClockHz: 0,
    hostClockLowConfidence: false,
    hostClockRatioMilli: 0,
    hostCyclesPerGuest: 0,
    isMaxMode: false,
    cycles: 0n,
    activeExecMs: 0,
    throttledSleepMs: 0,
    kbdIdleMs: 0,
    runTimeMs: 0,
    vramWrites: 0n,
    vramWritesPerSec: 0,
    peakVramWritesPerSec: 0,
    vramRunTimeMs: 0,
    vramCycles: 0n,
    vramWritesPerMcyc: 0,
  };
}

function computeVramWritesPerMcyc(vramWrites: bigint, vramCycles: bigint): number {
  return vramCycles > 0n ? (Number(vramWrites) * 1_000_000) / Number(vramCycles) : 0;
}

/**
 * Computes the trimmed mean of finite values: drops the single lowest and single highest sample
 * when `n >= 3`. By default ignores non-positive values; pass `includeZeros = true` to include
 * `0` samples (e.g., `WAITING_KBD` idle seconds in the `5s Trim` frequency column).
 */
export function computeTrimmedMean(values: readonly number[], includeZeros = false): number {
  const valid: number[] = [];
  for (const v of values) {
    if (Number.isFinite(v) && (includeZeros ? v >= 0 : v > 0)) {
      valid.push(v);
    }
  }
  if (valid.length === 0) return 0;
  if (valid.length <= 2) {
    let sum = 0;
    for (const v of valid) sum += v;
    return sum / valid.length;
  }
  valid.sort((a, b) => a - b);
  let sum = 0;
  for (let i = 1; i < valid.length - 1; i++) {
    sum += valid[i] ?? 0;
  }
  return sum / (valid.length - 2);
}

/** Formats a duration in milliseconds with optional percentage share of `refTotalMs`. */
export function formatStatsDuration(ms: number, refTotalMs: number, includePct = true): string {
  const safe = Math.max(0, Number.isFinite(ms) ? ms : 0);
  let base: string;
  if (safe < 999.5) {
    base = `${Math.round(safe)} ms`;
  } else if (safe < 59_950) {
    base = `${(safe / 1_000).toFixed(1)} s`;
  } else if (safe < 3_599_500) {
    const totalSec = Math.round(safe / 1_000);
    const min = Math.floor(totalSec / 60);
    const sec = totalSec % 60;
    base = `${min}m ${String(sec).padStart(2, '0')}s`;
  } else {
    const totalMin = Math.round(safe / 60_000);
    const hr = Math.floor(totalMin / 60);
    const min = totalMin % 60;
    base = `${hr}h ${String(min).padStart(2, '0')}m`;
  }
  if (!includePct || !(refTotalMs > 0)) {
    return base;
  }
  const pct = Math.min(100, Math.round((safe * 100) / refTotalMs));
  return `${base} (${pct}%)`;
}

/** Formats estimated host cycles per guest cycle (`~0.64 cyc`, `~12.5 cyc`, `~145 cyc`). */
export function formatStatsHostCycles(ratio: number, lowConfidence = false): string {
  if (!(ratio > 0) || !Number.isFinite(ratio)) {
    return '—';
  }
  const suffix = lowConfidence ? ' (?)' : '';
  if (ratio < 10) return `~${ratio.toFixed(2)} cyc${suffix}`;
  if (ratio < 100) return `~${ratio.toFixed(1)} cyc${suffix}`;
  return `~${Math.round(ratio).toLocaleString('en-US')} cyc${suffix}`;
}

function escapeCsvCell(value: string): string {
  if (value.includes(',') || value.includes('"') || value.includes('\n')) {
    return `"${value.replaceAll('"', '""')}"`;
  }
  return value;
}

/**
 * Formats the fixed 6-column statistics matrix as RFC 4180 CSV for clipboard export.
 */
export function formatStatsCsv(view: StatsViewSnapshot, romName: string): string {
  const columns: readonly { readonly id: StatsScopeId; readonly label: string }[] = [
    { id: 'last1s', label: 'Last 1s' },
    { id: 'trim5s', label: '5s Trim' },
    { id: 'sinceChange', label: 'Since Change' },
    { id: 'sinceReset', label: 'Since Reset' },
    { id: 'rom', label: 'ROM' },
    { id: 'manual', label: 'Manual' },
  ];

  const lines: string[] = [];
  lines.push(
    [`Metric (${romName || '—'})`, ...columns.map((c) => c.label)].map(escapeCsvCell).join(','),
  );

  const pushRow = (label: string, getValue: (s: StatsScopeSummary) => string): void => {
    lines.push(
      [label, ...columns.map((c) => getValue(view.scopes[c.id]))].map(escapeCsvCell).join(','),
    );
  };

  pushRow('Frequency (Hz)', (s) => (s.effectiveHz > 0 ? s.effectiveHz.toFixed(1) : '0'));
  pushRow('Peak Freq (Hz)', (s) => (s.peakHz > 0 ? s.peakHz.toFixed(1) : '0'));
  pushRow('Host Clock (GHz)', (s) => (s.hostClockHz > 0 ? (s.hostClockHz / 1e9).toFixed(3) : ''));
  pushRow('Host / Guest (cyc)', (s) =>
    s.hostCyclesPerGuest > 0 ? s.hostCyclesPerGuest.toFixed(3) : '',
  );
  pushRow('Cycles', (s) => s.cycles.toString());
  pushRow('Active Exec (ms)', (s) => s.activeExecMs.toFixed(1));
  pushRow('Throttled Sleep (ms)', (s) => s.throttledSleepMs.toFixed(1));
  pushRow('KBD Idle (ms)', (s) => s.kbdIdleMs.toFixed(1));
  pushRow('Run Time (ms)', (s) => s.runTimeMs.toFixed(1));
  if (view.vramEnabled) {
    pushRow('VRAM Rate (words/s)', (s) =>
      s.vramWritesPerSec > 0 ? s.vramWritesPerSec.toFixed(1) : '0',
    );
    pushRow('Peak VRAM (words/s)', (s) =>
      s.peakVramWritesPerSec > 0 ? s.peakVramWritesPerSec.toFixed(1) : '0',
    );
    pushRow('VRAM / Mcyc (words/Mcyc)', (s) =>
      s.vramCycles > 0n ? s.vramWritesPerMcyc.toFixed(1) : '',
    );
    pushRow('VRAM Writes (words)', (s) => s.vramWrites.toString());
  }
  return lines.join('\n');
}

function summarizeAccumulator(
  acc: ScopeAccumulator,
  includeHostTelemetry: boolean,
): StatsScopeSummary {
  const runTimeMs = acc.activeExecMs + acc.throttledSleepMs + acc.kbdIdleMs;
  const runningWallMs = acc.activeExecMs + acc.throttledSleepMs;
  const effectiveHz = runningWallMs > 0 ? (Number(acc.cycles) * 1_000) / runningWallMs : 0;
  // Pure monotonic read: returns 0 (rendered as —) until >= 1 s completes, never decreases.
  const peakHz = acc.peakBucketHz;
  const vramRunTimeMs = acc.vramActiveMs + acc.vramSleepMs + acc.vramKbdMs;
  const vramRunningWallMs = acc.vramActiveMs + acc.vramSleepMs;
  const vramWritesPerSec =
    vramRunningWallMs > 0 ? (Number(acc.vramWrites) * 1_000) / vramRunningWallMs : 0;
  const peakVramWritesPerSec = acc.peakVramWritesPerSec;
  const vramWritesPerMcyc = computeVramWritesPerMcyc(acc.vramWrites, acc.vramCycles);
  const hostClockHz =
    includeHostTelemetry && acc.pairedActiveMs > 0
      ? (acc.pairedHostCycles * 1_000) / acc.pairedActiveMs
      : 0;
  const hostCyclesPerGuest =
    includeHostTelemetry && acc.pairedHostCycles > 0 && acc.pairedGuestCycles > 0n
      ? acc.pairedHostCycles / Number(acc.pairedGuestCycles)
      : 0;
  return {
    effectiveHz,
    peakHz,
    hostClockHz,
    hostClockLowConfidence: hostClockHz > 0 ? acc.hostClockLowConfidence : false,
    hostClockRatioMilli: hostClockHz > 0 ? acc.hostClockLastRatioMilli : 0,
    hostCyclesPerGuest,
    isMaxMode: includeHostTelemetry && acc.pairedActiveMs > 0,
    cycles: acc.cycles,
    activeExecMs: acc.activeExecMs,
    throttledSleepMs: acc.throttledSleepMs,
    kbdIdleMs: acc.kbdIdleMs,
    runTimeMs,
    vramWrites: acc.vramWrites,
    vramWritesPerSec,
    peakVramWritesPerSec,
    vramRunTimeMs,
    vramCycles: acc.vramCycles,
    vramWritesPerMcyc,
  };
}

/**
 * Collects exact 1.0 s buckets with remainder carry-over, 5-second trimmed averages, fixed
 * cumulative scopes, pre-start `Ready` gating, and 60-second chart history from worker snapshots.
 */
export class StatsCollector {
  private readonly scopes: Record<CumulativeScopeId, ScopeAccumulator> = {
    sinceChange: createEmptyAccumulator(),
    sinceReset: createEmptyAccumulator(),
    rom: createEmptyAccumulator(),
    manual: createEmptyAccumulator(),
  };

  private subBuckets: SubBucket[] = [];
  private pendingPairSub: SubBucket | null = null;
  private live1sHz = 0;
  private live1sSeq = 0;
  private vramCountingEnabled = false;
  private live1sVramWordsPerSec = 0;
  private live1sVramSeq = 0;
  private last1s: CompletedBucket | null = null;
  private recentBuckets: CompletedBucket[] = [];
  private history: StatsHistoryPoint[] = [];

  private historyEnabled = false;
  private chartPaused = false;
  private autoHostProbe = true;
  private runState: ActualRunStateValue = ActualRunState.PAUSED;
  private hasStarted = false;
  private isThrottled = false;
  private lastActualMode: number | null = null;

  // Baseline for delta extraction from worker snapshots.
  private hasBaseline = false;
  private lastStatsEpoch = 0;
  private awaitingNewEpoch = false;
  private awaitedOldEpoch = 0;
  private lastWorkerCycles = 0n;
  private lastWorkerVramWrites = 0n;
  private lastWorkerActiveMs = 0;
  private lastWorkerSleepMs = 0;
  private lastWorkerKbdMs = 0;

  // Distinct host clock probe tracking.
  private lastHostClockSeq = 0;
  private lastHostClockHz = 0;
  private lastHostClockLowConfidence = false;
  private lastHostClockRatioMilli = 0;

  // Chronological FIFO queue of open slices awaiting exact 1,000 ms bucketization.
  // Eliminates exponential remainder leak when transitioning into WAITING_KBD.
  private openSlices: OpenBucketSlice[] = [];
  private sinceChangeGen = 0;
  private manualGen = 0;
  private bucketHostSumHz = 0;
  private bucketHostCount = 0;

  // Local WAITING_KBD estimation so UI ticks advance smoothly without double-counting on wake.
  private localKbdAnchorMs: number | null = null;
  private localKbdPendingMs = 0;

  /** Enables or disables recording into the 60-second chart history ring. */
  setHistoryEnabled(enabled: boolean): void {
    this.historyEnabled = enabled;
  }

  /** Pauses or resumes appending new points to the chart history ring. */
  setChartPaused(paused: boolean): void {
    this.chartPaused = paused;
  }

  /** Tracks whether periodic Max-mode host-clock probing is enabled by the user. */
  setAutoHostProbeEnabled(enabled: boolean): void {
    this.autoHostProbe = enabled;
  }

  /** Enables or disables opt-in VRAM write rate telemetry accumulation. */
  setVramCountingEnabled(enabled: boolean): void {
    this.vramCountingEnabled = enabled;
    if (!enabled) {
      this.live1sVramWordsPerSec = 0;
      this.live1sVramSeq = 0;
    }
  }

  /** Clears all recorded chart history points. */
  clearHistory(): void {
    this.history = [];
  }

  /** Resets only the `Manual` scope accumulator. */
  resetManual(): void {
    resetAccumulator(this.scopes.manual);
    this.manualGen++;
  }

  /** Clears all scopes, buckets, peaks, and history when loading a new ROM. */
  onRomLoaded(): void {
    for (const id of CUMULATIVE_SCOPES) {
      resetAccumulator(this.scopes[id]);
    }
    this.sinceChangeGen++;
    this.manualGen++;
    this.resetSubBucketWindow();
    this.last1s = null;
    this.recentBuckets = [];
    this.history = [];
    this.resetOpenBucket();
    this.clearLocalParked();
    this.hasStarted = false;
    this.runState = ActualRunState.PAUSED;
    this.lastActualMode = null;
    this.awaitingNewEpoch = this.hasBaseline;
    this.awaitedOldEpoch = this.lastStatsEpoch;
    this.clearHostProbeState();
  }

  /** Clears rolling windows (`Last 1s`/`5s Trim`), `Since Change`, and `Since Reset`; preserves `ROM`, `Manual`, and charts. */
  onReset(autoStart = false): void {
    this.resetSinceChange();
    resetAccumulator(this.scopes.sinceReset);
    this.resetSubBucketWindow();
    this.last1s = null;
    this.recentBuckets = [];
    this.resetOpenBucket();
    this.clearLocalParked();
    this.lastActualMode = null;
    this.awaitingNewEpoch = this.hasBaseline;
    this.awaitedOldEpoch = this.lastStatsEpoch;
    this.hasStarted = autoStart;
    if (!autoStart) {
      this.runState = ActualRunState.PAUSED;
    }
  }

  /** Restarts `Since Change` when resuming from Pause/Halt/Fault while keeping `last1s` held until new data arrives. */
  onResume(): void {
    this.resetSinceChange();
    this.resetOpenBucket();
    this.resetSubBucketWindow(false);
    this.clearLocalParked();
    this.hasStarted = true;
  }

  /** Restarts `Since Change` on target speed or mode change while letting `Last 1s`/`5s Trim` transition smoothly. */
  onSpeedOrModeChange(): void {
    this.resetSinceChange();
  }

  /**
   * Handles user execution-mode switches (`JS JIT <-> Wasm JIT <-> Interpreter`).
   * While actively running, defers the single `Since Change` reset to the authoritative
   * `snap.actualMode` transition in `onSnapshot()` so in-flight old-mode cycles cannot leak into
   * the new scope or cause a double reset. While paused/halted/waiting-KBD, resets immediately.
   */
  onExecutionModeChange(): void {
    const isActivelyRunning =
      this.hasStarted &&
      (this.runState === ActualRunState.RUNNING ||
        this.runState === ActualRunState.SLEEPING_THROTTLED);
    if (!isActivelyRunning) {
      this.resetSinceChange();
      this.lastActualMode = null;
    }
  }

  /** Returns the latest 2 Hz sliding `1.0 s` speed (`hz === 0` until a full `1.0 s` completes). */
  getLiveSlidingSpeed(): LiveSlidingSpeedState {
    return { hz: this.live1sHz, seq: this.live1sSeq };
  }

  /** Returns the unified Peak frequencies matching the `Since Reset` and `ROM` table cells. */
  getPeakFrequencyState(): UnifiedPeakFrequencyState {
    return {
      peakSinceResetHz: summarizeAccumulator(this.scopes.sinceReset, false).peakHz,
      peakForRomHz: summarizeAccumulator(this.scopes.rom, false).peakHz,
    };
  }

  /** Returns the latest 2 Hz sliding `1.0 s` VRAM write rate in 16-bit words/s. */
  getLiveSlidingVram(): LiveSlidingVramState {
    return { wordsPerSec: this.live1sVramWordsPerSec, seq: this.live1sVramSeq };
  }

  /** Returns the unified Peak VRAM write rates matching the `Since Reset` and `ROM` cells. */
  getPeakVramState(): UnifiedPeakVramState {
    return {
      peakSinceResetWordsPerSec: this.scopes.sinceReset.peakVramWritesPerSec,
      peakForRomWordsPerSec: this.scopes.rom.peakVramWritesPerSec,
    };
  }

  /** Returns a compact VRAM telemetry snapshot for the Details HUD and Status Bar FPS tooltip. */
  getLiveVramHudState(): LiveVramHudState {
    if (!this.vramCountingEnabled) {
      return DISABLED_VRAM_HUD_STATE;
    }
    const sr = this.scopes.sinceReset;
    const srRunningMs = sr.vramActiveMs + sr.vramSleepMs;
    const sinceResetAvgWordsPerSec =
      srRunningMs > 0 ? (Number(sr.vramWrites) * 1_000) / srRunningMs : 0;
    return {
      enabled: true,
      hasData: this.live1sVramSeq > 0,
      liveWordsPerSec: this.live1sVramWordsPerSec,
      seq: this.live1sVramSeq,
      peakSinceResetWordsPerSec: sr.peakVramWritesPerSec,
      peakForRomWordsPerSec: this.scopes.rom.peakVramWritesPerSec,
      sinceResetAvgWordsPerSec,
      sinceResetWrites: sr.vramWrites,
      sinceResetWritesPerMcyc: computeVramWritesPerMcyc(sr.vramWrites, sr.vramCycles),
      sinceResetVramCycles: sr.vramCycles,
    };
  }

  /** Returns `true` when `statsEpoch` belongs to a superseded ROM/reset epoch awaiting worker ack. */
  isStaleEpoch(statsEpoch: number): boolean {
    return this.awaitingNewEpoch && statsEpoch === this.awaitedOldEpoch;
  }

  /**
   * Ingests an authoritative worker snapshot, reconciles state-time deltas (without
   * double-counting parked estimates), splits completed intervals into exact `1,000 ms` buckets,
   * and detects automatic `Since Change` transitions. Returns `true` if a bucket finalized.
   */
  onSnapshot(snap: CpuSnapshot, nowMs: number, isThrottled: boolean): boolean {
    // Ignore stale in-flight snapshots emitted before the worker processed Reset/Load ROM.
    if (this.awaitingNewEpoch) {
      if (snap.statsEpoch === this.awaitedOldEpoch) {
        return false;
      }
      this.awaitingNewEpoch = false;
      this.resetWorkerBaseline(snap.statsEpoch);
    } else if (
      !this.hasBaseline ||
      snap.statsEpoch !== this.lastStatsEpoch ||
      snap.cycles < this.lastWorkerCycles ||
      snap.activeExecMs < this.lastWorkerActiveMs
    ) {
      this.resetWorkerBaseline(snap.statsEpoch);
    }

    const prevRunState = this.runState;
    const wasPausedLike = this.isPausedLike(prevRunState);
    const wasWaitingKbd = prevRunState === ActualRunState.WAITING_KBD;
    const isNowPausedLike = this.isPausedLike(snap.actualRunState);
    const isNowRunning =
      snap.actualRunState === ActualRunState.RUNNING ||
      snap.actualRunState === ActualRunState.SLEEPING_THROTTLED;

    this.isThrottled = isThrottled;
    this.runState = snap.actualRunState;

    if (
      snap.cycles > 0n ||
      snap.activeExecMs > 0 ||
      isNowRunning ||
      snap.actualRunState === ActualRunState.WAITING_KBD
    ) {
      this.hasStarted = true;
    }

    // Flush local KBD idle estimates only while still waiting; on wake the worker reports exact totals.
    if (this.localKbdAnchorMs !== null && snap.actualRunState === ActualRunState.WAITING_KBD) {
      this.flushLocalKbd(nowMs);
    } else {
      this.localKbdAnchorMs = null;
    }

    const dCycles = snap.cycles >= this.lastWorkerCycles ? snap.cycles - this.lastWorkerCycles : 0n;
    const dVramWrites =
      this.vramCountingEnabled && snap.vramWrites >= this.lastWorkerVramWrites
        ? snap.vramWrites - this.lastWorkerVramWrites
        : 0n;
    const rawActiveMs = Math.max(0, snap.activeExecMs - this.lastWorkerActiveMs);
    const rawSleepMs = Math.max(0, snap.throttledSleepMs - this.lastWorkerSleepMs);
    const rawKbdMs = Math.max(0, snap.kbdIdleMs - this.lastWorkerKbdMs);

    this.lastWorkerCycles = snap.cycles;
    this.lastWorkerVramWrites = snap.vramWrites;
    this.lastWorkerActiveMs = snap.activeExecMs;
    this.lastWorkerSleepMs = snap.throttledSleepMs;
    this.lastWorkerKbdMs = snap.kbdIdleMs;

    // Reconcile KBD idle deltas against already-accumulated local estimates to avoid double-counting.
    let dKbdMs = rawKbdMs;
    if (this.localKbdPendingMs > 0) {
      if (dKbdMs >= this.localKbdPendingMs) {
        dKbdMs -= this.localKbdPendingMs;
        this.localKbdPendingMs = 0;
      } else {
        this.localKbdPendingMs -= dKbdMs;
        dKbdMs = 0;
      }
    }

    const vramEnabled = this.vramCountingEnabled;
    const vramCycles = vramEnabled ? dCycles : 0n;
    const vramActiveMs = vramEnabled ? rawActiveMs : 0;
    const vramSleepMs = vramEnabled ? rawSleepMs : 0;
    const vramKbdMs = vramEnabled ? dKbdMs : 0;

    const deltaMaxMode = !isThrottled && rawActiveMs > 0;
    const isSingleStepOnly =
      wasPausedLike &&
      snap.actualRunState === ActualRunState.PAUSED &&
      dCycles <= 1n &&
      rawActiveMs + rawSleepMs < STATS_MIN_PEAK_MS;

    // When waking from Pause/KBD idle or changing effective mode, attribute old KBD time first,
    // then restart Since Change so the new active run starts cleanly.
    const modeChangedWhileRunning =
      isNowRunning && this.lastActualMode !== null && snap.actualMode !== this.lastActualMode;
    const wokeToRunning = isNowRunning && (wasPausedLike || wasWaitingKbd);
    if (modeChangedWhileRunning || wokeToRunning) {
      this.addDeltas(0n, 0, 0, dKbdMs, 0n, 0n, 0, 0, vramKbdMs, vramEnabled, false, true);
      this.resetSinceChange();
      if (wasPausedLike) {
        this.resetOpenBucket();
        this.resetSubBucketWindow(false);
      }
      this.addDeltas(
        dCycles,
        rawActiveMs,
        rawSleepMs,
        0,
        dVramWrites,
        vramCycles,
        vramActiveMs,
        vramSleepMs,
        0,
        vramEnabled,
        deltaMaxMode,
        true,
      );
    } else {
      this.addDeltas(
        dCycles,
        rawActiveMs,
        rawSleepMs,
        dKbdMs,
        dVramWrites,
        vramCycles,
        vramActiveMs,
        vramSleepMs,
        vramKbdMs,
        vramEnabled,
        deltaMaxMode,
        !isSingleStepOnly,
      );
    }

    if (isNowRunning) {
      this.lastActualMode = snap.actualMode;
    }

    // Record each distinct host clock probe sample strictly in Max mode.
    const hostValid = (snap.hostClockFlags & HostClockFlag.VALID) !== 0 && snap.hostClockKhz > 0;
    if (hostValid && snap.hostClockSeq !== this.lastHostClockSeq) {
      this.lastHostClockSeq = snap.hostClockSeq;
      if (!isThrottled) {
        const hz = snap.hostClockKhz * 1_000;
        const lowConf = (snap.hostClockFlags & HostClockFlag.LOW_CONFIDENCE) !== 0;
        this.lastHostClockHz = hz;
        this.lastHostClockLowConfidence = lowConf;
        this.lastHostClockRatioMilli = snap.hostClockRatioMilli;
        this.recordHostProbe(hz);
      }
    }

    const drained = this.drainCompletedBuckets();
    if (isNowPausedLike) {
      this.localKbdAnchorMs = null;
      const finalized = isSingleStepOnly ? false : this.finalizePausedRun();
      return drained || finalized;
    }
    this.localKbdAnchorMs = snap.actualRunState === ActualRunState.WAITING_KBD ? nowMs : null;

    return drained;
  }

  /**
   * Advances `WAITING_KBD` duration estimates locally while the CPU worker sleeps at 0% CPU.
   * Returns `false` immediately when paused/halted/faulted (zero UI updates while frozen).
   */
  tick(nowMs: number): boolean {
    if (this.isPausedLike(this.runState)) {
      return false;
    }
    this.flushLocalKbd(nowMs);
    return this.drainCompletedBuckets();
  }

  /** Produces an immutable view snapshot covering all 6 columns and the 60 s chart history. */
  getSnapshot(): StatsViewSnapshot {
    const last1sSummary = this.last1s ? bucketToSummary(this.last1s) : createEmptySummary();
    const trim5sSummary = this.buildTrim5sSummary();

    return {
      scopes: {
        last1s: last1sSummary,
        trim5s: trim5sSummary,
        sinceChange: summarizeAccumulator(this.scopes.sinceChange, true),
        sinceReset: summarizeAccumulator(this.scopes.sinceReset, false),
        rom: summarizeAccumulator(this.scopes.rom, false),
        manual: summarizeAccumulator(this.scopes.manual, false),
      },
      history: this.history,
      chartPaused: this.chartPaused,
      chartAutoFrozen: this.hasStarted && this.isPausedLike(this.runState),
      ready: !this.hasStarted && this.isPausedLike(this.runState),
      isThrottled: this.isThrottled,
      autoHostProbe: this.autoHostProbe,
      hostClockLive:
        !this.isThrottled && this.autoHostProbe && this.runState === ActualRunState.RUNNING,
      canCalibrateHost: !this.isThrottled && this.runState === ActualRunState.RUNNING,
      vramEnabled: this.vramCountingEnabled,
      runState: this.runState,
    };
  }

  private resetWorkerBaseline(statsEpoch: number): void {
    this.hasBaseline = true;
    this.lastStatsEpoch = statsEpoch;
    this.lastWorkerCycles = 0n;
    this.lastWorkerVramWrites = 0n;
    this.lastWorkerActiveMs = 0;
    this.lastWorkerSleepMs = 0;
    this.lastWorkerKbdMs = 0;
    this.clearLocalParked();
  }

  private resetSinceChange(): void {
    resetAccumulator(this.scopes.sinceChange);
    this.sinceChangeGen++;
  }

  private resetSubBucketWindow(clearVramLive = true): void {
    this.subBuckets = [];
    this.pendingPairSub = null;
    this.live1sHz = 0;
    if (clearVramLive) {
      this.live1sVramWordsPerSec = 0;
      this.live1sVramSeq = 0;
    }
  }

  private resetOpenBucket(): void {
    this.openSlices = [];
    this.bucketHostSumHz = 0;
    this.bucketHostCount = 0;
  }

  private clearLocalParked(): void {
    this.localKbdAnchorMs = null;
    this.localKbdPendingMs = 0;
  }

  private clearHostProbeState(): void {
    this.lastHostClockSeq = 0;
    this.lastHostClockHz = 0;
    this.lastHostClockLowConfidence = false;
    this.lastHostClockRatioMilli = 0;
  }

  private isPausedLike(state: ActualRunStateValue): boolean {
    return (
      state === ActualRunState.PAUSED ||
      state === ActualRunState.HALTED ||
      state === ActualRunState.STOPPED_ERROR
    );
  }

  private flushLocalKbd(nowMs: number): void {
    if (this.localKbdAnchorMs === null) {
      return;
    }
    const dt = Math.max(0, nowMs - this.localKbdAnchorMs);
    this.localKbdAnchorMs = nowMs;
    if (dt <= 0) return;

    this.localKbdPendingMs += dt;
    const vramEnabled = this.vramCountingEnabled;
    this.addDeltas(0n, 0, 0, dt, 0n, 0n, 0, 0, vramEnabled ? dt : 0, vramEnabled, false, true);
  }

  private appendOpenSlice(
    cycles: bigint,
    activeMs: number,
    sleepMs: number,
    kbdMs: number,
    vramWrites: bigint,
    vramCycles: bigint,
    vramActiveMs: number,
    vramSleepMs: number,
    vramKbdMs: number,
    vramEnabled: boolean,
    isMaxMode: boolean,
  ): void {
    const runningMs = activeMs + sleepMs;
    if (runningMs <= 0 && kbdMs <= 0 && cycles === 0n) {
      return;
    }

    // Separate running and KBD-idle segments chronologically so prior active cycles finish
    // in the first bucket instead of bleeding into subsequent WAITING_KBD buckets.
    if (runningMs > 0 || cycles > 0n) {
      this.pushOrCoalesceSlice(
        cycles,
        activeMs,
        sleepMs,
        0,
        vramWrites,
        vramCycles,
        vramActiveMs,
        vramSleepMs,
        0,
        vramEnabled,
        isMaxMode,
      );
    }
    if (kbdMs > 0) {
      this.pushOrCoalesceSlice(0n, 0, 0, kbdMs, 0n, 0n, 0, 0, vramKbdMs, vramEnabled, false);
    }
  }

  private pushOrCoalesceSlice(
    cycles: bigint,
    activeMs: number,
    sleepMs: number,
    kbdMs: number,
    vramWrites: bigint,
    vramCycles: bigint,
    vramActiveMs: number,
    vramSleepMs: number,
    vramKbdMs: number,
    vramEnabled: boolean,
    isMaxMode: boolean,
  ): void {
    const tail = this.openSlices[this.openSlices.length - 1];
    const isKbdOnly =
      kbdMs > 0 &&
      activeMs === 0 &&
      sleepMs === 0 &&
      cycles === 0n &&
      vramWrites === 0n &&
      vramCycles === 0n;
    if (tail) {
      const tailIsKbdOnly =
        tail.kbdMs > 0 &&
        tail.activeMs === 0 &&
        tail.sleepMs === 0 &&
        tail.cycles === 0n &&
        tail.vramWrites === 0n &&
        tail.vramCycles === 0n;
      // Never coalesce across a VRAM-counting toggle boundary so sub-bucket splits stay exact.
      if (tail.vramEnabled === vramEnabled) {
        if (isKbdOnly && tailIsKbdOnly) {
          tail.kbdMs += kbdMs;
          tail.vramKbdMs += vramKbdMs;
          return;
        }
        if (
          !isKbdOnly &&
          !tailIsKbdOnly &&
          tail.isMaxMode === isMaxMode &&
          tail.sinceChangeGen === this.sinceChangeGen &&
          tail.manualGen === this.manualGen
        ) {
          tail.cycles += cycles;
          tail.activeMs += activeMs;
          tail.sleepMs += sleepMs;
          tail.vramWrites += vramWrites;
          tail.vramCycles += vramCycles;
          tail.vramActiveMs += vramActiveMs;
          tail.vramSleepMs += vramSleepMs;
          return;
        }
      }
    }
    this.openSlices.push({
      cycles,
      activeMs,
      sleepMs,
      kbdMs,
      vramWrites,
      vramCycles,
      vramActiveMs,
      vramSleepMs,
      vramKbdMs,
      vramEnabled,
      isMaxMode,
      sinceChangeGen: this.sinceChangeGen,
      manualGen: this.manualGen,
    });
  }

  private addDeltas(
    cycles: bigint,
    activeMs: number,
    sleepMs: number,
    kbdMs: number,
    vramWrites: bigint,
    vramCycles: bigint,
    vramActiveMs: number,
    vramSleepMs: number,
    vramKbdMs: number,
    vramEnabled: boolean,
    isMaxMode: boolean,
    addToBucket: boolean,
  ): void {
    if (
      cycles === 0n &&
      activeMs === 0 &&
      sleepMs === 0 &&
      kbdMs === 0 &&
      vramWrites === 0n &&
      vramCycles === 0n &&
      vramActiveMs === 0 &&
      vramSleepMs === 0 &&
      vramKbdMs === 0
    ) {
      return;
    }
    if (addToBucket) {
      this.appendOpenSlice(
        cycles,
        activeMs,
        sleepMs,
        kbdMs,
        vramWrites,
        vramCycles,
        vramActiveMs,
        vramSleepMs,
        vramKbdMs,
        vramEnabled,
        isMaxMode,
      );
    }

    for (const id of CUMULATIVE_SCOPES) {
      const acc = this.scopes[id];
      acc.cycles += cycles;
      acc.activeExecMs += activeMs;
      acc.throttledSleepMs += sleepMs;
      acc.kbdIdleMs += kbdMs;
      acc.vramWrites += vramWrites;
      acc.vramCycles += vramCycles;
      acc.vramActiveMs += vramActiveMs;
      acc.vramSleepMs += vramSleepMs;
      acc.vramKbdMs += vramKbdMs;
    }
  }

  private latchPeakHz(hz: number, includeChange: boolean, includeManual: boolean): boolean {
    if (!(hz > 0) || !Number.isFinite(hz)) {
      return false;
    }
    let updated = false;
    for (const id of CUMULATIVE_SCOPES) {
      if (id === 'sinceChange' && !includeChange) continue;
      if (id === 'manual' && !includeManual) continue;
      const acc = this.scopes[id];
      if (hz > acc.peakBucketHz) {
        acc.peakBucketHz = hz;
        updated = true;
      }
    }
    return updated;
  }

  private latchPeakVram(
    wordsPerSec: number,
    includeChange: boolean,
    includeManual: boolean,
  ): boolean {
    if (!(wordsPerSec > 0) || !Number.isFinite(wordsPerSec)) {
      return false;
    }
    let updated = false;
    for (const id of CUMULATIVE_SCOPES) {
      if (id === 'sinceChange' && !includeChange) continue;
      if (id === 'manual' && !includeManual) continue;
      const acc = this.scopes[id];
      if (wordsPerSec > acc.peakVramWritesPerSec) {
        acc.peakVramWritesPerSec = wordsPerSec;
        updated = true;
      }
    }
    return updated;
  }

  private pushHistoryPoint(
    effectiveHz: number,
    hostClockHz: number,
    hostCyclesPerGuest: number,
    activeMs: number,
    sleepMs: number,
    kbdMs: number,
    totalWallMs: number,
  ): void {
    if (!this.historyEnabled || this.chartPaused) {
      return;
    }
    const point: StatsHistoryPoint = {
      effectiveHz,
      isThrottled: this.isThrottled,
      hostClockGhz: hostClockHz > 0 ? hostClockHz / 1e9 : 0,
      hostCyclesPerGuest,
      hostLowConfidence: this.lastHostClockLowConfidence,
      activePct: totalWallMs > 0 ? (activeMs * 100) / totalWallMs : 0,
      throttledPct: totalWallMs > 0 ? (sleepMs * 100) / totalWallMs : 0,
      kbdIdlePct: totalWallMs > 0 ? (kbdMs * 100) / totalWallMs : 0,
    };
    this.history.push(point);
    if (this.history.length > STATS_HISTORY_CAPACITY) {
      this.history.shift();
    }
  }

  private finalizePausedRun(): boolean {
    const priorSub = this.pendingPairSub;
    const avgSubHostHz =
      this.bucketHostCount > 0 ? this.bucketHostSumHz / this.bucketHostCount : this.lastHostClockHz;

    let cycles = priorSub ? priorSub.cycles : 0n;
    let activeExecMs = priorSub ? priorSub.activeExecMs : 0;
    let throttledSleepMs = priorSub ? priorSub.throttledSleepMs : 0;
    let kbdIdleMs = priorSub ? priorSub.kbdIdleMs : 0;
    let vramWrites = priorSub ? priorSub.vramWrites : 0n;
    let vramCycles = priorSub ? priorSub.vramCycles : 0n;
    let vramActiveMs = priorSub ? priorSub.vramActiveMs : 0;
    let vramSleepMs = priorSub ? priorSub.vramSleepMs : 0;
    let vramKbdMs = priorSub ? priorSub.vramKbdMs : 0;
    let sliceMaxActiveMs = 0;
    let sliceMaxCycles = 0n;
    let sliceChangeMaxActiveMs = 0;
    let sliceChangeMaxCycles = 0n;
    let pureChange = priorSub ? priorSub.pureSinceChangeGen === this.sinceChangeGen : true;
    let pureManual = priorSub ? priorSub.pureManualGen === this.manualGen : true;

    for (const slice of this.openSlices) {
      cycles += slice.cycles;
      activeExecMs += slice.activeMs;
      throttledSleepMs += slice.sleepMs;
      kbdIdleMs += slice.kbdMs;
      vramWrites += slice.vramWrites;
      vramCycles += slice.vramCycles;
      vramActiveMs += slice.vramActiveMs;
      vramSleepMs += slice.vramSleepMs;
      vramKbdMs += slice.vramKbdMs;
      if (slice.sinceChangeGen !== this.sinceChangeGen) {
        pureChange = false;
      }
      if (slice.manualGen !== this.manualGen) {
        pureManual = false;
      }
      if (slice.isMaxMode) {
        sliceMaxActiveMs += slice.activeMs;
        sliceMaxCycles += slice.cycles;
        if (slice.sinceChangeGen === this.sinceChangeGen) {
          sliceChangeMaxActiveMs += slice.activeMs;
          sliceChangeMaxCycles += slice.cycles;
        }
      }
    }

    this.openSlices = [];
    this.pendingPairSub = null;
    this.bucketHostSumHz = 0;
    this.bucketHostCount = 0;

    const runningMs = activeExecMs + throttledSleepMs;
    const totalWallMs = runningMs + kbdIdleMs;
    const vramRunningMs = vramActiveMs + vramSleepMs;
    const vramTotalWallMs = vramRunningMs + vramKbdMs;
    if (totalWallMs <= 0 && cycles === 0n) {
      this.subBuckets = [];
      return false;
    }

    // Case 1: entire run finished in < 1.0 s (no full 1 s bucket completed yet).
    if (this.last1s === null) {
      this.subBuckets = [];
      const maxActiveMs = (priorSub ? priorSub.maxActiveMs : 0) + sliceMaxActiveMs;
      const maxCycles = (priorSub ? priorSub.maxCycles : 0n) + sliceMaxCycles;
      const effectiveHz = totalWallMs > 0 ? (Number(cycles) * 1_000) / totalWallMs : 0;
      const vramWritesPerSec =
        vramTotalWallMs > 0 ? (Number(vramWrites) * 1_000) / vramTotalWallMs : 0;
      const maxBurstHz = maxActiveMs > 0 ? (Number(maxCycles) * 1_000) / maxActiveMs : 0;

      const priorHostMs = priorSub && priorSub.hostClockHz > 0 ? priorSub.maxActiveMs : 0;
      const sliceHostMs = avgSubHostHz > 0 ? sliceMaxActiveMs : 0;
      const hostNumer =
        (priorSub && priorSub.hostClockHz > 0 ? priorSub.hostClockHz * priorSub.maxActiveMs : 0) +
        (avgSubHostHz > 0 ? avgSubHostHz * sliceMaxActiveMs : 0);
      const hostDenom = priorHostMs + sliceHostMs;
      const hostClockHz = hostDenom > 0 ? hostNumer / hostDenom : 0;
      const bucketIsMaxMode = maxActiveMs > 0;
      const hostCyclesPerGuest =
        bucketIsMaxMode && hostClockHz > 0 && maxBurstHz > 0 ? hostClockHz / maxBurstHz : 0;

      if (priorSub && priorSub.hostClockHz > 0 && priorSub.changeMaxActiveMs > 0) {
        const sc = this.scopes.sinceChange;
        sc.pairedHostCycles += priorSub.hostClockHz * (priorSub.changeMaxActiveMs / 1_000);
        sc.pairedActiveMs += priorSub.changeMaxActiveMs;
        sc.pairedGuestCycles += priorSub.changeMaxCycles;
        sc.hostClockLowConfidence = this.lastHostClockLowConfidence;
        sc.hostClockLastRatioMilli = this.lastHostClockRatioMilli;
      }
      if (avgSubHostHz > 0 && sliceChangeMaxActiveMs > 0) {
        const sc = this.scopes.sinceChange;
        sc.pairedHostCycles += avgSubHostHz * (sliceChangeMaxActiveMs / 1_000);
        sc.pairedActiveMs += sliceChangeMaxActiveMs;
        sc.pairedGuestCycles += sliceChangeMaxCycles;
        sc.hostClockLowConfidence = this.lastHostClockLowConfidence;
        sc.hostClockLastRatioMilli = this.lastHostClockRatioMilli;
      }

      const completed: CompletedBucket = {
        cycles,
        activeExecMs,
        throttledSleepMs,
        kbdIdleMs,
        totalWallMs,
        effectiveHz,
        vramWrites,
        vramActiveMs,
        vramSleepMs,
        vramKbdMs,
        vramTotalWallMs,
        vramWritesPerSec,
        vramCycles,
        vramWritesPerMcyc: computeVramWritesPerMcyc(vramWrites, vramCycles),
        hostClockHz,
        hostClockLowConfidence: this.lastHostClockLowConfidence,
        hostClockRatioMilli: this.lastHostClockRatioMilli,
        hostCyclesPerGuest,
        isMaxMode: bucketIsMaxMode,
      };
      this.last1s = completed;
      this.recentBuckets.push(completed);
      if (this.recentBuckets.length > STATS_TRIM_WINDOW) {
        this.recentBuckets.shift();
      }

      if (runningMs >= STATS_MIN_PEAK_MS && cycles > 0n) {
        const runActiveHz = (Number(cycles) * 1_000) / runningMs;
        this.latchPeakHz(runActiveHz, pureChange, pureManual);
        this.live1sHz = effectiveHz;
        this.live1sSeq++;
        this.pushHistoryPoint(
          effectiveHz,
          hostClockHz,
          hostCyclesPerGuest,
          activeExecMs,
          throttledSleepMs,
          kbdIdleMs,
          totalWallMs,
        );
      }
      if (vramRunningMs >= STATS_MIN_PEAK_MS && vramWrites > 0n) {
        this.latchPeakVram((Number(vramWrites) * 1_000) / vramRunningMs, pureChange, pureManual);
        this.live1sVramWordsPerSec = vramWritesPerSec;
        this.live1sVramSeq++;
      } else if (vramTotalWallMs >= STATS_MIN_PEAK_MS) {
        this.live1sVramWordsPerSec = vramWritesPerSec;
        this.live1sVramSeq++;
      }
      return true;
    }

    // Case 2: run lasted >= 1.0 s — preserve clean 1.0 s buckets in Last 1s/5s Trim/charts,
    // and evaluate the trailing 1.0 s sliding window ending at halt/pause for Peak Freq/VRAM.
    let peakUpdated = false;
    if (runningMs >= STATS_MIN_PEAK_MS && totalWallMs < STATS_BUCKET_MS) {
      let trailCycles = cycles;
      let trailRunningMs = runningMs;
      let trailVramWrites = vramWrites;
      let trailVramRunningMs = vramRunningMs;
      let trailPureChange = pureChange;
      let trailPureManual = pureManual;
      let needPriorMs = STATS_BUCKET_MS - totalWallMs;

      for (let i = this.subBuckets.length - 1; i >= 0 && needPriorMs > 0; i--) {
        const sub = this.subBuckets[i];
        if (!sub || sub.totalWallMs <= 0) continue;
        if (sub.pureSinceChangeGen !== this.sinceChangeGen) trailPureChange = false;
        if (sub.pureManualGen !== this.manualGen) trailPureManual = false;
        const takeFrac = Math.min(1, needPriorMs / sub.totalWallMs);
        const takeCycles = BigInt(Math.round(Number(sub.cycles) * takeFrac));
        trailCycles += takeCycles <= sub.cycles ? takeCycles : sub.cycles;
        trailRunningMs += (sub.activeExecMs + sub.throttledSleepMs) * takeFrac;
        const takeVram = BigInt(Math.round(Number(sub.vramWrites) * takeFrac));
        trailVramWrites += takeVram <= sub.vramWrites ? takeVram : sub.vramWrites;
        trailVramRunningMs += (sub.vramActiveMs + sub.vramSleepMs) * takeFrac;
        needPriorMs -= sub.totalWallMs * takeFrac;
      }

      if (trailRunningMs >= STATS_MIN_PEAK_MS && trailCycles > 0n) {
        const trailActiveHz = (Number(trailCycles) * 1_000) / trailRunningMs;
        peakUpdated = this.latchPeakHz(trailActiveHz, trailPureChange, trailPureManual);
      }
      if (trailVramRunningMs >= STATS_MIN_PEAK_MS && trailVramWrites > 0n) {
        const trailVramRate = (Number(trailVramWrites) * 1_000) / trailVramRunningMs;
        if (this.latchPeakVram(trailVramRate, trailPureChange, trailPureManual)) {
          peakUpdated = true;
        }
      }
    }

    this.subBuckets = [];
    return peakUpdated;
  }

  private recordHostProbe(hz: number): void {
    this.bucketHostSumHz += hz;
    this.bucketHostCount++;
  }

  private computeOpenWallMs(): number {
    let total = 0;
    for (const slice of this.openSlices) {
      total += slice.activeMs + slice.sleepMs + slice.kbdMs;
    }
    return total;
  }

  private consumeSliceWallMs(dropMs: number): void {
    let remaining = dropMs;
    while (remaining > 0 && this.openSlices.length > 0) {
      const head = this.openSlices[0];
      if (!head) break;
      const headWallMs = head.activeMs + head.sleepMs + head.kbdMs;
      if (headWallMs <= remaining) {
        this.openSlices.shift();
        remaining -= headWallMs;
      } else {
        const keepFrac = (headWallMs - remaining) / headWallMs;
        head.activeMs *= keepFrac;
        head.sleepMs *= keepFrac;
        head.kbdMs *= keepFrac;
        const keptCycles = BigInt(Math.round(Number(head.cycles) * keepFrac));
        head.cycles = keptCycles <= head.cycles ? keptCycles : head.cycles;
        head.vramActiveMs *= keepFrac;
        head.vramSleepMs *= keepFrac;
        head.vramKbdMs *= keepFrac;
        const keptVram = BigInt(Math.round(Number(head.vramWrites) * keepFrac));
        head.vramWrites = keptVram <= head.vramWrites ? keptVram : head.vramWrites;
        const keptVramCycles = BigInt(Math.round(Number(head.vramCycles) * keepFrac));
        head.vramCycles = keptVramCycles <= head.vramCycles ? keptVramCycles : head.vramCycles;
        remaining = 0;
      }
    }
  }

  private drainCompletedBuckets(): boolean {
    let emittedSubAny = false;
    let emittedBucketAny = false;
    const maxTotalWallMs = STATS_HISTORY_CAPACITY * STATS_BUCKET_MS;
    let totalWallMs = this.computeOpenWallMs();

    // Fast-forward huge idle backlog in whole 1,000 ms pairs so looping stays O(<=120)
    // and sub-bucket pairing alignment remains exact.
    if (totalWallMs > maxTotalWallMs + STATS_BUCKET_MS) {
      const keepWallMs = maxTotalWallMs + (totalWallMs % STATS_BUCKET_MS);
      this.consumeSliceWallMs(totalWallMs - keepWallMs);
      totalWallMs = this.computeOpenWallMs();
    }

    const avgSubHostHz =
      this.bucketHostCount > 0 ? this.bucketHostSumHz / this.bucketHostCount : this.lastHostClockHz;

    while (totalWallMs >= STATS_SUB_BUCKET_MS && this.openSlices.length > 0) {
      let needMs = STATS_SUB_BUCKET_MS;
      let emitActive = 0;
      let emitSleep = 0;
      let emitKbd = 0;
      let emitCycles = 0n;
      let emitVramWrites = 0n;
      let emitVramCycles = 0n;
      let emitVramActive = 0;
      let emitVramSleep = 0;
      let emitVramKbd = 0;
      let emitMaxActiveMs = 0;
      let emitMaxCycles = 0n;
      let emitChangeMaxActiveMs = 0;
      let emitChangeMaxCycles = 0n;
      let allCurrentGen = true;
      let allCurrentManualGen = true;

      while (needMs > 0 && this.openSlices.length > 0) {
        const head = this.openSlices[0];
        if (!head) break;
        const headWallMs = head.activeMs + head.sleepMs + head.kbdMs;
        if (headWallMs <= 0) {
          this.openSlices.shift();
          continue;
        }
        if (head.sinceChangeGen !== this.sinceChangeGen) {
          allCurrentGen = false;
        }
        if (head.manualGen !== this.manualGen) {
          allCurrentManualGen = false;
        }
        if (headWallMs <= needMs) {
          emitActive += head.activeMs;
          emitSleep += head.sleepMs;
          emitKbd += head.kbdMs;
          emitCycles += head.cycles;
          emitVramWrites += head.vramWrites;
          emitVramActive += head.vramActiveMs;
          emitVramSleep += head.vramSleepMs;
          emitVramKbd += head.vramKbdMs;
          emitVramCycles += head.vramCycles;
          if (head.isMaxMode) {
            emitMaxActiveMs += head.activeMs;
            emitMaxCycles += head.cycles;
            if (head.sinceChangeGen === this.sinceChangeGen) {
              emitChangeMaxActiveMs += head.activeMs;
              emitChangeMaxCycles += head.cycles;
            }
          }
          needMs -= headWallMs;
          this.openSlices.shift();
        } else {
          const frac = needMs / headWallMs;
          const partActive = Math.min(head.activeMs, head.activeMs * frac);
          const partSleep = Math.min(head.sleepMs, head.sleepMs * frac);
          const partKbd = Math.min(head.kbdMs, head.kbdMs * frac);
          const rawPartCycles = BigInt(Math.round(Number(head.cycles) * frac));
          const partCycles =
            rawPartCycles < 0n ? 0n : rawPartCycles > head.cycles ? head.cycles : rawPartCycles;
          const partVramActive = Math.min(head.vramActiveMs, head.vramActiveMs * frac);
          const partVramSleep = Math.min(head.vramSleepMs, head.vramSleepMs * frac);
          const partVramKbd = Math.min(head.vramKbdMs, head.vramKbdMs * frac);
          const rawPartVram = BigInt(Math.round(Number(head.vramWrites) * frac));
          const partVram =
            rawPartVram < 0n ? 0n : rawPartVram > head.vramWrites ? head.vramWrites : rawPartVram;
          const rawPartVramCycles = BigInt(Math.round(Number(head.vramCycles) * frac));
          const partVramCycles =
            rawPartVramCycles < 0n
              ? 0n
              : rawPartVramCycles > head.vramCycles
                ? head.vramCycles
                : rawPartVramCycles;

          head.activeMs = Math.max(0, head.activeMs - partActive);
          head.sleepMs = Math.max(0, head.sleepMs - partSleep);
          head.kbdMs = Math.max(0, head.kbdMs - partKbd);
          head.cycles -= partCycles;
          head.vramActiveMs = Math.max(0, head.vramActiveMs - partVramActive);
          head.vramSleepMs = Math.max(0, head.vramSleepMs - partVramSleep);
          head.vramKbdMs = Math.max(0, head.vramKbdMs - partVramKbd);
          head.vramWrites -= partVram;
          head.vramCycles -= partVramCycles;

          emitActive += partActive;
          emitSleep += partSleep;
          emitKbd += partKbd;
          emitCycles += partCycles;
          emitVramActive += partVramActive;
          emitVramSleep += partVramSleep;
          emitVramKbd += partVramKbd;
          emitVramWrites += partVram;
          emitVramCycles += partVramCycles;
          if (head.isMaxMode) {
            emitMaxActiveMs += partActive;
            emitMaxCycles += partCycles;
            if (head.sinceChangeGen === this.sinceChangeGen) {
              emitChangeMaxActiveMs += partActive;
              emitChangeMaxCycles += partCycles;
            }
          }
          needMs = 0;
        }
      }

      totalWallMs = this.computeOpenWallMs();

      const sub: SubBucket = {
        cycles: emitCycles,
        activeExecMs: emitActive,
        throttledSleepMs: emitSleep,
        kbdIdleMs: emitKbd,
        totalWallMs: emitActive + emitSleep + emitKbd,
        vramWrites: emitVramWrites,
        vramActiveMs: emitVramActive,
        vramSleepMs: emitVramSleep,
        vramKbdMs: emitVramKbd,
        vramTotalWallMs: emitVramActive + emitVramSleep + emitVramKbd,
        vramCycles: emitVramCycles,
        maxActiveMs: emitMaxActiveMs,
        maxCycles: emitMaxCycles,
        changeMaxActiveMs: emitChangeMaxActiveMs,
        changeMaxCycles: emitChangeMaxCycles,
        pureSinceChangeGen: allCurrentGen ? this.sinceChangeGen : null,
        pureManualGen: allCurrentManualGen ? this.manualGen : null,
        hostClockHz: emitMaxActiveMs > 0 ? avgSubHostHz : 0,
      };

      this.subBuckets.push(sub);
      if (this.subBuckets.length > 2) {
        this.subBuckets.shift();
      }

      // Update the 2 Hz sliding 1.0 s wall speed (for Status Bar / Overlay) and latch cumulative
      // Peak Freq over active+throttled time (excluding KBD idle) on the same sliding window.
      if (this.subBuckets.length === 2) {
        const s0 = this.subBuckets[0];
        const s1 = this.subBuckets[1];
        if (s0 && s1) {
          const slidingWallMs = s0.totalWallMs + s1.totalWallMs;
          const slidingCycles = s0.cycles + s1.cycles;
          const slidingEffectiveHz =
            slidingWallMs > 0 ? (Number(slidingCycles) * 1_000) / slidingWallMs : 0;
          this.live1sHz = slidingEffectiveHz;
          this.live1sSeq++;

          const pureCurrentChange =
            s0.pureSinceChangeGen === this.sinceChangeGen &&
            s1.pureSinceChangeGen === this.sinceChangeGen;
          const pureCurrentManual =
            s0.pureManualGen === this.manualGen && s1.pureManualGen === this.manualGen;

          const slidingRunningMs =
            s0.activeExecMs + s0.throttledSleepMs + s1.activeExecMs + s1.throttledSleepMs;
          if (slidingRunningMs >= STATS_MIN_PEAK_MS && slidingCycles > 0n) {
            const slidingActiveHz = (Number(slidingCycles) * 1_000) / slidingRunningMs;
            this.latchPeakHz(slidingActiveHz, pureCurrentChange, pureCurrentManual);
          }

          const slidingVramWallMs = s0.vramTotalWallMs + s1.vramTotalWallMs;
          const slidingVramWrites = s0.vramWrites + s1.vramWrites;
          if (slidingVramWallMs >= STATS_MIN_PEAK_MS) {
            this.live1sVramWordsPerSec = (Number(slidingVramWrites) * 1_000) / slidingVramWallMs;
            this.live1sVramSeq++;
          }
          const slidingVramRunningMs =
            s0.vramActiveMs + s0.vramSleepMs + s1.vramActiveMs + s1.vramSleepMs;
          if (slidingVramRunningMs >= STATS_MIN_PEAK_MS && slidingVramWrites > 0n) {
            this.latchPeakVram(
              (Number(slidingVramWrites) * 1_000) / slidingVramRunningMs,
              pureCurrentChange,
              pureCurrentManual,
            );
          }
        }
      }

      // Pair every 2nd 500 ms sub-bucket into one disjoint 1,000 ms bucket for Last 1s, 5s Trim,
      // paired Since Change host telemetry, and the 60 s charts.
      if (this.pendingPairSub === null) {
        this.pendingPairSub = sub;
      } else {
        const p0 = this.pendingPairSub;
        const p1 = sub;
        this.pendingPairSub = null;

        const pairCycles = p0.cycles + p1.cycles;
        const pairActive = p0.activeExecMs + p1.activeExecMs;
        const pairSleep = p0.throttledSleepMs + p1.throttledSleepMs;
        const pairKbd = p0.kbdIdleMs + p1.kbdIdleMs;
        const pairTotalMs = pairActive + pairSleep + pairKbd;
        const pairVramWrites = p0.vramWrites + p1.vramWrites;
        const pairVramCycles = p0.vramCycles + p1.vramCycles;
        const pairVramActive = p0.vramActiveMs + p1.vramActiveMs;
        const pairVramSleep = p0.vramSleepMs + p1.vramSleepMs;
        const pairVramKbd = p0.vramKbdMs + p1.vramKbdMs;
        const pairVramTotalMs = pairVramActive + pairVramSleep + pairVramKbd;
        const pairMaxActiveMs = p0.maxActiveMs + p1.maxActiveMs;
        const pairMaxCycles = p0.maxCycles + p1.maxCycles;

        // Live wall frequency includes KBD idle so pure WAITING_KBD buckets emit 0 Hz.
        const effectiveHz = pairTotalMs > 0 ? (Number(pairCycles) * 1_000) / pairTotalMs : 0;
        const vramWritesPerSec =
          pairVramTotalMs > 0 ? (Number(pairVramWrites) * 1_000) / pairVramTotalMs : 0;
        const maxBurstHz =
          pairMaxActiveMs > 0 ? (Number(pairMaxCycles) * 1_000) / pairMaxActiveMs : 0;

        const hostNumer =
          (p0.hostClockHz > 0 ? p0.hostClockHz * p0.maxActiveMs : 0) +
          (p1.hostClockHz > 0 ? p1.hostClockHz * p1.maxActiveMs : 0);
        const hostDenom =
          (p0.hostClockHz > 0 ? p0.maxActiveMs : 0) + (p1.hostClockHz > 0 ? p1.maxActiveMs : 0);
        const hostClockHz = hostDenom > 0 ? hostNumer / hostDenom : 0;
        const bucketIsMaxMode = pairMaxActiveMs > 0;
        const hostCyclesPerGuest =
          bucketIsMaxMode && hostClockHz > 0 && maxBurstHz > 0 ? hostClockHz / maxBurstHz : 0;

        // Accumulate strictly paired host & guest totals over measured Max-mode sub-buckets of
        // the current Since Change generation so numerator and denominator share the exact window.
        for (const half of [p0, p1]) {
          if (half.hostClockHz > 0 && half.changeMaxActiveMs > 0) {
            const sc = this.scopes.sinceChange;
            sc.pairedHostCycles += half.hostClockHz * (half.changeMaxActiveMs / 1_000);
            sc.pairedActiveMs += half.changeMaxActiveMs;
            sc.pairedGuestCycles += half.changeMaxCycles;
            sc.hostClockLowConfidence = this.lastHostClockLowConfidence;
            sc.hostClockLastRatioMilli = this.lastHostClockRatioMilli;
          }
        }

        const completed: CompletedBucket = {
          cycles: pairCycles,
          activeExecMs: pairActive,
          throttledSleepMs: pairSleep,
          kbdIdleMs: pairKbd,
          totalWallMs: pairTotalMs,
          effectiveHz,
          vramWrites: pairVramWrites,
          vramActiveMs: pairVramActive,
          vramSleepMs: pairVramSleep,
          vramKbdMs: pairVramKbd,
          vramTotalWallMs: pairVramTotalMs,
          vramWritesPerSec,
          vramCycles: pairVramCycles,
          vramWritesPerMcyc: computeVramWritesPerMcyc(pairVramWrites, pairVramCycles),
          hostClockHz,
          hostClockLowConfidence: this.lastHostClockLowConfidence,
          hostClockRatioMilli: this.lastHostClockRatioMilli,
          hostCyclesPerGuest,
          isMaxMode: bucketIsMaxMode,
        };

        this.last1s = completed;
        this.recentBuckets.push(completed);
        if (this.recentBuckets.length > STATS_TRIM_WINDOW) {
          this.recentBuckets.shift();
        }

        if (!this.isPausedLike(this.runState)) {
          this.pushHistoryPoint(
            effectiveHz,
            hostClockHz,
            hostCyclesPerGuest,
            pairActive,
            pairSleep,
            pairKbd,
            pairTotalMs,
          );
        }

        emittedBucketAny = true;
      }

      emittedSubAny = true;
    }

    if (emittedSubAny) {
      this.bucketHostSumHz = 0;
      this.bucketHostCount = 0;
    }
    return emittedBucketAny;
  }

  private buildTrim5sSummary(): StatsScopeSummary {
    const buckets = this.recentBuckets;
    if (buckets.length === 0) {
      return createEmptySummary();
    }

    let cycles = 0n;
    let activeExecMs = 0;
    let throttledSleepMs = 0;
    let kbdIdleMs = 0;
    let totalWallMs = 0;
    let vramWrites = 0n;
    let vramCycles = 0n;
    let vramRunTimeMs = 0;
    let maxBucketHz = 0;
    let maxBucketVramRate = 0;
    let anyMaxMode = false;
    const effRates: number[] = [];
    const vramRates: number[] = [];
    const vramDensityRates: number[] = [];
    const hostRates: number[] = [];
    const cpiRates: number[] = [];

    for (const b of buckets) {
      cycles += b.cycles;
      activeExecMs += b.activeExecMs;
      throttledSleepMs += b.throttledSleepMs;
      kbdIdleMs += b.kbdIdleMs;
      totalWallMs += b.totalWallMs;
      vramWrites += b.vramWrites;
      vramCycles += b.vramCycles;
      vramRunTimeMs += b.vramTotalWallMs;
      if (b.isMaxMode) anyMaxMode = true;
      if (b.effectiveHz > maxBucketHz) maxBucketHz = b.effectiveHz;
      // Include 0 Hz KBD-idle buckets so 5s Trim decays smoothly during keyboard waits.
      effRates.push(b.effectiveHz);
      // Exclude pre-toggle VRAM-off buckets (vramTotalWallMs === 0) so toggling ON never dilutes.
      if (b.vramTotalWallMs > 0) {
        vramRates.push(b.vramWritesPerSec);
        if (b.vramWritesPerSec > maxBucketVramRate) maxBucketVramRate = b.vramWritesPerSec;
      }
      // Exclude pure KBD-idle / VRAM-off buckets (vramCycles === 0n), include active 0-write seconds.
      if (b.vramCycles > 0n) {
        vramDensityRates.push(b.vramWritesPerMcyc);
      }
      if (b.hostClockHz > 0) hostRates.push(b.hostClockHz);
      if (b.hostCyclesPerGuest > 0) cpiRates.push(b.hostCyclesPerGuest);
    }

    const effectiveHz = computeTrimmedMean(effRates, true);
    const vramWritesPerSec = computeTrimmedMean(vramRates, true);
    const vramWritesPerMcyc = computeTrimmedMean(vramDensityRates, true);
    const hostClockHz = computeTrimmedMean(hostRates);
    const hostCyclesPerGuest = computeTrimmedMean(cpiRates);

    return {
      effectiveHz,
      peakHz: Math.max(maxBucketHz, effectiveHz),
      hostClockHz,
      hostClockLowConfidence: this.lastHostClockLowConfidence,
      hostClockRatioMilli: this.lastHostClockRatioMilli,
      hostCyclesPerGuest,
      isMaxMode: anyMaxMode,
      cycles,
      activeExecMs,
      throttledSleepMs,
      kbdIdleMs,
      runTimeMs: totalWallMs,
      vramWrites,
      vramWritesPerSec,
      peakVramWritesPerSec: Math.max(maxBucketVramRate, vramWritesPerSec),
      vramRunTimeMs,
      vramCycles,
      vramWritesPerMcyc,
    };
  }
}

function bucketToSummary(b: CompletedBucket): StatsScopeSummary {
  return {
    effectiveHz: b.effectiveHz,
    peakHz: 0,
    hostClockHz: b.hostClockHz,
    hostClockLowConfidence: b.hostClockLowConfidence,
    hostClockRatioMilli: b.hostClockRatioMilli,
    hostCyclesPerGuest: b.hostCyclesPerGuest,
    isMaxMode: b.isMaxMode,
    cycles: b.cycles,
    activeExecMs: b.activeExecMs,
    throttledSleepMs: b.throttledSleepMs,
    kbdIdleMs: b.kbdIdleMs,
    runTimeMs: b.totalWallMs,
    vramWrites: b.vramWrites,
    vramWritesPerSec: b.vramWritesPerSec,
    peakVramWritesPerSec: 0,
    vramRunTimeMs: b.vramTotalWallMs,
    vramCycles: b.vramCycles,
    vramWritesPerMcyc: b.vramWritesPerMcyc,
  };
}
