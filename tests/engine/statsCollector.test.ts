/**
 * Purpose: Unit tests for StatsCollector covering trimmed-mean outlier filtering, exact 1.0 s
 * bucket splitting with remainder carry-over, guaranteed Peak >= Avg invariant, fixed 6-column
 * scope isolation (`Since Change`), pre-start Ready gating, smooth WAITING_KBD decay, high-load
 * Host/G gating, parked-time reconciliation without double-counting, and CSV export.
 */

import { describe, expect, it } from 'vitest';
import type { CpuSnapshot } from '../../src/engine/memory/controlProtocol.js';
import { ActualRunState, ErrorCode, HostClockFlag } from '../../src/engine/memory/memoryLayout.js';
import {
  computeTrimmedMean,
  formatStatsCsv,
  formatStatsDuration,
  formatStatsHostCycles,
  STATS_HISTORY_CAPACITY,
  STATS_MIN_PEAK_MS,
  STATS_SUB_BUCKET_MS,
  StatsCollector,
} from '../../src/engine/runtime/statsCollector.js';

function makeSnap(overrides: Partial<CpuSnapshot> = {}): CpuSnapshot {
  return {
    regA: 0,
    regD: 0,
    regPc: 0,
    regM: 0,
    regMValid: true,
    currentOpcode: 0,
    actualMode: 1,
    cycles: 0n,
    vramWrites: 0n,
    elapsedMs: 0,
    instantHz: 0,
    avgHz: 0,
    instantVramWritesPerSec: 0,
    segmentAvgHz: 0,
    activeBurstHz: 0,
    activeExecMs: 0,
    throttledSleepMs: 0,
    kbdIdleMs: 0,
    actualRunState: ActualRunState.RUNNING,
    errorCode: ErrorCode.NONE,
    errorPc: 0,
    errorAddr: 0,
    warningCount: 0,
    compiledRomWords: 0,
    totalRomWords: 100,
    safepointPollCycles: 65_536,
    hostClockKhz: 0,
    hostClockFlags: 0,
    hostClockRatioMilli: 0,
    hostClockSeq: 0,
    statsEpoch: 1,
    ...overrides,
  };
}

describe('statsCollector helpers', () => {
  it('computes trimmed means dropping single min & max outliers when n >= 3', () => {
    expect(computeTrimmedMean([])).toBe(0);
    expect(computeTrimmedMean([0, -1, Number.NaN])).toBe(0);
    expect(computeTrimmedMean([1.5])).toBeCloseTo(1.5);
    expect(computeTrimmedMean([1.0, 2.0])).toBeCloseTo(1.5);
    // Drops 0.1 and 99.0, returning 2.0.
    expect(computeTrimmedMean([0.1, 2.0, 99.0])).toBeCloseTo(2.0);
    // Drops 0.5 and 50.0, averaging [1.0, 2.0, 3.0] = 2.0.
    expect(computeTrimmedMean([50.0, 1.0, 0.5, 3.0, 2.0])).toBeCloseTo(2.0);
    // includeZeros=true includes 0 Hz KBD-idle buckets.
    expect(computeTrimmedMean([0, 0, 0, 3, 6], true)).toBeCloseTo(1.0);
    expect(computeTrimmedMean([0, 0, 0, 0, 0], true)).toBe(0);
  });

  it('formats durations with rounded boundary thresholds, % shares, and 6-column CSV output', () => {
    expect(formatStatsDuration(450, 1_000, true)).toBe('450 ms (45%)');
    expect(formatStatsDuration(999.4, 0, false)).toBe('999 ms');
    expect(formatStatsDuration(999.6, 0, false)).toBe('1.0 s');
    expect(formatStatsDuration(999.9999999, 0, false)).toBe('1.0 s');
    expect(formatStatsDuration(12_400, 12_400, false)).toBe('12.4 s');
    expect(formatStatsDuration(59_949, 0, false)).toBe('59.9 s');
    expect(formatStatsDuration(59_960, 0, false)).toBe('1m 00s');
    expect(formatStatsDuration(134_000, 200_000, true)).toBe('2m 14s (67%)');
    expect(formatStatsDuration(3_599_600, 0, false)).toBe('1h 00m');
    expect(formatStatsDuration(3_720_000, 0, false)).toBe('1h 02m');

    expect(formatStatsHostCycles(0)).toBe('—');
    expect(formatStatsHostCycles(1.64)).toBe('~1.64 cyc');
    expect(formatStatsHostCycles(12.54)).toBe('~12.5 cyc');
    expect(formatStatsHostCycles(178.2, true)).toBe('~178 cyc (?)');

    const collector = new StatsCollector();
    const csv = formatStatsCsv(collector.getSnapshot(), 'Pong.asm');
    const lines = csv.split('\n');
    expect(lines[0]).toContain('Metric (Pong.asm)');
    expect(lines[0]).toContain('Since Change');
    expect(lines[0]).not.toContain('Since Resume');
    expect(lines[0]).not.toContain('Since Speed/Mode');
    expect(csv).toContain('Frequency (Hz)');
    expect(csv).not.toContain('Active Speed');
    expect(csv).toContain('Run Time (ms)');
    expect(csv).not.toContain('Paused / Halted');
    expect(lines.length).toBe(10);
  });
});

describe('StatsCollector', () => {
  it('stays Ready without counting pause time until first Run or Step', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.PAUSED, statsEpoch: 1 }),
      0,
      false,
    );

    expect(collector.getSnapshot().ready).toBe(true);
    expect(collector.getSnapshot().chartAutoFrozen).toBe(false);
    for (let s = 1; s <= 10; s++) {
      expect(collector.tick(s * 1_000)).toBe(false);
    }
    let view = collector.getSnapshot();
    expect(view.scopes.sinceReset.runTimeMs).toBe(0);

    // Once running starts, Ready clears.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      12_000,
      false,
    );
    view = collector.getSnapshot();
    expect(view.ready).toBe(false);
    expect(view.scopes.sinceReset.activeExecMs).toBe(1_000);

    // Reset with Auto-run off returns cleanly to Ready.
    collector.onReset();
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.PAUSED, statsEpoch: 2 }),
      12_100,
      false,
    );
    expect(collector.getSnapshot().ready).toBe(true);
    expect(collector.tick(15_000)).toBe(false);
    expect(collector.getSnapshot().scopes.sinceReset.runTimeMs).toBe(0);
  });

  it('splits multi-second and jittered KBD deltas into exact 1.0 s buckets with zero overflow', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.WAITING_KBD, kbdIdleMs: 0, statsEpoch: 1 }),
      0,
      false,
    );

    // Deliver a huge 20,000 ms KBD idle burst all at once -> splits into 20 exact 1.0 s buckets!
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.WAITING_KBD,
          kbdIdleMs: 20_000,
          statsEpoch: 1,
        }),
        20_000,
        false,
      ),
    ).toBe(true);

    const view = collector.getSnapshot();
    expect(view.scopes.last1s.runTimeMs).toBeCloseTo(1_000, 3);
    expect(view.scopes.last1s.kbdIdleMs).toBeCloseTo(1_000, 3);
    expect(view.scopes.last1s.effectiveHz).toBe(0);
    expect(view.scopes.trim5s.runTimeMs).toBeCloseTo(5_000, 3);
    expect(view.scopes.trim5s.kbdIdleMs).toBeCloseTo(5_000, 3);
    expect(view.scopes.trim5s.effectiveHz).toBe(0);
    expect(view.scopes.sinceReset.kbdIdleMs).toBeCloseTo(20_000, 3);
    expect(view.history.length).toBe(20);
  });

  it('decays 5s Trim smoothly to 0 Hz in WAITING_KBD while keeping cumulative avg intact', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // 5 seconds @ 4 MHz.
    for (let s = 1; s <= 5; s++) {
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: BigInt(s) * 4_000_000n,
          activeExecMs: s * 1_000,
          statsEpoch: 1,
        }),
        s * 1_000,
        false,
      );
    }
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBeCloseTo(4_000_000);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBeCloseTo(4_000_000);

    // Enter WAITING_KBD for 1 s: Last 1s -> 0 Hz immediately; 5s Trim drops [0,4,4,4,4] -> trimmed [4,4,4]=4M.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 20_000_000n,
        activeExecMs: 5_000,
        kbdIdleMs: 1_000,
        statsEpoch: 1,
      }),
      6_000,
      false,
    );
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBeCloseTo(4_000_000);

    // 2 s KBD idle: [0,0,4,4,4] -> trimmed [0,4,4] ≈ 2.67 MHz!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 20_000_000n,
        activeExecMs: 5_000,
        kbdIdleMs: 2_000,
        statsEpoch: 1,
      }),
      7_000,
      false,
    );
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBeCloseTo(8_000_000 / 3, 0);

    // 4 s KBD idle: [0,0,0,0,4] -> trimmed [0,0,0] = 0 Hz!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 20_000_000n,
        activeExecMs: 5_000,
        kbdIdleMs: 4_000,
        statsEpoch: 1,
      }),
      9_000,
      false,
    );
    const view = collector.getSnapshot();
    expect(view.scopes.trim5s.effectiveHz).toBe(0);
    // Cumulative Since Reset excludes KBD Idle from Frequency denominator!
    expect(view.scopes.sinceReset.effectiveHz).toBeCloseTo(4_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeGreaterThanOrEqual(
      view.scopes.sinceReset.effectiveHz,
    );
  });

  it('keeps cumulative Peak strictly monotonic and hides noisy sub-second bursts before 1 s', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ cycles: 0n, activeExecMs: 0, statsEpoch: 1 }), 0, false);

    // Mid-bucket (before 1 s finishes): Peak stays 0 (— in UI) instead of flashing a partial burst.
    expect(
      collector.onSnapshot(
        makeSnap({ cycles: 500_000n, activeExecMs: 250, statsEpoch: 1 }),
        250,
        false,
      ),
    ).toBe(false);
    const mid = collector.getSnapshot().scopes.sinceReset;
    expect(mid.effectiveHz).toBeCloseTo(2_000_000);
    expect(mid.peakHz).toBe(0);

    // Push 5 completed 1 s buckets: 2M, 2M, 2M, 100M (spike), 0.1M (dip).
    const bucketRates = [2_000_000n, 2_000_000n, 2_000_000n, 100_000_000n, 100_000n];
    let cumCycles = 0n;
    let cumActive = 0;
    let now = 0;
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ cycles: 0n, activeExecMs: 0, statsEpoch: 2 }), 0, false);
    for (const rate of bucketRates) {
      cumCycles += rate;
      cumActive += 1_000;
      now += 1_000;
      expect(
        collector.onSnapshot(
          makeSnap({ cycles: cumCycles, activeExecMs: cumActive, statsEpoch: 2 }),
          now,
          false,
        ),
      ).toBe(true);
    }

    const view = collector.getSnapshot();
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(100_000);
    // Trimmed mean drops 0.1M and 100M, keeping exactly 2.00 MHz!
    expect(view.scopes.trim5s.effectiveHz).toBeCloseTo(2_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeCloseTo(100_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeGreaterThanOrEqual(
      view.scopes.sinceReset.effectiveHz,
    );
    expect(collector.getPeakFrequencyState().peakSinceResetHz).toBeCloseTo(100_000_000);
  });

  it('never lets Since Change Peak drop after a fast post-resume burst', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.PAUSED, statsEpoch: 1 }),
      0,
      false,
    );

    // Resume and emit a fast 33 ms burst @ 9.75 GHz.
    collector.onResume();
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 321_750_000n,
        activeExecMs: 33,
        statsEpoch: 1,
      }),
      33,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.peakHz).toBe(0);

    // Finish the first 1.0 s bucket @ 9.71 GHz total.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 9_710_000_000n,
          activeExecMs: 1_000,
          statsEpoch: 1,
        }),
        1_000,
        false,
      ),
    ).toBe(true);
    const peakAt1s = collector.getSnapshot().scopes.sinceChange.peakHz;
    expect(peakAt1s).toBeCloseTo(9_710_000_000, -4);

    // Subsequent slower bucket must keep Peak strictly unchanged and >= effectiveHz.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 9_710_000_000n + 9_500_000_000n,
          activeExecMs: 2_000,
          statsEpoch: 1,
        }),
        2_000,
        false,
      ),
    ).toBe(true);
    const after2s = collector.getSnapshot().scopes.sinceChange;
    expect(after2s.peakHz).toBe(peakAt1s);
    expect(after2s.peakHz).toBeGreaterThanOrEqual(after2s.effectiveHz);
  });

  it('resets Since Change on speed, mode, resume, and WAITING_KBD wake with zero pause leak', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ actualMode: 1, statsEpoch: 1 }), 0, false);

    // 1 s @ 1 MHz.
    collector.onSnapshot(
      makeSnap({ cycles: 1_000_000n, activeExecMs: 1_000, actualMode: 1, statsEpoch: 1 }),
      1_000,
      false,
    );

    // Pause for 10 s -> Since Change stays held for inspection!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.PAUSED,
        cycles: 1_000_000n,
        activeExecMs: 1_000,
        actualMode: 1,
        statsEpoch: 1,
      }),
      1_050,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(1_000_000n);

    // Resume after pause -> Since Change resets and Last 1s stays exactly 1,000 ms.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 3_000_000n,
        activeExecMs: 2_000,
        actualMode: 1,
        statsEpoch: 1,
      }),
      12_050,
      false,
    );
    let scopes = collector.getSnapshot().scopes;
    expect(scopes.sinceChange.cycles).toBe(2_000_000n);
    expect(scopes.last1s.runTimeMs).toBeCloseTo(1_000, 3);

    // Auto mode change resets Since Change.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 3_500_000n,
        activeExecMs: 2_500,
        actualMode: 0,
        statsEpoch: 1,
      }),
      12_550,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(500_000n);

    // Reset clears Reset & Since Change while preserving ROM & Manual; stale epoch is ignored.
    collector.onReset();
    expect(
      collector.onSnapshot(
        makeSnap({ cycles: 3_600_000n, activeExecMs: 2_600, statsEpoch: 1 }),
        12_650,
        false,
      ),
    ).toBe(false);
    collector.onSnapshot(
      makeSnap({ cycles: 500_000n, activeExecMs: 500, statsEpoch: 2 }),
      13_150,
      false,
    );
    scopes = collector.getSnapshot().scopes;
    expect(scopes.sinceReset.cycles).toBe(500_000n);
    expect(scopes.rom.cycles).toBe(4_000_000n);
    expect(scopes.manual.cycles).toBe(4_000_000n);

    // Manual reset clears only Manual.
    collector.resetManual();
    expect(collector.getSnapshot().scopes.manual.cycles).toBe(0n);
    expect(collector.getSnapshot().scopes.rom.cycles).toBe(4_000_000n);

    // Loading a new ROM clears everything including Manual.
    collector.onRomLoaded();
    expect(collector.getSnapshot().scopes.rom.cycles).toBe(0n);
    expect(collector.getSnapshot().scopes.manual.cycles).toBe(0n);
  });

  it('reconciles parked local ticks against authoritative worker wake deltas without double-counting', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.WAITING_KBD, kbdIdleMs: 0, statsEpoch: 1 }),
      0,
      false,
    );

    // UI ticks twice while CPU worker sleeps in Atomics.wait (local estimate = 2,000 ms).
    expect(collector.tick(1_000)).toBe(true);
    expect(collector.tick(2_000)).toBe(true);
    expect(collector.getSnapshot().scopes.sinceReset.kbdIdleMs).toBeCloseTo(2_000, 1);

    // Worker wakes and reports exact committed 2,050 ms kbdIdleMs -> total must be 2,050 ms, NOT 4,050 ms!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000n,
        activeExecMs: 10,
        kbdIdleMs: 2_050,
        statsEpoch: 1,
      }),
      2_060,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceReset.kbdIdleMs).toBeCloseTo(2_050, 1);
    expect(collector.getSnapshot().scopes.sinceReset.activeExecMs).toBeCloseTo(10, 1);
  });

  it('counts each distinct hostClockSeq probe once and gates/freezes 60 s chart history', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    // History disabled -> 0 chart points recorded even after completed buckets.
    collector.onSnapshot(
      makeSnap({
        cycles: 0n,
        activeExecMs: 0,
        hostClockKhz: 3_500_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      0,
      false,
    );
    collector.onSnapshot(
      makeSnap({
        cycles: 1_000_000n,
        activeExecMs: 1_000,
        hostClockKhz: 3_500_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1, // same seq -> must NOT double-count
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getSnapshot().history.length).toBe(0);
    expect(collector.getSnapshot().scopes.sinceChange.hostClockHz).toBeCloseTo(3_500_000_000);
    expect(collector.getSnapshot().scopes.sinceReset.hostClockHz).toBe(0);
    expect(collector.getSnapshot().scopes.rom.hostClockHz).toBe(0);
    expect(collector.getSnapshot().scopes.manual.hostClockHz).toBe(0);

    // Enable history and feed > 60 points -> caps cleanly at STATS_HISTORY_CAPACITY (60).
    collector.setHistoryEnabled(true);
    for (let s = 2; s <= 65; s++) {
      collector.onSnapshot(
        makeSnap({
          cycles: BigInt(s) * 1_000_000n,
          activeExecMs: s * 1_000,
          hostClockKhz: 4_000_000,
          hostClockFlags: HostClockFlag.VALID,
          hostClockSeq: s,
          statsEpoch: 1,
        }),
        s * 1_000,
        false,
      );
    }
    expect(collector.getSnapshot().history.length).toBe(STATS_HISTORY_CAPACITY);

    // PAUSED auto-freezes charts, whereas WAITING_KBD keeps ticking.
    collector.clearHistory();
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.PAUSED,
        cycles: 65_000_000n,
        activeExecMs: 65_000,
        statsEpoch: 1,
      }),
      65_500,
      false,
    );
    expect(collector.tick(66_500)).toBe(false);
    expect(collector.getSnapshot().history.length).toBe(0);
    expect(collector.getSnapshot().chartAutoFrozen).toBe(true);

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 65_000_000n,
        activeExecMs: 65_000,
        statsEpoch: 1,
      }),
      66_600,
      false,
    );
    expect(collector.tick(67_600)).toBe(true);
    expect(collector.getSnapshot().history.length).toBe(1);
    expect(collector.getSnapshot().history[0]?.kbdIdlePct).toBeCloseTo(100, 1);

    // Manual pause freezes history even while RUNNING.
    collector.setChartPaused(true);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 66_000_000n,
        activeExecMs: 66_000,
        statsEpoch: 1,
      }),
      68_600,
      false,
    );
    expect(collector.getSnapshot().history.length).toBe(1);
  });

  it('holds Last 1s and 5s Trim when paused while cumulative Paused & Wall timers keep ticking', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // Complete 1 active second @ 4 MHz.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_000_000n,
        activeExecMs: 1_000,
        hostClockKhz: 4_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBeCloseTo(4_000_000);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBeCloseTo(4_000_000);

    // Enter PAUSED and advance 10 seconds via 1 Hz ticks.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.PAUSED,
        cycles: 4_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_050,
      false,
    );
    for (let s = 1; s <= 10; s++) {
      expect(collector.tick(1_050 + s * 1_000)).toBe(false);
    }

    const view = collector.getSnapshot();
    expect(view.chartAutoFrozen).toBe(true);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(4_000_000);
    expect(view.scopes.trim5s.effectiveHz).toBeCloseTo(4_000_000);
    expect(view.scopes.last1s.hostClockHz).toBeCloseTo(4_000_000_000);
    expect(view.scopes.sinceReset.runTimeMs).toBeCloseTo(1_000, 1);
  });

  it('transitions Last 1s and 5s Trim smoothly on speed/mode change and clears them on Reset', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    collector.onSpeedOrModeChange();
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(0n);
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBeCloseTo(4_000_000);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBeCloseTo(4_000_000);

    collector.onReset(true);
    expect(collector.getSnapshot().scopes.sinceReset.cycles).toBe(0n);
    expect(collector.getSnapshot().ready).toBe(false);
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBe(0);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);

    // Non-auto-running reset clears into Ready.
    collector.onReset(false);
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().ready).toBe(true);
  });

  it('gates Host Clock and Host/Guest strictly to Max mode without corrupting ratios', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // 1 s Max mode @ 2 GHz guest / 4 GHz host -> Host/G = 2.0 cyc.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000_000n,
        activeExecMs: 1_000,
        hostClockKhz: 4_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    let view = collector.getSnapshot();
    expect(view.scopes.last1s.isMaxMode).toBe(true);
    expect(view.scopes.last1s.hostCyclesPerGuest).toBeCloseTo(2.0);
    expect(view.scopes.sinceChange.hostCyclesPerGuest).toBeCloseTo(2.0);
    expect(view.scopes.sinceReset.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.rom.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.manual.hostCyclesPerGuest).toBe(0);
    expect(view.hostClockLive).toBe(true);
    expect(view.canCalibrateHost).toBe(true);

    // Switch to throttled mode even with 50% active duty — must still NOT measure Host Clock / Host/G.
    collector.onSpeedOrModeChange();
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_050_000_000n,
        activeExecMs: 1_500,
        throttledSleepMs: 500,
        hostClockKhz: 2_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 2,
        statsEpoch: 1,
      }),
      2_000,
      true,
    );

    view = collector.getSnapshot();
    expect(view.isThrottled).toBe(true);
    expect(view.hostClockLive).toBe(false);
    expect(view.canCalibrateHost).toBe(false);
    expect(view.scopes.last1s.isMaxMode).toBe(false);
    expect(view.scopes.last1s.hostClockHz).toBe(0);
    expect(view.scopes.last1s.hostCyclesPerGuest).toBe(0);
    // trim5s smoothly transitions out the previous Max-mode bucket until 5 throttled buckets roll in.
    expect(view.scopes.trim5s.hostClockHz).toBeCloseTo(4_000_000_000);
    expect(view.scopes.sinceChange.hostClockHz).toBe(0);
    expect(view.scopes.sinceChange.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.rom.hostCyclesPerGuest).toBe(0);

    // After 4 more throttled seconds (5 total), trim5s drops cleanly to 0 too.
    for (let s = 3; s <= 6; s++) {
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 2_050_000_000n + BigInt(s - 2) * 50_000_000n,
          activeExecMs: 1_500 + (s - 2) * 500,
          throttledSleepMs: (s - 1) * 500,
          statsEpoch: 1,
        }),
        s * 1_000,
        true,
      );
    }
    view = collector.getSnapshot();
    expect(view.scopes.trim5s.hostClockHz).toBe(0);
    expect(view.scopes.trim5s.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.rom.hostCyclesPerGuest).toBe(0);
  });

  it('keeps Host/Guest active with Auto host off after manual calibration while marking hostClockLive false', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setAutoHostProbeEnabled(false);
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000_000n,
        activeExecMs: 1_000,
        hostClockKhz: 4_800_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.autoHostProbe).toBe(false);
    expect(view.hostClockLive).toBe(false);
    expect(view.canCalibrateHost).toBe(true);
    expect(view.scopes.last1s.hostClockHz).toBeCloseTo(4_800_000_000);
    expect(view.scopes.last1s.hostCyclesPerGuest).toBeCloseTo(2.4);
  });

  it('flushes active cycles cleanly in bucket 1 on WAITING_KBD with zero exponential tail', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // 400 ms active at 2 GHz, then enter WAITING_KBD immediately.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 800_000_000n,
        activeExecMs: 400,
        statsEpoch: 1,
      }),
      400,
      false,
    );

    // Advance in 250 ms UI timer steps through 600 ms of KBD idle (bucket 1 finishes at t=1000 ms).
    collector.tick(650);
    collector.tick(900);
    expect(collector.tick(1_000)).toBe(true);
    let view = collector.getSnapshot();
    expect(view.scopes.last1s.cycles).toBe(800_000_000n);
    expect(view.scopes.last1s.activeExecMs).toBeCloseTo(400);
    expect(view.scopes.last1s.kbdIdleMs).toBeCloseTo(600);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(800_000_000);

    // Bucket 2 (1000..2000 ms): pure KBD idle with exact 0 cycles and 0 ms active (no tail leak).
    collector.tick(1_250);
    collector.tick(1_500);
    collector.tick(1_750);
    expect(collector.tick(2_000)).toBe(true);
    view = collector.getSnapshot();
    expect(view.scopes.last1s.cycles).toBe(0n);
    expect(view.scopes.last1s.activeExecMs).toBe(0);
    expect(view.scopes.last1s.kbdIdleMs).toBeCloseTo(1_000);
    expect(view.scopes.last1s.effectiveHz).toBe(0);
    expect(view.hostClockLive).toBe(false);
    expect(view.canCalibrateHost).toBe(false);

    // After 4 more pure KBD buckets (6.0 s total -> 5 full pure KBD buckets), 5s Trim is completely 0.
    for (let t = 2_250; t <= 6_000; t += 250) {
      collector.tick(t);
    }
    view = collector.getSnapshot();
    expect(view.scopes.trim5s.cycles).toBe(0n);
    expect(view.scopes.trim5s.activeExecMs).toBe(0);
    expect(view.scopes.trim5s.kbdIdleMs).toBeCloseTo(5_000);
    expect(view.scopes.trim5s.effectiveHz).toBe(0);
    expect(view.scopes.trim5s.hostClockHz).toBe(0);
    expect(view.scopes.trim5s.hostCyclesPerGuest).toBe(0);
  });

  it('pairs Since Change host/guest over measured buckets only and blanks long-run CSV cells', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // First 2 s in Max mode with NO host clock sample (e.g. Stats was closed): 1 GHz guest.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000_000n,
        activeExecMs: 2_000,
        statsEpoch: 1,
      }),
      2_000,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.hostClockHz).toBe(0);
    expect(collector.getSnapshot().scopes.sinceChange.hostCyclesPerGuest).toBe(0);

    // Next 1 s measured: 4 GHz host, 2 GHz guest -> paired ratio must be exactly 2.0 (NOT diluted by prior 2 s!).
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_000_000_000n,
        activeExecMs: 3_000,
        hostClockKhz: 4_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      3_000,
      false,
    );
    // Next 1 s measured: 4 GHz host, 4 GHz guest -> paired: (4e9 + 4e9) / (2e9 + 4e9) = 4/3 cyc.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 8_000_000_000n,
        activeExecMs: 4_000,
        hostClockKhz: 4_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 2,
        statsEpoch: 1,
      }),
      4_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.scopes.sinceChange.hostClockHz).toBeCloseTo(4_000_000_000);
    expect(view.scopes.sinceChange.hostCyclesPerGuest).toBeCloseTo(8 / 6);
    expect(view.scopes.sinceReset.hostClockHz).toBe(0);
    expect(view.scopes.sinceReset.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.rom.hostClockHz).toBe(0);
    expect(view.scopes.rom.hostCyclesPerGuest).toBe(0);
    expect(view.scopes.manual.hostClockHz).toBe(0);
    expect(view.scopes.manual.hostCyclesPerGuest).toBe(0);

    const csv = formatStatsCsv(view, 'Test.asm');
    const hostClockRow = csv.split('\n').find((l) => l.startsWith('Host Clock (GHz),'));
    const hostGuestRow = csv.split('\n').find((l) => l.startsWith('Host / Guest (cyc),'));
    expect(hostClockRow).toBe('Host Clock (GHz),4.000,4.000,4.000,,,');
    expect(hostGuestRow).toBe('Host / Guest (cyc),1.000,1.500,1.333,,,');
  });

  it('prevents pre-change mid-bucket slices from leaking into Since Change host/guest', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // 500 ms before change: slow 1 GHz guest (should NOT affect new Since Change).
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 500_000_000n,
        activeExecMs: 500,
        statsEpoch: 1,
      }),
      500,
      false,
    );

    collector.onSpeedOrModeChange();

    // 500 ms after change: fast 4 GHz guest + 4 GHz host probe -> Since Change Host/G = 1.0 cyc.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_500_000_000n,
        activeExecMs: 1_000,
        hostClockKhz: 4_000_000,
        hostClockFlags: HostClockFlag.VALID,
        hostClockSeq: 1,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    // Last 1s blends both halves (2.5 GHz guest -> 1.6 cyc), while Since Change uses only post-change (1.0 cyc)!
    expect(view.scopes.last1s.hostCyclesPerGuest).toBeCloseTo(4_000_000_000 / 2_500_000_000);
    expect(view.scopes.sinceChange.hostClockHz).toBeCloseTo(4_000_000_000);
    expect(view.scopes.sinceChange.hostCyclesPerGuest).toBeCloseTo(1.0);
  });

  it('publishes 2 Hz sliding 1.0 s speeds starting at 1.0 s and resets cleanly on Resume/Reset', () => {
    expect(STATS_SUB_BUCKET_MS).toBe(500);
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // First 500 ms sub-bucket: sliding 1.0 s speed stays 0 (no premature warmup flash).
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 2_000_000_000n,
          activeExecMs: 500,
          statsEpoch: 1,
        }),
        500,
        false,
      ),
    ).toBe(false);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
    expect(collector.getLiveSlidingSpeed().seq).toBe(0);

    // Second 500 ms sub-bucket (1.0 s total): emits both sliding 1.0 s (4 GHz) AND disjoint 1 s bucket.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 4_000_000_000n,
          activeExecMs: 1_000,
          statsEpoch: 1,
        }),
        1_000,
        false,
      ),
    ).toBe(true);
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(4_000_000_000);
    const seqAt1s = collector.getLiveSlidingSpeed().seq;
    expect(seqAt1s).toBe(1);

    // Third 500 ms sub-bucket (1.5 s total): 2 Hz sliding updates to 5 GHz while 1 Hz bucket stays false.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 7_000_000_000n,
          activeExecMs: 1_500,
          statsEpoch: 1,
        }),
        1_500,
        false,
      ),
    ).toBe(false);
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(5_000_000_000);
    expect(collector.getLiveSlidingSpeed().seq).toBe(seqAt1s + 1);

    // onSpeedOrModeChange() preserves smooth sliding readout.
    collector.onSpeedOrModeChange();
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(5_000_000_000);

    // onReset(true), onResume(), and onReset(false) clear sliding speed until a fresh run completes.
    collector.onReset(true);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
    collector.onResume();
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
    collector.onReset(false);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
  });

  it('latches half-second phase-shifted peak so Peak Freq >= every 2 Hz Overlay reading', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // 4 sub-buckets (2.0 s total): [6G, 10G, 10G, 6G] per second equivalent rate.
    // Disjoint 1 s buckets see [8 GHz, 8 GHz], whereas the sliding window at t=1.5 s sees 10 GHz!
    const halfRates = [3_000_000_000n, 5_000_000_000n, 5_000_000_000n, 3_000_000_000n];
    let cumCycles = 0n;
    let cumMs = 0;
    let maxOverlayHz = 0;

    for (const halfCycles of halfRates) {
      cumCycles += halfCycles;
      cumMs += 500;
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: cumCycles,
          activeExecMs: cumMs,
          statsEpoch: 1,
        }),
        cumMs,
        false,
      );
      const liveHz = collector.getLiveSlidingSpeed().hz;
      if (liveHz > maxOverlayHz) maxOverlayHz = liveHz;
    }

    const view = collector.getSnapshot();
    expect(maxOverlayHz).toBeCloseTo(10_000_000_000);
    // Disjoint 1 s history & 5s Trim see exactly two non-overlapping 8 GHz buckets.
    expect(view.history.length).toBe(2);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(8_000_000_000);
    expect(view.scopes.trim5s.effectiveHz).toBeCloseTo(8_000_000_000);
    // Every cumulative Peak Freq latches the full 10 GHz sliding peak (>= Overlay always!).
    expect(view.scopes.sinceChange.peakHz).toBeCloseTo(10_000_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeCloseTo(10_000_000_000);
    expect(view.scopes.rom.peakHz).toBeCloseTo(10_000_000_000);
    expect(view.scopes.manual.peakHz).toBeCloseTo(10_000_000_000);
    expect(collector.getPeakFrequencyState().peakSinceResetHz).toBeCloseTo(10_000_000_000);
  });

  it('does not leak pre-change sliding sub-buckets into Since Change Peak Freq', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(makeSnap({ statsEpoch: 1 }), 0, false);

    // First 500 ms before change at 10 GHz equivalent.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 5_000_000_000n,
        activeExecMs: 500,
        statsEpoch: 1,
      }),
      500,
      false,
    );

    collector.onSpeedOrModeChange();

    // Next two 500 ms sub-buckets after change at steady 2 GHz equivalent.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 6_000_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    // At t=1.0 s the sliding window mixes pre-change (10G) + post-change (2G) = 6 GHz:
    // ROM/Since Reset latch 6 GHz, but Since Change MUST stay 0 until >= 1 s post-change completes.
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(6_000_000_000);
    expect(collector.getSnapshot().scopes.sinceChange.peakHz).toBe(0);
    expect(collector.getSnapshot().scopes.sinceReset.peakHz).toBeCloseTo(6_000_000_000);

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 7_000_000_000n,
        activeExecMs: 1_500,
        statsEpoch: 1,
      }),
      1_500,
      false,
    );
    // Now 1.0 s of pure post-change (2 GHz) is complete: Since Change latches strictly 2 GHz.
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(2_000_000_000);
    expect(collector.getSnapshot().scopes.sinceChange.peakHz).toBeCloseTo(2_000_000_000);
    expect(collector.getSnapshot().scopes.sinceReset.peakHz).toBeCloseTo(6_000_000_000);
  });

  it('keeps 1.00 MHz paced 16 ms slices exact on both 2 Hz sliding and 1 Hz buckets', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    let cycles = 0n;
    let activeMs = 0;
    let sleepMs = 0;
    let nowMs = 0;
    const slidingSamples: number[] = [];
    const bucketSamples: number[] = [];
    let lastSeq = collector.getLiveSlidingSpeed().seq;

    for (let slice = 1; slice <= 400; slice++) {
      cycles += 16_000n;
      activeMs += 0.05;
      nowMs += 0.05;
      if (slice % 2 === 1) {
        const emitted = collector.onSnapshot(
          makeSnap({
            actualRunState: ActualRunState.RUNNING,
            cycles,
            activeExecMs: activeMs,
            throttledSleepMs: sleepMs,
            statsEpoch: 1,
          }),
          nowMs,
          true,
        );
        const live = collector.getLiveSlidingSpeed();
        if (live.seq !== lastSeq) {
          lastSeq = live.seq;
          slidingSamples.push(live.hz);
        }
        if (emitted) {
          bucketSamples.push(collector.getSnapshot().scopes.last1s.effectiveHz);
        }
      }
      sleepMs += 15.95;
      nowMs += 15.95;
    }

    // After the initial slice warmup (steady state), every reading stays exact to 1.000 MHz
    // (within < 0.01%, eliminating the ±0.8% 16 ms slice beat-aliasing completely).
    expect(slidingSamples.length).toBeGreaterThanOrEqual(8);
    expect(bucketSamples.length).toBeGreaterThanOrEqual(4);
    for (const hz of slidingSamples.slice(2)) {
      expect(Math.abs(hz - 1_000_000)).toBeLessThan(100);
    }
    for (const hz of bucketSamples.slice(2)) {
      expect(Math.abs(hz - 1_000_000)).toBeLessThan(100);
    }
  });

  it('switches execution modes cleanly without old-mode leakage or double reset', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    // Active JS JIT run (mode 1): 1.0 s @ 1 GHz.
    collector.onSnapshot(
      makeSnap({
        actualMode: 1,
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    // User clicks Wasm JIT (mode 3) while running -> reset deferred until authoritative snapshot.
    collector.onExecutionModeChange();
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(1_000_000_000n);

    // In-flight JS JIT snapshot stays in old sinceChange (no leakage into new mode).
    collector.onSnapshot(
      makeSnap({
        actualMode: 1,
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_200_000_000n,
        activeExecMs: 1_200,
        statsEpoch: 1,
      }),
      1_200,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(1_200_000_000n);

    // First authoritative Wasm JIT snapshot resets sinceChange once and keeps only Wasm delta.
    collector.onSnapshot(
      makeSnap({
        actualMode: 3,
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_700_000_000n,
        activeExecMs: 1_700,
        statsEpoch: 1,
      }),
      1_700,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(500_000_000n);
    expect(collector.getSnapshot().scopes.sinceReset.cycles).toBe(1_700_000_000n);

    // Subsequent Wasm JIT snapshot accumulates without a second reset.
    collector.onSnapshot(
      makeSnap({
        actualMode: 3,
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_300_000_000n,
        activeExecMs: 2_200,
        statsEpoch: 1,
      }),
      2_200,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(1_100_000_000n);
    expect(collector.getSnapshot().scopes.sinceReset.cycles).toBe(2_300_000_000n);

    // Pausing and switching mode resets sinceChange immediately, and resuming does not double-reset.
    collector.onSnapshot(
      makeSnap({
        actualMode: 3,
        actualRunState: ActualRunState.PAUSED,
        cycles: 2_300_000_000n,
        activeExecMs: 2_200,
        statsEpoch: 1,
      }),
      2_250,
      false,
    );
    collector.onExecutionModeChange();
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(0n);

    collector.onSnapshot(
      makeSnap({
        actualMode: 1,
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_600_000_000n,
        activeExecMs: 2_500,
        statsEpoch: 1,
      }),
      2_600,
      false,
    );
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(300_000_000n);
  });

  it('keeps getPeakFrequencyState identical to Since Reset and ROM scope peaks mid-second', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    collector.onSnapshot(
      makeSnap({
        actualMode: 3,
        actualRunState: ActualRunState.RUNNING,
        cycles: 3_000_000_000n,
        activeExecMs: 1_200,
        statsEpoch: 1,
      }),
      1_200,
      false,
    );
    let view = collector.getSnapshot();
    let peaks = collector.getPeakFrequencyState();
    expect(peaks.peakSinceResetHz).toBe(view.scopes.sinceReset.peakHz);
    expect(peaks.peakForRomHz).toBe(view.scopes.rom.peakHz);
    expect(peaks.peakSinceResetHz).toBeGreaterThan(0);

    // Mid-second burst pushes peak higher before the next 1 s bucket completes.
    collector.onSnapshot(
      makeSnap({
        actualMode: 3,
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_800_000_000n,
        activeExecMs: 1_450,
        statsEpoch: 1,
      }),
      1_450,
      false,
    );
    view = collector.getSnapshot();
    peaks = collector.getPeakFrequencyState();
    expect(peaks.peakSinceResetHz).toBe(view.scopes.sinceReset.peakHz);
    expect(peaks.peakForRomHz).toBe(view.scopes.rom.peakHz);
  });

  it('rejects stale old-epoch snapshots after onRomLoaded even when paused or cycles regress', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 5_000_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getSnapshot().scopes.rom.cycles).toBe(5_000_000_000n);

    // Drag/load a new ROM while the old ROM is actively running.
    collector.onRomLoaded();
    expect(collector.isStaleEpoch(1)).toBe(true);
    expect(collector.isStaleEpoch(2)).toBe(false);
    expect(collector.getSnapshot().runState).toBe(ActualRunState.PAUSED);

    // Stale old-epoch RUNNING snapshot (even with lower cycles) must be ignored without mutating runState.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 1_000n,
          activeExecMs: 10,
          statsEpoch: 1,
        }),
        1_020,
        false,
      ),
    ).toBe(false);
    expect(collector.getSnapshot().runState).toBe(ActualRunState.PAUSED);
    expect(collector.getSnapshot().scopes.rom.cycles).toBe(0n);

    // Stale old-epoch PAUSED snapshot emitted by pauseAndWait() must also be ignored.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.PAUSED,
          cycles: 5_100_000_000n,
          activeExecMs: 1_050,
          statsEpoch: 1,
        }),
        1_030,
        false,
      ),
    ).toBe(false);
    expect(collector.isStaleEpoch(1)).toBe(true);
    expect(collector.getSnapshot().scopes.sinceReset.cycles).toBe(0n);
    expect(collector.getSnapshot().scopes.sinceChange.cycles).toBe(0n);

    // First new-epoch snapshot (epoch 2) starts cleanly with only the new ROM's cycles & time.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 0n,
        activeExecMs: 0,
        statsEpoch: 2,
      }),
      1_040,
      false,
    );
    expect(collector.isStaleEpoch(1)).toBe(false);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000n,
        activeExecMs: 500,
        statsEpoch: 2,
      }),
      1_540,
      false,
    );
    const view = collector.getSnapshot();
    expect(view.scopes.sinceChange.cycles).toBe(2_000_000n);
    expect(view.scopes.sinceReset.cycles).toBe(2_000_000n);
    expect(view.scopes.rom.cycles).toBe(2_000_000n);
    expect(view.scopes.manual.cycles).toBe(2_000_000n);
    expect(view.scopes.sinceReset.activeExecMs).toBeCloseTo(500);
  });

  it('rejects stale old-epoch snapshots after auto-running Reset and clears rolling windows', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getSnapshot().history.length).toBe(1);

    collector.onReset(true);
    expect(collector.isStaleEpoch(1)).toBe(true);
    expect(collector.getSnapshot().scopes.last1s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().scopes.trim5s.effectiveHz).toBe(0);
    expect(collector.getSnapshot().history.length).toBe(1);

    // Stale lower-cycle and PAUSED snapshots from old epoch must be dropped.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.PAUSED,
          cycles: 500_000n,
          activeExecMs: 100,
          statsEpoch: 1,
        }),
        1_050,
        false,
      ),
    ).toBe(false);
    expect(collector.getSnapshot().runState).toBe(ActualRunState.RUNNING);
    expect(collector.getSnapshot().scopes.sinceReset.cycles).toBe(0n);

    // New epoch accumulates cleanly in Since Change & Since Reset while adding to ROM.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        activeExecMs: 250,
        statsEpoch: 2,
      }),
      1_250,
      false,
    );
    const view = collector.getSnapshot();
    expect(view.scopes.sinceChange.cycles).toBe(1_000_000n);
    expect(view.scopes.sinceReset.cycles).toBe(1_000_000n);
    expect(view.scopes.rom.cycles).toBe(5_000_000n);
    expect(view.scopes.last1s.effectiveHz).toBe(0);
    expect(view.history.length).toBe(1);
  });

  it('flushes sub-second halted runs cleanly across auto-reset without peak-of-average bugs', () => {
    expect(STATS_MIN_PEAK_MS).toBe(50);
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);

    // Run 1 (cold WASM): 600 ms @ 2.0 GHz, halts.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.HALTED,
          cycles: 1_200_000_000n,
          activeExecMs: 600,
          hostClockKhz: 4_800_000,
          hostClockFlags: HostClockFlag.VALID,
          hostClockSeq: 1,
          statsEpoch: 1,
        }),
        600,
        false,
      ),
    ).toBe(true);

    let view = collector.getSnapshot();
    expect(view.scopes.last1s.activeExecMs).toBeCloseTo(600);
    expect(view.scopes.last1s.runTimeMs).toBeCloseTo(600);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(2_000_000_000);
    expect(view.scopes.trim5s.runTimeMs).toBeCloseTo(600);
    expect(view.scopes.sinceChange.peakHz).toBeCloseTo(2_000_000_000);
    expect(view.scopes.rom.peakHz).toBeCloseTo(2_000_000_000);
    expect(view.scopes.manual.peakHz).toBeCloseTo(2_000_000_000);
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(2_000_000_000);
    const seqRun1 = collector.getLiveSlidingSpeed().seq;
    expect(view.history.length).toBe(1);

    // Reset (Auto-Run ON) -> Run 2 (hot WASM): 250 ms @ 7.5 GHz, single-snapshot halt.
    collector.onReset(true);
    expect(collector.getSnapshot().scopes.last1s.runTimeMs).toBe(0);
    expect(collector.getSnapshot().scopes.trim5s.runTimeMs).toBe(0);
    expect(collector.getSnapshot().history.length).toBe(1);

    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.HALTED,
          cycles: 1_875_000_000n,
          activeExecMs: 250,
          hostClockKhz: 4_800_000,
          hostClockFlags: HostClockFlag.VALID,
          hostClockSeq: 2,
          statsEpoch: 2,
        }),
        900,
        false,
      ),
    ).toBe(true);

    view = collector.getSnapshot();
    // Last 1s and 5s Trim show Run 2's true 250 ms duration (never stale 1.0 s / 5.0 s).
    expect(view.scopes.last1s.activeExecMs).toBeCloseTo(250);
    expect(view.scopes.last1s.runTimeMs).toBeCloseTo(250);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(7_500_000_000);
    expect(view.scopes.trim5s.runTimeMs).toBeCloseTo(250);
    expect(view.scopes.trim5s.effectiveHz).toBeCloseTo(7_500_000_000);
    expect(view.scopes.sinceChange.effectiveHz).toBeCloseTo(7_500_000_000);
    expect(view.scopes.sinceChange.peakHz).toBeCloseTo(7_500_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeCloseTo(7_500_000_000);
    // ROM and Manual show true cumulative avg (~3.62 GHz) AND true peak (7.5 GHz, NOT avg!).
    const expectedAvgHz = (3_075_000_000 * 1_000) / 850;
    expect(view.scopes.rom.effectiveHz).toBeCloseTo(expectedAvgHz, -2);
    expect(view.scopes.rom.peakHz).toBeCloseTo(7_500_000_000);
    expect(view.scopes.manual.effectiveHz).toBeCloseTo(expectedAvgHz, -2);
    expect(view.scopes.manual.peakHz).toBeCloseTo(7_500_000_000);
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(7_500_000_000);
    expect(collector.getLiveSlidingSpeed().seq).toBe(seqRun1 + 1);
    expect(view.history.length).toBe(2);
  });

  it('guards single-instruction Step and sub-50 ms halts from polluting Peak, Overlay, or charts', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);
    collector.onSnapshot(
      makeSnap({ actualRunState: ActualRunState.PAUSED, statsEpoch: 1 }),
      0,
      false,
    );

    // Single-instruction Step while PAUSED updates Cycles only.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.PAUSED,
          cycles: 1n,
          activeExecMs: 0.01,
          statsEpoch: 1,
        }),
        50,
        false,
      ),
    ).toBe(false);
    let view = collector.getSnapshot();
    expect(view.scopes.sinceReset.cycles).toBe(1n);
    expect(view.scopes.last1s.runTimeMs).toBe(0);
    expect(view.scopes.rom.peakHz).toBe(0);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
    expect(view.history.length).toBe(0);

    // Sub-50 ms halted run flushes duration to Last 1s/5s Trim without latching Peak/Overlay/chart.
    collector.onReset(true);
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.HALTED,
          cycles: 300_000_000n,
          activeExecMs: 30,
          statsEpoch: 2,
        }),
        100,
        false,
      ),
    ).toBe(true);
    view = collector.getSnapshot();
    expect(view.scopes.last1s.activeExecMs).toBeCloseTo(30);
    expect(view.scopes.trim5s.activeExecMs).toBeCloseTo(30);
    expect(view.scopes.rom.peakHz).toBe(0);
    expect(collector.getLiveSlidingSpeed().hz).toBe(0);
    expect(view.history.length).toBe(0);
  });

  it('keeps clean 1.0 s buckets on >= 1.0 s halt while checking trailing 1.0 s window for Peak', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.setHistoryEnabled(true);

    // 1.0 s @ 7.0 GHz completes a full bucket and chart point.
    expect(
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 7_000_000_000n,
          activeExecMs: 1_000,
          statsEpoch: 1,
        }),
        1_000,
        false,
      ),
    ).toBe(true);
    expect(collector.getSnapshot().scopes.sinceReset.peakHz).toBeCloseTo(7_000_000_000);
    expect(collector.getSnapshot().history.length).toBe(1);

    // Halt after 300 ms tail @ 8.0 GHz -> trailing 1.0 s = 0.7*7G + 0.3*8G = 7.30 GHz.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.HALTED,
        cycles: 9_400_000_000n,
        activeExecMs: 1_300,
        statsEpoch: 1,
      }),
      1_300,
      false,
    );
    const view = collector.getSnapshot();
    expect(view.scopes.last1s.runTimeMs).toBeCloseTo(1_000);
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(7_000_000_000);
    expect(view.scopes.trim5s.runTimeMs).toBeCloseTo(1_000);
    expect(view.history.length).toBe(1);
    expect(view.scopes.sinceChange.peakHz).toBeCloseTo(7_300_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeCloseTo(7_300_000_000);
    expect(view.scopes.rom.peakHz).toBeCloseTo(7_300_000_000);
    expect(view.scopes.manual.peakHz).toBeCloseTo(7_300_000_000);
  });

  it('excludes KBD idle from cumulative Peak Freq while keeping wall speed on Last 1s and Overlay', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 4_000_000_000n,
        activeExecMs: 500,
        kbdIdleMs: 0,
        statsEpoch: 1,
      }),
      500,
      false,
    );
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 4_000_000_000n,
        activeExecMs: 500,
        kbdIdleMs: 500,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.scopes.last1s.effectiveHz).toBeCloseTo(4_000_000_000);
    expect(collector.getLiveSlidingSpeed().hz).toBeCloseTo(4_000_000_000);
    expect(view.scopes.sinceChange.effectiveHz).toBeCloseTo(8_000_000_000);
    expect(view.scopes.sinceChange.peakHz).toBeCloseTo(8_000_000_000);
    expect(view.scopes.sinceReset.peakHz).toBeCloseTo(8_000_000_000);
    expect(view.scopes.rom.peakHz).toBeCloseTo(8_000_000_000);
    expect(view.scopes.manual.peakHz).toBeCloseTo(8_000_000_000);
  });

  it('isolates Manual Peak Freq from pre-reset sub-buckets after mid-run resetManual()', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    // First 500 ms before resetManual() @ 10 GHz equivalent.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 5_000_000_000n,
        activeExecMs: 500,
        statsEpoch: 1,
      }),
      500,
      false,
    );
    collector.resetManual();

    // Next 500 ms @ 2 GHz mixes with pre-reset sub-bucket -> ROM latches 6 GHz, Manual stays 0!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 6_000_000_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getSnapshot().scopes.rom.peakHz).toBeCloseTo(6_000_000_000);
    expect(collector.getSnapshot().scopes.manual.peakHz).toBe(0);

    // Next 500 ms @ 2 GHz completes pure post-reset 1.0 s window -> Manual latches strictly 2 GHz!
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 7_000_000_000n,
        activeExecMs: 1_500,
        statsEpoch: 1,
      }),
      1_500,
      false,
    );
    expect(collector.getSnapshot().scopes.manual.peakHz).toBeCloseTo(2_000_000_000);
  });

  it('never populates ROM Peak Freq from cumulative average across many sub-50 ms runs', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    // 30 consecutive 40 ms runs = 1,200 ms total > 1.0 s, but no single run reached 50 ms.
    for (let i = 1; i <= 30; i++) {
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.HALTED,
          cycles: 200_000_000n,
          activeExecMs: 40,
          statsEpoch: i,
        }),
        i * 100,
        false,
      );
      if (i < 30) {
        collector.onReset(true);
      }
    }

    const view = collector.getSnapshot();
    expect(view.scopes.rom.activeExecMs).toBeCloseTo(1_200);
    expect(view.scopes.rom.effectiveHz).toBeCloseTo(5_000_000_000);
    expect(view.scopes.rom.peakHz).toBe(0);
    expect(view.scopes.manual.peakHz).toBe(0);
  });

  it('keeps VRAM telemetry disabled by default with 10-line CSV export', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 16_384n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.vramEnabled).toBe(false);
    expect(view.scopes.sinceReset.vramWrites).toBe(0n);
    expect(view.scopes.sinceReset.vramRunTimeMs).toBe(0);
    expect(collector.getLiveVramHudState().enabled).toBe(false);
    expect(formatStatsCsv(view, 'Screen.asm').split('\n').length).toBe(10);
  });

  it('tracks unified 2 Hz sliding VRAM rates, Peak >= live invariant, and 13-line CSV when enabled', () => {
    const collector = new StatsCollector();
    collector.setVramCountingEnabled(true);
    collector.onRomLoaded();

    // 500 ms @ 16,384 w/s (8,192 writes), then 500 ms @ 32,768 w/s (16,384 writes) -> 24,576 w/s.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 8_192n,
        activeExecMs: 500,
        statsEpoch: 1,
      }),
      500,
      false,
    );
    expect(collector.getLiveVramHudState().hasData).toBe(false);

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000n,
        vramWrites: 24_576n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    const live1 = collector.getLiveSlidingVram();
    expect(live1.wordsPerSec).toBeCloseTo(24_576);
    expect(collector.getPeakVramState().peakSinceResetWordsPerSec).toBeCloseTo(24_576);
    expect(collector.getPeakVramState().peakSinceResetWordsPerSec).toBeGreaterThanOrEqual(
      live1.wordsPerSec,
    );

    // Next 500 ms drops to 8,192 w/s (4,096 writes) -> sliding 1.0 s = 20,480 w/s; Peak stays 24,576.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 3_000_000n,
        vramWrites: 28_672n,
        activeExecMs: 1_500,
        statsEpoch: 1,
      }),
      1_500,
      false,
    );
    const live2 = collector.getLiveSlidingVram();
    expect(live2.wordsPerSec).toBeCloseTo(20_480);
    expect(collector.getPeakVramState().peakSinceResetWordsPerSec).toBeCloseTo(24_576);
    expect(collector.getPeakVramState().peakSinceResetWordsPerSec).toBeGreaterThanOrEqual(
      live2.wordsPerSec,
    );

    const view = collector.getSnapshot();
    expect(view.vramEnabled).toBe(true);
    expect(view.scopes.last1s.vramWrites).toBe(24_576n);
    expect(view.scopes.last1s.vramWritesPerSec).toBeCloseTo(24_576);
    expect(view.scopes.last1s.peakVramWritesPerSec).toBe(0);
    expect(view.scopes.sinceReset.vramWrites).toBe(28_672n);

    const csv = formatStatsCsv(view, 'Screen.asm');
    const lines = csv.split('\n');
    expect(lines.length).toBe(14);
    expect(csv).toContain('VRAM Rate (words/s)');
    expect(csv).toContain('Peak VRAM (words/s)');
    expect(csv).toContain('VRAM / Mcyc (words/Mcyc)');
    expect(csv).toContain('VRAM Writes (words)');
  });

  it('holds live VRAM rate on pause and flushes sub-second runs (>= 50 ms)', () => {
    const collector = new StatsCollector();
    collector.setVramCountingEnabled(true);
    collector.onRomLoaded();

    // Sub-second run: 400 ms, 4,096 writes -> 10,240 w/s.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.HALTED,
        cycles: 500_000n,
        vramWrites: 4_096n,
        activeExecMs: 400,
        statsEpoch: 1,
      }),
      400,
      false,
    );
    const hud = collector.getLiveVramHudState();
    expect(hud.hasData).toBe(true);
    expect(hud.liveWordsPerSec).toBeCloseTo(10_240);
    expect(hud.peakSinceResetWordsPerSec).toBeCloseTo(10_240);
    expect(collector.getSnapshot().scopes.last1s.vramWritesPerSec).toBeCloseTo(10_240);
    expect(collector.getSnapshot().scopes.trim5s.vramWritesPerSec).toBeCloseTo(10_240);

    // Resuming keeps the held live rate until new data completes.
    collector.onResume();
    expect(collector.getLiveVramHudState().liveWordsPerSec).toBeCloseTo(10_240);
  });

  it('decays live/last1s/5sTrim VRAM rates to 0 during WAITING_KBD while keeping cumulative peak', () => {
    const collector = new StatsCollector();
    collector.setVramCountingEnabled(true);
    collector.onRomLoaded();

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 8_192n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    expect(collector.getLiveVramHudState().liveWordsPerSec).toBeCloseTo(8_192);

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 1_000_000n,
        vramWrites: 8_192n,
        activeExecMs: 1_000,
        kbdIdleMs: 0,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    for (let s = 2; s <= 7; s++) {
      collector.tick(s * 1_000);
    }

    const view = collector.getSnapshot();
    expect(collector.getLiveVramHudState().liveWordsPerSec).toBe(0);
    expect(view.scopes.last1s.vramWritesPerSec).toBe(0);
    expect(view.scopes.last1s.vramRunTimeMs).toBeCloseTo(1_000);
    expect(view.scopes.trim5s.vramWritesPerSec).toBe(0);
    expect(view.scopes.sinceReset.vramWritesPerSec).toBeCloseTo(8_192);
    expect(view.scopes.sinceReset.peakVramWritesPerSec).toBeCloseTo(8_192);
  });

  it('never dilutes VRAM averages or smears writes across a mid-bucket toggle ON boundary', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    // First 250 ms with VRAM counting OFF (and pre-existing writes ignored).
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 250_000n,
        vramWrites: 50_000n,
        activeExecMs: 250,
        statsEpoch: 1,
      }),
      250,
      false,
    );

    // Toggle VRAM counting ON mid-run and run 750 ms writing 6,000 words -> 8,000 w/s exact.
    collector.setVramCountingEnabled(true);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 56_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.scopes.sinceReset.vramWrites).toBe(6_000n);
    expect(view.scopes.sinceReset.vramRunTimeMs).toBeCloseTo(750);
    expect(view.scopes.sinceReset.vramWritesPerSec).toBeCloseTo(8_000);
    expect(view.scopes.last1s.vramWrites).toBe(6_000n);
    expect(view.scopes.last1s.vramRunTimeMs).toBeCloseTo(750);
    expect(view.scopes.last1s.vramWritesPerSec).toBeCloseTo(8_000);
    expect(view.scopes.trim5s.vramWritesPerSec).toBeCloseTo(8_000);
    expect(collector.getLiveVramHudState().liveWordsPerSec).toBeCloseTo(8_000);
  });

  it('preserves ROM and Manual VRAM stats on Reset and clears all scopes on ROM load', () => {
    const collector = new StatsCollector();
    collector.setVramCountingEnabled(true);
    collector.onRomLoaded();

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 16_384n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    collector.onReset(true);
    let view = collector.getSnapshot();
    expect(view.scopes.sinceReset.vramWrites).toBe(0n);
    expect(view.scopes.sinceReset.peakVramWritesPerSec).toBe(0);
    expect(view.scopes.last1s.vramWrites).toBe(0n);
    expect(collector.getLiveVramHudState().hasData).toBe(false);
    expect(view.scopes.rom.vramWrites).toBe(16_384n);
    expect(view.scopes.rom.peakVramWritesPerSec).toBeCloseTo(16_384);
    expect(view.scopes.manual.vramWrites).toBe(16_384n);
    expect(view.scopes.manual.peakVramWritesPerSec).toBeCloseTo(16_384);

    collector.onRomLoaded();
    view = collector.getSnapshot();
    expect(view.scopes.rom.vramWrites).toBe(0n);
    expect(view.scopes.rom.peakVramWritesPerSec).toBe(0);
    expect(view.scopes.manual.vramWrites).toBe(0n);
    expect(view.scopes.manual.peakVramWritesPerSec).toBe(0);
  });

  it('computes identical VRAM / Mcyc across speeds, pacing, and WAITING_KBD idle', () => {
    const runAtDuration = (durationMs: number, isThrottled: boolean): StatsCollector => {
      const collector = new StatsCollector();
      collector.setVramCountingEnabled(true);
      collector.onRomLoaded();
      collector.onSnapshot(
        makeSnap({
          actualRunState: ActualRunState.RUNNING,
          cycles: 1_000_000n,
          vramWrites: 16_384n,
          activeExecMs: isThrottled ? durationMs / 2 : durationMs,
          throttledSleepMs: isThrottled ? durationMs / 2 : 0,
          statsEpoch: 1,
        }),
        durationMs,
        isThrottled,
      );
      if (durationMs < 1_000) {
        collector.onSnapshot(
          makeSnap({
            actualRunState: ActualRunState.HALTED,
            cycles: 1_000_000n,
            vramWrites: 16_384n,
            activeExecMs: isThrottled ? durationMs / 2 : durationMs,
            throttledSleepMs: isThrottled ? durationMs / 2 : 0,
            statsEpoch: 1,
          }),
          durationMs,
          isThrottled,
        );
      }
      return collector;
    };

    const fast = runAtDuration(100, false);
    const ref1s = runAtDuration(1_000, false);
    const slow = runAtDuration(10_000, true);

    for (const c of [fast, ref1s, slow]) {
      const view = c.getSnapshot();
      // Per-bucket integer rounding can shift a single 1 s split by ±1 write (< 0.1%).
      expect(Math.abs(view.scopes.last1s.vramWritesPerMcyc - 16_384)).toBeLessThan(15);
      expect(Math.abs(view.scopes.trim5s.vramWritesPerMcyc - 16_384)).toBeLessThan(15);
      expect(view.scopes.sinceChange.vramWritesPerMcyc).toBeCloseTo(16_384);
      expect(view.scopes.sinceReset.vramWritesPerMcyc).toBeCloseTo(16_384);
      expect(view.scopes.rom.vramWritesPerMcyc).toBeCloseTo(16_384);
      expect(view.scopes.manual.vramWritesPerMcyc).toBeCloseTo(16_384);
      expect(c.getLiveVramHudState().sinceResetWritesPerMcyc).toBeCloseTo(16_384);
    }

    // At 1.00 MHz (1M cycles in 1 s), VRAM / Mcyc equals VRAM Rate numerically.
    expect(ref1s.getSnapshot().scopes.sinceReset.vramWritesPerMcyc).toBeCloseTo(
      ref1s.getSnapshot().scopes.sinceReset.vramWritesPerSec,
    );
  });

  it('excludes pure WAITING_KBD buckets from VRAM / Mcyc while averaging active 0-write seconds', () => {
    const collector = new StatsCollector();
    collector.setVramCountingEnabled(true);
    collector.onRomLoaded();

    // Second 1: 1M cycles, 10k writes -> 10,000 w/Mcyc.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 10_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    // Second 2: pure WAITING_KBD -> last1s vramCycles = 0n, trim5s stays 10,000 w/Mcyc.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.WAITING_KBD,
        cycles: 1_000_000n,
        vramWrites: 10_000n,
        activeExecMs: 1_000,
        kbdIdleMs: 0,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );
    collector.tick(2_000);
    let view = collector.getSnapshot();
    expect(view.scopes.last1s.vramCycles).toBe(0n);
    expect(view.scopes.trim5s.vramWritesPerMcyc).toBeCloseTo(10_000);

    // Second 3: active compute-only (1M cycles, 0 writes) -> 0 w/Mcyc, averages with 10k -> 5,000.
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 2_000_000n,
        vramWrites: 10_000n,
        activeExecMs: 2_000,
        kbdIdleMs: 1_000,
        statsEpoch: 1,
      }),
      3_000,
      false,
    );
    view = collector.getSnapshot();
    expect(view.scopes.last1s.vramCycles).toBe(1_000_000n);
    expect(view.scopes.last1s.vramWritesPerMcyc).toBe(0);
    expect(view.scopes.trim5s.vramWritesPerMcyc).toBeCloseTo(5_000);
    expect(view.scopes.sinceReset.vramWritesPerMcyc).toBeCloseTo(5_000);
  });

  it('never dilutes vramCycles across a mid-bucket toggle ON boundary', () => {
    const collector = new StatsCollector();
    collector.onRomLoaded();

    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 500_000n,
        vramWrites: 50_000n,
        activeExecMs: 250,
        statsEpoch: 1,
      }),
      250,
      false,
    );
    collector.setVramCountingEnabled(true);
    collector.onSnapshot(
      makeSnap({
        actualRunState: ActualRunState.RUNNING,
        cycles: 1_000_000n,
        vramWrites: 54_000n,
        activeExecMs: 1_000,
        statsEpoch: 1,
      }),
      1_000,
      false,
    );

    const view = collector.getSnapshot();
    expect(view.scopes.sinceReset.vramCycles).toBe(500_000n);
    expect(view.scopes.sinceReset.vramWrites).toBe(4_000n);
    expect(view.scopes.sinceReset.vramWritesPerMcyc).toBeCloseTo(8_000);
    expect(view.scopes.last1s.vramWritesPerMcyc).toBeCloseTo(8_000);
  });
});
