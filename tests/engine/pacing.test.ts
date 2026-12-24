/**
 * Purpose: Unit tests for PacingController (16 ms default & custom slices, low-Hz cadence, debt cap) and RollingClockMeter.
 */

import { describe, expect, it } from 'vitest';
import {
  ActiveBurstRateTracker,
  DEFAULT_SAFEPOINT_POLL_CYCLES,
  MAX_SAFEPOINT_POLL_CYCLES,
  MIN_SAFEPOINT_POLL_CYCLES,
  PacingController,
  RollingClockMeter,
  SafepointPollController,
} from '../../src/engine/runtime/pacing.js';

describe('pacing', () => {
  it('computes 2 ms slices down to 0.001 MHz (1000 Hz) and caps catch-up debt', () => {
    const pacing = new PacingController(2.0, 50.0);
    pacing.reanchor(1000);

    expect(pacing.computeSliceCycles(1000, 1000)).toBe(2); // 1000 Hz * 2ms = 2 cycles
    expect(pacing.computeSliceCycles(2_000_000, 1000)).toBe(4000); // 2 MHz * 2ms = 4000 cycles

    const sleepMs = pacing.finishSlice(1000, 1000.1);
    expect(sleepMs).toBeCloseTo(1.9, 5);

    // Simulate 200 ms tab suspension -> must re-anchor and not try to run catch-up burst.
    const afterSuspendSleep = pacing.finishSlice(1000, 1200);
    expect(afterSuspendSleep).toBe(0);
    expect(pacing.computeSliceCycles(1000, 1200)).toBe(2);
  });

  it('defaults to 16 ms slices, supports sub-60 Hz stepping accurately, and bypasses MAX mode', () => {
    const pacing = new PacingController();
    pacing.reanchor(1000);

    // 1 MHz * 16 ms = 16,000 cycles; fast burst wakes up only ~62.5 times/sec.
    expect(pacing.computeSliceCycles(1_000_000, 1000)).toBe(16_000);
    expect(pacing.finishSlice(1_000_000, 1000.05)).toBeCloseTo(15.95, 2);

    // Sub-60 Hz (10 Hz -> 1 cycle per 100 ms): steps deadline by 100 ms rather than 16 ms.
    const slowPacing = new PacingController();
    slowPacing.reanchor(2000);
    expect(slowPacing.computeSliceCycles(10, 2000)).toBe(1);
    expect(slowPacing.finishSlice(10, 2000.1)).toBeCloseTo(99.9, 2);

    // Unrestricted MAX mode (targetHz = 0) never sleeps.
    expect(pacing.computeSliceCycles(0, 1000, 2_000_000)).toBe(2_000_000);
    expect(pacing.finishSlice(0, 1000)).toBe(0);
  });

  it('excludes paused durations from RollingClockMeter active elapsed time', () => {
    const meter = new RollingClockMeter(100);
    meter.reset(0, 0n);
    meter.start(100, 0n);
    const s1 = meter.sample(350, 250_000n);
    expect(s1.elapsedMs).toBe(250);
    expect(s1.avgHz).toBeCloseTo(1_000_000);
    expect(s1.instantHz).toBeCloseTo(1_000_000);

    meter.pause(400);
    // While paused from 400 to 1400, active elapsed time stays frozen at 300 ms.
    const sPaused = meter.sample(1400, 250_000n);
    expect(sPaused.elapsedMs).toBe(300);
    expect(sPaused.instantHz).toBe(0);
    expect(sPaused.instantVramWritesPerSec).toBe(0);
  });

  it('tracks rolling recent VRAM writes/s independently of cumulative elapsed time', () => {
    const meter = new RollingClockMeter(250);
    meter.reset(0, 0n, 0n);
    meter.start(0, 0n, 0n);

    // 10 seconds with 0 VRAM writes (e.g. before user enables telemetry or while idling in a menu).
    const idleSample = meter.sample(10_000, 10_000_000n, 0n);
    expect(idleSample.instantVramWritesPerSec).toBe(0);

    // Next 500 ms writes 8192 * 20 = 163,840 words -> 327,680 writes/sec = 40.0 Full Screens/s.
    const burstSample = meter.sample(10_500, 11_000_000n, 163_840n);
    expect(burstSample.instantVramWritesPerSec).toBeCloseTo(327_680, 1);

    // When VRAM writes stop for the next window, rolling rate drops cleanly back to 0.
    const quietAgain = meter.sample(11_000, 12_000_000n, 163_840n);
    expect(quietAgain.instantVramWritesPerSec).toBe(0);

    // Pausing immediately reports 0 even without waiting for the next sample window.
    const activeAgain = meter.sample(11_300, 12_500_000n, 172_032n);
    expect(activeAgain.instantVramWritesPerSec).toBeGreaterThan(0);
    meter.pause(11_350);
    expect(meter.sample(12_000, 12_500_000n, 172_032n).instantVramWritesPerSec).toBe(0);
  });

  it('caps overload slice quotas, guards early wakeups, and advances deadline by actual cycles', () => {
    const pacing = new PacingController();
    pacing.reanchor(5000);

    // Overload chunk cap prevents freezing when targetHz exceeds host throughput (e.g. 2000 MHz in Interpreter).
    expect(pacing.computeSliceCycles(2_000_000_000, 5000, 100_000)).toBe(100_000);
    expect(pacing.computeSliceCycles(2_000_000_000, 5000, 2_000_000)).toBe(2_000_000);

    // Running 32,000 cycles at 1 MHz (2x requested 16 ms slice) advances deadline by 32 ms instead of 16 ms.
    pacing.reanchor(10_000);
    expect(pacing.computeSliceCycles(1_000_000, 10_000)).toBe(16_000);
    const sleepAfterOvershoot = pacing.finishSlice(1_000_000, 10_000.5, 32_000);
    expect(sleepAfterOvershoot).toBeCloseTo(31.5, 5);

    // Early wakeups (e.g. keystrokes) before deadline report pending sleep without double-bursting.
    expect(pacing.getPendingSleepMs(1_000_000, 10_010)).toBeCloseTo(22.0, 5);
    // Within 1.0 ms (MIN_SLEEP_MS) or past deadline returns 0 so next slice proceeds.
    expect(pacing.getPendingSleepMs(1_000_000, 10_031.5)).toBe(0);
    expect(pacing.getPendingSleepMs(1_000_000, 10_035)).toBe(0);
    // Max mode (targetHz = 0) never reports pending sleep.
    expect(pacing.getPendingSleepMs(0, 10_010)).toBe(0);
  });

  it('smooths clock frequency over a 1000 ms sliding window and resets cleanly on speed change', () => {
    const meter = new RollingClockMeter(); // defaults: 1000 ms Hz window, 500 ms VRAM window
    meter.reset(0, 0n, 0n);
    meter.start(0, 0n, 0n);

    // Feed 16 ms slices at ~2.00 MHz across 1200 ms, alternating +5%/-5% jitter per slice.
    let cycles = 0n;
    for (let t = 16; t <= 1200; t += 16) {
      const jitter = (t / 16) % 2 === 0 ? 1.05 : 0.95;
      cycles += BigInt(Math.round(32_000 * jitter));
      meter.sample(t, cycles, 0n);
    }
    const steady = meter.sample(1216, cycles + 32_000n, 0n);
    // Sliding 1 s window averages away the +/-5% single-slice jitter cleanly.
    expect(steady.instantHz).toBeGreaterThan(1_950_000);
    expect(steady.instantHz).toBeLessThan(2_050_000);

    // Changing speed clears rate history and restarts segmentAvgHz without erasing cumulative elapsedMs or avgHz.
    const totalCyclesAfterRestart = cycles + 32_000n;
    meter.resetWindow(1216, totalCyclesAfterRestart, 0n);
    const resetSample = meter.sample(1216, totalCyclesAfterRestart, 0n);
    expect(resetSample.elapsedMs).toBe(1216);
    expect(resetSample.instantHz).toBe(0);
    expect(resetSample.segmentAvgHz).toBe(0);

    // Run 500 ms at 4.00 MHz after speed change: segmentAvgHz tracks ~4 MHz while avgHz keeps lifetime total.
    const afterChange = meter.sample(1716, totalCyclesAfterRestart + 2_000_000n, 0n);
    expect(afterChange.segmentAvgHz).toBeCloseTo(4_000_000, 1);
    expect(afterChange.avgHz).toBeLessThan(3_000_000);
  });

  it('excludes brief probe overhead via excludeOverhead without clearing rolling rates', () => {
    const meter = new RollingClockMeter(100);
    meter.reset(0, 0n, 0n);
    meter.start(0, 0n, 0n);
    const before = meter.sample(200, 200_000n, 8_192n);
    expect(before.elapsedMs).toBe(200);
    expect(before.instantHz).toBeCloseTo(1_000_000);
    expect(before.instantVramWritesPerSec).toBeGreaterThan(0);

    // A 2.5 ms probe shifts the segment start forward so elapsedMs stays frozen at 200 ms.
    meter.excludeOverhead(2.5);
    const after = meter.sample(202.5, 200_000n, 8_192n);
    expect(after.elapsedMs).toBeCloseTo(200, 5);
    expect(after.instantHz).toBeCloseTo(1_000_000);
    expect(after.instantVramWritesPerSec).toBeGreaterThan(0);
  });
});

describe('ActiveBurstRateTracker', () => {
  it('accumulates short bursts, smooths via EMA, ignores invalid input, and resets', () => {
    const tracker = new ActiveBurstRateTracker();
    expect(tracker.getHz()).toBe(0);

    // Invalid inputs are ignored.
    expect(tracker.recordBurst(0, 5)).toBe(0);
    expect(tracker.recordBurst(5_000, -1)).toBe(0);
    expect(tracker.recordBurst(5_000, Number.NaN)).toBe(0);

    // Below 1 ms waits to accumulate even when cycles >= 1,024.
    expect(tracker.recordBurst(16_000, 0.4)).toBe(0);
    // Below 1,024 cycles waits to accumulate even when elapsedMs >= 1 ms.
    tracker.reset();
    expect(tracker.recordBurst(500, 1.5)).toBe(0);
    // Ignored (0 cycles) does not trigger flush.
    expect(tracker.recordBurst(0, 1)).toBe(0);

    // Completing the window computes 16,500 / 2.0 ms = 8.25 MHz (seeds EMA directly).
    const seeded = tracker.recordBurst(16_000, 0.5);
    expect(seeded).toBeCloseTo(8_250_000, 1);
    expect(tracker.getHz()).toBeCloseTo(8_250_000, 1);

    // Next completed window (20.25 MHz) blends with alpha=0.25 -> 11.25 MHz.
    const next = tracker.recordBurst(40_500, 2.0);
    expect(next).toBeCloseTo(11_250_000, 1);

    tracker.reset();
    expect(tracker.getHz()).toBe(0);
  });
});

describe('SafepointPollController', () => {
  it('starts at 65,536 cycles, resets cleanly, and ignores invalid inputs', () => {
    const ctrl = new SafepointPollController();
    expect(ctrl.getCycles()).toBe(DEFAULT_SAFEPOINT_POLL_CYCLES);
    expect(DEFAULT_SAFEPOINT_POLL_CYCLES).toBe(65_536);

    expect(ctrl.recordBurst(0, 5)).toBe(65_536);
    expect(ctrl.recordBurst(100_000, -1)).toBe(65_536);
    expect(ctrl.recordBurst(100_000, Number.NaN)).toBe(65_536);

    // Push up to max, then verify reset() restores default.
    for (let i = 0; i < 8; i++) {
      ctrl.recordBurst(12_000_000, 2);
    }
    expect(ctrl.getCycles()).toBe(MAX_SAFEPOINT_POLL_CYCLES);
    expect(ctrl.reset()).toBe(DEFAULT_SAFEPOINT_POLL_CYCLES);
    expect(ctrl.getCycles()).toBe(DEFAULT_SAFEPOINT_POLL_CYCLES);
  });

  it('accumulates sub-2ms timer-quantized bursts without false spikes', () => {
    const ctrl = new SafepointPollController();
    // Simulate a coarse 1 ms timer returning 0, 0, 1, 0, 0, 1 ms for bursts at ~131 MHz (ideal ~65.5K).
    expect(ctrl.recordBurst(40_000, 0)).toBe(65_536);
    expect(ctrl.recordBurst(40_000, 0)).toBe(65_536);
    expect(ctrl.recordBurst(51_000, 1)).toBe(65_536);
    expect(ctrl.recordBurst(40_000, 0)).toBe(65_536);
    expect(ctrl.recordBurst(40_000, 0)).toBe(65_536);
    // Window reaches 2 ms and 262,000 cycles -> 131,000 cycles/ms -> ideal 65,500 cycles (stays at 65,536).
    expect(ctrl.recordBurst(51_000, 1)).toBe(65_536);
  });

  it('adapts upward to 1,048,576 on fast ROMs and downward to 4,096 on slow hosts', () => {
    const fast = new SafepointPollController();
    // 6,000 MHz = 6,000,000 cycles/ms -> ideal 3,000,000 cycles -> clamped to 1,048,576 (2^20).
    expect(fast.recordBurst(12_000_000, 2)).toBe(MAX_SAFEPOINT_POLL_CYCLES);
    expect(MAX_SAFEPOINT_POLL_CYCLES).toBe(1_048_576);

    const slow = new SafepointPollController();
    // 6 MHz = 6,000 cycles/ms -> ideal 3,000 cycles -> clamped to 4,096 (2^12).
    expect(slow.recordBurst(18_000, 3)).toBe(MIN_SAFEPOINT_POLL_CYCLES);
    expect(MIN_SAFEPOINT_POLL_CYCLES).toBe(4_096);
  });

  it('respects the hysteresis band [0.85x .. 2.25x] to avoid power-of-2 oscillation', () => {
    const ctrl = new SafepointPollController();
    // Settle at 65,536; ideal = 2.0x (131,072) is < 2.25x so stride stays 65,536.
    ctrl.recordBurst(524_288, 2); // 262,144 cycles/ms -> ideal 131,072 (2.0x)
    expect(ctrl.getCycles()).toBe(65_536);

    // Ideal = 0.90x (58,982) is > 0.85x so stride stays 65,536.
    const steady = new SafepointPollController();
    steady.recordBurst(235_930, 2); // 117,965 cycles/ms -> ideal 58,982.5 (0.90x)
    expect(steady.getCycles()).toBe(65_536);

    // Ideal = 0.80x (52,428) drops one power of 2 to 32,768.
    const drop = new SafepointPollController();
    drop.recordBurst(209_715, 2); // 104,857.5 cycles/ms -> ideal 52,428.75 (0.80x)
    expect(drop.getCycles()).toBe(32_768);
  });
});
