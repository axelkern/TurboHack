/**
 * Purpose: Unit tests for HUD and status-bar display formatters (`formatDisplayFps()`,
 * `formatDisplayFpsTooltip()`, `formatExecutionMode()`, `formatFrequency()`, `formatCycleCount()`,
 * and `formatHackWord()`).
 * Public API: Vitest suite covering src/ui/overlays.ts pure helpers.
 * Usage: `npm test -- tests/ui/overlays.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  ActualRunState,
  ExecutionMode,
  HostClockFlag,
} from '../../src/engine/memory/memoryLayout.js';
import type { StatsScopeSummary } from '../../src/engine/runtime/statsCollector.js';
import { formatStatsCellValue } from '../../src/ui/statsPanel.js';
import {
  classifyPacedSpeed,
  formatChangedFrames,
  formatCompiledCoverageTooltip,
  formatCycleCount,
  formatCycleCountTooltip,
  formatDisplayFps,
  formatDisplayFpsTooltip,
  formatExactCycleCount,
  formatExecutionMode,
  formatFrequency,
  formatFrequencyWithUnit,
  formatHackWord,
  formatHostClock,
  formatHostClockTooltip,
  formatHostCyclesPerGuest,
  formatHostCyclesPerGuestTooltip,
  formatHudPeakFrequency,
  formatHudVramTooltip,
  formatPeakFrequency,
  formatPeakFrequencyTooltip,
  formatSafepointQuantum,
  formatVramCount,
  formatVramCycleShare,
  formatVramDualRate,
  formatVramPerCycleBreakdown,
  formatVramPerMcyc,
  formatVramRate,
  formatCyclesPerVramWrite,
  formatWarningBadge,
  formatWarningCount,
  frequencyUnitForHz,
  MAX_INT32_WARNINGS,
  resolveStableFrequencyUnit,
} from '../../src/ui/overlays.js';

describe('overlay formatters', () => {
  it('formats primary status-bar FPS as display refresh rate', () => {
    expect(formatDisplayFps(60)).toBe('60 fps');
    expect(formatDisplayFps(120)).toBe('120 fps');
    expect(formatDisplayFps(0)).toBe('0 fps');
  });

  it('formats status-bar FPS tooltips with changed frames and optional VRAM rate/peak', () => {
    expect(formatDisplayFpsTooltip(60, 14, null)).toBe('Display: 14 / 60 changed frames/s');
    expect(
      formatDisplayFpsTooltip(60, 60, {
        liveWordsPerSec: 12_400,
        peakSinceResetWordsPerSec: 18_200,
        hasData: true,
      }),
    ).toBe(
      'Display: 60 / 60 changed frames/s · VRAM: 12.4k w/s (1.51 scr/s) · Peak: 18.2k w/s (2.22 scr/s)',
    );
    expect(
      formatDisplayFpsTooltip(60, 0, {
        liveWordsPerSec: 0,
        peakSinceResetWordsPerSec: 0,
        hasData: false,
      }),
    ).toBe('Display: 0 / 60 changed frames/s · VRAM: — · Peak: —');
    expect(formatDisplayFpsTooltip(0, 0, null)).toBe('Display paused (0 fps)');
    expect(
      formatDisplayFpsTooltip(0, 0, {
        liveWordsPerSec: 8_192,
        peakSinceResetWordsPerSec: 16_384,
        hasData: true,
      }),
    ).toBe('Display paused (0 fps) · VRAM: 8.2k w/s (1.00 scr/s) · Peak: 16.4k w/s (2.00 scr/s)');
  });

  it('formats Changed Frames and dual-unit VRAM throughput/count helpers', () => {
    expect(formatChangedFrames(18, 60)).toBe('18 / 60 fps');
    expect(formatChangedFrames(0, 0)).toBe('0 / 0 fps');

    expect(formatVramRate(0, 'words')).toBe('0 w/s');
    expect(formatVramRate(0.5, 'words')).toBe('0.5 w/s');
    expect(formatVramRate(842, 'words')).toBe('842 w/s');
    expect(formatVramRate(999.6, 'words')).toBe('1.0k w/s');
    expect(formatVramRate(12_400, 'words')).toBe('12.4k w/s');
    expect(formatVramRate(346_850, 'words')).toBe('347k w/s');
    expect(formatVramRate(5_000_000_000, 'words')).toBe('5.00G w/s');

    expect(formatVramRate(0, 'screens')).toBe('0.00 scr/s');
    expect(formatVramRate(10, 'screens')).toBe('<0.01 scr/s');
    expect(formatVramRate(842, 'screens')).toBe('0.10 scr/s');
    expect(formatVramRate(12_400, 'screens')).toBe('1.51 scr/s');
    expect(formatVramRate(346_850, 'screens')).toBe('42.3 scr/s');

    expect(formatVramDualRate(842)).toBe('842 w/s · 0.10 scr/s');
    expect(formatVramDualRate(12_400)).toBe('12.4k w/s · 1.51 scr/s');

    expect(formatVramCount(16_384n, 'words')).toBe('16,384');
    expect(formatVramCount(16_384n, 'screens')).toBe('2.00 scr');
    expect(formatVramCount(10n, 'screens')).toBe('<0.01 scr');

    expect(
      formatHudVramTooltip({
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
      }),
    ).toContain('Count VRAM writes');

    const tip = formatHudVramTooltip({
      enabled: true,
      hasData: true,
      liveWordsPerSec: 12_400,
      seq: 3,
      peakSinceResetWordsPerSec: 18_200,
      peakForRomWordsPerSec: 24_576,
      sinceResetAvgWordsPerSec: 10_000,
      sinceResetWrites: 24_576n,
      sinceResetWritesPerMcyc: 2_400,
      sinceResetVramCycles: 1_000_000n,
    });
    expect(tip).toContain('Peak (since reset): 18.2k w/s (2.22 scr/s)');
    expect(tip).toContain('ROM peak: 24.6k w/s (3.00 scr/s)');
    expect(tip).toContain('Total: 24,576 words (3.00 scr)');
    expect(tip).toContain(
      'Per Mcyc (since reset): 2.4k w/Mcyc · 0.29 scr/Mcyc · 0.24% of cycles · 417 cyc/w',
    );

    expect(formatVramPerMcyc(0, 'words')).toBe('0 w/Mcyc');
    expect(formatVramPerMcyc(0, 'screens')).toBe('0.00 scr/Mcyc');
    expect(formatVramPerMcyc(2_400, 'words')).toBe('2.4k w/Mcyc');
    expect(formatVramPerMcyc(16_384, 'screens')).toBe('2.00 scr/Mcyc');
    expect(formatVramCycleShare(0)).toBe('0.00%');
    expect(formatVramCycleShare(50)).toBe('<0.01%');
    expect(formatVramCycleShare(2_400)).toBe('0.24%');
    expect(formatVramCycleShare(167_000)).toBe('16.7%');
    expect(formatCyclesPerVramWrite(0)).toBe('—');
    expect(formatCyclesPerVramWrite(166_667)).toBe('6.00 cyc/w');
    expect(formatCyclesPerVramWrite(2_400)).toBe('417 cyc/w');
    expect(formatCyclesPerVramWrite(2_400, 'screens')).toBe('3.41M cyc/scr');
    expect(formatVramPerCycleBreakdown(0)).toBe('0 w/Mcyc · 0.00 scr/Mcyc · 0.00% of cycles');
  });

  it('formats clock frequencies across Hz, kHz, MHz, and GHz scales', () => {
    expect(formatFrequency(0)).toBe('0 Hz');
    expect(formatFrequency(850)).toBe('850 Hz');
    expect(formatFrequency(2_500)).toBe('2.50 kHz');
    expect(formatFrequency(42_500_000)).toBe('42.50 MHz');
    expect(formatFrequency(4_370_000_000)).toBe('4.37 GHz');
  });

  it('formats peak frequencies for the detailed HUD and status-bar tooltip', () => {
    expect(formatPeakFrequency(0)).toBe('—');
    expect(formatPeakFrequency(3_850_000_000)).toBe('3.85 GHz');

    expect(formatHudPeakFrequency({ peakSinceResetHz: 0, peakForRomHz: 0 })).toBe('—');
    expect(formatHudPeakFrequency({ peakSinceResetHz: 0, peakForRomHz: 4_500_000_000 })).toBe(
      '— (ROM: 4.50 GHz)',
    );
    expect(
      formatHudPeakFrequency({ peakSinceResetHz: 4_200_000_000, peakForRomHz: 4_500_000_000 }),
    ).toBe('4.20 GHz (ROM: 4.50 GHz)');

    expect(formatPeakFrequencyTooltip({ peakSinceResetHz: 0, peakForRomHz: 0 })).toBe(
      'Peak (since reset): — · ROM peak: —',
    );
    expect(
      formatPeakFrequencyTooltip({ peakSinceResetHz: 1_250_000_000, peakForRomHz: 4_500_000_000 }),
    ).toBe('Peak (since reset): 1.25 GHz · ROM peak: 4.50 GHz');
    expect(
      formatPeakFrequencyTooltip(
        { peakSinceResetHz: 1_000_000, peakForRomHz: 1_000_000 },
        1_000_000,
        'on-target',
      ),
    ).toBe('Target: 1.00 MHz (holding target) · Peak (since reset): 1.00 MHz · ROM peak: 1.00 MHz');
    expect(
      formatPeakFrequencyTooltip(
        { peakSinceResetHz: 50_000_000, peakForRomHz: 50_000_000 },
        100_000_000,
        'behind',
      ),
    ).toBe(
      'Target: 100.00 MHz (capped by host) · Peak (since reset): 50.00 MHz · ROM peak: 50.00 MHz',
    );
  });

  it('stabilizes frequency units with target locking and ±15% hysteresis', () => {
    expect(frequencyUnitForHz(500)).toBe('Hz');
    expect(frequencyUnitForHz(1_000)).toBe('kHz');
    expect(frequencyUnitForHz(1_000_000)).toBe('MHz');
    expect(frequencyUnitForHz(1_000_000_000)).toBe('GHz');

    // Target lock around 1 MHz keeps 990 kHz and 1.05 MHz in MHz.
    expect(resolveStableFrequencyUnit(990_000, 'kHz', 1_000_000)).toBe('MHz');
    expect(resolveStableFrequencyUnit(1_050_000, 'MHz', 1_000_000)).toBe('MHz');
    expect(formatFrequencyWithUnit(990_000, 'MHz')).toBe('0.99 MHz');

    // Hysteresis deadband prevents bouncing in Max mode.
    expect(resolveStableFrequencyUnit(900_000, 'MHz', 0)).toBe('MHz');
    expect(resolveStableFrequencyUnit(840_000, 'MHz', 0)).toBe('kHz');
    expect(resolveStableFrequencyUnit(1_100_000, 'kHz', 0)).toBe('kHz');
    expect(resolveStableFrequencyUnit(1_160_000, 'kHz', 0)).toBe('MHz');

    // Multi-decade jumps & zero-Hz fallback.
    expect(resolveStableFrequencyUnit(2_500_000_000, 'Hz', 0)).toBe('GHz');
    expect(resolveStableFrequencyUnit(0, null, 500_000)).toBe('kHz');
    expect(resolveStableFrequencyUnit(0, null, 0)).toBe('MHz');

    expect(classifyPacedSpeed(1_000_000, 0)).toBe('max');
    expect(classifyPacedSpeed(0, 1_000_000)).toBe('on-target');
    expect(classifyPacedSpeed(900_000, 1_000_000)).toBe('on-target');
    expect(classifyPacedSpeed(840_000, 1_000_000)).toBe('behind');
  });

  it('formats cycle counts compactly from 1M upward and preserves exact tooltip totals', () => {
    expect(formatCycleCount(12_345n)).toBe('12,345');
    expect(formatCycleCount(999_999n)).toBe('999,999');
    expect(formatCycleCount(1_234_567n)).toBe('1.23 M');
    expect(formatCycleCount(2_500_000_000n)).toBe('2.50 G');
    expect(formatCycleCount(1_250_000_000_000n)).toBe('1.25 T');
    expect(formatExactCycleCount(1_234_567_890n)).toBe('1,234,567,890');
    expect(formatCycleCountTooltip(1_234_567_890n)).toBe('Exact: 1,234,567,890 cycles');
  });

  it('formats status-bar execution modes including JIT auto-fallback reasons', () => {
    expect(formatExecutionMode(ExecutionMode.INTERPRETER)).toBe('Interpreter');
    expect(formatExecutionMode(ExecutionMode.JS_JIT)).toBe('JS JIT');
    expect(formatExecutionMode(ExecutionMode.JS_JIT_EXACT)).toBe('Interpreter (auto <0.1 MHz)');
    expect(formatExecutionMode(ExecutionMode.JS_JIT_PASTE)).toBe('Interpreter (auto paste)');
    expect(formatExecutionMode(ExecutionMode.WASM_JIT)).toBe('Wasm JIT');
    expect(formatExecutionMode(ExecutionMode.WASM_JIT_FALLBACK)).toBe('JS JIT (Wasm fallback)');
    expect(formatExecutionMode(ExecutionMode.PROFILER)).toBe('Profiler');
  });

  it('formats live adaptive JIT safepoint poll quantum only in JIT modes', () => {
    expect(formatSafepointQuantum(4_096, ExecutionMode.JS_JIT)).toBe('4,096 (2^12)');
    expect(formatSafepointQuantum(65_536, ExecutionMode.JS_JIT)).toBe('65,536 (2^16)');
    expect(formatSafepointQuantum(1_048_576, ExecutionMode.WASM_JIT)).toBe('1,048,576 (2^20)');
    expect(formatSafepointQuantum(1_048_576, ExecutionMode.WASM_JIT_FALLBACK)).toBe(
      '1,048,576 (2^20)',
    );
    expect(formatSafepointQuantum(50_000, ExecutionMode.JS_JIT)).toBe('50,000');
    expect(formatSafepointQuantum(0, ExecutionMode.JS_JIT)).toBe('—');
    expect(formatSafepointQuantum(65_536, ExecutionMode.INTERPRETER)).toBe('—');
    expect(formatSafepointQuantum(65_536, ExecutionMode.JS_JIT_EXACT)).toBe('—');
    expect(formatSafepointQuantum(65_536, ExecutionMode.JS_JIT_PASTE)).toBe('—');
    expect(formatSafepointQuantum(65_536, ExecutionMode.PROFILER)).toBe('—');
  });

  it('formats estimated host clock, low-confidence flag, and active-burst Host/Guest ratios', () => {
    const valid = HostClockFlag.VALID;
    const low = HostClockFlag.VALID | HostClockFlag.LOW_CONFIDENCE;

    expect(formatHostClock(0, 0)).toBe('—');
    expect(formatHostClock(3_550_000, 0)).toBe('—');
    expect(formatHostClock(3_550_000, valid)).toBe('~3.55 GHz');
    expect(formatHostClock(3_550_000, low)).toBe('~3.55 GHz (?)');

    expect(formatHostClockTooltip(0, 0, 0)).toContain('add+xor probe');
    expect(formatHostClockTooltip(3_550_000, valid, 970)).toContain('0.97×');
    expect(formatHostClockTooltip(3_550_000, low, 1_420)).toContain('Low confidence');
    expect(formatHostClockTooltip(3_550_000, low, 1_420)).toContain('1.42×');

    expect(formatHostCyclesPerGuest(3_550_000, valid, 5_546_875_000, ActualRunState.RUNNING)).toBe(
      '~0.64 cyc',
    );
    expect(
      formatHostCyclesPerGuest(3_550_000, valid, 284_000_000, ActualRunState.SLEEPING_THROTTLED),
    ).toBe('~12.5 cyc');
    expect(formatHostCyclesPerGuest(3_550_000, valid, 20_000_000, ActualRunState.RUNNING)).toBe(
      '~178 cyc',
    );
    expect(formatHostCyclesPerGuest(3_550_000, low, 5_546_875_000, ActualRunState.RUNNING)).toBe(
      '~0.64 cyc (?)',
    );
    expect(formatHostCyclesPerGuest(3_550_000, valid, 5_546_875_000, ActualRunState.PAUSED)).toBe(
      '—',
    );
    expect(formatHostCyclesPerGuest(3_550_000, valid, 5_546_875_000, ActualRunState.HALTED)).toBe(
      '—',
    );
    expect(
      formatHostCyclesPerGuest(3_550_000, valid, 5_546_875_000, ActualRunState.WAITING_KBD),
    ).toBe('—');
    expect(formatHostCyclesPerGuest(3_550_000, valid, 0, ActualRunState.RUNNING)).toBe('—');

    expect(
      formatHostCyclesPerGuestTooltip(3_550_000, valid, 500_000_000, ActualRunState.PAUSED),
    ).toContain('while running');
    expect(formatHostCyclesPerGuestTooltip(3_550_000, valid, 0, ActualRunState.RUNNING)).toContain(
      'Waiting for active burst',
    );
    expect(
      formatHostCyclesPerGuestTooltip(
        3_550_000,
        valid,
        500_000_000,
        ActualRunState.SLEEPING_THROTTLED,
      ),
    ).toContain('~3.55 GHz');
    expect(
      formatHostCyclesPerGuestTooltip(3_550_000, low, 500_000_000, ActualRunState.RUNNING),
    ).toContain('Low confidence');
  });

  it('formats signed 16-bit Hack words in dec, hex, and bin radices', () => {
    expect(formatHackWord(-1, 'dec')).toBe('-1');
    expect(formatHackWord(-1, 'hex')).toBe('0xFFFF');
    expect(formatHackWord(-1, 'bin')).toBe('1111111111111111');
    expect(formatHackWord(0x0041, 'hex')).toBe('0x0041');
  });

  it('formats warning counts and compact status-bar warning badges with Int32 saturation', () => {
    expect(formatWarningCount(0)).toBe('0');
    expect(formatWarningCount(42)).toBe('42');
    expect(formatWarningCount(12_345)).toBe('12,345');
    expect(formatWarningCount(MAX_INT32_WARNINGS)).toBe('2,147,483,647+');
    expect(formatWarningCount(MAX_INT32_WARNINGS + 500)).toBe('2,147,483,647+');

    expect(formatWarningBadge(0)).toBe('0 warn');
    expect(formatWarningBadge(999)).toBe('999 warn');
    expect(formatWarningBadge(1_500)).toBe('1.5k warn');
    expect(formatWarningBadge(2_400_000)).toBe('2.4M warn');
    expect(formatWarningBadge(MAX_INT32_WARNINGS)).toBe('2.1B+ warn');
  });

  it('formats active on-demand compiled ROM coverage tooltips with clamping', () => {
    expect(formatCompiledCoverageTooltip(0, 0)).toBe(
      'ROM words compiled on demand as executed (unreached cold code is not precompiled)',
    );
    expect(formatCompiledCoverageTooltip(1_234, 16_000)).toBe(
      '1,234 / 16,000 ROM words compiled on demand as executed (unreached cold code is not precompiled)',
    );
    expect(formatCompiledCoverageTooltip(-5, 100)).toBe(
      '0 / 100 ROM words compiled on demand as executed (unreached cold code is not precompiled)',
    );
    expect(formatCompiledCoverageTooltip(150, 100)).toBe(
      '100 / 100 ROM words compiled on demand as executed (unreached cold code is not precompiled)',
    );
  });

  it('formats Stats table peakHz and VRAM cells consistently in words and screens units', () => {
    const stickyMhz = (_key: string, hz: number): string => formatFrequencyWithUnit(hz, 'MHz');
    const makeSummary = (overrides: Partial<StatsScopeSummary> = {}): StatsScopeSummary => ({
      effectiveHz: 0,
      peakHz: 0,
      hostClockHz: 0,
      hostClockLowConfidence: false,
      hostClockRatioMilli: 0,
      hostCyclesPerGuest: 0,
      cycles: 0n,
      activeExecMs: 0,
      throttledSleepMs: 0,
      kbdIdleMs: 0,
      runTimeMs: 1_000,
      vramWrites: 0n,
      vramWritesPerSec: 0,
      peakVramWritesPerSec: 0,
      vramRunTimeMs: 0,
      vramCycles: 0n,
      vramWritesPerMcyc: 0,
      isMaxMode: true,
      ...overrides,
    });

    expect(
      formatStatsCellValue('peakHz', 'last1s', makeSummary({ peakHz: 950_000_000 }), stickyMhz),
    ).toBe('—');
    expect(
      formatStatsCellValue('peakHz', 'sinceReset', makeSummary({ peakHz: 0 }), stickyMhz),
    ).toBe('—');
    expect(
      formatStatsCellValue('peakHz', 'sinceReset', makeSummary({ peakHz: 950_000_000 }), stickyMhz),
    ).toBe(formatPeakFrequency(950_000_000));
    expect(
      formatStatsCellValue(
        'peakHz',
        'sinceReset',
        makeSummary({ peakHz: 1_050_000_000 }),
        stickyMhz,
      ),
    ).toBe(formatPeakFrequency(1_050_000_000));
    expect(
      formatStatsCellValue('peakHz', 'rom', makeSummary({ peakHz: 1_050_000_000 }), stickyMhz),
    ).toBe('1.05 GHz');

    // Uncounted vs counted zero vs active VRAM scopes.
    expect(formatStatsCellValue('vramRate', 'sinceReset', makeSummary(), stickyMhz, 'words')).toBe(
      '—',
    );
    expect(
      formatStatsCellValue(
        'vramRate',
        'last1s',
        makeSummary({ vramRunTimeMs: 1_000 }),
        stickyMhz,
        'words',
      ),
    ).toBe('0 w/s');
    const vramActive = makeSummary({
      vramWrites: 16_384n,
      vramWritesPerSec: 12_400,
      peakVramWritesPerSec: 16_384,
      vramRunTimeMs: 1_000,
    });
    expect(formatStatsCellValue('vramRate', 'sinceReset', vramActive, stickyMhz, 'words')).toBe(
      '12.4k w/s',
    );
    expect(formatStatsCellValue('vramRate', 'sinceReset', vramActive, stickyMhz, 'screens')).toBe(
      '1.51 scr/s',
    );
    expect(formatStatsCellValue('peakVram', 'last1s', vramActive, stickyMhz, 'words')).toBe('—');
    expect(formatStatsCellValue('peakVram', 'sinceReset', vramActive, stickyMhz, 'words')).toBe(
      '16.4k w/s',
    );
    expect(formatStatsCellValue('peakVram', 'sinceReset', vramActive, stickyMhz, 'screens')).toBe(
      '2.00 scr/s',
    );
    expect(formatStatsCellValue('vramWrites', 'sinceReset', vramActive, stickyMhz, 'words')).toBe(
      '16,384',
    );
    expect(formatStatsCellValue('vramWrites', 'sinceReset', vramActive, stickyMhz, 'screens')).toBe(
      '2.00 scr',
    );
    expect(formatStatsCellValue('vramPerMcyc', 'last1s', makeSummary(), stickyMhz, 'words')).toBe(
      '—',
    );
    expect(
      formatStatsCellValue(
        'vramPerMcyc',
        'last1s',
        makeSummary({ vramCycles: 1_000_000n, vramWritesPerMcyc: 0 }),
        stickyMhz,
        'words',
      ),
    ).toBe('0 w/Mcyc');
    expect(
      formatStatsCellValue(
        'vramPerMcyc',
        'sinceReset',
        makeSummary({ vramCycles: 1_000_000n, vramWritesPerMcyc: 16_384 }),
        stickyMhz,
        'words',
      ),
    ).toBe('16.4k w/Mcyc');
    expect(
      formatStatsCellValue(
        'vramPerMcyc',
        'sinceReset',
        makeSummary({ vramCycles: 1_000_000n, vramWritesPerMcyc: 16_384 }),
        stickyMhz,
        'screens',
      ),
    ).toBe('2.00 scr/Mcyc');
  });
});
