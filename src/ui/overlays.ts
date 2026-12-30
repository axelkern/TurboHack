/**
 * Purpose: Manages draggable translucent HUD overlays (CPU State & Detailed Status) with
 * Dec/Hex/Bin radix formatting, header double-click dismiss, and side-effect-free M inspection.
 * Public API: HudOverlayController, NumberRadix, FrequencyUnit, VramDisplayUnit,
 * DisplayVramTooltipInfo, CHANGED_FRAMES_TOOLTIP, PacedSpeedStatus, PeakFrequencyState,
 * formatHackWord(), formatCycleCount(), formatExactCycleCount(), formatCycleCountTooltip(),
 * formatFrequency(), frequencyUnitForHz(), resolveStableFrequencyUnit(), formatFrequencyWithUnit(),
 * classifyPacedSpeed(), formatPeakFrequency(), formatHudPeakFrequency(), formatPeakFrequencyTooltip(),
 * formatVramRate(), formatVramDualRate(), formatVramPerMcyc(), formatVramCycleShare(),
 * formatCyclesPerVramWrite(), formatVramPerCycleBreakdown(), formatVramCount(),
 * formatChangedFrames(), formatHudVramTooltip(), formatDisplayFps(), formatDisplayFpsTooltip(), formatExecutionMode(),
 * formatSafepointQuantum(), formatHostClock(), formatHostClockTooltip(), formatHostCyclesPerGuest(),
 * formatHostCyclesPerGuestTooltip(), formatCompiledCoverageTooltip(), formatWarningCount(),
 * formatWarningBadge().
 * Usage: const huds = new HudOverlayController(onClose); huds.updateCpuHud(snap, rom);
 */

import type { CpuSnapshot } from '../engine/memory/controlProtocol.js';
import {
  ActualRunState,
  ExecutionMode,
  HostClockFlag,
  VRAM_WORDS,
  type ActualRunStateValue,
} from '../engine/memory/memoryLayout.js';
import { formatWarningEntry, type WarningLogSnapshot } from '../engine/memory/warningLog.js';
import type { DisplayMetrics } from '../engine/runtime/runtimeHost.js';
import type { LiveVramHudState } from '../engine/runtime/statsCollector.js';
import { disassemble } from '../platforms/hack/isa.js';
import type { HackRomImage } from '../platforms/hack/loader.js';
import { disassembleAtPc, type RomSymbolTable } from '../platforms/hack/symbols.js';
import { formatFullBuildVersion, formatShortBuildVersion, getBuildInfo } from '../version.js';
import { requireElement } from './dom.js';

/** Display radix for CPU registers and opcodes. */
export type NumberRadix = 'dec' | 'hex' | 'bin';

const RADIX_CYCLE: readonly NumberRadix[] = ['dec', 'hex', 'bin'];

/** Formats a 16-bit Hack value in decimal, unsigned hex, or 16-bit binary. */
export function formatHackWord(value: number, radix: NumberRadix): string {
  const signed = (value << 16) >> 16;
  const u16 = value & 0xffff;
  switch (radix) {
    case 'dec':
      return String(signed);
    case 'hex':
      return `0x${u16.toString(16).toUpperCase().padStart(4, '0')}`;
    case 'bin':
      return u16.toString(2).padStart(16, '0');
  }
}

/** Display unit scale for frequency readouts. */
export type FrequencyUnit = 'Hz' | 'kHz' | 'MHz' | 'GHz';

/** Pacing indicator state comparing live throughput against an active target frequency. */
export type PacedSpeedStatus = 'max' | 'on-target' | 'behind';

const FREQUENCY_UNITS: readonly FrequencyUnit[] = ['Hz', 'kHz', 'MHz', 'GHz'];
const FREQUENCY_THRESHOLDS: readonly number[] = [1, 1e3, 1e6, 1e9];
const FREQUENCY_HYSTERESIS_LOW = 0.85;
const FREQUENCY_HYSTERESIS_HIGH = 1.15;

/** Formats cycle counts compactly with locale grouping below 1M and SI units from 1M upward. */
export function formatCycleCount(cycles: bigint): string {
  if (cycles < 1_000_000n) {
    return cycles.toLocaleString('en-US');
  }
  const n = Number(cycles);
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} G`;
  return `${(n / 1e6).toFixed(2)} M`;
}

/** Formats exact cycle counts with full comma grouping. */
export function formatExactCycleCount(cycles: bigint): string {
  return cycles.toLocaleString('en-US');
}

/** Formats the status-bar Cycles hover/focus tooltip displaying the exact cycle total. */
export function formatCycleCountTooltip(cycles: bigint): string {
  return `Exact: ${formatExactCycleCount(cycles)} cycles`;
}

/** Returns the natural SI frequency unit for `hz`. */
export function frequencyUnitForHz(hz: number): FrequencyUnit {
  if (hz >= 1e9) return 'GHz';
  if (hz >= 1e6) return 'MHz';
  if (hz >= 1e3) return 'kHz';
  return 'Hz';
}

/**
 * Selects a flicker-free frequency unit by locking to the target unit when near `targetHz`
 * and applying ±15% hysteresis around unit boundaries otherwise.
 */
export function resolveStableFrequencyUnit(
  hz: number,
  prevUnit: FrequencyUnit | null,
  targetHz = 0,
): FrequencyUnit {
  if (hz <= 0) {
    return targetHz > 0 ? frequencyUnitForHz(targetHz) : 'MHz';
  }
  if (targetHz > 0) {
    const targetUnit = frequencyUnitForHz(targetHz);
    if (hz >= targetHz * 0.75 && hz <= targetHz * 1.25) {
      return targetUnit;
    }
  }
  if (prevUnit === null) {
    return frequencyUnitForHz(hz);
  }
  let idx = FREQUENCY_UNITS.indexOf(prevUnit);
  if (idx < 0) return frequencyUnitForHz(hz);

  while (idx < FREQUENCY_UNITS.length - 1) {
    const nextThreshold = FREQUENCY_THRESHOLDS[idx + 1] ?? Number.POSITIVE_INFINITY;
    if (hz >= nextThreshold * FREQUENCY_HYSTERESIS_HIGH) {
      idx++;
    } else {
      break;
    }
  }
  while (idx > 0) {
    const curThreshold = FREQUENCY_THRESHOLDS[idx] ?? 1;
    if (hz < curThreshold * FREQUENCY_HYSTERESIS_LOW) {
      idx--;
    } else {
      break;
    }
  }
  return FREQUENCY_UNITS[idx] ?? 'Hz';
}

/** Formats clock frequency `hz` using an explicit SI unit. */
export function formatFrequencyWithUnit(hz: number, unit: FrequencyUnit): string {
  switch (unit) {
    case 'GHz':
      return `${(hz / 1e9).toFixed(2)} GHz`;
    case 'MHz':
      return `${(hz / 1e6).toFixed(2)} MHz`;
    case 'kHz':
      return `${(hz / 1e3).toFixed(2)} kHz`;
    case 'Hz':
      return `${hz.toFixed(0)} Hz`;
  }
}

/** Formats clock frequency in Hz into Hz / kHz / MHz / GHz. */
export function formatFrequency(hz: number): string {
  return formatFrequencyWithUnit(hz, frequencyUnitForHz(hz));
}

/** Classifies live throughput against an active target frequency (`0` = unrestricted Max). */
export function classifyPacedSpeed(actualHz: number, targetHz: number): PacedSpeedStatus {
  if (targetHz <= 0) return 'max';
  if (actualHz <= 0) return 'on-target';
  return actualHz < targetHz * 0.85 ? 'behind' : 'on-target';
}

/** Highest non-zero status-bar clock frequencies observed since reset and across resets for the ROM. */
export interface PeakFrequencyState {
  readonly peakSinceResetHz: number;
  readonly peakForRomHz: number;
}

/** Formats a peak clock frequency in Hz, using an em dash when no non-zero speed has been observed yet. */
export function formatPeakFrequency(hz: number): string {
  return hz > 0 ? formatFrequency(hz) : '—';
}

/** Formats the detailed HUD Peak Freq readout combining since-reset and per-ROM peaks. */
export function formatHudPeakFrequency(peak: PeakFrequencyState): string {
  if (peak.peakForRomHz <= 0 && peak.peakSinceResetHz <= 0) return '—';
  return `${formatPeakFrequency(peak.peakSinceResetHz)} (ROM: ${formatPeakFrequency(peak.peakForRomHz)})`;
}

/** Formats the status-bar Speed tooltip summarizing optional pacing target and peak speeds. */
export function formatPeakFrequencyTooltip(
  peak: PeakFrequencyState,
  targetHz = 0,
  pacedStatus: PacedSpeedStatus = 'max',
): string {
  const peakPart = `Peak (since reset): ${formatPeakFrequency(peak.peakSinceResetHz)} · ROM peak: ${formatPeakFrequency(peak.peakForRomHz)}`;
  if (targetHz > 0) {
    const statusLabel = pacedStatus === 'behind' ? 'capped by host' : 'holding target';
    return `Target: ${formatFrequency(targetHz)} (${statusLabel}) · ${peakPart}`;
  }
  return peakPart;
}

/** Display unit toggle for emulated VRAM throughput and totals. */
export type VramDisplayUnit = 'words' | 'screens';

/** Compact VRAM rate/peak info shown inside the status-bar FPS hover tooltip. */
export interface DisplayVramTooltipInfo {
  readonly liveWordsPerSec: number;
  readonly peakSinceResetWordsPerSec: number;
  readonly hasData: boolean;
}

/** Shared tooltip explaining the host-display `Changed Frames` readout. */
export const CHANGED_FRAMES_TOOLTIP =
  'Host VSync frames with ≥1 changed pixel triggering a GPU upload out of display refresh rate';

function formatCompactSi(n: number): string {
  const safe = Math.max(0, Number.isFinite(n) ? n : 0);
  if (safe === 0) return '0';
  if (safe < 1) return safe.toFixed(1);
  if (safe < 999.5) return String(Math.round(safe));
  if (safe < 99_950) return `${(safe / 1e3).toFixed(1)}k`;
  if (safe < 999_500) return `${Math.round(safe / 1e3)}k`;
  if (safe < 9_995_000) return `${(safe / 1e6).toFixed(2)}M`;
  if (safe < 99_950_000) return `${(safe / 1e6).toFixed(1)}M`;
  if (safe < 999_500_000) return `${Math.round(safe / 1e6)}M`;
  return `${(safe / 1e9).toFixed(2)}G`;
}

function formatScreensScalar(screens: number): string {
  const safe = Math.max(0, Number.isFinite(screens) ? screens : 0);
  if (safe <= 0) return '0.00';
  if (safe < 0.01) return '<0.01';
  if (safe < 10) return safe.toFixed(2);
  if (safe < 100) return safe.toFixed(1);
  if (safe < 9_995) return Math.round(safe).toLocaleString('en-US');
  return formatCompactSi(safe);
}

/** Formats an emulated VRAM write rate in `w/s` or equivalent full `scr/s`. */
export function formatVramRate(wordsPerSec: number, unit: VramDisplayUnit): string {
  const safe = Math.max(0, Number.isFinite(wordsPerSec) ? wordsPerSec : 0);
  if (unit === 'words') {
    return `${formatCompactSi(safe)} w/s`;
  }
  return `${formatScreensScalar(safe / VRAM_WORDS)} scr/s`;
}

/** Formats dual-unit VRAM throughput for the Details HUD (`12.4k w/s · 1.51 scr/s`). */
export function formatVramDualRate(wordsPerSec: number): string {
  return `${formatVramRate(wordsPerSec, 'words')} · ${formatVramRate(wordsPerSec, 'screens')}`;
}

/** Formats speed-independent VRAM writes per million Hack cycles (`w/Mcyc` or `scr/Mcyc`). */
export function formatVramPerMcyc(wordsPerMcyc: number, unit: VramDisplayUnit): string {
  const safe = Math.max(0, Number.isFinite(wordsPerMcyc) ? wordsPerMcyc : 0);
  if (unit === 'words') {
    return `${formatCompactSi(safe)} w/Mcyc`;
  }
  return `${formatScreensScalar(safe / VRAM_WORDS)} scr/Mcyc`;
}

/** Formats the share of Hack cycles that wrote to VRAM (`0.00%`..`100%`). */
export function formatVramCycleShare(wordsPerMcyc: number): string {
  const pct = Math.max(0, Number.isFinite(wordsPerMcyc) ? wordsPerMcyc : 0) / 10_000;
  if (pct === 0) return '0.00%';
  if (pct < 0.01) return '<0.01%';
  if (pct < 10) return `${pct.toFixed(2)}%`;
  if (pct < 100) return `${pct.toFixed(1)}%`;
  return '100%';
}

/** Formats inverse Hack cycles per VRAM word or equivalent full screen (`cyc/w` or `cyc/scr`). */
export function formatCyclesPerVramWrite(
  wordsPerMcyc: number,
  unit: VramDisplayUnit = 'words',
): string {
  if (!(wordsPerMcyc > 0) || !Number.isFinite(wordsPerMcyc)) {
    return '—';
  }
  const cycPerWord = 1_000_000 / wordsPerMcyc;
  if (unit === 'screens') {
    return `${formatCompactSi(cycPerWord * VRAM_WORDS)} cyc/scr`;
  }
  if (cycPerWord < 10) return `${cycPerWord.toFixed(2)} cyc/w`;
  if (cycPerWord < 100) return `${cycPerWord.toFixed(1)} cyc/w`;
  if (cycPerWord < 999.5) return `${Math.round(cycPerWord)} cyc/w`;
  return `${formatCompactSi(cycPerWord)} cyc/w`;
}

/** Formats all cycle-normalized VRAM lenses together for hover tooltips. */
export function formatVramPerCycleBreakdown(wordsPerMcyc: number): string {
  if (!(wordsPerMcyc > 0) || !Number.isFinite(wordsPerMcyc)) {
    return '0 w/Mcyc · 0.00 scr/Mcyc · 0.00% of cycles';
  }
  return [
    formatVramPerMcyc(wordsPerMcyc, 'words'),
    formatVramPerMcyc(wordsPerMcyc, 'screens'),
    `${formatVramCycleShare(wordsPerMcyc)} of cycles`,
    formatCyclesPerVramWrite(wordsPerMcyc, 'words'),
  ].join(' · ');
}

/** Formats a cumulative VRAM write count in 16-bit words or equivalent full screens. */
export function formatVramCount(words: bigint, unit: VramDisplayUnit): string {
  if (unit === 'words') {
    return words.toLocaleString('en-US');
  }
  return `${formatScreensScalar(Number(words) / VRAM_WORDS)} scr`;
}

/** Formats host-display changed frames relative to VSync refresh rate (`18 / 60 fps`). */
export function formatChangedFrames(updatedFps: number, displayFps: number): string {
  return `${updatedFps} / ${displayFps} fps`;
}

/** Formats the multi-line Details HUD hover tooltip for `VRAM Writes`. */
export function formatHudVramTooltip(vram: LiveVramHudState): string {
  if (!vram.enabled) {
    return 'Enable "Count VRAM writes" in Settings to measure emulated Hack VRAM throughput (8,192 16-px words = 1 full screen)';
  }
  const fmtOpt = (rate: number): string =>
    rate > 0 ? `${formatVramRate(rate, 'words')} (${formatVramRate(rate, 'screens')})` : '—';
  const lines = [
    `Peak (since reset): ${fmtOpt(vram.peakSinceResetWordsPerSec)} · ROM peak: ${fmtOpt(vram.peakForRomWordsPerSec)}`,
    `Since reset avg: ${fmtOpt(vram.sinceResetAvgWordsPerSec)} · Total: ${vram.sinceResetWrites.toLocaleString('en-US')} words (${formatVramCount(vram.sinceResetWrites, 'screens')})`,
  ];
  if (vram.sinceResetVramCycles > 0n) {
    lines.push(
      `Per Mcyc (since reset): ${formatVramPerCycleBreakdown(vram.sinceResetWritesPerMcyc)}`,
    );
  }
  lines.push('8,192 16-px words = 1 full screen');
  return lines.join('\n');
}

/** Formats the primary status-bar FPS pill (`60 fps` while running, `0 fps` when paused). */
export function formatDisplayFps(displayFps: number): string {
  return `${displayFps} fps`;
}

/** Formats the status-bar FPS hover tooltip with changed frames/s and optional VRAM rate/peak. */
export function formatDisplayFpsTooltip(
  displayFps: number,
  updatedFps: number,
  vram: DisplayVramTooltipInfo | null,
): string {
  const base =
    displayFps > 0
      ? `Display: ${updatedFps} / ${displayFps} changed frames/s`
      : 'Display paused (0 fps)';
  if (vram === null) {
    return base;
  }
  const live = vram.hasData
    ? `${formatVramRate(vram.liveWordsPerSec, 'words')} (${formatVramRate(vram.liveWordsPerSec, 'screens')})`
    : '—';
  const peak =
    vram.peakSinceResetWordsPerSec > 0
      ? `${formatVramRate(vram.peakSinceResetWordsPerSec, 'words')} (${formatVramRate(vram.peakSinceResetWordsPerSec, 'screens')})`
      : '—';
  return `${base} · VRAM: ${live} · Peak: ${peak}`;
}

/** Maximum positive signed 32-bit integer warning count stored in shared status memory. */
export const MAX_INT32_WARNINGS = 0x7fffffff;

/** Formats total warning counts with locale grouping and Int32 saturation indicator. */
export function formatWarningCount(count: number): string {
  const safe = Math.max(0, Math.floor(count));
  if (safe >= MAX_INT32_WARNINGS) {
    return `${MAX_INT32_WARNINGS.toLocaleString('en-US')}+`;
  }
  return safe.toLocaleString('en-US');
}

/** Formats the compact status-bar warning badge (`42 warn`, `1.5k warn`, `2.1B+ warn`). */
export function formatWarningBadge(count: number): string {
  const safe = Math.max(0, Math.floor(count));
  if (safe >= MAX_INT32_WARNINGS) return '2.1B+ warn';
  if (safe >= 1_000_000) return `${(safe / 1e6).toFixed(1)}M warn`;
  if (safe >= 1_000) return `${(safe / 1e3).toFixed(1)}k warn`;
  return `${safe} warn`;
}

/** Formats the effective CPU execution mode (including JIT auto-fallbacks) for the status pill. */
export function formatExecutionMode(actualMode: number): string {
  switch (actualMode) {
    case ExecutionMode.JS_JIT:
      return 'JS JIT';
    case ExecutionMode.JS_JIT_EXACT:
      return 'Interpreter (auto <0.1 MHz)';
    case ExecutionMode.JS_JIT_PASTE:
      return 'Interpreter (auto paste)';
    case ExecutionMode.WASM_JIT:
      return 'Wasm JIT';
    case ExecutionMode.WASM_JIT_FALLBACK:
      return 'JS JIT (Wasm fallback)';
    case ExecutionMode.PROFILER:
      return 'Profiler';
    default:
      return 'Interpreter';
  }
}

/** Formats the live adaptive JIT outer safepoint poll quantum (or `—` when not in JIT mode). */
export function formatSafepointQuantum(cycles: number, actualMode: number): string {
  if (
    (actualMode !== ExecutionMode.JS_JIT &&
      actualMode !== ExecutionMode.WASM_JIT &&
      actualMode !== ExecutionMode.WASM_JIT_FALLBACK) ||
    cycles <= 0
  ) {
    return '—';
  }
  const formatted = cycles.toLocaleString('en-US');
  if ((cycles & (cycles - 1)) === 0) {
    return `${formatted} (2^${Math.round(Math.log2(cycles))})`;
  }
  return formatted;
}

/** Formats the estimated live host CPU clock frequency (`~3.55 GHz` or `~3.55 GHz (?)`). */
export function formatHostClock(hostClockKhz: number, hostClockFlags: number): string {
  if ((hostClockFlags & HostClockFlag.VALID) === 0 || hostClockKhz <= 0) {
    return '—';
  }
  const suffix = (hostClockFlags & HostClockFlag.LOW_CONFIDENCE) !== 0 ? ' (?)' : '';
  return `~${formatFrequency(hostClockKhz * 1000)}${suffix}`;
}

/** Formats the hover tooltip explaining the host CPU clock estimate and sanity cross-check. */
export function formatHostClockTooltip(
  hostClockKhz: number,
  hostClockFlags: number,
  hostClockRatioMilli: number,
): string {
  if ((hostClockFlags & HostClockFlag.VALID) === 0 || hostClockKhz <= 0) {
    return 'Estimated host CPU clock via WebAssembly 1-cycle add+xor probe (~every 2.5 s while Details is open & running).';
  }
  const ratioText = hostClockRatioMilli > 0 ? `${(hostClockRatioMilli / 1000).toFixed(2)}×` : 'n/a';
  if ((hostClockFlags & HostClockFlag.LOW_CONFIDENCE) !== 0) {
    return `Estimated host clock via WebAssembly add+xor probe (~every 2.5 s while running). Low confidence: mul+xor cross-check diverged (${ratioText} vs ~1.00×).`;
  }
  return `Estimated host clock via WebAssembly add+xor probe (~every 2.5 s while running; mul+xor cross-check: ${ratioText}).`;
}

function formatHostGuestRatio(ratio: number): string {
  if (ratio < 10) return `~${ratio.toFixed(2)} cyc`;
  if (ratio < 100) return `~${ratio.toFixed(1)} cyc`;
  return `~${Math.round(ratio).toLocaleString('en-US')} cyc`;
}

/** Formats estimated host CPU cycles per guest Hack cycle from active burst speed. */
export function formatHostCyclesPerGuest(
  hostClockKhz: number,
  hostClockFlags: number,
  activeBurstHz: number,
  actualRunState: ActualRunStateValue,
): string {
  const isActive =
    actualRunState === ActualRunState.RUNNING ||
    actualRunState === ActualRunState.SLEEPING_THROTTLED;
  if (
    !isActive ||
    (hostClockFlags & HostClockFlag.VALID) === 0 ||
    hostClockKhz <= 0 ||
    !(activeBurstHz > 0)
  ) {
    return '—';
  }
  const ratio = (hostClockKhz * 1000) / activeBurstHz;
  const suffix = (hostClockFlags & HostClockFlag.LOW_CONFIDENCE) !== 0 ? ' (?)' : '';
  return `${formatHostGuestRatio(ratio)}${suffix}`;
}

/** Formats the hover tooltip explaining active-burst `Host / Guest` efficiency. */
export function formatHostCyclesPerGuestTooltip(
  hostClockKhz: number,
  hostClockFlags: number,
  activeBurstHz: number,
  actualRunState: ActualRunStateValue,
): string {
  const isActive =
    actualRunState === ActualRunState.RUNNING ||
    actualRunState === ActualRunState.SLEEPING_THROTTLED;
  if (!isActive) {
    return 'Estimated host cycles per guest cycle (computed while running from active burst speed, excluding sleeps/idle).';
  }
  if ((hostClockFlags & HostClockFlag.VALID) === 0 || hostClockKhz <= 0 || !(activeBurstHz > 0)) {
    return 'Waiting for active burst speed and host clock probe sample (excludes pacing sleeps and idle waits).';
  }
  const hostText = `~${formatFrequency(hostClockKhz * 1000)}`;
  const burstText = formatFrequency(activeBurstHz);
  const lowNote =
    (hostClockFlags & HostClockFlag.LOW_CONFIDENCE) !== 0
      ? ' Low confidence: mul+xor cross-check diverged.'
      : '';
  return `Estimated from ${hostText} host clock ÷ ${burstText} active burst speed (excludes pacing sleeps, so it stays accurate when throttled).${lowNote}`;
}

/** Formats the hover tooltip explaining on-demand active-code ROM compilation coverage. */
export function formatCompiledCoverageTooltip(compiledWords: number, totalWords: number): string {
  const suffix =
    'ROM words compiled on demand as executed (unreached cold code is not precompiled)';
  if (totalWords <= 0) {
    return suffix;
  }
  const total = Math.trunc(totalWords);
  const clamped = Math.max(0, Math.min(total, Math.trunc(compiledWords)));
  return `${clamped.toLocaleString('en-US')} / ${total.toLocaleString('en-US')} ${suffix}`;
}

function makeDraggable(
  panel: HTMLElement,
  handle: HTMLElement,
  onDoubleClickHide: () => void,
): void {
  let dragging = false;
  let startX = 0;
  let startY = 0;
  let origLeft = 0;
  let origTop = 0;

  handle.addEventListener('pointerdown', (ev) => {
    if ((ev.target as HTMLElement).closest('button')) return;
    dragging = true;
    handle.setPointerCapture(ev.pointerId);
    const parent = panel.offsetParent as HTMLElement | null;
    const panelRect = panel.getBoundingClientRect();
    const parentRect = parent ? parent.getBoundingClientRect() : { left: 0, top: 0 };
    origLeft = panelRect.left - parentRect.left;
    origTop = panelRect.top - parentRect.top;
    startX = ev.clientX;
    startY = ev.clientY;
    panel.style.insetInlineStart = `${origLeft}px`;
    panel.style.insetInlineEnd = 'auto';
    panel.style.insetBlockStart = `${origTop}px`;
  });

  handle.addEventListener('pointermove', (ev) => {
    if (!dragging) return;
    const dx = ev.clientX - startX;
    const dy = ev.clientY - startY;
    panel.style.insetInlineStart = `${Math.max(4, origLeft + dx)}px`;
    panel.style.insetBlockStart = `${Math.max(4, origTop + dy)}px`;
  });

  const endDrag = (): void => {
    dragging = false;
  };
  handle.addEventListener('pointerup', endDrag);
  handle.addEventListener('pointercancel', endDrag);
  handle.addEventListener('dblclick', (ev) => {
    if ((ev.target as HTMLElement).closest('button')) return;
    onDoubleClickHide();
  });
}

function setText(el: HTMLElement, text: string): void {
  if (el.textContent !== text) {
    el.textContent = text;
  }
}

/**
 * Controls the translucent CPU State and Detailed Status HUD overlays.
 */
export class HudOverlayController {
  private radix: NumberRadix = 'dec';
  private readonly onRadixChange?: () => void;

  private readonly cpuHud: HTMLElement;
  private readonly statusHud: HTMLElement;
  private readonly radixBtn: HTMLButtonElement;

  private readonly pcEl: HTMLElement;
  private readonly opcodeEl: HTMLElement;
  private readonly asmEl: HTMLElement;
  private readonly aEl: HTMLElement;
  private readonly dEl: HTMLElement;
  private readonly mEl: HTMLElement;

  private readonly romNameEl: HTMLElement;
  private readonly romSizeEl: HTMLElement;
  private readonly compiledEl: HTMLElement;
  private readonly pollCyclesEl: HTMLElement;
  private readonly screenUpdatesEl: HTMLElement;
  private readonly fullScreensEl: HTMLElement;
  private readonly dprEl: HTMLElement;
  private readonly resolutionEl: HTMLElement;
  private readonly warningsEl: HTMLElement;
  private readonly warnLogSectionEl: HTMLElement;
  private readonly warnLogTitleEl: HTMLElement;
  private readonly warnLogListEl: HTMLElement;
  private lastWarnLogSeq = -1;

  constructor(onHideCpu: () => void, onHideStatus: () => void, onRadixChange?: () => void) {
    this.onRadixChange = onRadixChange;
    this.cpuHud = requireElement('cpu-hud');
    this.statusHud = requireElement('status-hud');
    this.radixBtn = requireElement('btn-radix-cycle') as HTMLButtonElement;

    this.pcEl = requireElement('hud-pc');
    this.opcodeEl = requireElement('hud-opc');
    this.asmEl = requireElement('hud-asm');
    this.aEl = requireElement('hud-a');
    this.dEl = requireElement('hud-d');
    this.mEl = requireElement('hud-m');

    this.romNameEl = requireElement('hud-rom-name');
    this.romSizeEl = requireElement('hud-rom-size');
    this.compiledEl = requireElement('hud-compiled');
    this.pollCyclesEl = requireElement('hud-poll-cycles');
    this.screenUpdatesEl = requireElement('hud-screen-updates');
    this.fullScreensEl = requireElement('hud-full-screens');
    this.dprEl = requireElement('hud-dpr');
    this.resolutionEl = requireElement('hud-res');
    this.warningsEl = requireElement('hud-warnings');
    this.warnLogSectionEl = requireElement('hud-warning-log-section');
    this.warnLogTitleEl = requireElement('hud-warning-log-title');
    this.warnLogListEl = requireElement('hud-warning-log');
    const versionEl = requireElement('hud-version');
    const buildInfo = getBuildInfo();
    setText(versionEl, formatShortBuildVersion(buildInfo));
    versionEl.title = formatFullBuildVersion(buildInfo);

    const cpuHandle = this.cpuHud.querySelector<HTMLElement>('[data-drag-handle="cpu-hud"]');
    const statusHandle = this.statusHud.querySelector<HTMLElement>(
      '[data-drag-handle="status-hud"]',
    );
    if (cpuHandle) makeDraggable(this.cpuHud, cpuHandle, onHideCpu);
    if (statusHandle) makeDraggable(this.statusHud, statusHandle, onHideStatus);

    requireElement('btn-close-cpu-hud').addEventListener('click', onHideCpu);
    requireElement('btn-close-status-hud').addEventListener('click', onHideStatus);
    this.radixBtn.addEventListener('click', () => {
      const idx = RADIX_CYCLE.indexOf(this.radix);
      this.radix = RADIX_CYCLE[(idx + 1) % RADIX_CYCLE.length] ?? 'dec';
      this.radixBtn.textContent = this.radix.toUpperCase();
      this.onRadixChange?.();
    });
  }

  setCpuVisible(visible: boolean): void {
    this.cpuHud.hidden = !visible;
  }

  setStatusVisible(visible: boolean): void {
    this.statusHud.hidden = !visible;
  }

  /** Updates the host-display `Changed Frames` row in Details HUD immediately. */
  updateDisplayMetrics(metrics: DisplayMetrics): void {
    if (this.statusHud.hidden) return;
    setText(this.screenUpdatesEl, formatChangedFrames(metrics.updatedFps, metrics.displayFps));
    if (this.screenUpdatesEl.title !== CHANGED_FRAMES_TOOLTIP) {
      this.screenUpdatesEl.title = CHANGED_FRAMES_TOOLTIP;
    }
  }

  /** Updates the opt-in emulated `VRAM Writes` row in Details HUD immediately. */
  updateVramTelemetry(vram: LiveVramHudState): void {
    if (this.statusHud.hidden) return;
    const text = !vram.enabled
      ? 'Off'
      : vram.hasData
        ? formatVramDualRate(vram.liveWordsPerSec)
        : '—';
    setText(this.fullScreensEl, text);
    const title = formatHudVramTooltip(vram);
    if (this.fullScreensEl.title !== title) {
      this.fullScreensEl.title = title;
    }
  }

  update(
    snap: CpuSnapshot,
    rom: HackRomImage | null,
    metrics: DisplayMetrics,
    vramTelemetry: LiveVramHudState,
    canvasWidth: number,
    canvasHeight: number,
    observedPhysWidth?: number | null,
    observedPhysHeight?: number | null,
    warningLog?: WarningLogSnapshot,
    symbols?: RomSymbolTable | null,
  ): void {
    if (!this.cpuHud.hidden) {
      setText(
        this.pcEl,
        this.radix === 'dec' ? String(snap.regPc) : formatHackWord(snap.regPc, this.radix),
      );
      setText(this.opcodeEl, formatHackWord(snap.currentOpcode, this.radix));
      const asmText =
        rom && snap.regPc >= 0 && snap.regPc < rom.instructions.length
          ? disassembleAtPc(rom.instructions, snap.regPc, symbols)
          : disassemble(snap.currentOpcode);
      setText(this.asmEl, asmText);
      setText(this.aEl, formatHackWord(snap.regA, this.radix));
      setText(this.dEl, formatHackWord(snap.regD, this.radix));
      setText(this.mEl, snap.regMValid ? formatHackWord(snap.regM, this.radix) : 'OOB');
    }

    if (!this.statusHud.hidden) {
      setText(this.romNameEl, rom?.name ?? '—');
      setText(this.romSizeEl, `${snap.totalRomWords} words`);
      const pct =
        snap.totalRomWords > 0
          ? ((snap.compiledRomWords * 100) / snap.totalRomWords).toFixed(0)
          : '0';
      setText(this.compiledEl, `${pct}%`);
      const compiledTitle = formatCompiledCoverageTooltip(
        snap.compiledRomWords,
        snap.totalRomWords,
      );
      if (this.compiledEl.title !== compiledTitle) {
        this.compiledEl.title = compiledTitle;
      }
      const isJitMode =
        snap.actualMode === ExecutionMode.JS_JIT ||
        snap.actualMode === ExecutionMode.WASM_JIT ||
        snap.actualMode === ExecutionMode.WASM_JIT_FALLBACK;
      setText(this.pollCyclesEl, formatSafepointQuantum(snap.safepointPollCycles, snap.actualMode));
      const pollTitle = isJitMode
        ? 'Dynamic outer JIT safepoint poll quantum (targets ~0.5 ms per host event check, range 4,096–1,048,576 cycles)'
        : 'Active only while running in JIT mode (targets ~0.5 ms per host event check)';
      if (this.pollCyclesEl.title !== pollTitle) {
        this.pollCyclesEl.title = pollTitle;
      }
      this.updateDisplayMetrics(metrics);
      this.updateVramTelemetry(vramTelemetry);

      setText(this.dprEl, (window.devicePixelRatio || 1).toFixed(2));
      if (observedPhysWidth && observedPhysHeight) {
        if (observedPhysWidth === canvasWidth && observedPhysHeight === canvasHeight) {
          setText(this.resolutionEl, `${canvasWidth}×${canvasHeight} 1:1 (${metrics.backend})`);
        } else {
          setText(
            this.resolutionEl,
            `${canvasWidth}×${canvasHeight} [box ${observedPhysWidth}×${observedPhysHeight}] (${metrics.backend})`,
          );
        }
      } else {
        setText(this.resolutionEl, `${canvasWidth}×${canvasHeight} (${metrics.backend})`);
      }
      setText(this.warningsEl, formatWarningCount(snap.warningCount));
      if (snap.warningCount === 0 || !warningLog || warningLog.entries.length === 0) {
        this.warnLogSectionEl.hidden = true;
        if (snap.warningCount === 0) {
          this.lastWarnLogSeq = -1;
          this.warnLogListEl.replaceChildren();
        }
      } else {
        this.warnLogSectionEl.hidden = false;
        if (warningLog.sequence !== this.lastWarnLogSeq) {
          this.lastWarnLogSeq = warningLog.sequence;
          const overflowSuffix =
            warningLog.overflowCount > 0 ? `, +${warningLog.overflowCount} overflow` : '';
          setText(
            this.warnLogTitleEl,
            `Warning Log (${warningLog.entries.length} ${warningLog.entries.length === 1 ? 'site' : 'sites'}${overflowSuffix})`,
          );
          const entries = warningLog.entries;
          const children = this.warnLogListEl.children;
          for (let i = 0; i < entries.length; i++) {
            const entry = entries[i];
            if (!entry) continue;
            const formatted = formatWarningEntry(entry);
            let li = children[i] as HTMLLIElement | undefined;
            if (!li) {
              li = document.createElement('li');
              this.warnLogListEl.appendChild(li);
            }
            if (li.textContent !== formatted) {
              li.textContent = formatted;
              li.title = formatted;
            }
          }
          while (this.warnLogListEl.children.length > entries.length) {
            this.warnLogListEl.lastElementChild?.remove();
          }
        }
      }
    }
  }
}
