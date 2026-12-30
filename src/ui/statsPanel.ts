/**
 * Purpose: Resizable Statistics drawer controller managing Bottom/Right dock toggle, accessible
 * splitter drag/keyboard resize, 6/7-column unified KPI + Time Breakdown table diffing, CSV copy,
 * Manual scope reset, and 1 Hz parked-state UI refresh with 3 synchronized Task-Manager charts.
 * Public API: StatsDockSide, StatsPanelLayoutPrefs, StatsPanelOptions, StatsRowId, formatStatsCellValue, StatsPanelController.
 * Usage: const panel = new StatsPanelController({ collector, onVisibilityChange, ... });
 */

import {
  formatStatsCsv,
  formatStatsDuration,
  formatStatsHostCycles,
  type StatsCollector,
  type StatsScopeId,
  type StatsScopeSummary,
  type StatsViewSnapshot,
} from '../engine/runtime/statsCollector.js';
import { ActualRunState } from '../engine/memory/memoryLayout.js';
import { requireElement } from './dom.js';
import {
  formatExactCycleCount,
  formatFrequency,
  formatFrequencyWithUnit,
  formatPeakFrequency,
  formatVramCount,
  formatVramDualRate,
  formatVramPerCycleBreakdown,
  formatVramPerMcyc,
  formatVramRate,
  resolveStableFrequencyUnit,
  type FrequencyUnit,
  type VramDisplayUnit,
} from './overlays.js';
import { StatsChartsController } from './statsCharts.js';

/** Dock placement for the resizable Statistics drawer. */
export type StatsDockSide = 'bottom' | 'right';

/** Layout preferences persisted under opt-in `Remember settings`. */
export interface StatsPanelLayoutPrefs {
  readonly dock: StatsDockSide;
  readonly bottomHeightPx: number;
  readonly rightWidthPx: number;
  readonly autoHostProbe: boolean;
  readonly vramUnit: VramDisplayUnit;
}

/** Options wiring `StatsPanelController` into the application shell. */
export interface StatsPanelOptions {
  readonly collector: StatsCollector;
  readonly onVisibilityChange: (visible: boolean) => void;
  readonly onAutoHostProbeChange: (enabled: boolean) => void;
  readonly onCalibrateHost: () => void;
  readonly onLayoutChange: () => void;
  readonly onPrefsChange: () => void;
  readonly onAnnounce: (message: string) => void;
}

const ALL_COLUMNS: readonly StatsScopeId[] = [
  'last1s',
  'trim5s',
  'sinceChange',
  'sinceReset',
  'rom',
  'manual',
];

/** Row identifiers rendered in the unified Statistics table. */
export type StatsRowId =
  | 'effectiveHz'
  | 'peakHz'
  | 'hostClock'
  | 'hostPerGuest'
  | 'cycles'
  | 'activeExec'
  | 'throttledSleep'
  | 'kbdIdle'
  | 'runTime'
  | 'vramRate'
  | 'peakVram'
  | 'vramPerMcyc'
  | 'vramWrites';

const ALL_ROWS: readonly StatsRowId[] = [
  'effectiveHz',
  'peakHz',
  'hostClock',
  'hostPerGuest',
  'cycles',
  'activeExec',
  'throttledSleep',
  'kbdIdle',
  'runTime',
  'vramRate',
  'peakVram',
  'vramPerMcyc',
  'vramWrites',
];

const VRAM_ROWS: ReadonlySet<StatsRowId> = new Set([
  'vramRate',
  'peakVram',
  'vramPerMcyc',
  'vramWrites',
]);

const CALIBRATE_COOLDOWN_MS = 300;

const MIN_BOTTOM_HEIGHT = 180;
const MAX_BOTTOM_HEIGHT = 700;
const MIN_RIGHT_WIDTH = 320;
const MAX_RIGHT_WIDTH = 900;

function setCell(el: HTMLElement | undefined, text: string, title = ''): void {
  if (!el) return;
  if (el.textContent !== text) el.textContent = text;
  if (el.title !== title) el.title = title;
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.round(val)));
}

/** Formats a single Statistics table cell; `peakHz` matches the Status Bar via `formatPeakFrequency`. */
export function formatStatsCellValue(
  row: StatsRowId,
  col: StatsScopeId,
  s: StatsScopeSummary,
  formatStableHz: (key: string, hz: number) => string,
  vramUnit: VramDisplayUnit = 'words',
): string {
  switch (row) {
    case 'effectiveHz':
      if (s.effectiveHz > 0) return formatStableHz(`${row}:${col}`, s.effectiveHz);
      if ((col === 'last1s' || col === 'trim5s') && s.runTimeMs > 0) return '0 Hz';
      return '—';
    case 'peakHz':
      if (col === 'last1s') return '—';
      return formatPeakFrequency(s.peakHz);
    case 'hostClock': {
      if (!(s.hostClockHz > 0)) return '—';
      const suffix = s.hostClockLowConfidence ? ' (?)' : '';
      return `~${formatFrequency(s.hostClockHz)}${suffix}`;
    }
    case 'hostPerGuest':
      return formatStatsHostCycles(s.hostCyclesPerGuest, s.hostClockLowConfidence);
    case 'cycles':
      return s.runTimeMs > 0 || s.cycles > 0n ? s.cycles.toLocaleString('en-US') : '—';
    case 'activeExec':
      return s.runTimeMs > 0 ? formatStatsDuration(s.activeExecMs, s.runTimeMs, true) : '—';
    case 'throttledSleep':
      return s.runTimeMs > 0 ? formatStatsDuration(s.throttledSleepMs, s.runTimeMs, true) : '—';
    case 'kbdIdle':
      return s.runTimeMs > 0 ? formatStatsDuration(s.kbdIdleMs, s.runTimeMs, true) : '—';
    case 'runTime':
      return s.runTimeMs > 0 ? formatStatsDuration(s.runTimeMs, s.runTimeMs, false) : '—';
    case 'vramRate':
      if (s.vramWritesPerSec > 0) return formatVramRate(s.vramWritesPerSec, vramUnit);
      if (s.vramRunTimeMs > 0) return formatVramRate(0, vramUnit);
      return '—';
    case 'peakVram':
      if (col === 'last1s') return '—';
      return s.peakVramWritesPerSec > 0 ? formatVramRate(s.peakVramWritesPerSec, vramUnit) : '—';
    case 'vramPerMcyc':
      return s.vramCycles > 0n ? formatVramPerMcyc(s.vramWritesPerMcyc, vramUnit) : '—';
    case 'vramWrites':
      return s.vramRunTimeMs > 0 || s.vramWrites > 0n
        ? formatVramCount(s.vramWrites, vramUnit)
        : '—';
  }
}

function getHostHeldReason(view: StatsViewSnapshot): string {
  if (view.chartAutoFrozen) {
    return 'Held while paused or halted — resume in Max mode to refresh.';
  }
  if (view.runState === ActualRunState.WAITING_KBD) {
    return 'Held while waiting for keyboard input — resume execution in Max mode to refresh.';
  }
  if (view.isThrottled) {
    return 'Held from previous Max-mode run — switch to Max to refresh.';
  }
  if (!view.autoHostProbe) {
    return 'Host clock Auto is off — click Calibrate to refresh.';
  }
  return '';
}

function isHostTelemetryScope(col: StatsScopeId): boolean {
  return col === 'last1s' || col === 'trim5s' || col === 'sinceChange';
}

function formatCellTooltip(
  row: StatsRowId,
  col: StatsScopeId,
  s: StatsScopeSummary,
  view: StatsViewSnapshot,
): string {
  if (row === 'cycles' && s.cycles > 0n) {
    return `${formatExactCycleCount(s.cycles)} cycles`;
  }
  if (row === 'effectiveHz') {
    return col === 'last1s' || col === 'trim5s'
      ? 'Live wall frequency including KBD idle (drops to 0 Hz during keyboard waits)'
      : 'Effective emulation frequency (Cycles ÷ Active + Throttled Sleep)';
  }
  if (row === 'hostClock') {
    if (!isHostTelemetryScope(col)) {
      return 'Not applicable for long-run scopes that can span multiple engines, speeds, or resets.';
    }
    if (!(s.hostClockHz > 0)) {
      if (view.isThrottled) {
        return 'Measured only in Max mode (JS-JIT or Interpreter) — throttled slices suffer hybrid core and DVFS drift.';
      }
      if (!view.autoHostProbe) {
        return 'Host clock Auto is off — click Calibrate while running in Max mode to measure.';
      }
      return 'Waiting for the first Max-mode host clock sample.';
    }
    const ratio =
      s.hostClockRatioMilli > 0 ? `${(s.hostClockRatioMilli / 1000).toFixed(2)}×` : 'n/a';
    const warn = s.hostClockLowConfidence ? ' · Low confidence (mul+xor diverged >20%)' : '';
    const heldReason = !view.hostClockLive || view.chartAutoFrozen ? getHostHeldReason(view) : '';
    const base = `WebAssembly add+xor probe · mul+xor cross-check: ${ratio}${warn}`;
    return heldReason ? `${base}\n${heldReason}` : base;
  }
  if (row === 'hostPerGuest') {
    if (!isHostTelemetryScope(col)) {
      return 'Not applicable for long-run scopes that can span multiple engines, speeds, or resets.';
    }
    if (!(s.hostCyclesPerGuest > 0)) {
      if (view.isThrottled) {
        return 'Measured only in Max mode (JS-JIT or Interpreter) — throttled slices suffer hybrid core and DVFS drift.';
      }
      if (!view.autoHostProbe) {
        return 'Host clock Auto is off — click Calibrate while running in Max mode to measure.';
      }
      return 'Waiting for the first Max-mode host clock sample.';
    }
    const heldReason = !view.hostClockLive || view.chartAutoFrozen ? getHostHeldReason(view) : '';
    const base = 'Estimated host cycles per guest cycle during Max-mode execution.';
    return heldReason ? `${base}\n${heldReason}` : base;
  }
  if (row === 'peakHz' && col !== 'last1s' && s.peakHz > 0) {
    return col === 'trim5s'
      ? 'Highest 1 s wall frequency in the current 5 s window'
      : 'Highest 1 s sliding emulation speed (or full run if < 1 s, ≥ 50 ms), excluding KBD idle';
  }
  if (row === 'vramRate' && (s.vramWritesPerSec > 0 || s.vramRunTimeMs > 0)) {
    const desc =
      col === 'last1s' || col === 'trim5s'
        ? 'Live 1 s wall VRAM write rate including KBD idle'
        : 'Average VRAM write rate over VRAM-counted execution time (excluding KBD idle)';
    return `${formatVramDualRate(s.vramWritesPerSec)}\n${desc} · 8,192 words = 1 full screen`;
  }
  if (row === 'peakVram' && col !== 'last1s' && s.peakVramWritesPerSec > 0) {
    const desc =
      col === 'trim5s'
        ? 'Highest 1 s wall VRAM write rate in the current 5 s window'
        : 'Highest 1 s sliding VRAM write rate (or full run if < 1 s, ≥ 50 ms), excluding KBD idle';
    return `${formatVramDualRate(s.peakVramWritesPerSec)}\n${desc}`;
  }
  if (row === 'vramPerMcyc' && s.vramCycles > 0n) {
    return `${formatVramPerCycleBreakdown(s.vramWritesPerMcyc)}\nSpeed-, engine-, and pacing-independent (equals rate on a 1 MHz Hack CPU)`;
  }
  if (row === 'vramWrites' && (s.vramRunTimeMs > 0 || s.vramWrites > 0n)) {
    return `${s.vramWrites.toLocaleString('en-US')} words (${formatVramCount(s.vramWrites, 'screens')}; 8,192 words = 1 full screen)`;
  }
  return '';
}

/**
 * Controls the docked, resizable Statistics drawer, KPI table, and 3 synchronized 60 s charts.
 */
export class StatsPanelController {
  private readonly opts: StatsPanelOptions;
  private readonly workspaceOuterEl = requireElement('workspace-outer');
  private readonly drawerEl = requireElement('stats-drawer');
  private readonly splitterEl = requireElement('stats-splitter');
  private readonly toggleBtn = requireElement('btn-toggle-stats-drawer') as HTMLButtonElement;
  private readonly badgeEl = requireElement('stats-chart-badge');
  private readonly autoHostCheckbox = requireElement('stats-auto-host') as HTMLInputElement;
  private readonly calibrateBtn = requireElement('btn-stats-calibrate') as HTMLButtonElement;
  private readonly copyBtn = requireElement('btn-stats-copy') as HTMLButtonElement;
  private readonly pauseChartBtn = requireElement('btn-stats-pause-chart') as HTMLButtonElement;
  private readonly clearChartBtn = requireElement('btn-stats-clear-chart') as HTMLButtonElement;
  private readonly dockBtn = requireElement('btn-stats-dock') as HTMLButtonElement;
  private readonly closeBtn = requireElement('btn-stats-close') as HTMLButtonElement;
  private readonly resetManualBtn = requireElement('btn-stats-reset-manual') as HTMLButtonElement;
  private readonly tableEl = requireElement('stats-table');
  private readonly vramGroupEl = requireElement('stats-vram-group');
  private readonly vramUnitBtn = requireElement('btn-stats-vram-unit') as HTMLButtonElement;

  private readonly charts: StatsChartsController;
  private readonly cells = new Map<string, HTMLElement>();
  private readonly freqUnits = new Map<string, FrequencyUnit>();

  private visible = false;
  private pageVisible = true;
  private romName = '—';
  private dock: StatsDockSide = 'right';
  private bottomHeightPx = 310;
  private rightWidthPx = 540;
  private autoHostProbe = true;
  private vramUnit: VramDisplayUnit = 'words';
  private uiTimerId: number | null = null;
  private calibratingUntilMs = 0;
  private calibrateCooldownTimerId: number | null = null;
  private chartResizeObserver: ResizeObserver | null = null;

  constructor(opts: StatsPanelOptions) {
    this.opts = opts;
    this.charts = new StatsChartsController({
      freqCanvas: requireElement('stats-chart-freq') as HTMLCanvasElement,
      hostCanvas: requireElement('stats-chart-host') as HTMLCanvasElement,
      stateCanvas: requireElement('stats-chart-state') as HTMLCanvasElement,
      freqLegendEl: requireElement('stats-legend-freq'),
      hostLegendEl: requireElement('stats-legend-host'),
      stateLegendEl: requireElement('stats-legend-state'),
      crosshairReadoutEl: requireElement('stats-crosshair-readout'),
    });

    this.indexTableElements();
    this.syncVramUnitButton();
    this.applyDockAndSize();
    this.bindEvents();
  }

  /** Returns `true` when the Statistics drawer is currently open. */
  isVisible(): boolean {
    return this.visible;
  }

  /** Returns `true` when periodic Max-mode host clock probing is enabled. */
  isAutoHostProbeEnabled(): boolean {
    return this.autoHostProbe;
  }

  /** Returns the current persisted drawer layout preferences. */
  getLayoutPrefs(): StatsPanelLayoutPrefs {
    return {
      dock: this.dock,
      bottomHeightPx: this.bottomHeightPx,
      rightWidthPx: this.rightWidthPx,
      autoHostProbe: this.autoHostProbe,
      vramUnit: this.vramUnit,
    };
  }

  /** Applies saved layout preferences without forcing the drawer open on cold startup. */
  applyLayoutPrefs(prefs: StatsPanelLayoutPrefs): void {
    this.dock = prefs.dock === 'right' ? 'right' : 'bottom';
    this.bottomHeightPx = clamp(prefs.bottomHeightPx, MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
    this.rightWidthPx = clamp(prefs.rightWidthPx, MIN_RIGHT_WIDTH, MAX_RIGHT_WIDTH);
    this.autoHostProbe = prefs.autoHostProbe;
    this.vramUnit = prefs.vramUnit === 'screens' ? 'screens' : 'words';
    this.syncVramUnitButton();
    this.autoHostCheckbox.checked = prefs.autoHostProbe;
    this.opts.collector.setAutoHostProbeEnabled(prefs.autoHostProbe);
    this.applyDockAndSize();
    if (this.visible) {
      this.charts.resize();
      this.render();
    }
  }

  /** Records the loaded ROM name for CSV export headers and resets frequency unit hysteresis. */
  setRomName(name: string): void {
    this.romName = name;
    this.freqUnits.clear();
  }

  /** Clears sticky frequency unit hysteresis for all scopes or only the specified scopes. */
  clearFreqUnits(scopes?: readonly StatsScopeId[]): void {
    if (!scopes) {
      this.freqUnits.clear();
      return;
    }
    for (const scope of scopes) {
      for (const row of ALL_ROWS) {
        this.freqUnits.delete(`${row}:${scope}`);
      }
    }
  }

  /** Shows or hides the Statistics drawer, toggling host-clock probing and chart history. */
  setVisible(visible: boolean): void {
    if (this.visible === visible) return;
    this.visible = visible;
    this.drawerEl.hidden = !visible;
    this.splitterEl.hidden = !visible;
    this.toggleBtn.setAttribute('aria-pressed', String(visible));
    this.opts.collector.setHistoryEnabled(visible);
    this.syncUiTimer();
    this.opts.onVisibilityChange(visible);
    this.opts.onLayoutChange();
    if (visible) {
      window.requestAnimationFrame(() => {
        if (this.visible) {
          this.charts.resize();
          this.render();
        }
      });
    }
  }

  /** Suspends the 1 Hz parked-state UI refresh timer while the browser tab is hidden. */
  setPageVisible(visible: boolean): void {
    this.pageVisible = visible;
    this.syncUiTimer();
    if (visible && this.visible) {
      this.render();
    }
  }

  /** Diffs and updates every KPI cell and optionally redraws all 3 synchronized charts. */
  render(redrawCharts = true): void {
    if (!this.visible) return;
    const view = this.opts.collector.getSnapshot();
    const isHeld = view.chartAutoFrozen;
    const isCoolingDown = performance.now() < this.calibratingUntilMs;

    this.calibrateBtn.disabled = !view.canCalibrateHost || isCoolingDown;
    this.calibrateBtn.setAttribute('aria-busy', String(isCoolingDown));
    this.calibrateBtn.title = !view.canCalibrateHost
      ? 'Available while running in Max mode'
      : isCoolingDown
        ? 'Calibrating host clock…'
        : 'Run a ~50 ms high-precision host clock calibration burst (excluded from guest speed)';

    const formatStableHz = (key: string, hz: number): string => {
      const prev = this.freqUnits.get(key) ?? null;
      const next = resolveStableFrequencyUnit(hz, prev, 0);
      this.freqUnits.set(key, next);
      return formatFrequencyWithUnit(hz, next);
    };

    this.vramGroupEl.hidden = !view.vramEnabled;
    for (const row of ALL_ROWS) {
      if (!view.vramEnabled && VRAM_ROWS.has(row)) continue;
      for (const col of ALL_COLUMNS) {
        const cell = this.cells.get(`${row}:${col}`);
        if (!cell) continue;
        const summary = view.scopes[col];
        const text = formatStatsCellValue(row, col, summary, formatStableHz, this.vramUnit);
        setCell(cell, text, formatCellTooltip(row, col, summary, view));
        const isHostRow = row === 'hostClock' || row === 'hostPerGuest';
        const showHeld = text !== '—' && (isHeld || (isHostRow && !view.hostClockLive));
        cell.classList.toggle('is-held', showHeld);
      }
    }

    if (view.ready) {
      setCell(this.badgeEl, 'Ready', 'Loaded and waiting for Run or Step.');
      this.badgeEl.classList.add('is-frozen');
    } else if (view.chartPaused) {
      setCell(this.badgeEl, 'Chart Paused', 'Chart history recording manually paused');
      this.badgeEl.classList.add('is-frozen');
    } else if (view.chartAutoFrozen) {
      setCell(
        this.badgeEl,
        'Paused (held)',
        'All metrics and charts are frozen while paused or halted.',
      );
      this.badgeEl.classList.add('is-frozen');
    } else {
      setCell(this.badgeEl, 'Live · 1 Hz', 'Updating once per second');
      this.badgeEl.classList.remove('is-frozen');
    }

    if (redrawCharts) {
      this.charts.render(view);
    }
  }

  private indexTableElements(): void {
    for (const row of ALL_ROWS) {
      for (const col of ALL_COLUMNS) {
        const el = this.tableEl.querySelector<HTMLElement>(
          `[data-row="${row}"][data-col="${col}"]`,
        );
        if (el) {
          this.cells.set(`${row}:${col}`, el);
        }
      }
    }
  }

  private syncVramUnitButton(): void {
    const isWords = this.vramUnit === 'words';
    const label = isWords ? 'w/s' : 'scr/s';
    if (this.vramUnitBtn.textContent !== label) {
      this.vramUnitBtn.textContent = label;
    }
    this.vramUnitBtn.setAttribute(
      'aria-label',
      isWords
        ? 'w/s — switch VRAM display unit to full screens per second'
        : 'scr/s — switch VRAM display unit to words per second',
    );
  }

  private applyDockAndSize(): void {
    const isRight = this.dock === 'right';
    this.workspaceOuterEl.classList.toggle('is-stats-right', isRight);
    this.drawerEl.classList.toggle('is-dock-right', isRight);
    this.splitterEl.classList.toggle('is-vertical', isRight);
    this.splitterEl.setAttribute('aria-orientation', isRight ? 'vertical' : 'horizontal');
    this.dockBtn.textContent = isRight ? 'Dock Bottom' : 'Dock Right';
    this.drawerEl.style.setProperty('--stats-drawer-height', `${this.bottomHeightPx}px`);
    this.drawerEl.style.setProperty('--stats-drawer-width', `${this.rightWidthPx}px`);
  }

  private syncUiTimer(): void {
    const wantTimer = this.visible && this.pageVisible;
    if (wantTimer && this.uiTimerId === null) {
      // Poll at 250 ms so completed 1 s KBD-idle buckets flush promptly; zero renders while paused.
      this.uiTimerId = window.setInterval(() => {
        if (!this.visible || !this.pageVisible) return;
        if (this.opts.collector.tick(performance.now())) {
          this.render();
        }
      }, 250);
    } else if (!wantTimer && this.uiTimerId !== null) {
      window.clearInterval(this.uiTimerId);
      this.uiTimerId = null;
    }
  }

  private bindEvents(): void {
    this.toggleBtn.addEventListener('click', () => {
      this.setVisible(!this.visible);
    });
    this.closeBtn.addEventListener('click', () => {
      this.setVisible(false);
    });
    this.autoHostCheckbox.addEventListener('change', () => {
      this.autoHostProbe = this.autoHostCheckbox.checked;
      this.opts.collector.setAutoHostProbeEnabled(this.autoHostProbe);
      this.opts.onAutoHostProbeChange(this.autoHostProbe);
      this.opts.onPrefsChange();
      this.render();
    });
    this.calibrateBtn.addEventListener('click', () => {
      const now = performance.now();
      if (now < this.calibratingUntilMs) {
        return;
      }
      this.calibratingUntilMs = now + CALIBRATE_COOLDOWN_MS;
      this.calibrateBtn.disabled = true;
      this.calibrateBtn.setAttribute('aria-busy', 'true');
      this.opts.onCalibrateHost();
      this.opts.onAnnounce('Running high-precision host clock calibration.');
      if (this.calibrateCooldownTimerId !== null) {
        window.clearTimeout(this.calibrateCooldownTimerId);
      }
      this.calibrateCooldownTimerId = window.setTimeout(() => {
        this.calibrateCooldownTimerId = null;
        this.calibratingUntilMs = 0;
        this.calibrateBtn.setAttribute('aria-busy', 'false');
        if (this.visible) {
          this.render();
        }
      }, CALIBRATE_COOLDOWN_MS);
    });
    this.pauseChartBtn.addEventListener('click', () => {
      const nextPaused = this.pauseChartBtn.getAttribute('aria-pressed') !== 'true';
      this.pauseChartBtn.setAttribute('aria-pressed', String(nextPaused));
      this.pauseChartBtn.textContent = nextPaused ? 'Resume Chart' : 'Pause Chart';
      this.opts.collector.setChartPaused(nextPaused);
      this.render();
    });
    this.clearChartBtn.addEventListener('click', () => {
      this.opts.collector.clearHistory();
      this.render();
      this.opts.onAnnounce('Cleared chart history.');
    });
    this.resetManualBtn.addEventListener('click', () => {
      this.opts.collector.resetManual();
      this.clearFreqUnits(['manual']);
      this.render();
      this.opts.onAnnounce('Reset Manual statistics column.');
    });
    this.vramUnitBtn.addEventListener('click', () => {
      this.vramUnit = this.vramUnit === 'words' ? 'screens' : 'words';
      this.syncVramUnitButton();
      this.render(false);
      this.opts.onPrefsChange();
      this.opts.onAnnounce(
        this.vramUnit === 'words'
          ? 'VRAM unit switched to words per second.'
          : 'VRAM unit switched to full screens per second.',
      );
    });
    this.dockBtn.addEventListener('click', () => {
      this.dock = this.dock === 'bottom' ? 'right' : 'bottom';
      this.applyDockAndSize();
      this.opts.onLayoutChange();
      this.opts.onPrefsChange();
      window.requestAnimationFrame(() => {
        if (this.visible) {
          this.charts.resize();
        }
      });
    });
    this.copyBtn.addEventListener('click', () => {
      const csv = formatStatsCsv(this.opts.collector.getSnapshot(), this.romName);
      const clipboard = (navigator as { readonly clipboard?: Clipboard }).clipboard;
      if (clipboard && typeof clipboard.writeText === 'function') {
        void clipboard.writeText(csv).then(
          () => {
            this.opts.onAnnounce('Copied statistics CSV to clipboard.');
          },
          () => {
            this.opts.onAnnounce('Clipboard write blocked.');
          },
        );
      } else {
        this.opts.onAnnounce('Clipboard unavailable in this browser context.');
      }
    });

    if (typeof ResizeObserver !== 'undefined') {
      this.chartResizeObserver = new ResizeObserver(() => {
        if (this.visible) {
          this.charts.resize();
        }
      });
      this.chartResizeObserver.observe(this.drawerEl);
    }

    this.bindSplitterEvents();
  }

  private bindSplitterEvents(): void {
    let dragging = false;
    let startPos = 0;
    let startSize = 0;

    this.splitterEl.addEventListener('pointerdown', (ev) => {
      dragging = true;
      this.splitterEl.setPointerCapture(ev.pointerId);
      if (this.dock === 'right') {
        startPos = ev.clientX;
        startSize = this.rightWidthPx;
      } else {
        startPos = ev.clientY;
        startSize = this.bottomHeightPx;
      }
    });

    this.splitterEl.addEventListener('pointermove', (ev) => {
      if (!dragging) return;
      if (this.dock === 'right') {
        const dx = startPos - ev.clientX;
        this.rightWidthPx = clamp(startSize + dx, MIN_RIGHT_WIDTH, MAX_RIGHT_WIDTH);
        this.drawerEl.style.setProperty('--stats-drawer-width', `${this.rightWidthPx}px`);
      } else {
        const dy = startPos - ev.clientY;
        this.bottomHeightPx = clamp(startSize + dy, MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
        this.drawerEl.style.setProperty('--stats-drawer-height', `${this.bottomHeightPx}px`);
      }
      this.opts.onLayoutChange();
    });

    const endDrag = (): void => {
      if (!dragging) return;
      dragging = false;
      this.charts.resize();
      this.opts.onPrefsChange();
    };
    this.splitterEl.addEventListener('pointerup', endDrag);
    this.splitterEl.addEventListener('pointercancel', endDrag);

    this.splitterEl.addEventListener('keydown', (ev) => {
      const step = ev.shiftKey ? 40 : 16;
      if (this.dock === 'right') {
        if (ev.key === 'ArrowLeft') {
          this.rightWidthPx = clamp(this.rightWidthPx + step, MIN_RIGHT_WIDTH, MAX_RIGHT_WIDTH);
        } else if (ev.key === 'ArrowRight') {
          this.rightWidthPx = clamp(this.rightWidthPx - step, MIN_RIGHT_WIDTH, MAX_RIGHT_WIDTH);
        } else {
          return;
        }
        this.drawerEl.style.setProperty('--stats-drawer-width', `${this.rightWidthPx}px`);
      } else {
        if (ev.key === 'ArrowUp') {
          this.bottomHeightPx = clamp(
            this.bottomHeightPx + step,
            MIN_BOTTOM_HEIGHT,
            MAX_BOTTOM_HEIGHT,
          );
        } else if (ev.key === 'ArrowDown') {
          this.bottomHeightPx = clamp(
            this.bottomHeightPx - step,
            MIN_BOTTOM_HEIGHT,
            MAX_BOTTOM_HEIGHT,
          );
        } else {
          return;
        }
        this.drawerEl.style.setProperty('--stats-drawer-height', `${this.bottomHeightPx}px`);
      }
      ev.preventDefault();
      this.charts.resize();
      this.opts.onLayoutChange();
      this.opts.onPrefsChange();
    });
  }
}
