/**
 * Purpose: Renders the three synchronized 60-second Task-Manager-style statistics charts
 * (Guest Frequency, Host Efficiency dual-axis, and Stacked Time/State Breakdown) with HiDPI
 * canvas scaling, theme-aware CSS token colors, rounded auto-scaling Y-axes, and hover crosshair.
 * Public API: computeNiceCeiling(), findHoveredHistoryIndex(), StatsChartsController.
 * Usage: const charts = new StatsChartsController(refs); charts.render(snapshot);
 */

import {
  STATS_HISTORY_CAPACITY,
  type StatsHistoryPoint,
  type StatsViewSnapshot,
} from '../engine/runtime/statsCollector.js';
import { formatFrequency, frequencyUnitForHz, formatFrequencyWithUnit } from './overlays.js';

/** DOM element references required by `StatsChartsController`. */
export interface StatsChartElements {
  readonly freqCanvas: HTMLCanvasElement;
  readonly hostCanvas: HTMLCanvasElement;
  readonly stateCanvas: HTMLCanvasElement;
  readonly freqLegendEl: HTMLElement;
  readonly hostLegendEl: HTMLElement;
  readonly stateLegendEl: HTMLElement;
  readonly crosshairReadoutEl: HTMLElement;
}

interface ChartTheme {
  readonly bg: string;
  readonly grid: string;
  readonly axisText: string;
  readonly primaryText: string;
  readonly accent: string;
  readonly running: string;
  readonly waiting: string;
  readonly halted: string;
  readonly warn: string;
  readonly isLight: boolean;
}

interface PlotRect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

const CHART_HEIGHT_CSS_PX = 104;
const PAD_LEFT = 46;
const PAD_RIGHT = 44;
const PAD_RIGHT_SINGLE = 8;
const PAD_TOP = 8;
const PAD_BOTTOM = 16;

/**
 * Selects a crisp `1 / 2 / 2.5 / 5 × 10^k` axis ceiling above `maxValue` with headroom.
 */
export function computeNiceCeiling(maxValue: number, minCeiling = 1): number {
  const safeMin = minCeiling > 0 && Number.isFinite(minCeiling) ? minCeiling : 1;
  if (!(maxValue > 0) || !Number.isFinite(maxValue)) {
    return safeMin;
  }
  const padded = Math.max(maxValue * 1.12, safeMin);
  const exp = Math.floor(Math.log10(padded));
  const base = 10 ** exp;
  const frac = padded / base;
  let nice: number;
  if (frac <= 1) nice = 1;
  else if (frac <= 2) nice = 2;
  else if (frac <= 2.5) nice = 2.5;
  else if (frac <= 5) nice = 5;
  else nice = 10;
  return nice * base;
}

/**
 * Maps a canvas pointer X coordinate onto the right-aligned rolling history array index.
 * Returns `null` when no history points exist or the pointer lies outside the populated span.
 */
export function findHoveredHistoryIndex(
  offsetX: number,
  plotLeft: number,
  plotWidth: number,
  pointCount: number,
  capacity = STATS_HISTORY_CAPACITY,
): number | null {
  if (pointCount <= 0 || !(plotWidth > 0) || capacity < 2) {
    return null;
  }
  const clampedX = Math.max(plotLeft, Math.min(plotLeft + plotWidth, offsetX));
  const slot = Math.round(((clampedX - plotLeft) / plotWidth) * (capacity - 1));
  const startSlot = capacity - pointCount;
  const idx = slot - startSlot;
  if (idx < 0 || idx >= pointCount) {
    return null;
  }
  return idx;
}

function readThemeColor(styles: CSSStyleDeclaration, name: string, fallback: string): string {
  const v = styles.getPropertyValue(name).trim();
  return v.length > 0 ? v : fallback;
}

function readChartTheme(): ChartTheme {
  const root = document.documentElement;
  const styles = getComputedStyle(root);
  return {
    bg: readThemeColor(styles, '--bg-code', '#0d1116'),
    grid: readThemeColor(styles, '--border-subtle', '#2e3a46'),
    axisText: readThemeColor(styles, '--text-muted', '#9eb0c2'),
    primaryText: readThemeColor(styles, '--text-primary', '#eef3f7'),
    accent: readThemeColor(styles, '--accent', '#4cc2ff'),
    running: readThemeColor(styles, '--status-running', '#3ddc84'),
    waiting: readThemeColor(styles, '--status-waiting', '#7cd4ff'),
    halted: readThemeColor(styles, '--status-halted', '#f5c26b'),
    warn: readThemeColor(styles, '--status-warn-fg', '#f5b963'),
    isLight: root.dataset.theme === 'light',
  };
}

function withAlpha(hexOrColor: string, alpha: number): string {
  const trimmed = hexOrColor.trim();
  const match = /^#([0-9a-fA-F]{6})$/.exec(trimmed);
  if (match?.[1]) {
    const num = Number.parseInt(match[1], 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return trimmed;
}

function pointX(
  index: number,
  pointCount: number,
  rect: PlotRect,
  capacity = STATS_HISTORY_CAPACITY,
): number {
  const slot = capacity - pointCount + index;
  return rect.left + (slot / (capacity - 1)) * rect.width;
}

function formatAxisFreq(hz: number, ceilHz: number): string {
  if (hz <= 0) return '0';
  const unit = frequencyUnitForHz(ceilHz);
  switch (unit) {
    case 'GHz':
      return `${(hz / 1e9).toFixed(hz / 1e9 >= 10 ? 0 : 1)}G`;
    case 'MHz':
      return `${(hz / 1e6).toFixed(hz / 1e6 >= 10 ? 0 : 1)}M`;
    case 'kHz':
      return `${(hz / 1e3).toFixed(hz / 1e3 >= 10 ? 0 : 1)}k`;
    case 'Hz':
      return `${Math.round(hz)}`;
  }
}

function setLegendText(el: HTMLElement, text: string): void {
  if (el.textContent !== text) el.textContent = text;
}

/**
 * Owns the 3 synchronized 2D Canvas charts inside the resizable Statistics drawer.
 */
export class StatsChartsController {
  private readonly els: StatsChartElements;
  private lastSnapshot: StatsViewSnapshot | null = null;
  private hoveredIndex: number | null = null;
  private readonly canvases: readonly {
    readonly canvas: HTMLCanvasElement;
    readonly dual: boolean;
  }[];

  constructor(els: StatsChartElements) {
    this.els = els;
    this.canvases = [
      { canvas: els.freqCanvas, dual: false },
      { canvas: els.hostCanvas, dual: true },
      { canvas: els.stateCanvas, dual: false },
    ];
    this.bindPointerEvents();
  }

  /** Re-syncs canvas backing dimensions to current CSS box × devicePixelRatio and redraws. */
  resize(): void {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    for (const item of this.canvases) {
      const rect = item.canvas.getBoundingClientRect();
      const cssW = Math.max(120, Math.floor(rect.width));
      const cssH = Math.max(72, Math.floor(rect.height || CHART_HEIGHT_CSS_PX));
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (item.canvas.width !== targetW || item.canvas.height !== targetH) {
        item.canvas.width = targetW;
        item.canvas.height = targetH;
      }
    }
    if (this.lastSnapshot) {
      this.render(this.lastSnapshot);
    }
  }

  /** Renders all 3 charts from the latest `StatsViewSnapshot`. */
  render(snapshot: StatsViewSnapshot): void {
    this.lastSnapshot = snapshot;
    const theme = readChartTheme();
    const history = snapshot.history;
    if (this.hoveredIndex !== null && this.hoveredIndex >= history.length) {
      this.hoveredIndex = null;
    }

    this.drawFreqChart(history, theme);
    this.drawHostChart(snapshot, theme);
    this.drawStateChart(history, theme);
    this.updateCrosshairReadout(history);
  }

  private bindPointerEvents(): void {
    for (const item of this.canvases) {
      item.canvas.addEventListener('pointermove', (ev) => {
        if (!this.lastSnapshot || this.lastSnapshot.history.length === 0) {
          return;
        }
        const rect = item.canvas.getBoundingClientRect();
        const plotRightPad = item.dual ? PAD_RIGHT : PAD_RIGHT_SINGLE;
        const plotWidth = Math.max(1, rect.width - PAD_LEFT - plotRightPad);
        const idx = findHoveredHistoryIndex(
          ev.clientX - rect.left,
          PAD_LEFT,
          plotWidth,
          this.lastSnapshot.history.length,
        );
        if (idx !== this.hoveredIndex) {
          this.hoveredIndex = idx;
          this.render(this.lastSnapshot);
        }
      });
      item.canvas.addEventListener('pointerleave', () => {
        if (this.hoveredIndex !== null && this.lastSnapshot) {
          this.hoveredIndex = null;
          this.render(this.lastSnapshot);
        }
      });
    }
  }

  private prepareCanvas(
    canvas: HTMLCanvasElement,
    dualAxis: boolean,
    theme: ChartTheme,
  ): { ctx: CanvasRenderingContext2D; cssW: number; cssH: number; plot: PlotRect } | null {
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(120, Math.floor(rect.width || canvas.width / dpr));
    const cssH = Math.max(72, Math.floor(rect.height || canvas.height / dpr));
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    const padRight = dualAxis ? PAD_RIGHT : PAD_RIGHT_SINGLE;
    const plot: PlotRect = {
      left: PAD_LEFT,
      top: PAD_TOP,
      width: Math.max(10, cssW - PAD_LEFT - padRight),
      height: Math.max(10, cssH - PAD_TOP - PAD_BOTTOM),
    };

    // Task-Manager-style grid (4 horizontal bands, 10 s vertical divisions).
    ctx.strokeStyle = withAlpha(theme.grid, theme.isLight ? 0.55 : 0.45);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = Math.round(plot.top + (plot.height * i) / 4) + 0.5;
      ctx.moveTo(plot.left, y);
      ctx.lineTo(plot.left + plot.width, y);
    }
    for (let s = 0; s <= 6; s++) {
      const x = Math.round(plot.left + (plot.width * s) / 6) + 0.5;
      ctx.moveTo(x, plot.top);
      ctx.lineTo(x, plot.top + plot.height);
    }
    ctx.stroke();

    // Shared X-axis labels.
    ctx.fillStyle = theme.axisText;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText('-60s', plot.left, plot.top + plot.height + 3);
    ctx.textAlign = 'center';
    ctx.fillText('-30s', plot.left + plot.width / 2, plot.top + plot.height + 3);
    ctx.textAlign = 'right';
    ctx.fillText('now', plot.left + plot.width, plot.top + plot.height + 3);

    return { ctx, cssW, cssH, plot };
  }

  private drawYLabels(
    ctx: CanvasRenderingContext2D,
    plot: PlotRect,
    topLabel: string,
    midLabel: string,
    botLabel: string,
    color: string,
    side: 'left' | 'right',
  ): void {
    ctx.fillStyle = color;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.textBaseline = 'middle';
    if (side === 'left') {
      ctx.textAlign = 'right';
      ctx.fillText(topLabel, plot.left - 4, plot.top + 3);
      ctx.fillText(midLabel, plot.left - 4, plot.top + plot.height / 2);
      ctx.fillText(botLabel, plot.left - 4, plot.top + plot.height - 2);
    } else {
      ctx.textAlign = 'left';
      ctx.fillText(topLabel, plot.left + plot.width + 4, plot.top + 3);
      ctx.fillText(midLabel, plot.left + plot.width + 4, plot.top + plot.height / 2);
      ctx.fillText(botLabel, plot.left + plot.width + 4, plot.top + plot.height - 2);
    }
  }

  private drawCrosshair(
    ctx: CanvasRenderingContext2D,
    plot: PlotRect,
    pointCount: number,
    theme: ChartTheme,
  ): void {
    if (this.hoveredIndex === null || this.hoveredIndex >= pointCount) return;
    const x = Math.round(pointX(this.hoveredIndex, pointCount, plot)) + 0.5;
    ctx.save();
    ctx.strokeStyle = withAlpha(theme.primaryText, 0.5);
    ctx.setLineDash([2, 2]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, plot.top);
    ctx.lineTo(x, plot.top + plot.height);
    ctx.stroke();
    ctx.restore();
  }

  private drawFreqChart(history: readonly StatsHistoryPoint[], theme: ChartTheme): void {
    const setup = this.prepareCanvas(this.els.freqCanvas, false, theme);
    if (!setup) return;
    const { ctx, plot } = setup;

    let maxHz = 0;
    for (const p of history) {
      if (p.effectiveHz > maxHz) maxHz = p.effectiveHz;
    }
    const ceilHz = computeNiceCeiling(maxHz, 1_000_000);
    this.drawYLabels(
      ctx,
      plot,
      formatAxisFreq(ceilHz, ceilHz),
      formatAxisFreq(ceilHz / 2, ceilHz),
      '0',
      theme.axisText,
      'left',
    );

    if (history.length > 0) {
      const n = history.length;
      // Filled area for guest frequency.
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const p = history[i];
        if (!p) continue;
        const x = pointX(i, n, plot);
        const y = plot.top + plot.height - Math.min(1, p.effectiveHz / ceilHz) * plot.height;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.lineTo(pointX(n - 1, n, plot), plot.top + plot.height);
      ctx.lineTo(pointX(0, n, plot), plot.top + plot.height);
      ctx.closePath();
      ctx.fillStyle = withAlpha(theme.accent, theme.isLight ? 0.16 : 0.22);
      ctx.fill();

      // Solid guest frequency stroke.
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const p = history[i];
        if (!p) continue;
        const x = pointX(i, n, plot);
        const y = plot.top + plot.height - Math.min(1, p.effectiveHz / ceilHz) * plot.height;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    this.drawCrosshair(ctx, plot, history.length, theme);
    const latest = history[history.length - 1];
    const freqText = latest ? formatFrequency(latest.effectiveHz) : '—';
    setLegendText(this.els.freqLegendEl, `Freq ${freqText}`);
  }

  private drawHostChart(snapshot: StatsViewSnapshot, theme: ChartTheme): void {
    const history = snapshot.history;
    const setup = this.prepareCanvas(this.els.hostCanvas, true, theme);
    if (!setup) return;
    const { ctx, plot } = setup;

    let maxCpi = 0;
    let maxGhz = 0;
    for (const p of history) {
      if (p.hostCyclesPerGuest > maxCpi) maxCpi = p.hostCyclesPerGuest;
      if (p.hostClockGhz > maxGhz) maxGhz = p.hostClockGhz;
    }
    const ceilCpi = computeNiceCeiling(maxCpi, 2);
    const ceilGhz = computeNiceCeiling(maxGhz, 4);

    this.drawYLabels(
      ctx,
      plot,
      ceilCpi >= 10 ? ceilCpi.toFixed(0) : ceilCpi.toFixed(1),
      ceilCpi / 2 >= 10 ? (ceilCpi / 2).toFixed(0) : (ceilCpi / 2).toFixed(1),
      '0',
      theme.accent,
      'left',
    );
    this.drawYLabels(
      ctx,
      plot,
      `${ceilGhz.toFixed(1)}G`,
      `${(ceilGhz / 2).toFixed(1)}G`,
      '0',
      theme.warn,
      'right',
    );

    const hasHostData = history.some((p) => p.hostClockGhz > 0);
    if (!hasHostData) {
      ctx.fillStyle = theme.axisText;
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const emptyMsg = snapshot.isThrottled
        ? 'Available in Max mode'
        : !snapshot.autoHostProbe
          ? 'Host clock Auto off — click Calibrate'
          : 'Collecting host clock…';
      ctx.fillText(emptyMsg, plot.left + plot.width / 2, plot.top + plot.height / 2);
      setLegendText(
        this.els.hostLegendEl,
        snapshot.isThrottled
          ? 'Host/G — (Max mode only)'
          : !snapshot.autoHostProbe
            ? 'Host/G — (Auto off)'
            : 'Host/G — · Host —',
      );
      return;
    }

    const n = history.length;
    // Left axis: Host / Guest filled area + curve.
    ctx.beginPath();
    let startedCpi = false;
    let firstCpiX = plot.left;
    let lastCpiX = plot.left;
    for (let i = 0; i < n; i++) {
      const p = history[i];
      if (!p || !(p.hostCyclesPerGuest > 0)) continue;
      const x = pointX(i, n, plot);
      const y = plot.top + plot.height - Math.min(1, p.hostCyclesPerGuest / ceilCpi) * plot.height;
      if (!startedCpi) {
        ctx.moveTo(x, y);
        firstCpiX = x;
        startedCpi = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastCpiX = x;
    }
    if (startedCpi) {
      ctx.lineTo(lastCpiX, plot.top + plot.height);
      ctx.lineTo(firstCpiX, plot.top + plot.height);
      ctx.closePath();
      ctx.fillStyle = withAlpha(theme.accent, theme.isLight ? 0.14 : 0.2);
      ctx.fill();

      ctx.beginPath();
      let strokeStarted = false;
      for (let i = 0; i < n; i++) {
        const p = history[i];
        if (!p || !(p.hostCyclesPerGuest > 0)) {
          strokeStarted = false;
          continue;
        }
        const x = pointX(i, n, plot);
        const y =
          plot.top + plot.height - Math.min(1, p.hostCyclesPerGuest / ceilCpi) * plot.height;
        if (!strokeStarted) {
          ctx.moveTo(x, y);
          strokeStarted = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Right axis: Host clock (~GHz) dashed curve.
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let startedGhz = false;
    for (let i = 0; i < n; i++) {
      const p = history[i];
      if (!p || !(p.hostClockGhz > 0)) continue;
      const x = pointX(i, n, plot);
      const y = plot.top + plot.height - Math.min(1, p.hostClockGhz / ceilGhz) * plot.height;
      if (!startedGhz) {
        ctx.moveTo(x, y);
        startedGhz = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    if (startedGhz) {
      ctx.strokeStyle = theme.warn;
      ctx.lineWidth = 1.3;
      ctx.stroke();
    }
    ctx.restore();

    this.drawCrosshair(ctx, plot, n, theme);
    const latest = history[n - 1];
    if (
      (snapshot.isThrottled || latest?.isThrottled) &&
      !(latest && latest.hostCyclesPerGuest > 0)
    ) {
      setLegendText(this.els.hostLegendEl, 'Host/G — (Max mode only)');
    } else {
      const cpiText =
        latest && latest.hostCyclesPerGuest > 0
          ? `~${latest.hostCyclesPerGuest < 10 ? latest.hostCyclesPerGuest.toFixed(2) : latest.hostCyclesPerGuest.toFixed(1)}cyc`
          : '—';
      const hostText =
        latest && latest.hostClockGhz > 0 ? `~${latest.hostClockGhz.toFixed(2)}GHz` : '—';
      setLegendText(this.els.hostLegendEl, `Host/G ${cpiText} · Host ${hostText}`);
    }
  }

  private drawStateChart(history: readonly StatsHistoryPoint[], theme: ChartTheme): void {
    const setup = this.prepareCanvas(this.els.stateCanvas, false, theme);
    if (!setup) return;
    const { ctx, plot } = setup;

    this.drawYLabels(ctx, plot, '100%', '50%', '0%', theme.axisText, 'left');

    const n = history.length;
    if (n > 0) {
      // Stacked bands bottom-to-top: Active, Throttled, KBD Idle.
      const drawBand = (
        getLo: (p: StatsHistoryPoint) => number,
        getHi: (p: StatsHistoryPoint) => number,
        color: string,
        alpha: number,
      ): void => {
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const p = history[i];
          if (!p) continue;
          const x = pointX(i, n, plot);
          const y = plot.top + plot.height - (Math.min(100, getHi(p)) / 100) * plot.height;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        for (let i = n - 1; i >= 0; i--) {
          const p = history[i];
          if (!p) continue;
          const x = pointX(i, n, plot);
          const y = plot.top + plot.height - (Math.min(100, getLo(p)) / 100) * plot.height;
          ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.fillStyle = withAlpha(color, alpha);
        ctx.fill();
      };

      const a = theme.isLight ? 0.65 : 0.72;
      drawBand(
        () => 0,
        (p) => p.activePct,
        theme.running,
        a,
      );
      drawBand(
        (p) => p.activePct,
        (p) => p.activePct + p.throttledPct,
        theme.accent,
        a,
      );
      drawBand(
        (p) => p.activePct + p.throttledPct,
        (p) => p.activePct + p.throttledPct + p.kbdIdlePct,
        theme.waiting,
        a,
      );
    }

    this.drawCrosshair(ctx, plot, n, theme);
    const latest = history[n - 1];
    if (latest) {
      setLegendText(
        this.els.stateLegendEl,
        `Exec ${Math.round(latest.activePct)}% · Sleep ${Math.round(latest.throttledPct)}% · KBD ${Math.round(latest.kbdIdlePct)}%`,
      );
    } else {
      setLegendText(this.els.stateLegendEl, 'Exec — · Sleep — · KBD —');
    }
  }

  private updateCrosshairReadout(history: readonly StatsHistoryPoint[]): void {
    const p = this.hoveredIndex !== null ? history[this.hoveredIndex] : undefined;
    if (!p || this.hoveredIndex === null) {
      setLegendText(this.els.crosshairReadoutEl, 'Hover a chart to inspect per-second values');
      this.els.crosshairReadoutEl.classList.add('is-idle');
      return;
    }
    this.els.crosshairReadoutEl.classList.remove('is-idle');
    const ago = history.length - 1 - this.hoveredIndex;
    const unit = frequencyUnitForHz(p.effectiveHz || 1_000_000);
    const freqText = formatFrequencyWithUnit(p.effectiveHz, unit);
    const cpiText =
      p.hostCyclesPerGuest > 0
        ? ` · ${p.hostCyclesPerGuest < 10 ? p.hostCyclesPerGuest.toFixed(2) : p.hostCyclesPerGuest.toFixed(1)} cyc`
        : '';
    const hostText = p.hostClockGhz > 0 ? ` · ~${p.hostClockGhz.toFixed(2)} GHz` : '';
    setLegendText(
      this.els.crosshairReadoutEl,
      `-${ago}s: ${freqText}${cpiText}${hostText} · Exec ${Math.round(p.activePct)}% / Sleep ${Math.round(p.throttledPct)}% / KBD ${Math.round(p.kbdIdlePct)}%`,
    );
  }
}
