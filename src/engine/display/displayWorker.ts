/**
 * Purpose: OffscreenCanvas Display Worker that reads the 16 KiB VRAM directly from
 * SharedArrayBuffer at VSync rate, performs off-thread Uint32 diffing, and reports FPS metrics.
 * Public API: Worker message protocol (`DisplayWorkerInbound` / `DisplayWorkerOutbound`).
 * Usage: Spawned via `new Worker(new URL('./displayWorker.ts', import.meta.url), { type: 'module' })`.
 */

import {
  attachMemoryViews,
  VRAM_U32_WORDS,
  type SharedMemoryViews,
} from '../memory/memoryLayout.js';
import {
  HackScreenRenderer,
  type DisplayOverlaySettings,
  type DisplayStyleSettings,
} from './screenRenderer.js';

/** Messages sent from Main Thread to the Display Worker. */
export type DisplayWorkerInbound =
  | {
      readonly type: 'INIT';
      readonly canvas: OffscreenCanvas;
      readonly buffer: ArrayBufferLike | null;
      readonly isShared: boolean;
      readonly style: DisplayStyleSettings;
      readonly overlay?: DisplayOverlaySettings;
      readonly width: number;
      readonly height: number;
    }
  | {
      readonly type: 'STYLE';
      readonly style: DisplayStyleSettings;
    }
  | {
      readonly type: 'OVERLAY';
      readonly overlay: DisplayOverlaySettings;
    }
  | {
      readonly type: 'RESIZE';
      readonly width: number;
      readonly height: number;
    }
  | {
      readonly type: 'FRAME';
      readonly vramBytes: Uint8Array;
    }
  | {
      readonly type: 'SET_ACTIVE';
      readonly active: boolean;
    }
  | {
      readonly type: 'FLUSH';
    }
  | {
      readonly type: 'STOP';
    };

/** Metrics sent from Display Worker to Main Thread. */
export interface DisplayWorkerOutbound {
  readonly type: 'METRICS';
  readonly displayFps: number;
  readonly updatedFps: number;
  readonly backend: 'WebGL2' | 'Canvas2D';
}

let renderer: HackScreenRenderer | null = null;
let sharedViews: SharedMemoryViews | null = null;
const shadowVramU32 = new Uint32Array(VRAM_U32_WORDS);
const shadowVramU8 = new Uint8Array(shadowVramU32.buffer);

let rafId = 0;
let resizeRafId = 0;
let pendingResizeWidth = 0;
let pendingResizeHeight = 0;
let pendingOverlay: DisplayOverlaySettings | null = null;
let loopActive = false;
let firstFrame = true;

let displayFrames = 0;
let updatedFrames = 0;
let lastMetricTime = 0;

function cancelPendingResizeRaf(): void {
  if (resizeRafId) {
    self.cancelAnimationFrame(resizeRafId);
    resizeRafId = 0;
  }
}

function applyPendingResize(redrawIfNoShared = true): boolean {
  if (pendingResizeWidth <= 0 || pendingResizeHeight <= 0) {
    return false;
  }
  const w = pendingResizeWidth;
  const h = pendingResizeHeight;
  pendingResizeWidth = 0;
  pendingResizeHeight = 0;
  if (!renderer) {
    return false;
  }
  renderer.resize(w, h, !sharedViews && redrawIfNoShared);
  return true;
}

function applyPendingOverlay(redrawIfNoShared = true): boolean {
  if (!pendingOverlay) {
    return false;
  }
  const next = pendingOverlay;
  pendingOverlay = null;
  if (!renderer) {
    return false;
  }
  renderer.setOverlay(next, !sharedViews && redrawIfNoShared);
  return true;
}

function scanSharedVramAndDraw(forceRedraw = false): void {
  if (!renderer || !sharedViews) {
    return;
  }
  const srcU32 = sharedViews.vramU32;

  let dirty = firstFrame;
  for (let i = 0; i < VRAM_U32_WORDS; i++) {
    const val = srcU32[i] ?? 0;
    if (val !== shadowVramU32[i]) {
      shadowVramU32[i] = val;
      dirty = true;
    }
  }

  if (dirty) {
    firstFrame = false;
    updatedFrames++;
    renderer.uploadAndDraw(shadowVramU8);
  } else if (forceRedraw) {
    renderer.drawCached();
  }
}

function emitMetrics(nowMs: number, force = false): void {
  const dt = nowMs - lastMetricTime;
  if (!force && dt < 500) {
    return;
  }
  const scale = dt > 0 ? 1000 / dt : 0;
  const msg: DisplayWorkerOutbound = {
    type: 'METRICS',
    displayFps: Math.round(displayFrames * scale),
    updatedFps: Math.round(updatedFrames * scale),
    backend: renderer?.getBackendName() ?? 'Canvas2D',
  };
  self.postMessage(msg);
  displayFrames = 0;
  updatedFrames = 0;
  lastMetricTime = nowMs;
}

function resetMetricCounters(nowMs: number): void {
  displayFrames = 0;
  updatedFrames = 0;
  lastMetricTime = nowMs;
}

function stopLoop(nowMs: number): void {
  loopActive = false;
  cancelPendingResizeRaf();
  if (rafId) {
    self.cancelAnimationFrame(rafId);
    rafId = 0;
  }
  const resized = applyPendingResize(true);
  const overlayChanged = applyPendingOverlay(true);
  scanSharedVramAndDraw(resized || overlayChanged);
  resetMetricCounters(nowMs);
  emitMetrics(nowMs, true);
}

function tick(nowMs: number): void {
  if (!loopActive) {
    return;
  }
  displayFrames++;
  const resized = applyPendingResize(true);
  const overlayChanged = applyPendingOverlay(true);
  if (sharedViews) {
    scanSharedVramAndDraw(resized || overlayChanged);
  }
  emitMetrics(nowMs);
  rafId = self.requestAnimationFrame(tick);
}

self.addEventListener('message', (event: MessageEvent<DisplayWorkerInbound>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'INIT': {
      cancelPendingResizeRaf();
      pendingResizeWidth = 0;
      pendingResizeHeight = 0;
      pendingOverlay = null;
      if (rafId) {
        self.cancelAnimationFrame(rafId);
        rafId = 0;
      }
      loopActive = false;
      renderer?.dispose();
      renderer = new HackScreenRenderer(msg.canvas);
      if (msg.overlay) {
        renderer.setOverlay(msg.overlay, false);
      }
      renderer.resize(msg.width, msg.height);
      renderer.setStyle(msg.style);
      sharedViews = msg.buffer ? attachMemoryViews(msg.buffer, msg.isShared) : null;
      firstFrame = true;
      shadowVramU32.fill(0);
      if (sharedViews) {
        scanSharedVramAndDraw();
      }
      const nowMs = performance.now();
      resetMetricCounters(nowMs);
      emitMetrics(nowMs, true);
      break;
    }
    case 'SET_ACTIVE': {
      cancelPendingResizeRaf();
      const nowMs = performance.now();
      if (msg.active) {
        if (!loopActive) {
          loopActive = true;
          resetMetricCounters(nowMs);
          rafId = self.requestAnimationFrame(tick);
        }
      } else if (loopActive) {
        stopLoop(nowMs);
      } else {
        const resized = applyPendingResize(true);
        const overlayChanged = applyPendingOverlay(true);
        scanSharedVramAndDraw(resized || overlayChanged);
      }
      break;
    }
    case 'FLUSH': {
      const resized = applyPendingResize(true);
      const overlayChanged = applyPendingOverlay(true);
      scanSharedVramAndDraw(resized || overlayChanged);
      break;
    }
    case 'STYLE': {
      renderer?.setStyle(msg.style);
      break;
    }
    case 'OVERLAY': {
      if (loopActive) {
        pendingOverlay = msg.overlay;
      } else {
        pendingOverlay = null;
        renderer?.setOverlay(msg.overlay, true);
      }
      break;
    }
    case 'RESIZE': {
      pendingResizeWidth = msg.width;
      pendingResizeHeight = msg.height;
      if (!loopActive && !resizeRafId) {
        resizeRafId = self.requestAnimationFrame(() => {
          resizeRafId = 0;
          const resized = applyPendingResize(true);
          const overlayChanged = applyPendingOverlay(true);
          if (sharedViews) {
            scanSharedVramAndDraw(resized || overlayChanged);
          }
        });
      }
      break;
    }
    case 'FRAME': {
      applyPendingResize(false);
      applyPendingOverlay(false);
      if (renderer) {
        updatedFrames++;
        renderer.uploadAndDraw(msg.vramBytes);
      }
      break;
    }
    case 'STOP': {
      cancelPendingResizeRaf();
      pendingResizeWidth = 0;
      pendingResizeHeight = 0;
      pendingOverlay = null;
      loopActive = false;
      if (rafId) {
        self.cancelAnimationFrame(rafId);
        rafId = 0;
      }
      renderer?.dispose();
      renderer = null;
      sharedViews = null;
      break;
    }
  }
});
