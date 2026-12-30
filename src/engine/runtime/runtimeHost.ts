/**
 * Purpose: Main-thread engine coordinator managing SharedMemoryAllocation, CPU Worker,
 * OffscreenCanvas Display Worker (with main-thread WebGL2 fallback), SPSC paste feeding, and snapshots.
 * Public API: RuntimeHost, DisplayMetrics.
 * Usage: const host = new RuntimeHost(canvas, onSnapshot, onDisplayMetrics); await host.init();
 */

import { makeCompileProfile, type CompileProfile } from '../../compiler/profile.js';
import { HACK_KBD_ADDR } from '../../platforms/hack/isa.js';
import {
  DEFAULT_DISPLAY_OVERLAY,
  HackScreenRenderer,
  type DisplayOverlaySettings,
  type DisplayStyleSettings,
  DEFAULT_DISPLAY_STYLE,
} from '../display/screenRenderer.js';
import type { DisplayWorkerInbound, DisplayWorkerOutbound } from '../display/displayWorker.js';
import {
  addInt32,
  clearPasteFifo,
  enqueuePasteSlice,
  getPasteQueueCount,
  isPasteActive,
  issueCommand,
  loadInt32,
  readSnapshot,
  storeInt32,
  wakeCpuIfSleeping,
  writePluginConfigJson,
  type CpuSnapshot,
} from '../memory/controlProtocol.js';
import type { PluginsConfig } from '../plugins/types.js';
import {
  ActualRunState,
  attachMemoryViews,
  CommandType,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlF64Index,
  CtrlIndex,
  DesiredRunState,
  ExecutionMode,
  IllegalAccessMode,
  InputIndex,
  JIT_LOG_MAX_ENTRIES,
  JitLogHeaderIndex,
  ResetRamMode,
  StatusIndex,
  TelemetryFlag,
  VRAM_BYTES,
  VRAM_U32_WORDS,
  type ExecutionModeValue,
  type IllegalAccessModeValue,
  type ResetRamModeValue,
  type SharedMemoryAllocation,
  type SharedMemoryViews,
} from '../memory/memoryLayout.js';
import {
  EMPTY_WARNING_LOG,
  readWarningLog,
  type WarningLogSnapshot,
} from '../memory/warningLog.js';
import type { CpuWorkerInbound, CpuWorkerOutbound } from './cpuWorker.js';

/** Live frame rates and backend info reported by the display pipeline. */
export interface DisplayMetrics {
  readonly displayFps: number;
  readonly updatedFps: number;
  readonly backend: 'WebGL2' | 'Canvas2D';
}

/** Live keystroke paste queue state reported to the UI. */
export interface PasteQueueStatus {
  readonly active: boolean;
  readonly remaining: number;
}

/** Callback invoked when new CPU snapshot, display metrics, or paste queue status arrive. */
export interface RuntimeHostCallbacks {
  readonly onSnapshot: (snapshot: CpuSnapshot) => void;
  readonly onDisplayMetrics: (metrics: DisplayMetrics) => void;
  readonly onPasteStatusChange?: (status: PasteQueueStatus) => void;
}

const DEFAULT_PAUSE_AND_WAIT_TIMEOUT_MS = 2_000;
const DEFAULT_SETTLE_TIMEOUT_MS = 2_000;

function isWorkerActiveRunState(state: number): boolean {
  return (
    state === ActualRunState.RUNNING ||
    state === ActualRunState.SLEEPING_THROTTLED ||
    state === ActualRunState.WAITING_KBD
  );
}

/**
 * Coordinates the emulator workers, shared memory, display canvas, and input/paste streaming.
 */
export class RuntimeHost {
  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: RuntimeHostCallbacks;

  private allocation: SharedMemoryAllocation | null = null;
  private views: SharedMemoryViews | null = null;
  private cpuWorker: Worker | null = null;
  private displayWorker: Worker | null = null;
  private mainThreadRenderer: HackScreenRenderer | null = null;
  private mainThreadShadowVram: Uint32Array | null = null;
  private mainThreadRafId = 0;

  private latestSnapshot: CpuSnapshot | null = null;
  private lastFallbackWarningLog: WarningLogSnapshot = EMPTY_WARNING_LOG;
  private snapshotTimerId: ReturnType<typeof setInterval> | null = null;
  private settleTimerId: ReturnType<typeof setTimeout> | null = null;
  private pendingPasteKeys: Uint16Array | null = null;
  private pendingPasteCursor = 0;
  private fallbackPasteRemaining = 0;
  private lastEmittedPasteActive = false;
  private lastEmittedPasteRemaining = 0;
  private pendingJitEntryResolvers: ((entries: readonly number[]) => void)[] = [];

  private running = false;
  private waitingKbdIdle = false;
  private minRunningAckEpoch = 0;
  private fallbackCommandSeq = 0;
  private minFallbackCommandSeq = 0;
  private loadRomSeq = 0;
  private pluginsActive = false;
  private displayVisible = true;
  private highFrequencySnapshots = false;
  private displayActiveSent = false;
  private mainThreadDisplayActive = false;
  private mainThreadFirstFrame = true;

  private style: DisplayStyleSettings = { ...DEFAULT_DISPLAY_STYLE };
  private overlay: DisplayOverlaySettings = { ...DEFAULT_DISPLAY_OVERLAY };
  private displayMetrics: DisplayMetrics = {
    displayFps: 0,
    updatedFps: 0,
    backend: 'WebGL2',
  };
  private mainThreadDisplayFrames = 0;
  private mainThreadUpdatedFrames = 0;
  private mainThreadLastMetricTime = 0;
  private lastDisplayWidth = 0;
  private lastDisplayHeight = 0;

  constructor(canvas: HTMLCanvasElement, callbacks: RuntimeHostCallbacks) {
    this.canvas = canvas;
    this.callbacks = callbacks;
  }

  /** Returns true when backed by crossOriginIsolated SharedArrayBuffer. */
  isSharedMemoryActive(): boolean {
    return this.allocation?.isShared ?? false;
  }

  /** Returns the current shared memory views (throws if not yet initialized). */
  getViews(): SharedMemoryViews {
    if (!this.views) {
      throw new Error('RuntimeHost has not been initialized');
    }
    return this.views;
  }

  /** Initializes memory, spawns CPU and Display workers, and starts telemetry polling. */
  async init(preferShared = true): Promise<void> {
    this.allocation = createSharedMemory(preferShared);
    this.views = attachMemoryViews(this.allocation.buffer, this.allocation.isShared);

    // Initialize default control registers.
    const { ctrl, ctrlF64 } = this.views;
    ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
    ctrl[CtrlIndex.TARGET_SPEED_HZ] = 0; // Unrestricted max speed by default
    ctrlF64[CtrlF64Index.TARGET_SPEED_HZ] = 0;
    ctrl[CtrlIndex.EXECUTION_MODE] = ExecutionMode.WASM_JIT;
    ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    ctrl[CtrlIndex.TELEMETRY_FLAGS] = TelemetryFlag.LIVE_SNAPSHOTS;
    ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = CpuFeatureFlag.DETECT_HALT | CpuFeatureFlag.SMART_KBD_IDLE;

    this.cpuWorker = new Worker(new URL('./cpuWorker.ts', import.meta.url), { type: 'module' });
    const readyPromise = new Promise<void>((resolve) => {
      if (!this.cpuWorker) {
        resolve();
        return;
      }
      const onReady = (ev: MessageEvent<CpuWorkerOutbound>): void => {
        if (ev.data.type === 'READY') {
          this.cpuWorker?.removeEventListener('message', onReady);
          resolve();
        }
      };
      this.cpuWorker.addEventListener('message', onReady);
    });

    this.cpuWorker.addEventListener('message', (ev: MessageEvent<CpuWorkerOutbound>) => {
      this.handleCpuMessage(ev.data);
    });

    const initMsg: CpuWorkerInbound = {
      type: 'INIT',
      buffer: this.allocation.buffer,
      isShared: this.allocation.isShared,
      ...(this.allocation.isShared && this.allocation.wasmMemory
        ? { wasmMemory: this.allocation.wasmMemory }
        : {}),
    };
    this.cpuWorker.postMessage(initMsg);
    await readyPromise;

    this.initDisplay();

    if (this.allocation.isShared) {
      this.emitSnapshot(readSnapshot(this.views));
    }
  }

  private initDisplay(): void {
    if (!this.views || !this.allocation) return;
    this.lastDisplayWidth = Math.max(1, Math.round(this.canvas.width));
    this.lastDisplayHeight = Math.max(1, Math.round(this.canvas.height));
    const canOffscreen = typeof this.canvas.transferControlToOffscreen === 'function';

    if (canOffscreen) {
      try {
        const offscreen = this.canvas.transferControlToOffscreen();
        this.displayWorker = new Worker(new URL('../display/displayWorker.ts', import.meta.url), {
          type: 'module',
        });
        this.displayWorker.addEventListener(
          'message',
          (ev: MessageEvent<DisplayWorkerOutbound>) => {
            this.displayMetrics = {
              displayFps: ev.data.displayFps,
              updatedFps: ev.data.updatedFps,
              backend: ev.data.backend,
            };
            this.callbacks.onDisplayMetrics(this.displayMetrics);
          },
        );

        const initDisplayMsg: DisplayWorkerInbound = {
          type: 'INIT',
          canvas: offscreen,
          buffer: this.allocation.isShared ? this.allocation.buffer : null,
          isShared: this.allocation.isShared,
          style: this.style,
          overlay: this.overlay,
          width: this.canvas.width,
          height: this.canvas.height,
        };
        this.displayWorker.postMessage(initDisplayMsg, { transfer: [offscreen] });
        return;
      } catch {
        this.displayWorker = null;
      }
    }

    // Main-thread renderer fallback when OffscreenCanvas is unavailable.
    this.mainThreadRenderer = new HackScreenRenderer(this.canvas);
    this.mainThreadRenderer.setOverlay(this.overlay, false);
    this.mainThreadRenderer.resize(this.canvas.width, this.canvas.height);
    this.mainThreadRenderer.setStyle(this.style);
    this.mainThreadShadowVram = new Uint32Array(VRAM_U32_WORDS);
    this.mainThreadFirstFrame = true;
    this.mainThreadLastMetricTime = performance.now();
    this.emitZeroDisplayMetrics();
    if (this.allocation.isShared) {
      this.flushMainThreadDisplay();
    }
  }

  private scheduleMainThreadRaf(): void {
    const loop = (nowMs: number): void => {
      if (!this.mainThreadDisplayActive) {
        return;
      }
      this.mainThreadDisplayFrames++;
      if (this.views && this.allocation?.isShared && this.mainThreadRenderer) {
        if (this.flushMainThreadDisplay()) {
          this.mainThreadUpdatedFrames++;
        }
      }
      const dt = nowMs - this.mainThreadLastMetricTime;
      if (dt >= 500) {
        const scale = 1000 / dt;
        this.displayMetrics = {
          displayFps: Math.round(this.mainThreadDisplayFrames * scale),
          updatedFps: Math.round(this.mainThreadUpdatedFrames * scale),
          backend: this.mainThreadRenderer?.getBackendName() ?? 'Canvas2D',
        };
        this.callbacks.onDisplayMetrics(this.displayMetrics);
        this.mainThreadDisplayFrames = 0;
        this.mainThreadUpdatedFrames = 0;
        this.mainThreadLastMetricTime = nowMs;
      }
      this.mainThreadRafId = window.requestAnimationFrame(loop);
    };
    this.mainThreadRafId = window.requestAnimationFrame(loop);
  }

  private flushMainThreadDisplay(): boolean {
    if (!this.views || !this.allocation?.isShared || !this.mainThreadRenderer) {
      return false;
    }
    let dirty = this.mainThreadFirstFrame;
    const src = this.views.vramU32;
    const shadow = this.mainThreadShadowVram;
    if (shadow) {
      for (let i = 0; i < VRAM_U32_WORDS; i++) {
        const val = src[i] ?? 0;
        if (val !== shadow[i]) {
          shadow[i] = val;
          dirty = true;
        }
      }
    }
    if (dirty) {
      this.mainThreadFirstFrame = false;
      const copy = new Uint8Array(VRAM_BYTES);
      copy.set(this.views.vramU8);
      this.mainThreadRenderer.uploadAndDraw(copy);
      return true;
    }
    return false;
  }

  private emitZeroDisplayMetrics(): void {
    this.displayMetrics = {
      displayFps: 0,
      updatedFps: 0,
      backend: this.mainThreadRenderer?.getBackendName() ?? 'WebGL2',
    };
    this.callbacks.onDisplayMetrics(this.displayMetrics);
  }

  private handleCpuMessage(msg: CpuWorkerOutbound): void {
    switch (msg.type) {
      case 'SNAPSHOT': {
        if ((msg.commandSeq ?? 0) < this.minFallbackCommandSeq) {
          break;
        }
        if (msg.warningLog) {
          this.lastFallbackWarningLog = msg.warningLog;
        }
        if (this.views && !this.views.isShared && msg.pasteRemaining !== undefined) {
          this.fallbackPasteRemaining = Math.max(0, msg.pasteRemaining | 0);
        }
        this.emitSnapshot(msg.snapshot);
        if (
          msg.snapshot.actualRunState === ActualRunState.PAUSED ||
          msg.snapshot.actualRunState === ActualRunState.STOPPED_ERROR ||
          msg.snapshot.actualRunState === ActualRunState.HALTED
        ) {
          this.enterIdleState(true);
        } else if (msg.snapshot.actualRunState === ActualRunState.WAITING_KBD) {
          this.enterWaitingKbdIdleState();
        } else if (
          (msg.snapshot.actualRunState === ActualRunState.RUNNING ||
            msg.snapshot.actualRunState === ActualRunState.SLEEPING_THROTTLED) &&
          (!this.running || this.waitingKbdIdle)
        ) {
          this.enterRunningState();
        }
        break;
      }
      case 'VRAM': {
        if (this.displayWorker) {
          const frameMsg: DisplayWorkerInbound = { type: 'FRAME', vramBytes: msg.vramBytes };
          this.displayWorker.postMessage(frameMsg, { transfer: [msg.vramBytes.buffer] });
        } else if (this.mainThreadRenderer) {
          this.mainThreadUpdatedFrames++;
          this.mainThreadRenderer.uploadAndDraw(msg.vramBytes);
        }
        break;
      }
      case 'PASTE_NEED_DATA': {
        this.drainPendingPaste();
        break;
      }
      case 'JIT_ENTRIES': {
        const resolvers = this.pendingJitEntryResolvers.splice(0);
        for (const resolve of resolvers) {
          resolve(msg.entries);
        }
        break;
      }
      default:
        break;
    }
  }

  /** Loads a ROM safely into the CPU worker and optionally starts execution. */
  async loadRom(instructions: Uint16Array, autoStart: boolean): Promise<void> {
    if (!this.views || !this.cpuWorker) return;
    const seq = ++this.loadRomSeq;
    this.clearPaste();

    if (this.views.isShared) {
      // Ensure CPU worker is parked before mutating shared ROM words.
      this.clearSettleTimer();
      this.stopSnapshotTimer();
      this.minRunningAckEpoch = 0;
      const pauseEpoch = issueCommand(this.views, CommandType.PAUSE);
      const stillCurrent = await this.waitForPauseAck(
        pauseEpoch,
        DEFAULT_PAUSE_AND_WAIT_TIMEOUT_MS,
        () => seq !== this.loadRomSeq || !this.views || !this.cpuWorker,
      );
      if (!stillCurrent || seq !== this.loadRomSeq) {
        return;
      }
      const len = Math.min(instructions.length, 32768);
      this.views.rom.set(instructions.subarray(0, len), 0);
      const epoch = issueCommand(this.views, CommandType.LOAD_ROM, len, autoStart ? 1 : 0);
      if (autoStart) {
        this.minRunningAckEpoch = epoch;
        this.enterRunningState();
      } else {
        this.settleAfterCommand(epoch, true);
      }
      return;
    }

    const cmdSeq = this.nextFallbackCommandSeq();
    if (autoStart) {
      this.enterRunningState();
    } else {
      this.enterIdleState(true);
    }
    const copy = new Uint16Array(instructions);
    const msg: CpuWorkerInbound = {
      type: 'LOAD_ROM',
      instructions: copy,
      autoStart,
      commandSeq: cmdSeq,
    };
    this.cpuWorker.postMessage(msg, { transfer: [copy.buffer] });
  }

  /** Pauses execution and resolves once the CPU worker acknowledges the pause (SAB mode). */
  async pauseAndWait(
    timeoutMs = DEFAULT_PAUSE_AND_WAIT_TIMEOUT_MS,
    emitFinalSnapshot = true,
  ): Promise<void> {
    if (!this.views || !this.cpuWorker) return;
    this.clearSettleTimer();
    this.stopSnapshotTimer();
    this.minRunningAckEpoch = 0;
    if (!this.views.isShared) {
      this.enterIdleState(true);
      this.sendFallbackCommand(CommandType.PAUSE);
      return;
    }

    const epoch = issueCommand(this.views, CommandType.PAUSE);
    const alive = await this.waitForPauseAck(epoch, timeoutMs);
    this.enterIdleState(true);
    if (emitFinalSnapshot && alive) {
      this.emitSnapshot(readSnapshot(this.views));
    }
  }

  /** Starts/resumes CPU execution. */
  start(): void {
    if (!this.views || !this.cpuWorker) return;
    if (this.views.isShared) {
      const epoch = issueCommand(this.views, CommandType.RESUME);
      this.minRunningAckEpoch = epoch;
      this.enterRunningState();
    } else {
      this.enterRunningState();
      this.sendFallbackCommand(CommandType.RESUME);
    }
  }

  /** Pauses CPU execution. */
  pause(): void {
    if (!this.views || !this.cpuWorker) return;
    this.minRunningAckEpoch = 0;
    if (this.views.isShared) {
      const epoch = issueCommand(this.views, CommandType.PAUSE);
      this.settleAfterCommand(epoch, true);
    } else {
      this.enterIdleState(true);
      this.sendFallbackCommand(CommandType.PAUSE);
    }
  }

  /** Executes a single instruction step. */
  step(): void {
    if (!this.views || !this.cpuWorker) return;
    if (this.views.isShared) {
      const epoch = issueCommand(this.views, CommandType.STEP);
      if (!this.running) {
        this.settleAfterCommand(epoch, false);
      }
    } else {
      this.sendFallbackCommand(CommandType.STEP);
    }
  }

  /** Returns the current bounded warning log snapshot from shared or fallback state. */
  getWarningLog(): WarningLogSnapshot {
    if (this.views?.isShared) {
      return readWarningLog(this.views);
    }
    return this.lastFallbackWarningLog;
  }

  /**
   * Resets registers and cycles using the specified free-RAM mode (`KEEP`, `CLEAR`, or `RANDOM`).
   * Optional `randomSeed` supplies a deterministic non-zero uint32 seed for `RANDOM` mode.
   * When `autoStart` is `true`, resumes execution immediately after reset.
   */
  reset(
    mode: ResetRamModeValue | boolean = ResetRamMode.CLEAR,
    randomSeed?: number,
    autoStart = false,
  ): void {
    if (!this.views || !this.cpuWorker) return;
    const willRun = autoStart || this.running;
    const resetMode: ResetRamModeValue =
      typeof mode === 'boolean' ? (mode ? ResetRamMode.CLEAR : ResetRamMode.KEEP) : mode;
    const arg1 = randomSeed !== undefined ? randomSeed | 0 : 0;
    const arg2 = autoStart ? 1 : 0;
    if (this.views.isShared) {
      const epoch = issueCommand(this.views, CommandType.RESET, resetMode, arg1, arg2);
      if (willRun) {
        this.minRunningAckEpoch = epoch;
        this.enterRunningState();
      } else {
        this.settleAfterCommand(epoch, false);
      }
    } else {
      this.sendFallbackCommand(CommandType.RESET, resetMode, arg1, arg2);
      if (willRun) {
        this.enterRunningState();
      }
    }
    this.emitPasteStatusIfChanged();
  }

  /** Updates target speed in Hz (`0` = unrestricted max speed, up to `10,000,000,000` Hz). */
  setTargetSpeedHz(hz: number): void {
    if (!this.views || !this.cpuWorker) return;
    const clamped = hz <= 0 ? 0 : Math.max(1, Math.min(10_000_000_000, Math.round(hz)));
    if (this.views.isShared) {
      this.views.ctrlF64[CtrlF64Index.TARGET_SPEED_HZ] = clamped;
      storeInt32(
        this.views.ctrl,
        CtrlIndex.TARGET_SPEED_HZ,
        Math.min(2_000_000_000, clamped),
        true,
      );
      issueCommand(this.views, CommandType.SET_SPEED);
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_CONFIG', targetSpeedHz: clamped };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Updates illegal memory/opcode handling mode. */
  setIllegalAccessMode(mode: IllegalAccessModeValue): void {
    if (!this.views || !this.cpuWorker) return;
    if (this.views.isShared) {
      storeInt32(this.views.ctrl, CtrlIndex.ILLEGAL_ACCESS_MODE, mode, true);
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_CONFIG', illegalAccessMode: mode };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Updates execution mode (`INTERPRETER`, `PROFILER`, etc.). */
  setExecutionMode(mode: ExecutionModeValue): void {
    if (!this.views || !this.cpuWorker) return;
    if (this.views.isShared) {
      storeInt32(this.views.ctrl, CtrlIndex.EXECUTION_MODE, mode, true);
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
      if (!this.running) {
        const epoch = issueCommand(this.views, CommandType.SET_MODE, mode);
        this.settleAfterCommand(epoch, false);
      }
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_CONFIG', executionMode: mode };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Sets hardware-compatible 64-pattern ALU toggle. */
  setHardwareAluEnabled(enabled: boolean): void {
    this.setCpuFeatureFlag(CpuFeatureFlag.HARDWARE_ALU, enabled);
  }

  /** Enables or disables allowing bit-15 jump addresses (`A > 32767`) in Warn/Stop modes. */
  setAllowHighBitJumpEnabled(enabled: boolean): void {
    this.setCpuFeatureFlag(CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP, enabled);
  }

  /** Enables or disables automatic program halt loop detection (`CpuFeatureFlag.DETECT_HALT`). */
  setHaltDetectionEnabled(enabled: boolean): void {
    this.setCpuFeatureFlag(CpuFeatureFlag.DETECT_HALT, enabled);
  }

  /** Enables or disables smart keyboard-idle 0% CPU sleep (`CpuFeatureFlag.SMART_KBD_IDLE`). */
  setSmartKbdIdleEnabled(enabled: boolean): void {
    this.setCpuFeatureFlag(CpuFeatureFlag.SMART_KBD_IDLE, enabled);
    if (!enabled && this.views) {
      if (
        this.views.isShared &&
        loadInt32(this.views.status, StatusIndex.ACTUAL_RUN_STATE, true) ===
          ActualRunState.WAITING_KBD
      ) {
        wakeCpuIfSleeping(this.views);
      }
      this.leaveWaitingKbdIdleState();
    }
  }

  private setCpuFeatureFlag(flag: number, enabled: boolean): void {
    if (!this.views || !this.cpuWorker) return;
    const prev = loadInt32(this.views.ctrl, CtrlIndex.CPU_FEATURE_FLAGS, this.views.isShared);
    const next = enabled ? prev | flag : prev & ~flag;
    if (this.views.isShared) {
      storeInt32(this.views.ctrl, CtrlIndex.CPU_FEATURE_FLAGS, next, true);
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_CONFIG', featureFlags: next };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Enables or disables VRAM write counting telemetry. */
  setCountVramWrites(enabled: boolean): void {
    this.setTelemetryFlag(TelemetryFlag.COUNT_VRAM_WRITES, enabled);
  }

  /** Enables or disables periodic host CPU clock probing (Statistics open and Auto host enabled). */
  setHostClockMeasurement(enabled: boolean): void {
    this.setTelemetryFlag(TelemetryFlag.MEASURE_HOST_CLOCK, enabled);
  }

  /**
   * Sends a validated MMIO plugin configuration live to the CPU worker (works identically
   * in SharedArrayBuffer and postMessage fallback modes without requiring a Reset).
   */
  setPluginsConfig(config: PluginsConfig): void {
    if (!this.views || !this.cpuWorker) return;
    const anyEnabled =
      config.masterEnabled && Object.values(config.plugins).some((entry) => entry.enabled);
    this.pluginsActive = anyEnabled;
    if (this.views.isShared) {
      const json = JSON.stringify(config);
      if (writePluginConfigJson(this.views, json)) {
        issueCommand(this.views, CommandType.SET_PLUGINS_CONFIG);
      }
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_PLUGINS_CONFIG', config };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Requests a one-shot deep host CPU clock calibration burst (runs only while running at Max). */
  calibrateHostClock(): void {
    if (!this.views || !this.cpuWorker) return;
    if (this.views.isShared) {
      issueCommand(this.views, CommandType.CALIBRATE_HOST_CLOCK);
    } else {
      this.sendFallbackCommand(CommandType.CALIBRATE_HOST_CLOCK, 0, 0, 0, false);
    }
  }

  private setTelemetryFlag(flag: number, enabled: boolean): void {
    if (!this.views || !this.cpuWorker) return;
    const prev = loadInt32(this.views.ctrl, CtrlIndex.TELEMETRY_FLAGS, this.views.isShared);
    const next = enabled ? prev | flag : prev & ~flag;
    if (this.views.isShared) {
      storeInt32(this.views.ctrl, CtrlIndex.TELEMETRY_FLAGS, next, true);
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
    } else {
      const msg: CpuWorkerInbound = { type: 'SET_CONFIG', telemetryFlags: next };
      this.cpuWorker.postMessage(msg);
    }
  }

  /** Updates live keyboard register without blocking or waking the CPU thread unnecessarily. */
  setKeyboardKeyCode(keycode: number): void {
    if (!this.views || !this.cpuWorker) return;
    const k = keycode & 0xffff;
    const prevK = loadInt32(this.views.input, InputIndex.KBD_KEYCODE, this.views.isShared) & 0xffff;
    if (this.views.isShared) {
      storeInt32(this.views.input, InputIndex.KBD_KEYCODE, k, true);
      addInt32(this.views.input, InputIndex.INPUT_EPOCH, 1, true);
      if (!isPasteActive(this.views)) {
        this.views.ram[HACK_KBD_ADDR] = k;
      }
      const runState = loadInt32(this.views.status, StatusIndex.ACTUAL_RUN_STATE, true);
      if (
        runState === ActualRunState.SLEEPING_THROTTLED ||
        (runState === ActualRunState.WAITING_KBD && k !== prevK)
      ) {
        wakeCpuIfSleeping(this.views);
      }
      if (k !== prevK && (this.waitingKbdIdle || runState === ActualRunState.WAITING_KBD)) {
        this.leaveWaitingKbdIdleState();
      }
    } else {
      this.views.input[InputIndex.KBD_KEYCODE] = k;
      const msg: CpuWorkerInbound = { type: 'INPUT', keycode: k };
      this.cpuWorker.postMessage(msg);
      if (k !== prevK && this.waitingKbdIdle) {
        this.leaveWaitingKbdIdleState();
      }
    }
  }

  /** Returns the current live keystroke paste status and remaining event count. */
  getPasteStatus(): PasteQueueStatus {
    if (!this.views) {
      return { active: false, remaining: 0 };
    }
    if (!this.views.isShared) {
      const remaining = Math.max(0, this.fallbackPasteRemaining);
      return { active: remaining > 0, remaining };
    }
    const ringCount = getPasteQueueCount(this.views);
    const overflowCount = this.pendingPasteKeys
      ? Math.max(0, this.pendingPasteKeys.length - this.pendingPasteCursor)
      : 0;
    const remaining = ringCount + overflowCount;
    const active = isPasteActive(this.views) || overflowCount > 0;
    return { active, remaining };
  }

  /** Enqueues a keystroke paste script, streaming chunks on demand if longer than the 32,768-word ring. */
  startPaste(keys: Uint16Array): void {
    if (!this.views || !this.cpuWorker) return;
    this.clearPaste();
    if (keys.length === 0) return;

    this.leaveWaitingKbdIdleState();

    if (!this.views.isShared) {
      this.fallbackPasteRemaining = keys.length;
      const copy = new Uint16Array(keys);
      const msg: CpuWorkerInbound = { type: 'PASTE_ENQUEUE', keys: copy };
      this.cpuWorker.postMessage(msg, { transfer: [copy.buffer] });
      this.emitPasteStatusIfChanged();
      return;
    }

    const written = enqueuePasteSlice(this.views, keys, 0);
    if (written < keys.length) {
      this.pendingPasteKeys = keys;
      this.pendingPasteCursor = written;
    }
    addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
    this.emitPasteStatusIfChanged();
    wakeCpuIfSleeping(this.views);
  }

  /** Cancels any active keystroke paste immediately. */
  clearPaste(): void {
    this.pendingPasteKeys = null;
    this.pendingPasteCursor = 0;
    this.fallbackPasteRemaining = 0;

    if (!this.views || !this.cpuWorker) {
      this.emitPasteStatusIfChanged();
      return;
    }
    if (this.views.isShared) {
      clearPasteFifo(this.views);
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
      wakeCpuIfSleeping(this.views);
    } else {
      const msg: CpuWorkerInbound = { type: 'PASTE_CLEAR' };
      this.cpuWorker.postMessage(msg);
    }
    this.emitPasteStatusIfChanged();
  }

  private drainPendingPaste(): void {
    if (!this.views?.isShared || !this.pendingPasteKeys) return;
    const added = enqueuePasteSlice(this.views, this.pendingPasteKeys, this.pendingPasteCursor);
    this.pendingPasteCursor += added;
    if (this.pendingPasteCursor >= this.pendingPasteKeys.length) {
      this.pendingPasteKeys = null;
      this.pendingPasteCursor = 0;
    }
    if (added > 0 || !this.pendingPasteKeys) {
      addInt32(this.views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, true);
      wakeCpuIfSleeping(this.views);
    }
    this.emitPasteStatusIfChanged();
  }

  /** Updates display rendering style (colors, brightness, contrast, interpolation). */
  setDisplayStyle(style: DisplayStyleSettings): void {
    this.style = { ...style };
    if (this.displayWorker) {
      const msg: DisplayWorkerInbound = { type: 'STYLE', style: this.style };
      this.displayWorker.postMessage(msg);
    } else if (this.mainThreadRenderer) {
      this.mainThreadRenderer.setStyle(this.style);
    }
  }

  /** Updates the canvas-composited frequency overlay (no-op when disabled or unchanged). */
  setDisplayOverlay(overlay: DisplayOverlaySettings): void {
    if (!overlay.enabled && !this.overlay.enabled) {
      return;
    }
    if (
      overlay.enabled === this.overlay.enabled &&
      overlay.text === this.overlay.text &&
      overlay.corner === this.overlay.corner &&
      overlay.color === this.overlay.color &&
      overlay.outline === this.overlay.outline
    ) {
      return;
    }
    this.overlay = { ...overlay };
    if (this.displayWorker) {
      const msg: DisplayWorkerInbound = { type: 'OVERLAY', overlay: this.overlay };
      this.displayWorker.postMessage(msg);
    } else if (this.mainThreadRenderer) {
      this.mainThreadRenderer.setOverlay(this.overlay);
    }
  }

  /** Resizes the display backing surface when dimensions change. */
  resizeDisplay(width: number, height: number): void {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    if (w === this.lastDisplayWidth && h === this.lastDisplayHeight) {
      return;
    }
    this.lastDisplayWidth = w;
    this.lastDisplayHeight = h;
    if (this.displayWorker) {
      const msg: DisplayWorkerInbound = { type: 'RESIZE', width: w, height: h };
      this.displayWorker.postMessage(msg);
    } else if (this.mainThreadRenderer) {
      this.mainThreadRenderer.resize(w, h);
    }
  }

  /** Returns the most recent CPU snapshot if available. */
  getLatestSnapshot(): CpuSnapshot | null {
    if (this.views?.isShared) {
      return readSnapshot(this.views);
    }
    return this.latestSnapshot;
  }

  /** Reads active `CompileProfile` settings from shared control flags. */
  getActiveCompileProfile(): CompileProfile {
    if (!this.views) {
      return makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    }
    const { ctrl, isShared } = this.views;
    const illegalAccessMode = loadInt32(
      ctrl,
      CtrlIndex.ILLEGAL_ACCESS_MODE,
      isShared,
    ) as IllegalAccessModeValue;
    const telemetry = loadInt32(ctrl, CtrlIndex.TELEMETRY_FLAGS, isShared);
    const features = loadInt32(ctrl, CtrlIndex.CPU_FEATURE_FLAGS, isShared);
    return makeCompileProfile(
      illegalAccessMode,
      (telemetry & TelemetryFlag.COUNT_VRAM_WRITES) !== 0,
      (features & CpuFeatureFlag.HARDWARE_ALU) !== 0,
      isShared,
      (features & CpuFeatureFlag.DISABLE_SPECULATIVE_GUARDS) === 0,
      (features & CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP) !== 0,
      this.pluginsActive,
    );
  }

  /**
   * Returns compiled region entry PCs in hot-first compile order together with active profile.
   * Uses lock-free shared log reads in SAB mode and lightweight worker message in fallback mode.
   */
  async getCompiledEntries(): Promise<{
    readonly entries: readonly number[];
    readonly profile: CompileProfile;
  }> {
    const profile = this.getActiveCompileProfile();
    if (!this.views || !this.cpuWorker) {
      return { entries: [], profile };
    }

    if (this.views.isShared) {
      const count = Math.min(
        loadInt32(this.views.jitLogHeader, JitLogHeaderIndex.ENTRY_COUNT, true),
        JIT_LOG_MAX_ENTRIES,
      );
      const entries = count > 0 ? Array.from(this.views.jitLogEntries.subarray(0, count)) : [];
      return { entries, profile };
    }

    const entries = await new Promise<readonly number[]>((resolve) => {
      const timer = setTimeout(() => {
        const idx = this.pendingJitEntryResolvers.indexOf(wrapped);
        if (idx >= 0) this.pendingJitEntryResolvers.splice(idx, 1);
        resolve([]);
      }, 250);
      const wrapped = (list: readonly number[]): void => {
        clearTimeout(timer);
        resolve(list);
      };
      this.pendingJitEntryResolvers.push(wrapped);
      const msg: CpuWorkerInbound = { type: 'GET_JIT_ENTRIES' };
      this.cpuWorker?.postMessage(msg);
    });
    return { entries, profile };
  }

  /** Controls whether the display refresh loop and snapshot timer should be active. */
  setDisplayVisible(visible: boolean): void {
    if (this.displayVisible === visible) {
      return;
    }
    this.displayVisible = visible;
    this.syncDisplayActive();
    if (visible) {
      this.startSnapshotTimer();
      if (this.views?.isShared && (!this.running || this.waitingKbdIdle)) {
        this.flushDisplay();
        this.emitSnapshot(readSnapshot(this.views));
      }
    } else {
      this.stopSnapshotTimer();
    }
  }

  /** Enables higher-frequency (33 ms vs 100 ms) UI telemetry polling while HUDs are visible. */
  setHighFrequencySnapshots(enabled: boolean): void {
    if (this.highFrequencySnapshots === enabled) {
      return;
    }
    this.highFrequencySnapshots = enabled;
    if (this.running && this.displayVisible) {
      this.startSnapshotTimer();
    }
  }

  /** Immediately reads and delivers the latest CPU snapshot (useful when paused). */
  refreshSnapshot(): void {
    if (this.views?.isShared) {
      this.emitSnapshot(readSnapshot(this.views));
    } else if (this.latestSnapshot) {
      this.callbacks.onSnapshot(this.latestSnapshot);
    }
  }

  /** Terminates worker threads and clears intervals. */
  dispose(): void {
    this.loadRomSeq++;
    this.minRunningAckEpoch = 0;
    this.clearSettleTimer();
    this.stopSnapshotTimer();
    this.mainThreadDisplayActive = false;
    if (this.mainThreadRafId) {
      window.cancelAnimationFrame(this.mainThreadRafId);
      this.mainThreadRafId = 0;
    }
    this.displayWorker?.postMessage({ type: 'STOP' } satisfies DisplayWorkerInbound);
    this.displayWorker?.terminate();
    this.displayWorker = null;
    this.cpuWorker?.terminate();
    this.cpuWorker = null;
    this.mainThreadRenderer?.dispose();
    this.mainThreadRenderer = null;
  }

  private emitSnapshot(snap: CpuSnapshot): void {
    this.latestSnapshot = snap;
    this.callbacks.onSnapshot(snap);
    this.emitPasteStatusIfChanged();
  }

  private emitPasteStatusIfChanged(): void {
    const status = this.getPasteStatus();
    if (
      status.active !== this.lastEmittedPasteActive ||
      status.remaining !== this.lastEmittedPasteRemaining
    ) {
      this.lastEmittedPasteActive = status.active;
      this.lastEmittedPasteRemaining = status.remaining;
      this.callbacks.onPasteStatusChange?.(status);
    }
  }

  private clearSettleTimer(): void {
    if (this.settleTimerId !== null) {
      clearTimeout(this.settleTimerId);
      this.settleTimerId = null;
    }
  }

  private stopSnapshotTimer(): void {
    if (this.snapshotTimerId !== null) {
      clearInterval(this.snapshotTimerId);
      this.snapshotTimerId = null;
    }
  }

  private startSnapshotTimer(): void {
    if (
      !this.allocation?.isShared ||
      !this.views ||
      !this.running ||
      this.waitingKbdIdle ||
      !this.displayVisible
    ) {
      return;
    }
    this.stopSnapshotTimer();
    const intervalMs = this.highFrequencySnapshots ? 33 : 100;
    this.snapshotTimerId = setInterval(() => {
      if (!this.views) return;
      if (this.minRunningAckEpoch > 0) {
        const ack = loadInt32(this.views.status, StatusIndex.ACK_EPOCH, true);
        if (ack < this.minRunningAckEpoch) {
          return;
        }
        this.minRunningAckEpoch = 0;
      }
      const snap = readSnapshot(this.views);
      this.emitSnapshot(snap);
      if (snap.actualRunState === ActualRunState.WAITING_KBD) {
        this.enterWaitingKbdIdleState();
        return;
      }
      if (
        (snap.actualRunState === ActualRunState.PAUSED ||
          snap.actualRunState === ActualRunState.STOPPED_ERROR ||
          snap.actualRunState === ActualRunState.HALTED) &&
        loadInt32(this.views.ctrl, CtrlIndex.DESIRED_RUN_STATE, true) !== DesiredRunState.RUNNING
      ) {
        this.enterIdleState(true);
      }
    }, intervalMs);
  }

  private enterRunningState(): void {
    this.clearSettleTimer();
    this.running = true;
    this.waitingKbdIdle = false;
    this.syncDisplayActive();
    this.startSnapshotTimer();
  }

  private enterIdleState(flushFrame = false): void {
    this.clearSettleTimer();
    this.minRunningAckEpoch = 0;
    this.running = false;
    this.waitingKbdIdle = false;
    this.stopSnapshotTimer();
    this.syncDisplayActive();
    if (flushFrame && this.displayVisible) {
      this.flushDisplay();
    }
  }

  private enterWaitingKbdIdleState(): void {
    if (this.waitingKbdIdle) {
      return;
    }
    this.waitingKbdIdle = true;
    this.stopSnapshotTimer();
    this.syncDisplayActive();
    if (this.displayVisible) {
      this.flushDisplay();
    }
  }

  private leaveWaitingKbdIdleState(): void {
    if (!this.waitingKbdIdle) {
      return;
    }
    this.waitingKbdIdle = false;
    this.syncDisplayActive();
    this.startSnapshotTimer();
  }

  private syncDisplayActive(): void {
    const shouldBeActive = this.running && !this.waitingKbdIdle && this.displayVisible;
    if (this.displayWorker) {
      if (this.displayActiveSent !== shouldBeActive) {
        this.displayActiveSent = shouldBeActive;
        const msg: DisplayWorkerInbound = { type: 'SET_ACTIVE', active: shouldBeActive };
        this.displayWorker.postMessage(msg);
      }
      return;
    }
    if (this.mainThreadRenderer) {
      if (shouldBeActive && !this.mainThreadDisplayActive) {
        this.mainThreadDisplayActive = true;
        this.mainThreadDisplayFrames = 0;
        this.mainThreadUpdatedFrames = 0;
        this.mainThreadLastMetricTime = performance.now();
        this.scheduleMainThreadRaf();
      } else if (!shouldBeActive && this.mainThreadDisplayActive) {
        this.mainThreadDisplayActive = false;
        if (this.mainThreadRafId) {
          window.cancelAnimationFrame(this.mainThreadRafId);
          this.mainThreadRafId = 0;
        }
        this.flushMainThreadDisplay();
        this.mainThreadDisplayFrames = 0;
        this.mainThreadUpdatedFrames = 0;
        this.emitZeroDisplayMetrics();
      }
    }
  }

  private flushDisplay(): void {
    if (this.displayWorker) {
      const msg: DisplayWorkerInbound = { type: 'FLUSH' };
      this.displayWorker.postMessage(msg);
      return;
    }
    this.flushMainThreadDisplay();
  }

  private settleAfterCommand(expectedEpoch: number, stopIfPaused: boolean): void {
    if (!this.views?.isShared) {
      if (stopIfPaused) {
        this.enterIdleState(true);
      }
      return;
    }
    this.clearSettleTimer();
    const deadline = performance.now() + DEFAULT_SETTLE_TIMEOUT_MS;
    const poll = (): void => {
      this.settleTimerId = null;
      if (!this.views?.isShared) return;
      const ack = loadInt32(this.views.status, StatusIndex.ACK_EPOCH, true);
      const state = loadInt32(this.views.status, StatusIndex.ACTUAL_RUN_STATE, true);
      const settled = ack >= expectedEpoch && (!stopIfPaused || !isWorkerActiveRunState(state));
      if (settled || performance.now() >= deadline) {
        if (stopIfPaused) {
          this.enterIdleState(true);
        } else if (this.displayVisible) {
          this.flushDisplay();
        }
        this.emitSnapshot(readSnapshot(this.views));
        return;
      }
      this.settleTimerId = setTimeout(poll, 4);
    };
    this.settleTimerId = setTimeout(poll, 1);
  }

  private nextFallbackCommandSeq(): number {
    this.fallbackCommandSeq++;
    this.minFallbackCommandSeq = this.fallbackCommandSeq;
    return this.fallbackCommandSeq;
  }

  private sendFallbackCommand(
    commandType: number,
    arg0 = 0,
    arg1 = 0,
    arg2 = 0,
    advanceSeq = true,
  ): void {
    if (!this.cpuWorker) return;
    if (advanceSeq) {
      const commandSeq = this.nextFallbackCommandSeq();
      const msg: CpuWorkerInbound = { type: 'COMMAND', commandType, arg0, arg1, arg2, commandSeq };
      this.cpuWorker.postMessage(msg);
      return;
    }
    const msg: CpuWorkerInbound = { type: 'COMMAND', commandType, arg0, arg1, arg2 };
    this.cpuWorker.postMessage(msg);
  }

  private async waitForPauseAck(
    epoch: number,
    timeoutMs: number,
    shouldAbort?: () => boolean,
  ): Promise<boolean> {
    const deadline = performance.now() + timeoutMs;
    while (performance.now() < deadline) {
      if (shouldAbort?.() || !this.views) {
        return false;
      }
      const ack = loadInt32(this.views.status, StatusIndex.ACK_EPOCH, true);
      const state = loadInt32(this.views.status, StatusIndex.ACTUAL_RUN_STATE, true);
      if (ack >= epoch && !isWorkerActiveRunState(state)) {
        return true;
      }
      await new Promise((r) => setTimeout(r, 1));
    }
    return !(shouldAbort?.() ?? false);
  }
}
