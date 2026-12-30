/**
 * Purpose: Dedicated CPU Web Worker executing HackInterpreter with zero-copy SharedArrayBuffer
 * coordination (Atomics.wait zero-power pause, 2 ms paced sleeps, Seqlock snapshots) and
 * automatic non-SAB postMessage fallback.
 * Public API: Worker message protocol (`CpuWorkerInbound` / `CpuWorkerOutbound`).
 * Usage: Spawned via `new Worker(new URL('./cpuWorker.ts', import.meta.url), { type: 'module' })`.
 */

import { analyzeRom } from '../../compiler/analyzer/staticAnalyzer.js';
import { JsJitRuntime } from '../../compiler/js/jsRuntime.js';
import { isWasmJitSupported } from '../../compiler/wasm/wasmEncoder.js';
import { WasmJitRuntime } from '../../compiler/wasm/wasmRuntime.js';
import { HackInterpreter } from '../../platforms/hack/interpreter.js';
import { HACK_KBD_ADDR } from '../../platforms/hack/isa.js';
import type { InitialRamSegment } from '../../platforms/hack/loader.js';
import {
  clearPasteFifo,
  enqueuePasteSlice,
  getPasteQueueCount,
  isPasteActive,
  isPasteStreaming,
  loadInt32,
  publishSnapshot,
  readPluginConfigJson,
  readSnapshot,
  storeInt32,
  syncPasteClear,
  type CpuSnapshot,
} from '../memory/controlProtocol.js';
import { MmioBus } from '../plugins/mmioBus.js';
import {
  applyPluginsConfigToBus,
  BUILTIN_PLUGINS,
  sanitizePluginsConfig,
} from '../plugins/registry.js';
import type { MmioPluginInstance, PluginsConfig } from '../plugins/types.js';
import {
  ActualRunState,
  attachMemoryViews,
  CommandType,
  CpuFeatureFlag,
  CtrlF64Index,
  CtrlIndex,
  DesiredRunState,
  ErrorCode,
  ExecutionMode,
  HostClockFlag,
  INITIAL_WASM_PAGES,
  InputIndex,
  MAX_WASM_PAGES,
  PASTE_FIFO_CAPACITY,
  ResetRamMode,
  StatusIndex,
  TelemetryFlag,
  VRAM_BYTES,
  VRAM_U32_WORDS,
  WarningLogHeaderIndex,
  type ActualRunStateValue,
  type ResetRamModeValue,
  type SharedMemoryViews,
} from '../memory/memoryLayout.js';
import { readWarningLog, type WarningLogSnapshot } from '../memory/warningLog.js';
import { HaltDetector, probeHaltLoop } from './haltDetector.js';
import {
  HOST_CLOCK_PROBE_INTERVAL_MS,
  HostClockProbe,
  type HostClockSample,
} from './hostClockProbe.js';
import {
  ActiveBurstRateTracker,
  PacingController,
  RollingClockMeter,
  SafepointPollController,
} from './pacing.js';

/** Inbound messages accepted by the CPU worker. */
export type CpuWorkerInbound =
  | {
      readonly type: 'INIT';
      readonly buffer: ArrayBufferLike;
      readonly isShared: boolean;
      readonly wasmMemory?: WebAssembly.Memory;
    }
  | {
      readonly type: 'LOAD_ROM';
      readonly instructions: Uint16Array;
      readonly autoStart: boolean;
      readonly initialRam?: readonly InitialRamSegment[];
      readonly commandSeq?: number;
    }
  | {
      readonly type: 'COMMAND';
      readonly commandType: number;
      readonly arg0?: number;
      readonly arg1?: number;
      readonly arg2?: number;
      readonly commandSeq?: number;
    }
  | {
      readonly type: 'SET_CONFIG';
      readonly targetSpeedHz?: number;
      readonly illegalAccessMode?: number;
      readonly executionMode?: number;
      readonly telemetryFlags?: number;
      readonly featureFlags?: number;
    }
  | {
      readonly type: 'INPUT';
      readonly keycode: number;
    }
  | {
      readonly type: 'PASTE_ENQUEUE';
      readonly keys: Uint16Array;
    }
  | {
      readonly type: 'PASTE_CLEAR';
    }
  | {
      readonly type: 'GET_JIT_ENTRIES';
    }
  | {
      readonly type: 'SET_PLUGINS_CONFIG';
      readonly config: PluginsConfig;
    };

/** Outbound messages emitted in non-SAB fallback mode (and initial READY notification). */
export type CpuWorkerOutbound =
  | { readonly type: 'READY'; readonly isShared: boolean }
  | {
      readonly type: 'SNAPSHOT';
      readonly snapshot: CpuSnapshot;
      readonly warningLog?: WarningLogSnapshot;
      readonly pasteRemaining?: number;
      readonly commandSeq?: number;
    }
  | { readonly type: 'VRAM'; readonly vramBytes: Uint8Array }
  | { readonly type: 'PASTE_NEED_DATA' }
  | {
      readonly type: 'JIT_ENTRIES';
      readonly entries: readonly number[];
    };

let views: SharedMemoryViews | null = null;
let cpu: HackInterpreter | null = null;
let jit: JsJitRuntime | null = null;
let wasmJit: WasmJitRuntime | null = null;
const pacing = new PacingController();
const pollController = new SafepointPollController();
const activeBurstTracker = new ActiveBurstRateTracker();
const clockMeter = new RollingClockMeter();
const haltDetector = new HaltDetector();
const mmioBus = new MmioBus();
const pluginInstances = new Map<string, MmioPluginInstance>();

let hostClockProbe: HostClockProbe | null = null;
let lastHostProbeMs = Number.NEGATIVE_INFINITY;
let hostClockSeq = 0;
let statsEpoch = 0;
let activeExecMs = 0;
let throttledSleepMs = 0;
let kbdIdleMs = 0;
let fallbackParkedKind: 'kbd' | 'sleep' | null = null;
let fallbackParkedSinceMs: number | null = null;
let currentTargetHz = 0;
let lastRequestedExecutionMode = -1;
let lastEffectiveExecutionMode = -1;
let lastPublishedPollCycles = -1;
let lastCommandEpoch = 0;
let lastInputEpoch = 0;
let lastSnapshotTimeMs = 0;
let halted = false;
let waitingKbd = false;
const SNAPSHOT_INTERVAL_MS = 33; // ~30 Hz
const PASTE_REFILL_LOW_WATER = PASTE_FIFO_CAPACITY >>> 1;
let lastPasteRefillRequestMs = Number.NEGATIVE_INFINITY;

// Non-SAB fallback state.
let fallbackTimerId: ReturnType<typeof setTimeout> | null = null;
const fallbackShadowVram = new Uint32Array(VRAM_U32_WORDS);
let fallbackForceVram = true;
let lastFallbackWarnSeq = -1;
let lastFallbackCommandSeq = 0;
let fallbackPendingPasteKeys: Uint16Array | null = null;
let fallbackPendingPasteCursor = 0;
let pendingInitialRam: readonly InitialRamSegment[] | undefined;

function drainFallbackPendingPaste(): void {
  if (!views || !fallbackPendingPasteKeys) return;
  const added = enqueuePasteSlice(views, fallbackPendingPasteKeys, fallbackPendingPasteCursor);
  fallbackPendingPasteCursor += added;
  if (fallbackPendingPasteCursor >= fallbackPendingPasteKeys.length) {
    fallbackPendingPasteKeys = null;
    fallbackPendingPasteCursor = 0;
  }
}

function getFallbackPasteRemaining(): number {
  if (!views) return 0;
  const overflow = fallbackPendingPasteKeys
    ? Math.max(0, fallbackPendingPasteKeys.length - fallbackPendingPasteCursor)
    : 0;
  return getPasteQueueCount(views) + overflow;
}

function clearFallbackPendingPaste(): void {
  fallbackPendingPasteKeys = null;
  fallbackPendingPasteCursor = 0;
}

function maybeRequestSabPasteRefill(nowMs: number): void {
  if (!views?.isShared) return;
  if (
    isPasteStreaming(views) &&
    getPasteQueueCount(views) < PASTE_REFILL_LOW_WATER &&
    nowMs - lastPasteRefillRequestMs >= 2
  ) {
    lastPasteRefillRequestMs = nowMs;
    const msg: CpuWorkerOutbound = { type: 'PASTE_NEED_DATA' };
    self.postMessage(msg);
  }
}

/**
 * Parks the CPU worker until the host supplies more streamed paste entries, clears/stops the
 * paste, or issues a new command. Guarantees a ROM never reads a bogus live/zero key between
 * streamed paste chunks.
 */
function waitForSabPasteRefill(requireRunning: boolean): void {
  if (!views?.isShared) return;
  const { ctrl } = views;
  const waitStartMs = performance.now();
  let lastRequestMs = waitStartMs;
  lastPasteRefillRequestMs = waitStartMs;
  self.postMessage({ type: 'PASTE_NEED_DATA' } satisfies CpuWorkerOutbound);

  for (;;) {
    const seenWakeEpoch = Atomics.load(ctrl, CtrlIndex.WAKE_EPOCH);
    setActualRunState(ActualRunState.SLEEPING_THROTTLED);
    syncPasteClear(views);

    if (
      Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH) !== lastCommandEpoch ||
      (requireRunning &&
        Atomics.load(ctrl, CtrlIndex.DESIRED_RUN_STATE) !== DesiredRunState.RUNNING) ||
      getPasteQueueCount(views) > 0 ||
      !isPasteStreaming(views)
    ) {
      break;
    }

    const nowMs = performance.now();
    if (nowMs - lastRequestMs >= 10) {
      lastRequestMs = nowMs;
      lastPasteRefillRequestMs = nowMs;
      self.postMessage({ type: 'PASTE_NEED_DATA' } satisfies CpuWorkerOutbound);
    }
    Atomics.wait(ctrl, CtrlIndex.WAKE_EPOCH, seenWakeEpoch, 5);
  }

  if (requireRunning) {
    setActualRunState(ActualRunState.RUNNING);
    const afterWaitMs = performance.now();
    if (afterWaitMs - waitStartMs > 10) {
      pacing.reanchor(afterWaitMs);
    }
  }
}

function publishCurrentSnapshot(nowMs: number, actualMode: number): void {
  if (!views || !cpu) return;
  const mInfo = cpu.inspectM();
  const opcode = cpu.regPc < cpu.romLength ? (views.rom[cpu.regPc] ?? 0) : 0;
  const rates = clockMeter.sample(nowMs, cpu.cycles, cpu.vramWrites);

  publishSnapshot(views, {
    regA: cpu.regA,
    regD: cpu.regD,
    regPc: cpu.regPc,
    regM: mInfo.value,
    regMValid: mInfo.valid,
    currentOpcode: opcode,
    actualMode,
    cycles: cpu.cycles,
    vramWrites: cpu.vramWrites,
    elapsedMs: rates.elapsedMs,
    instantHz: rates.instantHz,
    avgHz: rates.avgHz,
    instantVramWritesPerSec: rates.instantVramWritesPerSec,
    segmentAvgHz: rates.segmentAvgHz,
    activeBurstHz: activeBurstTracker.getHz(),
    activeExecMs,
    throttledSleepMs,
    kbdIdleMs,
    statsEpoch,
  });
}

function resetWorkerStateTimers(bumpEpoch: boolean): void {
  activeExecMs = 0;
  throttledSleepMs = 0;
  kbdIdleMs = 0;
  fallbackParkedKind = null;
  fallbackParkedSinceMs = null;
  if (bumpEpoch) {
    statsEpoch = (statsEpoch + 1) | 0;
  }
}

function flushFallbackParkedTime(nowMs: number): void {
  if (fallbackParkedKind === null || fallbackParkedSinceMs === null) {
    return;
  }
  const dt = Math.max(0, nowMs - fallbackParkedSinceMs);
  fallbackParkedSinceMs = nowMs;
  if (fallbackParkedKind === 'kbd') kbdIdleMs += dt;
  else throttledSleepMs += dt;
}

function enterFallbackParked(kind: 'kbd' | 'sleep', nowMs: number): void {
  fallbackParkedKind = kind;
  fallbackParkedSinceMs = nowMs;
}

function publishHostClockStatus(sample: HostClockSample | null): void {
  if (!views) return;
  if (sample === null) {
    hostClockSeq = 0;
    storeInt32(views.status, StatusIndex.HOST_CLOCK_KHZ, 0, views.isShared);
    storeInt32(views.status, StatusIndex.HOST_CLOCK_FLAGS, 0, views.isShared);
    storeInt32(views.status, StatusIndex.HOST_CLOCK_RATIO_MILLI, 0, views.isShared);
    storeInt32(views.status, StatusIndex.HOST_CLOCK_SEQ, 0, views.isShared);
    return;
  }
  const khz = Math.max(1, Math.min(0x7fffffff, Math.round(sample.estHostHz / 1000)));
  const flags = HostClockFlag.VALID | (sample.lowConfidence ? HostClockFlag.LOW_CONFIDENCE : 0);
  const ratioMilli = Number.isFinite(sample.crossCheckRatio)
    ? Math.max(0, Math.min(0x7fffffff, Math.round(sample.crossCheckRatio * 1000)))
    : 0;
  hostClockSeq = (hostClockSeq + 1) | 0;
  storeInt32(views.status, StatusIndex.HOST_CLOCK_KHZ, khz, views.isShared);
  storeInt32(views.status, StatusIndex.HOST_CLOCK_FLAGS, flags, views.isShared);
  storeInt32(views.status, StatusIndex.HOST_CLOCK_RATIO_MILLI, ratioMilli, views.isShared);
  storeInt32(views.status, StatusIndex.HOST_CLOCK_SEQ, hostClockSeq, views.isShared);
}

function maybeSampleHostClock(nowMs: number, isMaxMode: boolean): number {
  if (!views || !isMaxMode) return nowMs;
  const telemetry = loadInt32(views.ctrl, CtrlIndex.TELEMETRY_FLAGS, views.isShared);
  if ((telemetry & TelemetryFlag.MEASURE_HOST_CLOCK) === 0) {
    return nowMs;
  }
  if (nowMs - lastHostProbeMs < HOST_CLOCK_PROBE_INTERVAL_MS) {
    return nowMs;
  }
  hostClockProbe ??= new HostClockProbe();
  if (!hostClockProbe.isAvailable()) {
    lastHostProbeMs = Number.POSITIVE_INFINITY;
    return nowMs;
  }
  const t0 = performance.now();
  const sample = hostClockProbe.sample(true);
  const t1 = performance.now();
  clockMeter.excludeOverhead(t1 - t0);
  lastHostProbeMs = t1;
  if (sample !== null) {
    publishHostClockStatus(sample);
  }
  return t1;
}

function calibrateHostClockNow(): void {
  if (!views || !cpu) return;
  const desiredRun = loadInt32(views.ctrl, CtrlIndex.DESIRED_RUN_STATE, views.isShared);
  if (
    currentTargetHz > 0 ||
    desiredRun !== DesiredRunState.RUNNING ||
    halted ||
    waitingKbd ||
    cpu.lastFault !== null
  ) {
    return;
  }
  hostClockProbe ??= new HostClockProbe();
  if (!hostClockProbe.isAvailable()) {
    lastHostProbeMs = Number.POSITIVE_INFINITY;
    return;
  }
  const t0 = performance.now();
  const sample = hostClockProbe.sampleDeep();
  const t1 = performance.now();
  clockMeter.excludeOverhead(t1 - t0);
  lastHostProbeMs = t1;
  if (sample !== null) {
    publishHostClockStatus(sample);
    const effectiveMode = resolveEffectiveMode(lastRequestedExecutionMode, currentTargetHz);
    if (views.isShared) {
      publishCurrentSnapshot(t1, effectiveMode);
      lastSnapshotTimeMs = t1;
    } else {
      emitFallbackState(t1, effectiveMode);
      lastSnapshotTimeMs = t1;
    }
  }
}

function setActualRunState(state: ActualRunStateValue): void {
  if (!views) return;
  if (views.isShared) {
    Atomics.store(views.status, StatusIndex.ACTUAL_RUN_STATE, state);
  } else {
    views.status[StatusIndex.ACTUAL_RUN_STATE] = state;
  }
}

function publishSafepointPollCycles(cycles: number): void {
  if (!views || cycles === lastPublishedPollCycles) return;
  lastPublishedPollCycles = cycles;
  storeInt32(views.status, StatusIndex.SAFEPOINT_POLL_CYCLES, cycles, views.isShared);
}

function processPendingCommands(nowMs: number): boolean {
  if (!views || !cpu) return false;
  const { ctrl, status, isShared } = views;
  const cmdEpoch = isShared
    ? Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH)
    : (ctrl[CtrlIndex.COMMAND_EPOCH] ?? 0);

  if (cmdEpoch === lastCommandEpoch) {
    return false;
  }

  const cmdType = isShared
    ? Atomics.load(ctrl, CtrlIndex.COMMAND_TYPE)
    : (ctrl[CtrlIndex.COMMAND_TYPE] ?? 0);
  const arg0 = ctrl[CtrlIndex.CMD_ARG0] ?? 0;
  const arg1 = ctrl[CtrlIndex.CMD_ARG1] ?? 0;

  switch (cmdType) {
    case CommandType.PAUSE: {
      halted = false;
      waitingKbd = false;
      if (isShared) {
        Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
      } else {
        ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
      }
      activeBurstTracker.reset();
      clockMeter.pause(nowMs);
      break;
    }
    case CommandType.RESUME: {
      waitingKbd = false;
      if (halted) {
        halted = false;
        haltDetector.suppressUntilReset();
      } else {
        haltDetector.onExternalActivity();
      }
      if (isShared) {
        Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.RUNNING);
      } else {
        ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.RUNNING;
      }
      if ((status[StatusIndex.ERROR_CODE] ?? 0) !== ErrorCode.NONE) {
        cpu.lastFault = null;
        status[StatusIndex.ERROR_CODE] = ErrorCode.NONE;
      }
      pacing.reanchor(nowMs);
      clockMeter.start(nowMs, cpu.cycles, cpu.vramWrites);
      setActualRunState(ActualRunState.RUNNING);
      break;
    }
    case CommandType.RESET: {
      halted = false;
      waitingKbd = false;
      lastFallbackCommandSeq = 0;
      haltDetector.reset(true);
      const mode: ResetRamModeValue =
        arg0 === ResetRamMode.CLEAR || arg0 === ResetRamMode.RANDOM ? arg0 : ResetRamMode.KEEP;
      const seed = arg1 !== 0 ? arg1 >>> 0 : undefined;
      const autoStart = (ctrl[CtrlIndex.CMD_ARG2] ?? 0) === 1;
      cpu.reset(mode, seed);
      clearFallbackPendingPaste();
      syncPasteClear(views);
      pollController.reset();
      activeBurstTracker.reset();
      resetWorkerStateTimers(true);
      const resetPollCycles = pollController.getCycles();
      jit?.setSafepointPollCycles(resetPollCycles);
      wasmJit?.setSafepointPollCycles(resetPollCycles);
      publishSafepointPollCycles(resetPollCycles);
      clockMeter.reset(nowMs, 0n);
      pacing.reanchor(nowMs);
      if (autoStart) {
        if (isShared) {
          Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.RUNNING);
        } else {
          ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.RUNNING;
        }
        clockMeter.start(nowMs, 0n);
      }
      const willRunAfterReset =
        autoStart ||
        loadInt32(ctrl, CtrlIndex.DESIRED_RUN_STATE, isShared) === DesiredRunState.RUNNING;
      setActualRunState(willRunAfterReset ? ActualRunState.RUNNING : ActualRunState.PAUSED);
      publishCurrentSnapshot(
        nowMs,
        resolveEffectiveMode(lastRequestedExecutionMode, currentTargetHz),
      );
      if (!isShared) {
        lastSnapshotTimeMs = Number.NEGATIVE_INFINITY;
      }
      fallbackForceVram = true;
      break;
    }
    case CommandType.FULL_RESET: {
      halted = false;
      waitingKbd = false;
      lastFallbackCommandSeq = 0;
      haltDetector.reset(true);
      cpu.reset(ResetRamMode.CLEAR);
      clearFallbackPendingPaste();
      syncPasteClear(views);
      pollController.reset();
      activeBurstTracker.reset();
      resetWorkerStateTimers(true);
      const fullResetPollCycles = pollController.getCycles();
      jit?.setSafepointPollCycles(fullResetPollCycles);
      wasmJit?.setSafepointPollCycles(fullResetPollCycles);
      publishSafepointPollCycles(fullResetPollCycles);
      clockMeter.reset(nowMs, 0n);
      pacing.reanchor(nowMs);
      const willRunAfterFullReset =
        loadInt32(ctrl, CtrlIndex.DESIRED_RUN_STATE, isShared) === DesiredRunState.RUNNING;
      setActualRunState(willRunAfterFullReset ? ActualRunState.RUNNING : ActualRunState.PAUSED);
      publishCurrentSnapshot(
        nowMs,
        resolveEffectiveMode(lastRequestedExecutionMode, currentTargetHz),
      );
      if (!isShared) {
        lastSnapshotTimeMs = Number.NEGATIVE_INFINITY;
      }
      fallbackForceVram = true;
      break;
    }
    case CommandType.STEP: {
      halted = false;
      waitingKbd = false;
      haltDetector.reset(false);
      if (isShared) {
        Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
      } else {
        ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
      }
      clockMeter.pause(nowMs);
      let stepRes = cpu.runCycles(1, false);
      if (stepRes.pasteNeedsRefill) {
        if (isShared) {
          waitForSabPasteRefill(false);
        } else {
          drainFallbackPendingPaste();
        }
        stepRes = cpu.runCycles(1, false);
      }
      if (stepRes.fault) {
        setActualRunState(ActualRunState.STOPPED_ERROR);
      }
      fallbackForceVram = true;
      break;
    }
    case CommandType.SET_SPEED: {
      haltDetector.onExternalActivity();
      const prevTargetHz = currentTargetHz;
      currentTargetHz = views.ctrlF64[CtrlF64Index.TARGET_SPEED_HZ] ?? 0;
      if (prevTargetHz > 0 && currentTargetHz <= 0) {
        lastHostProbeMs = Number.NEGATIVE_INFINITY;
        hostClockProbe?.reset();
      }
      pacing.reanchor(nowMs);
      clockMeter.resetWindow(nowMs, cpu.cycles, cpu.vramWrites);
      break;
    }
    case CommandType.SET_MODE: {
      haltDetector.onExternalActivity();
      const nextMode = isShared
        ? Atomics.load(ctrl, CtrlIndex.EXECUTION_MODE)
        : (ctrl[CtrlIndex.EXECUTION_MODE] ?? 0);
      if (nextMode !== lastRequestedExecutionMode) {
        lastRequestedExecutionMode = nextMode;
        pollController.reset();
        activeBurstTracker.reset();
        const modePollCycles = pollController.getCycles();
        jit?.setSafepointPollCycles(modePollCycles);
        wasmJit?.setSafepointPollCycles(modePollCycles);
        publishSafepointPollCycles(modePollCycles);
        clockMeter.resetWindow(nowMs, cpu.cycles, cpu.vramWrites);
      }
      break;
    }
    case CommandType.SET_REG: {
      halted = false;
      waitingKbd = false;
      haltDetector.reset(false);
      if (arg0 === 0) cpu.regA = (arg1 << 16) >> 16;
      else if (arg0 === 1) cpu.regD = (arg1 << 16) >> 16;
      else if (arg0 === 2) cpu.regPc = arg1 & 0x7fff;
      break;
    }
    case CommandType.SET_RAM: {
      halted = false;
      waitingKbd = false;
      haltDetector.reset(false);
      if (arg0 >= 0 && arg0 < HACK_KBD_ADDR) {
        views.ram[arg0] = (arg1 << 16) >> 16;
        fallbackForceVram = true;
      }
      break;
    }
    case CommandType.LOAD_ROM: {
      halted = false;
      waitingKbd = false;
      lastFallbackCommandSeq = 0;
      haltDetector.reset(true);
      const len = Math.max(0, Math.min(32768, arg0));
      cpu.romLength = len;
      if (len < 32768) {
        views.rom.fill(0, len);
      }
      status[StatusIndex.TOTAL_ROM_WORDS] = len;
      status[StatusIndex.COMPILED_ROM_WORDS] = 0;
      cpu.setInitialRamSegments(pendingInitialRam);
      pendingInitialRam = undefined;
      cpu.reset(ResetRamMode.CLEAR);
      clearFallbackPendingPaste();
      syncPasteClear(views);
      const sharedAnalysis = jit || wasmJit ? analyzeRom(views.rom, len) : undefined;
      jit?.onRomLoaded(len, sharedAnalysis);
      wasmJit?.onRomLoaded(len, sharedAnalysis);
      pollController.reset();
      activeBurstTracker.reset();
      resetWorkerStateTimers(true);
      lastHostProbeMs = Number.NEGATIVE_INFINITY;
      hostClockProbe?.reset();
      publishHostClockStatus(null);
      const loadPollCycles = pollController.getCycles();
      jit?.setSafepointPollCycles(loadPollCycles);
      wasmJit?.setSafepointPollCycles(loadPollCycles);
      publishSafepointPollCycles(loadPollCycles);
      clockMeter.reset(nowMs, 0n);
      pacing.reanchor(nowMs);
      if (arg1 === 1) {
        if (isShared) {
          Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.RUNNING);
        } else {
          ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.RUNNING;
        }
        clockMeter.start(nowMs, 0n);
      } else {
        if (isShared) {
          Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
        } else {
          ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
        }
        clockMeter.pause(nowMs);
      }
      const willRunAfterLoad = arg1 === 1;
      setActualRunState(willRunAfterLoad ? ActualRunState.RUNNING : ActualRunState.PAUSED);
      publishCurrentSnapshot(
        nowMs,
        resolveEffectiveMode(lastRequestedExecutionMode, currentTargetHz),
      );
      if (!isShared) {
        lastSnapshotTimeMs = Number.NEGATIVE_INFINITY;
      }
      fallbackForceVram = true;
      break;
    }
    case CommandType.CALIBRATE_HOST_CLOCK: {
      calibrateHostClockNow();
      break;
    }
    case CommandType.SET_PLUGINS_CONFIG: {
      const json = readPluginConfigJson(views);
      if (json !== null) {
        try {
          const parsed: unknown = JSON.parse(json);
          const sanitized = sanitizePluginsConfig(parsed, BUILTIN_PLUGINS);
          if (applyPluginsConfigToBus(mmioBus, sanitized, BUILTIN_PLUGINS, pluginInstances)) {
            jit?.onPluginsConfigChanged();
            wasmJit?.onPluginsConfigChanged();
            haltDetector.onExternalActivity();
          }
        } catch {
          // Ignore malformed mailbox payloads defensively.
        }
      }
      break;
    }
    default:
      break;
  }

  lastCommandEpoch = cmdEpoch;
  if (isShared) {
    Atomics.store(status, StatusIndex.ACK_EPOCH, cmdEpoch);
  } else {
    status[StatusIndex.ACK_EPOCH] = cmdEpoch;
  }
  return true;
}

function syncInputState(nowMs: number): void {
  if (!views || !cpu) return;
  syncPasteClear(views);
  const inputEpoch = views.isShared
    ? Atomics.load(views.input, InputIndex.INPUT_EPOCH)
    : (views.input[InputIndex.INPUT_EPOCH] ?? 0);
  if (inputEpoch !== lastInputEpoch) {
    lastInputEpoch = inputEpoch;
    cpu.syncKeyboardRegister();
    haltDetector.onExternalActivity();
  }
  maybeRequestSabPasteRefill(nowMs);
}

function resolveEffectiveMode(requestedMode: number, targetHz: number): number {
  if (!views) return ExecutionMode.INTERPRETER;
  if (requestedMode === ExecutionMode.PROFILER) {
    return ExecutionMode.PROFILER;
  }
  const pasteActive = isPasteActive(views);
  const wantsJit =
    requestedMode === ExecutionMode.JS_JIT || requestedMode === ExecutionMode.WASM_JIT;
  if (wantsJit && (jit || wasmJit)) {
    if (pasteActive) {
      return ExecutionMode.JS_JIT_PASTE;
    }
    if (targetHz > 0 && targetHz < 100_000) {
      return ExecutionMode.JS_JIT_EXACT;
    }
    if (requestedMode === ExecutionMode.WASM_JIT) {
      if (wasmJit !== null) {
        return ExecutionMode.WASM_JIT;
      }
      return jit !== null ? ExecutionMode.WASM_JIT_FALLBACK : ExecutionMode.INTERPRETER;
    }
    return jit !== null ? ExecutionMode.JS_JIT : ExecutionMode.INTERPRETER;
  }
  return ExecutionMode.INTERPRETER;
}

function isAnyJitMode(mode: number): boolean {
  return (
    mode === ExecutionMode.JS_JIT ||
    mode === ExecutionMode.WASM_JIT ||
    mode === ExecutionMode.WASM_JIT_FALLBACK
  );
}

function runSabLoop(): void {
  if (!views || !cpu) return;
  const { ctrl, status } = views;

  for (;;) {
    const seenWakeEpoch = Atomics.load(ctrl, CtrlIndex.WAKE_EPOCH);
    let nowMs = performance.now();
    if (processPendingCommands(nowMs)) {
      // Refresh start timestamp so command execution (e.g. ~50 ms host calibration) never leaks into activeExecMs.
      nowMs = performance.now();
    }
    syncInputState(nowMs);

    const desiredRun = Atomics.load(ctrl, CtrlIndex.DESIRED_RUN_STATE);
    const hasFault = cpu.lastFault !== null;

    if (desiredRun !== DesiredRunState.RUNNING || hasFault) {
      clockMeter.pause(nowMs);
      const execMode = Atomics.load(ctrl, CtrlIndex.EXECUTION_MODE);
      setActualRunState(
        hasFault
          ? ActualRunState.STOPPED_ERROR
          : halted
            ? ActualRunState.HALTED
            : ActualRunState.PAUSED,
      );
      publishCurrentSnapshot(nowMs, resolveEffectiveMode(execMode, currentTargetHz));

      // Re-check command epoch before parking to close any wake race.
      if (Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH) !== lastCommandEpoch) {
        continue;
      }
      Atomics.wait(ctrl, CtrlIndex.WAKE_EPOCH, seenWakeEpoch);
      continue;
    }

    clockMeter.start(nowMs, cpu.cycles, cpu.vramWrites);
    setActualRunState(ActualRunState.RUNNING);

    const targetHz = currentTargetHz;
    const pendingSleepMs = pacing.getPendingSleepMs(targetHz, nowMs);
    if (pendingSleepMs > 0) {
      if (Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH) !== lastCommandEpoch) {
        continue;
      }
      setActualRunState(ActualRunState.SLEEPING_THROTTLED);
      const sleepStartMs = performance.now();
      Atomics.wait(ctrl, CtrlIndex.WAKE_EPOCH, seenWakeEpoch, pendingSleepMs);
      throttledSleepMs += Math.max(0, performance.now() - sleepStartMs);
      setActualRunState(ActualRunState.RUNNING);
      continue;
    }

    const execMode = Atomics.load(ctrl, CtrlIndex.EXECUTION_MODE);
    if (execMode !== lastRequestedExecutionMode) {
      lastRequestedExecutionMode = execMode;
      clockMeter.resetWindow(nowMs, cpu.cycles, cpu.vramWrites);
    }
    const effectiveMode = resolveEffectiveMode(execMode, targetHz);
    if (effectiveMode !== lastEffectiveExecutionMode) {
      lastEffectiveExecutionMode = effectiveMode;
      pollController.reset();
      activeBurstTracker.reset();
      const effPollCycles = pollController.getCycles();
      jit?.setSafepointPollCycles(effPollCycles);
      wasmJit?.setSafepointPollCycles(effPollCycles);
      publishSafepointPollCycles(effPollCycles);
      clockMeter.resetWindow(nowMs, cpu.cycles, cpu.vramWrites);
    }
    const isWasmActive = effectiveMode === ExecutionMode.WASM_JIT && wasmJit !== null;
    const isJsJitActive =
      (effectiveMode === ExecutionMode.JS_JIT ||
        effectiveMode === ExecutionMode.WASM_JIT_FALLBACK) &&
      jit !== null;
    const isJitActive = isWasmActive || isJsJitActive;
    const sliceCycles = pacing.computeSliceCycles(
      targetHz,
      nowMs,
      isAnyJitMode(effectiveMode) ? 2_000_000 : 100_000,
    );

    const allowFastHalt = haltDetector.isHaltDetectionActive(views);
    const telemetryBeforeSlice = Atomics.load(ctrl, CtrlIndex.TELEMETRY_FLAGS);
    const shouldTimeExec =
      isJitActive ||
      targetHz > 0 ||
      (telemetryBeforeSlice & TelemetryFlag.MEASURE_HOST_CLOCK) !== 0;
    const execStartMs = shouldTimeExec ? performance.now() : 0;
    const result =
      isWasmActive && wasmJit
        ? wasmJit.runCycles(sliceCycles, false, allowFastHalt)
        : isJsJitActive && jit
          ? jit.runCycles(sliceCycles, false, allowFastHalt)
          : cpu.runCycles(sliceCycles, effectiveMode === ExecutionMode.PROFILER, allowFastHalt);
    const execEndMs = shouldTimeExec ? performance.now() : 0;
    if (
      !result.fault &&
      !result.suspectHalt &&
      !result.pasteNeedsRefill &&
      result.cyclesExecuted > 0
    ) {
      if (shouldTimeExec) {
        activeBurstTracker.recordBurst(result.cyclesExecuted, execEndMs - execStartMs);
      }
      if (isJitActive) {
        const nextPollCycles = pollController.recordBurst(
          result.cyclesExecuted,
          execEndMs - execStartMs,
        );
        jit?.setSafepointPollCycles(nextPollCycles);
        wasmJit?.setSafepointPollCycles(nextPollCycles);
        publishSafepointPollCycles(nextPollCycles);
      }
    }
    // Both JS-JIT and WASM-JIT compile purely on demand (WASM consolidates hot regions automatically).
    const afterMs = shouldTimeExec ? execEndMs : performance.now();
    const sliceExecMs = Math.max(0, shouldTimeExec ? execEndMs - execStartMs : afterMs - nowMs);
    // Align Max-mode activeExecMs with wall time (excluding host probes).
    activeExecMs += targetHz <= 0 ? Math.max(0, afterMs - nowMs) : sliceExecMs;

    if (result.fault) {
      halted = false;
      waitingKbd = false;
      Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
      activeBurstTracker.reset();
      clockMeter.pause(afterMs);
      setActualRunState(ActualRunState.STOPPED_ERROR);
      publishCurrentSnapshot(afterMs, effectiveMode);
      continue;
    }

    if (result.pasteNeedsRefill) {
      if (result.cyclesExecuted > 0) {
        pacing.finishSlice(targetHz, afterMs, result.cyclesExecuted);
      }
      waitForSabPasteRefill(true);
      continue;
    }

    if (
      result.suspectHalt &&
      probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc, undefined, mmioBus).halted
    ) {
      halted = true;
      Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
      activeBurstTracker.reset();
      clockMeter.pause(afterMs);
      setActualRunState(ActualRunState.HALTED);
      publishCurrentSnapshot(afterMs, effectiveMode);
      continue;
    }

    const idleHit = haltDetector.maybeDetectIdle(views, cpu, afterMs, undefined, mmioBus);
    if (idleHit?.kind === 'halt') {
      halted = true;
      Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
      activeBurstTracker.reset();
      clockMeter.pause(afterMs);
      setActualRunState(ActualRunState.HALTED);
      publishCurrentSnapshot(afterMs, effectiveMode);
      continue;
    }
    if (idleHit?.kind === 'kbd_idle') {
      waitingKbd = true;
      activeBurstTracker.reset();
      clockMeter.pause(afterMs);
      const wakeEpochBeforeWait = Atomics.load(ctrl, CtrlIndex.WAKE_EPOCH);
      setActualRunState(ActualRunState.WAITING_KBD);
      publishCurrentSnapshot(afterMs, effectiveMode);

      // Dekker SeqCst race guard: re-check all wake sources after publishing WAITING_KBD.
      const shouldStayAsleep =
        Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH) === lastCommandEpoch &&
        Atomics.load(views.input, InputIndex.INPUT_EPOCH) === lastInputEpoch &&
        !isPasteActive(views) &&
        (Atomics.load(ctrl, CtrlIndex.CPU_FEATURE_FLAGS) & CpuFeatureFlag.SMART_KBD_IDLE) !== 0 &&
        Atomics.load(ctrl, CtrlIndex.DESIRED_RUN_STATE) === DesiredRunState.RUNNING;

      if (shouldStayAsleep) {
        const kbdStartMs = performance.now();
        Atomics.wait(ctrl, CtrlIndex.WAKE_EPOCH, wakeEpochBeforeWait);
        kbdIdleMs += Math.max(0, performance.now() - kbdStartMs);
      }

      waitingKbd = false;
      pacing.reanchor(performance.now());
      haltDetector.onExternalActivity();
      continue;
    }

    const afterProbeMs = maybeSampleHostClock(afterMs, targetHz <= 0);
    const telemetry = Atomics.load(ctrl, CtrlIndex.TELEMETRY_FLAGS);
    if (
      (telemetry & TelemetryFlag.LIVE_SNAPSHOTS) !== 0 &&
      afterProbeMs - lastSnapshotTimeMs >= SNAPSHOT_INTERVAL_MS
    ) {
      publishCurrentSnapshot(afterProbeMs, effectiveMode);
      lastSnapshotTimeMs = afterProbeMs;
    }

    maybeRequestSabPasteRefill(afterProbeMs);

    const sleepMs = pacing.finishSlice(targetHz, afterProbeMs, result.cyclesExecuted);
    if (sleepMs > 0) {
      const wakeEpochBeforeSleep = Atomics.load(ctrl, CtrlIndex.WAKE_EPOCH);
      if (Atomics.load(ctrl, CtrlIndex.COMMAND_EPOCH) !== lastCommandEpoch) {
        continue;
      }
      setActualRunState(ActualRunState.SLEEPING_THROTTLED);
      const sleepStartMs = performance.now();
      Atomics.wait(ctrl, CtrlIndex.WAKE_EPOCH, wakeEpochBeforeSleep, sleepMs);
      throttledSleepMs += Math.max(0, performance.now() - sleepStartMs);
      setActualRunState(ActualRunState.RUNNING);
    }

    // Check if an immediate command arrived during the slice.
    if (Atomics.load(status, StatusIndex.ERROR_CODE) !== ErrorCode.NONE) {
      Atomics.store(ctrl, CtrlIndex.DESIRED_RUN_STATE, DesiredRunState.PAUSED);
    }
  }
}

function emitFallbackState(nowMs: number, execMode: number): void {
  if (!views || !cpu) return;
  publishCurrentSnapshot(nowMs, execMode);
  const snapshot = readSnapshot(views);
  const warnSeq = views.warningLogHeader[WarningLogHeaderIndex.SEQUENCE] ?? 0;
  let warningLog: WarningLogSnapshot | undefined;
  if (warnSeq !== lastFallbackWarnSeq) {
    lastFallbackWarnSeq = warnSeq;
    warningLog = readWarningLog(views);
  }
  const pasteRemaining = getFallbackPasteRemaining();
  const outSnap: CpuWorkerOutbound = warningLog
    ? {
        type: 'SNAPSHOT',
        snapshot,
        warningLog,
        pasteRemaining,
        commandSeq: lastFallbackCommandSeq,
      }
    : { type: 'SNAPSHOT', snapshot, pasteRemaining, commandSeq: lastFallbackCommandSeq };
  self.postMessage(outSnap);

  // Diff VRAM and post frame only if modified.
  let dirty = fallbackForceVram;
  const vramU32 = views.vramU32;
  for (let i = 0; i < VRAM_U32_WORDS; i++) {
    const val = vramU32[i] ?? 0;
    if (val !== fallbackShadowVram[i]) {
      fallbackShadowVram[i] = val;
      dirty = true;
    }
  }
  if (dirty) {
    fallbackForceVram = false;
    const copy = new Uint8Array(VRAM_BYTES);
    copy.set(views.vramU8);
    const outVram: CpuWorkerOutbound = { type: 'VRAM', vramBytes: copy };
    self.postMessage(outVram, { transfer: [copy.buffer] });
  }
}

function scheduleFallbackTick(delayMs: number): void {
  if (fallbackTimerId !== null) {
    clearTimeout(fallbackTimerId);
  }
  fallbackTimerId = setTimeout(runFallbackTick, delayMs);
}

function runFallbackTick(): void {
  fallbackTimerId = null;
  if (!views || !cpu) return;
  const { ctrl } = views;
  const nowMs = performance.now();
  flushFallbackParkedTime(nowMs);
  fallbackParkedKind = null;
  fallbackParkedSinceMs = null;

  processPendingCommands(nowMs);
  syncInputState(nowMs);

  const desiredRun = ctrl[CtrlIndex.DESIRED_RUN_STATE] ?? DesiredRunState.PAUSED;
  const execMode = ctrl[CtrlIndex.EXECUTION_MODE] ?? ExecutionMode.INTERPRETER;
  if (execMode !== lastRequestedExecutionMode) {
    lastRequestedExecutionMode = execMode;
    clockMeter.resetWindow(nowMs, cpu.cycles, cpu.vramWrites);
  }

  if (desiredRun !== DesiredRunState.RUNNING || cpu.lastFault !== null) {
    clockMeter.pause(nowMs);
    setActualRunState(
      cpu.lastFault !== null
        ? ActualRunState.STOPPED_ERROR
        : halted
          ? ActualRunState.HALTED
          : ActualRunState.PAUSED,
    );
    emitFallbackState(nowMs, resolveEffectiveMode(execMode, currentTargetHz));
    return;
  }

  clockMeter.start(nowMs, cpu.cycles, cpu.vramWrites);
  setActualRunState(ActualRunState.RUNNING);

  const targetHz = currentTargetHz;
  const pendingSleepMs = pacing.getPendingSleepMs(targetHz, nowMs);
  if (pendingSleepMs > 0) {
    setActualRunState(ActualRunState.SLEEPING_THROTTLED);
    enterFallbackParked('sleep', nowMs);
    scheduleFallbackTick(pendingSleepMs);
    return;
  }

  // Cap a single fallback turn to ~6 ms so postMessage control remains responsive.
  const sliceStart = performance.now();
  const maxTurnMs = 6;
  let lastEffectiveMode = execMode;
  do {
    drainFallbackPendingPaste();
    const effectiveMode = resolveEffectiveMode(execMode, targetHz);
    if (effectiveMode !== lastEffectiveExecutionMode) {
      lastEffectiveExecutionMode = effectiveMode;
      pollController.reset();
      activeBurstTracker.reset();
      const effPollCycles = pollController.getCycles();
      jit?.setSafepointPollCycles(effPollCycles);
      wasmJit?.setSafepointPollCycles(effPollCycles);
      publishSafepointPollCycles(effPollCycles);
      clockMeter.resetWindow(performance.now(), cpu.cycles, cpu.vramWrites);
    }
    lastEffectiveMode = effectiveMode;
    const isWasmActive = effectiveMode === ExecutionMode.WASM_JIT && wasmJit !== null;
    const isJsJitActive =
      (effectiveMode === ExecutionMode.JS_JIT ||
        effectiveMode === ExecutionMode.WASM_JIT_FALLBACK) &&
      jit !== null;
    const isJitActive = isWasmActive || isJsJitActive;
    const sliceCycles = pacing.computeSliceCycles(
      targetHz,
      performance.now(),
      isAnyJitMode(effectiveMode) ? 2_000_000 : 100_000,
    );
    const allowFastHalt = haltDetector.isHaltDetectionActive(views);
    const execStartMs = performance.now();
    const result =
      isWasmActive && wasmJit
        ? wasmJit.runCycles(sliceCycles, false, allowFastHalt)
        : isJsJitActive && jit
          ? jit.runCycles(sliceCycles, false, allowFastHalt)
          : cpu.runCycles(sliceCycles, effectiveMode === ExecutionMode.PROFILER, allowFastHalt);
    const execEndMs = performance.now();
    const sliceExecMs = Math.max(0, execEndMs - execStartMs);
    activeExecMs += sliceExecMs;
    if (
      !result.fault &&
      !result.suspectHalt &&
      !result.pasteNeedsRefill &&
      result.cyclesExecuted > 0
    ) {
      activeBurstTracker.recordBurst(result.cyclesExecuted, execEndMs - execStartMs);
      if (isJitActive) {
        const nextPollCycles = pollController.recordBurst(
          result.cyclesExecuted,
          execEndMs - execStartMs,
        );
        jit?.setSafepointPollCycles(nextPollCycles);
        wasmJit?.setSafepointPollCycles(nextPollCycles);
        publishSafepointPollCycles(nextPollCycles);
      }
    }
    if (result.fault) {
      halted = false;
      waitingKbd = false;
      ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
      activeBurstTracker.reset();
      const faultNow = performance.now();
      clockMeter.pause(faultNow);
      setActualRunState(ActualRunState.STOPPED_ERROR);
      emitFallbackState(faultNow, effectiveMode);
      return;
    }
    if (result.pasteNeedsRefill) {
      if (fallbackPendingPasteKeys) {
        drainFallbackPendingPaste();
      } else {
        storeInt32(views.input, InputIndex.PASTE_STREAMING, 0, false);
      }
      continue;
    }
    const sliceAfterMs = performance.now();
    if (
      result.suspectHalt &&
      probeHaltLoop(views, cpu.romLength, cpu.regA, cpu.regD, cpu.regPc, undefined, mmioBus).halted
    ) {
      halted = true;
      ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
      activeBurstTracker.reset();
      clockMeter.pause(sliceAfterMs);
      setActualRunState(ActualRunState.HALTED);
      emitFallbackState(sliceAfterMs, effectiveMode);
      return;
    }
    const idleHit = haltDetector.maybeDetectIdle(views, cpu, sliceAfterMs, undefined, mmioBus);
    if (idleHit?.kind === 'halt') {
      halted = true;
      ctrl[CtrlIndex.DESIRED_RUN_STATE] = DesiredRunState.PAUSED;
      activeBurstTracker.reset();
      clockMeter.pause(sliceAfterMs);
      setActualRunState(ActualRunState.HALTED);
      emitFallbackState(sliceAfterMs, effectiveMode);
      return;
    }
    if (idleHit?.kind === 'kbd_idle') {
      waitingKbd = true;
      activeBurstTracker.reset();
      clockMeter.pause(sliceAfterMs);
      setActualRunState(ActualRunState.WAITING_KBD);
      enterFallbackParked('kbd', sliceAfterMs);
      emitFallbackState(sliceAfterMs, effectiveMode);
      return;
    }
    const afterProbeMs = maybeSampleHostClock(sliceAfterMs, targetHz <= 0);
    const sleepMs = pacing.finishSlice(targetHz, afterProbeMs, result.cyclesExecuted);
    if (sleepMs > 0) {
      const afterMs = performance.now();
      if (afterMs - lastSnapshotTimeMs >= 16) {
        emitFallbackState(afterMs, effectiveMode);
        lastSnapshotTimeMs = afterMs;
      }
      setActualRunState(ActualRunState.SLEEPING_THROTTLED);
      enterFallbackParked('sleep', afterMs);
      scheduleFallbackTick(sleepMs);
      return;
    }
  } while (
    performance.now() - sliceStart < maxTurnMs &&
    (ctrl[CtrlIndex.DESIRED_RUN_STATE] ?? 0) === DesiredRunState.RUNNING
  );

  const afterMs = maybeSampleHostClock(performance.now(), targetHz <= 0);
  if (afterMs - lastSnapshotTimeMs >= 16) {
    emitFallbackState(afterMs, lastEffectiveMode);
    lastSnapshotTimeMs = afterMs;
  }
  scheduleFallbackTick(0);
}

self.addEventListener('message', (event: MessageEvent<CpuWorkerInbound>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'INIT': {
      let workerWasmMem: WebAssembly.Memory | null = null;
      let activeBuffer: ArrayBufferLike = msg.buffer;
      if (msg.isShared) {
        workerWasmMem = msg.wasmMemory ?? null;
        if (workerWasmMem) {
          activeBuffer = workerWasmMem.buffer;
        }
      } else if (typeof WebAssembly !== 'undefined') {
        try {
          workerWasmMem = new WebAssembly.Memory({
            initial: INITIAL_WASM_PAGES,
            maximum: MAX_WASM_PAGES,
          });
          new Uint8Array(workerWasmMem.buffer).set(new Uint8Array(msg.buffer));
          activeBuffer = workerWasmMem.buffer;
        } catch {
          workerWasmMem = null;
          activeBuffer = msg.buffer;
        }
      }
      views = attachMemoryViews(activeBuffer, msg.isShared);
      cpu = new HackInterpreter(views, mmioBus);
      jit = new JsJitRuntime(views, cpu, undefined, mmioBus);
      wasmJit =
        workerWasmMem && isWasmJitSupported()
          ? new WasmJitRuntime(views, cpu, workerWasmMem, undefined, { mmioBus })
          : null;
      halted = false;
      waitingKbd = false;
      lastFallbackCommandSeq = 0;
      haltDetector.reset(true);
      const initFeatures = views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0;
      haltDetector.syncFlags(
        (initFeatures & CpuFeatureFlag.DETECT_HALT) !== 0,
        (initFeatures & CpuFeatureFlag.SMART_KBD_IDLE) !== 0,
      );
      lastCommandEpoch = views.ctrl[CtrlIndex.COMMAND_EPOCH] ?? 0;
      lastInputEpoch = views.input[InputIndex.INPUT_EPOCH] ?? 0;
      currentTargetHz = views.ctrlF64[CtrlF64Index.TARGET_SPEED_HZ] ?? 0;
      lastRequestedExecutionMode =
        views.ctrl[CtrlIndex.EXECUTION_MODE] ?? ExecutionMode.INTERPRETER;
      lastEffectiveExecutionMode = resolveEffectiveMode(
        lastRequestedExecutionMode,
        currentTargetHz,
      );
      clockMeter.reset(performance.now(), 0n);
      lastPublishedPollCycles = -1;
      hostClockProbe = null;
      lastHostProbeMs = Number.NEGATIVE_INFINITY;
      publishHostClockStatus(null);
      activeBurstTracker.reset();
      resetWorkerStateTimers(true);
      pollController.reset();
      const initPollCycles = pollController.getCycles();
      jit.setSafepointPollCycles(initPollCycles);
      wasmJit?.setSafepointPollCycles(initPollCycles);
      publishSafepointPollCycles(initPollCycles);
      pacing.reanchor(performance.now());

      const ready: CpuWorkerOutbound = { type: 'READY', isShared: msg.isShared };
      self.postMessage(ready);

      if (msg.isShared) {
        runSabLoop();
      } else {
        emitFallbackState(performance.now(), lastEffectiveExecutionMode);
      }
      break;
    }
    case 'LOAD_ROM': {
      if (!views || !cpu) break;
      if (msg.commandSeq !== undefined) {
        lastFallbackCommandSeq = msg.commandSeq;
      }
      const len = Math.min(msg.instructions.length, 32768);
      views.rom.set(msg.instructions.subarray(0, len), 0);
      pendingInitialRam = msg.initialRam;
      views.ctrl[CtrlIndex.CMD_ARG0] = len;
      views.ctrl[CtrlIndex.CMD_ARG1] = msg.autoStart ? 1 : 0;
      views.ctrl[CtrlIndex.COMMAND_TYPE] = CommandType.LOAD_ROM;
      views.ctrl[CtrlIndex.COMMAND_EPOCH] = (views.ctrl[CtrlIndex.COMMAND_EPOCH] ?? 0) + 1;
      runFallbackTick();
      break;
    }
    case 'COMMAND': {
      if (!views) break;
      if (msg.commandSeq !== undefined) {
        lastFallbackCommandSeq = msg.commandSeq;
      }
      views.ctrl[CtrlIndex.CMD_ARG0] = msg.arg0 ?? 0;
      views.ctrl[CtrlIndex.CMD_ARG1] = msg.arg1 ?? 0;
      views.ctrl[CtrlIndex.CMD_ARG2] = msg.arg2 ?? 0;
      views.ctrl[CtrlIndex.COMMAND_TYPE] = msg.commandType;
      views.ctrl[CtrlIndex.COMMAND_EPOCH] = (views.ctrl[CtrlIndex.COMMAND_EPOCH] ?? 0) + 1;
      runFallbackTick();
      break;
    }
    case 'SET_CONFIG': {
      if (!views) break;
      if (msg.targetSpeedHz !== undefined) {
        const prevTargetHz = currentTargetHz;
        currentTargetHz = msg.targetSpeedHz;
        if (prevTargetHz > 0 && currentTargetHz <= 0) {
          lastHostProbeMs = Number.NEGATIVE_INFINITY;
          hostClockProbe?.reset();
        }
        views.ctrlF64[CtrlF64Index.TARGET_SPEED_HZ] = msg.targetSpeedHz;
        views.ctrl[CtrlIndex.TARGET_SPEED_HZ] = Math.min(2_000_000_000, msg.targetSpeedHz);
        const now = performance.now();
        pacing.reanchor(now);
        clockMeter.resetWindow(now, cpu?.cycles ?? 0n, cpu?.vramWrites ?? 0n);
      }
      if (msg.illegalAccessMode !== undefined) {
        views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = msg.illegalAccessMode;
        haltDetector.onExternalActivity();
      }
      if (msg.executionMode !== undefined) {
        if (msg.executionMode !== lastRequestedExecutionMode) {
          lastRequestedExecutionMode = msg.executionMode;
          pollController.reset();
          activeBurstTracker.reset();
          const cfgPollCycles = pollController.getCycles();
          jit?.setSafepointPollCycles(cfgPollCycles);
          wasmJit?.setSafepointPollCycles(cfgPollCycles);
          publishSafepointPollCycles(cfgPollCycles);
          clockMeter.resetWindow(performance.now(), cpu?.cycles ?? 0n, cpu?.vramWrites ?? 0n);
        }
        views.ctrl[CtrlIndex.EXECUTION_MODE] = msg.executionMode;
        haltDetector.onExternalActivity();
      }
      if (msg.telemetryFlags !== undefined) {
        views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = msg.telemetryFlags;
      }
      if (msg.featureFlags !== undefined) {
        views.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = msg.featureFlags;
        haltDetector.syncFlags(
          (msg.featureFlags & CpuFeatureFlag.DETECT_HALT) !== 0,
          (msg.featureFlags & CpuFeatureFlag.SMART_KBD_IDLE) !== 0,
        );
        haltDetector.onExternalActivity();
        if (waitingKbd && (msg.featureFlags & CpuFeatureFlag.SMART_KBD_IDLE) === 0) {
          waitingKbd = false;
          pacing.reanchor(performance.now());
          runFallbackTick();
        }
      }
      break;
    }
    case 'INPUT': {
      if (!views || !cpu) break;
      const prevK = (views.input[InputIndex.KBD_KEYCODE] ?? 0) & 0xffff;
      const nextK = msg.keycode & 0xffff;
      views.input[InputIndex.KBD_KEYCODE] = nextK;
      views.input[InputIndex.INPUT_EPOCH] = (views.input[InputIndex.INPUT_EPOCH] ?? 0) + 1;
      cpu.syncKeyboardRegister();
      haltDetector.onExternalActivity();
      if (waitingKbd && nextK !== prevK) {
        waitingKbd = false;
        pacing.reanchor(performance.now());
        runFallbackTick();
      }
      break;
    }
    case 'PASTE_ENQUEUE': {
      if (!views) break;
      clearFallbackPendingPaste();
      clearPasteFifo(views);
      syncPasteClear(views);
      const written = enqueuePasteSlice(views, msg.keys, 0);
      if (written < msg.keys.length) {
        fallbackPendingPasteKeys = msg.keys;
        fallbackPendingPasteCursor = written;
      }
      haltDetector.onExternalActivity();
      if (waitingKbd) {
        waitingKbd = false;
        pacing.reanchor(performance.now());
        runFallbackTick();
      } else {
        emitFallbackState(
          performance.now(),
          resolveEffectiveMode(
            views.ctrl[CtrlIndex.EXECUTION_MODE] ?? ExecutionMode.INTERPRETER,
            currentTargetHz,
          ),
        );
      }
      break;
    }
    case 'PASTE_CLEAR': {
      if (!views) break;
      clearFallbackPendingPaste();
      clearPasteFifo(views);
      syncPasteClear(views);
      cpu?.syncKeyboardRegister();
      if (!views.isShared) {
        emitFallbackState(
          performance.now(),
          resolveEffectiveMode(
            views.ctrl[CtrlIndex.EXECUTION_MODE] ?? ExecutionMode.INTERPRETER,
            currentTargetHz,
          ),
        );
      }
      break;
    }
    case 'GET_JIT_ENTRIES': {
      const effectiveMode = resolveEffectiveMode(lastRequestedExecutionMode, currentTargetHz);
      const activeJit = effectiveMode === ExecutionMode.WASM_JIT && wasmJit ? wasmJit : jit;
      const entries = activeJit ? Array.from(activeJit.getCompiledEntries()) : [];
      const out: CpuWorkerOutbound = { type: 'JIT_ENTRIES', entries };
      self.postMessage(out);
      break;
    }
    case 'SET_PLUGINS_CONFIG': {
      const sanitized = sanitizePluginsConfig(msg.config, BUILTIN_PLUGINS);
      if (applyPluginsConfigToBus(mmioBus, sanitized, BUILTIN_PLUGINS, pluginInstances)) {
        jit?.onPluginsConfigChanged();
        wasmJit?.onPluginsConfigChanged();
        haltDetector.onExternalActivity();
      }
      break;
    }
  }
});
