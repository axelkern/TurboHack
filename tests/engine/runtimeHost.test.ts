/**
 * Purpose: Unit tests for RuntimeHost display-wakeup epoch guards, pause/settle waits,
 * non-SAB fallback stale-snapshot protection, overlapping ROM-load supersession, and shared
 * RomStaticAnalysis reuse across JS and WASM runtimes.
 * Public API: Vitest suite (no runtime exports).
 * Usage: npx vitest run tests/engine/runtimeHost.test.ts
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import type { DisplayWorkerInbound } from '../../src/engine/display/displayWorker.js';
import { publishSnapshot, type CpuSnapshot } from '../../src/engine/memory/controlProtocol.js';
import {
  ActualRunState,
  attachMemoryViews,
  CommandType,
  createSharedMemory,
  CtrlIndex,
  DesiredRunState,
  StatusIndex,
  type ActualRunStateValue,
  type SharedMemoryViews,
} from '../../src/engine/memory/memoryLayout.js';
import type { CpuWorkerInbound, CpuWorkerOutbound } from '../../src/engine/runtime/cpuWorker.js';
import { RuntimeHost } from '../../src/engine/runtime/runtimeHost.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

type WorkerListener = (ev: MessageEvent<unknown>) => void;

class FakeWorker {
  readonly url: string;
  readonly posted: unknown[] = [];
  private readonly listeners = new Map<string, Set<WorkerListener>>();
  terminated = false;

  constructor(url: string | URL) {
    this.url = String(url);
    createdWorkers.push(this);
  }

  addEventListener(type: string, listener: WorkerListener): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(listener);
  }

  removeEventListener(type: string, listener: WorkerListener): void {
    this.listeners.get(type)?.delete(listener);
  }

  postMessage(data: unknown): void {
    this.posted.push(data);
  }

  terminate(): void {
    this.terminated = true;
  }

  dispatchMessage(data: unknown): void {
    const set = this.listeners.get('message');
    if (!set) return;
    const ev = { data } as MessageEvent<unknown>;
    for (const listener of [...set]) {
      listener(ev);
    }
  }
}

let createdWorkers: FakeWorker[] = [];
let originalWorker: typeof globalThis.Worker | undefined;

function createFakeCanvas(): HTMLCanvasElement {
  return {
    width: 512,
    height: 256,
    transferControlToOffscreen: (): Record<string, never> => ({}),
  } as unknown as HTMLCanvasElement;
}

function makeSnapshot(
  actualRunState: ActualRunStateValue,
  overrides: Partial<CpuSnapshot> = {},
): CpuSnapshot {
  return {
    regA: 0,
    regD: 0,
    regPc: 0,
    regM: 0,
    regMValid: false,
    currentOpcode: 0,
    actualMode: 0,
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
    actualRunState,
    errorCode: 0,
    errorPc: 0,
    errorAddr: 0,
    warningCount: 0,
    compiledRomWords: 0,
    totalRomWords: 0,
    safepointPollCycles: 0,
    hostClockKhz: 0,
    hostClockFlags: 0,
    hostClockRatioMilli: 0,
    hostClockSeq: 0,
    statsEpoch: 0,
    ...overrides,
  };
}

function writeSabState(
  views: SharedMemoryViews,
  actualRunState: ActualRunStateValue,
  desiredRunState: number,
  ackEpoch?: number,
): void {
  Atomics.store(views.ctrl, CtrlIndex.DESIRED_RUN_STATE, desiredRunState);
  Atomics.store(views.status, StatusIndex.ACTUAL_RUN_STATE, actualRunState);
  if (ackEpoch !== undefined) {
    Atomics.store(views.status, StatusIndex.ACK_EPOCH, ackEpoch);
  }
  publishSnapshot(views, {
    regA: 0,
    regD: 0,
    regPc: 0,
    regM: 0,
    regMValid: false,
    currentOpcode: 0,
    actualMode: 0,
    cycles: 10n,
    vramWrites: 1n,
    elapsedMs: 1,
    instantHz: 1_000_000,
    avgHz: 1_000_000,
    instantVramWritesPerSec: 0,
    segmentAvgHz: 0,
    activeBurstHz: 0,
    activeExecMs: 1,
    throttledSleepMs: 0,
    kbdIdleMs: 0,
    statsEpoch: 1,
  });
}

function getDisplayMessages(worker: FakeWorker): DisplayWorkerInbound[] {
  return worker.posted as DisplayWorkerInbound[];
}

function getLastActiveState(worker: FakeWorker): boolean | undefined {
  let active: boolean | undefined;
  for (const msg of getDisplayMessages(worker)) {
    if (msg.type === 'SET_ACTIVE') {
      active = msg.active;
    }
  }
  return active;
}

function getFlushCount(worker: FakeWorker): number {
  let count = 0;
  for (const msg of getDisplayMessages(worker)) {
    if (msg.type === 'FLUSH') count++;
  }
  return count;
}

async function initHost(preferShared: boolean): Promise<{
  host: RuntimeHost;
  cpuWorker: FakeWorker;
  displayWorker: FakeWorker;
  snapshots: CpuSnapshot[];
}> {
  const snapshots: CpuSnapshot[] = [];
  const host = new RuntimeHost(createFakeCanvas(), {
    onSnapshot: (snap): void => {
      snapshots.push(snap);
    },
    onDisplayMetrics: (): void => {
      // No-op for lifecycle tests.
    },
  });

  const initPromise = host.init(preferShared);
  const cpuWorker = createdWorkers[0];
  if (!cpuWorker) {
    throw new Error('Expected CPU worker to be created');
  }
  cpuWorker.dispatchMessage({ type: 'READY', isShared: preferShared } satisfies CpuWorkerOutbound);
  await initPromise;
  const displayWorker = createdWorkers[1];
  if (!displayWorker) {
    throw new Error('Expected Display worker to be created');
  }
  return { host, cpuWorker, displayWorker, snapshots };
}

describe('RuntimeHost display-wakeup lifecycle', () => {
  beforeEach(() => {
    createdWorkers = [];
    originalWorker = globalThis.Worker;
    globalThis.Worker = FakeWorker as unknown as typeof Worker;
  });

  afterEach(() => {
    vi.useRealTimers();
    if (originalWorker === undefined) {
      delete (globalThis as { Worker?: typeof Worker }).Worker;
    } else {
      globalThis.Worker = originalWorker;
    }
  });

  it('keeps display active during unacknowledged SAB loadRom from HALTED and WAITING_KBD', async () => {
    vi.useFakeTimers();
    const { host, displayWorker, snapshots } = await initHost(true);
    const views = host.getViews();

    for (const startState of [ActualRunState.HALTED, ActualRunState.WAITING_KBD]) {
      displayWorker.posted.length = 0;
      snapshots.length = 0;

      const currentEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
      writeSabState(views, startState, DesiredRunState.PAUSED, currentEpoch);

      const loadPromise = host.loadRom(new Uint16Array([0, 0xea87]), true);
      // Acknowledge PAUSE so loadRom copies ROM words and issues LOAD_ROM.
      const pauseEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
      writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, pauseEpoch);
      await vi.advanceTimersByTimeAsync(5);
      await loadPromise;

      const loadEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
      expect(Atomics.load(views.ctrl, CtrlIndex.COMMAND_TYPE)).toBe(CommandType.LOAD_ROM);
      expect(getLastActiveState(displayWorker)).toBe(true);

      // Snapshot ticks before ACK_EPOCH reaches loadEpoch must NOT deactivate display or emit stale state.
      snapshots.length = 0;
      await vi.advanceTimersByTimeAsync(350);
      expect(snapshots).toHaveLength(0);
      expect(getLastActiveState(displayWorker)).toBe(true);
      expect(getFlushCount(displayWorker)).toBe(0);

      // Once CPU acks LOAD_ROM and reports RUNNING, snapshots flow normally.
      writeSabState(views, ActualRunState.RUNNING, DesiredRunState.RUNNING, loadEpoch);
      await vi.advanceTimersByTimeAsync(120);
      expect(snapshots.length).toBeGreaterThan(0);
      expect(snapshots.at(-1)?.actualRunState).toBe(ActualRunState.RUNNING);
      expect(getLastActiveState(displayWorker)).toBe(true);

      // Once the new ROM later halts or waits on keyboard, display flushes and parks cleanly.
      const flushesBefore = getFlushCount(displayWorker);
      writeSabState(
        views,
        startState,
        startState === ActualRunState.HALTED ? DesiredRunState.PAUSED : DesiredRunState.RUNNING,
        loadEpoch,
      );
      await vi.advanceTimersByTimeAsync(120);
      expect(getLastActiveState(displayWorker)).toBe(false);
      expect(getFlushCount(displayWorker)).toBeGreaterThan(flushesBefore);
    }

    host.dispose();
  });

  it('guards SAB start() and reset() until their command epoch is acknowledged', async () => {
    vi.useFakeTimers();
    const { host, displayWorker, snapshots } = await initHost(true);
    const views = host.getViews();

    // start() from PAUSED
    writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, 0);
    host.start();
    const resumeEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
    expect(Atomics.load(views.ctrl, CtrlIndex.COMMAND_TYPE)).toBe(CommandType.RESUME);
    expect(getLastActiveState(displayWorker)).toBe(true);

    snapshots.length = 0;
    await vi.advanceTimersByTimeAsync(250);
    expect(snapshots).toHaveLength(0);
    expect(getLastActiveState(displayWorker)).toBe(true);

    writeSabState(views, ActualRunState.RUNNING, DesiredRunState.RUNNING, resumeEpoch);
    await vi.advanceTimersByTimeAsync(120);
    expect(snapshots.at(-1)?.actualRunState).toBe(ActualRunState.RUNNING);

    // reset() with autoStart = true from HALTED
    writeSabState(views, ActualRunState.HALTED, DesiredRunState.PAUSED, resumeEpoch);
    host.reset(0, undefined, true);
    const resetAutoEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
    expect(Atomics.load(views.ctrl, CtrlIndex.COMMAND_TYPE)).toBe(CommandType.RESET);
    snapshots.length = 0;
    await vi.advanceTimersByTimeAsync(250);
    expect(snapshots).toHaveLength(0);
    expect(getLastActiveState(displayWorker)).toBe(true);

    // Ack reset and park in WAITING_KBD, then reset with autoStart = false (still running!).
    writeSabState(views, ActualRunState.WAITING_KBD, DesiredRunState.RUNNING, resetAutoEpoch);
    await vi.advanceTimersByTimeAsync(120);
    expect(getLastActiveState(displayWorker)).toBe(false);

    host.reset(0, undefined, false);
    const resetWhileRunningEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
    expect(getLastActiveState(displayWorker)).toBe(true);
    snapshots.length = 0;
    await vi.advanceTimersByTimeAsync(250);
    expect(snapshots).toHaveLength(0);
    expect(getLastActiveState(displayWorker)).toBe(true);

    writeSabState(views, ActualRunState.RUNNING, DesiredRunState.RUNNING, resetWhileRunningEpoch);
    await vi.advanceTimersByTimeAsync(120);
    expect(snapshots.at(-1)?.actualRunState).toBe(ActualRunState.RUNNING);

    host.dispose();
  });

  it('waits past 200ms and for SLEEPING_THROTTLED to clear in pauseAndWait() and settleAfterCommand()', async () => {
    vi.useFakeTimers();
    const { host, displayWorker, snapshots } = await initHost(true);
    const views = host.getViews();

    // 1. pauseAndWait() must not resolve while SLEEPING_THROTTLED or before 200ms.
    writeSabState(views, ActualRunState.SLEEPING_THROTTLED, DesiredRunState.RUNNING, 0);
    let pauseDone = false;
    const pausePromise = host.pauseAndWait().then(() => {
      pauseDone = true;
    });
    const pauseEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);

    await vi.advanceTimersByTimeAsync(350);
    expect(pauseDone).toBe(false);

    // Even after ackEpoch updates, SLEEPING_THROTTLED is still non-parked.
    writeSabState(views, ActualRunState.SLEEPING_THROTTLED, DesiredRunState.PAUSED, pauseEpoch);
    await vi.advanceTimersByTimeAsync(20);
    expect(pauseDone).toBe(false);

    writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, pauseEpoch);
    await vi.advanceTimersByTimeAsync(10);
    await pausePromise;
    expect(pauseDone).toBe(true);

    // 2. loadRom(..., false) settleAfterCommand() must wait past 200ms and clear SLEEPING_THROTTLED.
    const loadPromise = host.loadRom(new Uint16Array([42]), false);
    const loadPauseEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
    writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, loadPauseEpoch);
    await vi.advanceTimersByTimeAsync(5);
    await loadPromise;

    const loadEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);
    const flushesBefore = getFlushCount(displayWorker);
    snapshots.length = 0;

    writeSabState(views, ActualRunState.SLEEPING_THROTTLED, DesiredRunState.PAUSED, loadEpoch);
    await vi.advanceTimersByTimeAsync(350);
    expect(getFlushCount(displayWorker)).toBe(flushesBefore);
    expect(snapshots).toHaveLength(0);

    writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, loadEpoch);
    await vi.advanceTimersByTimeAsync(20);
    expect(getFlushCount(displayWorker)).toBeGreaterThan(flushesBefore);
    expect(snapshots.at(-1)?.actualRunState).toBe(ActualRunState.PAUSED);

    host.dispose();
  });

  it('lets a newer overlapping loadRom() supersede an earlier pending loadRom()', async () => {
    vi.useFakeTimers();
    const { host, displayWorker } = await initHost(true);
    const views = host.getViews();

    writeSabState(views, ActualRunState.RUNNING, DesiredRunState.RUNNING, 0);
    const romA = new Uint16Array([0x1111, 0x2222]);
    const romB = new Uint16Array([0x3333, 0x4444, 0x5555]);

    const loadA = host.loadRom(romA, true);
    const loadB = host.loadRom(romB, true);
    const latestPauseEpoch = Atomics.load(views.ctrl, CtrlIndex.COMMAND_EPOCH);

    writeSabState(views, ActualRunState.PAUSED, DesiredRunState.PAUSED, latestPauseEpoch);
    await vi.advanceTimersByTimeAsync(10);
    await Promise.all([loadA, loadB]);

    expect(views.rom[0]).toBe(0x3333);
    expect(views.rom[1]).toBe(0x4444);
    expect(views.rom[2]).toBe(0x5555);
    expect(Atomics.load(views.ctrl, CtrlIndex.CMD_ARG0)).toBe(3);
    expect(getLastActiveState(displayWorker)).toBe(true);

    host.dispose();
  });

  it('guards non-SAB fallback against stale snapshots and self-heals on RUNNING snapshots', async () => {
    const { host, cpuWorker, displayWorker, snapshots } = await initHost(false);

    const getLastCmdSeq = (): number => {
      for (let i = cpuWorker.posted.length - 1; i >= 0; i--) {
        const msg = cpuWorker.posted[i] as CpuWorkerInbound;
        if (msg.type === 'LOAD_ROM' || msg.type === 'COMMAND') {
          if (msg.commandSeq !== undefined) return msg.commandSeq;
        }
      }
      return 0;
    };

    const loadPromise = host.loadRom(new Uint16Array([0]), true);
    await loadPromise;
    const loadSeq = getLastCmdSeq();
    expect(loadSeq).toBeGreaterThan(0);
    expect(getLastActiveState(displayWorker)).toBe(true);

    // Stale HALTED and WAITING_KBD snapshots from before loadRom must be dropped.
    cpuWorker.dispatchMessage({
      type: 'SNAPSHOT',
      snapshot: makeSnapshot(ActualRunState.HALTED),
      commandSeq: loadSeq - 1,
    } satisfies CpuWorkerOutbound);
    cpuWorker.dispatchMessage({
      type: 'SNAPSHOT',
      snapshot: makeSnapshot(ActualRunState.WAITING_KBD),
      commandSeq: loadSeq - 1,
    } satisfies CpuWorkerOutbound);
    expect(snapshots).toHaveLength(0);
    expect(getLastActiveState(displayWorker)).toBe(true);

    // Current-seq WAITING_KBD parks display.
    cpuWorker.dispatchMessage({
      type: 'SNAPSHOT',
      snapshot: makeSnapshot(ActualRunState.WAITING_KBD),
      commandSeq: loadSeq,
    } satisfies CpuWorkerOutbound);
    expect(getLastActiveState(displayWorker)).toBe(false);

    // Current-seq RUNNING self-heals display back to active.
    cpuWorker.dispatchMessage({
      type: 'SNAPSHOT',
      snapshot: makeSnapshot(ActualRunState.RUNNING),
      commandSeq: loadSeq,
    } satisfies CpuWorkerOutbound);
    expect(getLastActiveState(displayWorker)).toBe(true);

    // After pause(), stale in-flight RUNNING snapshot must NOT reactivate display.
    host.pause();
    const pauseSeq = getLastCmdSeq();
    expect(pauseSeq).toBeGreaterThan(loadSeq);
    expect(getLastActiveState(displayWorker)).toBe(false);

    cpuWorker.dispatchMessage({
      type: 'SNAPSHOT',
      snapshot: makeSnapshot(ActualRunState.RUNNING),
      commandSeq: loadSeq,
    } satisfies CpuWorkerOutbound);
    expect(getLastActiveState(displayWorker)).toBe(false);

    host.dispose();
  });

  it('reuses a shared RomStaticAnalysis instance in both JsJitRuntime and WasmJitRuntime', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.rom[0] = 0;
    views.rom[1] = 0xea87;
    const cpu = new HackInterpreter(views);
    const analysis = analyzeRom(views.rom, 2);

    const jsJit = new JsJitRuntime(views, cpu);
    jsJit.onRomLoaded(2, analysis);
    expect(jsJit.getAnalysis()).toBe(analysis);

    if (!alloc.wasmMemory) {
      throw new Error('Expected createSharedMemory() to provide wasmMemory');
    }
    const wasmJit = new WasmJitRuntime(views, cpu, alloc.wasmMemory);
    wasmJit.onRomLoaded(2, analysis);
    expect(wasmJit.getAnalysis()).toBe(analysis);
  });
});
