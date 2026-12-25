/**
 * Purpose: Implements lock-free concurrency primitives over SharedMemoryViews:
 * Seqlock CPU snapshots, epoch-based commands with guarded Atomics.notify, and the SPSC Paste FIFO.
 * Public API: publishSnapshot(), readSnapshot(), issueCommand(), wakeCpuIfSleeping(), SPSC paste helpers.
 * Usage: issueCommand(views, CommandType.RESUME); const snap = readSnapshot(views);
 */

import {
  ActualRunState,
  CtrlIndex,
  ErrorCode,
  InputIndex,
  PASTE_FIFO_CAPACITY,
  PASTE_FIFO_MASK,
  PLUGIN_CONFIG_MAX_BYTES,
  SnapshotF64Index,
  SnapshotI32Index,
  SnapshotU64Index,
  StatusIndex,
  type ActualRunStateValue,
  type CommandTypeValue,
  type ErrorCodeValue,
} from './memoryLayout.js';

/** Tear-free CPU & telemetry snapshot read via Seqlock. */
export interface CpuSnapshot {
  readonly regA: number;
  readonly regD: number;
  readonly regPc: number;
  readonly regM: number;
  readonly regMValid: boolean;
  readonly currentOpcode: number;
  readonly actualMode: number;
  readonly cycles: bigint;
  readonly vramWrites: bigint;
  readonly elapsedMs: number;
  readonly instantHz: number;
  readonly avgHz: number;
  readonly instantVramWritesPerSec: number;
  readonly segmentAvgHz: number;
  readonly activeBurstHz: number;
  readonly activeExecMs: number;
  readonly throttledSleepMs: number;
  readonly kbdIdleMs: number;
  readonly actualRunState: ActualRunStateValue;
  readonly errorCode: ErrorCodeValue;
  readonly errorPc: number;
  readonly errorAddr: number;
  readonly warningCount: number;
  readonly compiledRomWords: number;
  readonly totalRomWords: number;
  readonly safepointPollCycles: number;
  readonly hostClockKhz: number;
  readonly hostClockFlags: number;
  readonly hostClockRatioMilli: number;
  readonly hostClockSeq: number;
  readonly statsEpoch: number;
}

/** Input payload written by CPU worker into Seqlock snapshot slots. */
export interface CpuSnapshotWriteData {
  readonly regA: number;
  readonly regD: number;
  readonly regPc: number;
  readonly regM: number;
  readonly regMValid: boolean;
  readonly currentOpcode: number;
  readonly actualMode: number;
  readonly cycles: bigint;
  readonly vramWrites: bigint;
  readonly elapsedMs: number;
  readonly instantHz: number;
  readonly avgHz: number;
  readonly instantVramWritesPerSec: number;
  readonly segmentAvgHz: number;
  readonly activeBurstHz: number;
  readonly activeExecMs: number;
  readonly throttledSleepMs: number;
  readonly kbdIdleMs: number;
  readonly statsEpoch: number;
}

/** Atomically reads an Int32 slot when backed by SharedArrayBuffer, or reads directly otherwise. */
export function loadInt32(arr: Int32Array, index: number, isShared: boolean): number {
  return isShared ? Atomics.load(arr, index) : (arr[index] ?? 0);
}

/** Atomically stores an Int32 slot when backed by SharedArrayBuffer, or stores directly otherwise. */
export function storeInt32(arr: Int32Array, index: number, value: number, isShared: boolean): void {
  if (isShared) {
    Atomics.store(arr, index, value);
  } else {
    arr[index] = value;
  }
}

/** Atomically adds delta to an Int32 slot when shared, or adds directly otherwise, returning previous value. */
export function addInt32(arr: Int32Array, index: number, delta: number, isShared: boolean): number {
  if (isShared) {
    return Atomics.add(arr, index, delta);
  }
  const prev = arr[index] ?? 0;
  arr[index] = (prev + delta) | 0;
  return prev;
}

/**
 * Wakes the CPU worker only if it is parked in `Atomics.wait` (PAUSED, SLEEPING_THROTTLED,
 * STOPPED_ERROR, STOPPED_BREAKPOINT, HALTED, or WAITING_KBD), avoiding kernel futex syscall overhead on running frames.
 */
export function wakeCpuIfSleeping(views: {
  readonly ctrl: Int32Array;
  readonly status: Int32Array;
  readonly isShared: boolean;
}): void {
  if (!views.isShared) {
    return;
  }
  Atomics.add(views.ctrl, CtrlIndex.WAKE_EPOCH, 1);
  const runState = Atomics.load(views.status, StatusIndex.ACTUAL_RUN_STATE);
  if (
    runState === ActualRunState.PAUSED ||
    runState === ActualRunState.SLEEPING_THROTTLED ||
    runState === ActualRunState.STOPPED_ERROR ||
    runState === ActualRunState.STOPPED_BREAKPOINT ||
    runState === ActualRunState.HALTED ||
    runState === ActualRunState.WAITING_KBD
  ) {
    Atomics.notify(views.ctrl, CtrlIndex.WAKE_EPOCH, 1);
  }
}

/**
 * Issues a control command from the Host to the CPU worker using monotonic epochs.
 */
export function issueCommand(
  views: {
    readonly ctrl: Int32Array;
    readonly status: Int32Array;
    readonly isShared: boolean;
  },
  commandType: CommandTypeValue,
  arg0 = 0,
  arg1 = 0,
  arg2 = 0,
): number {
  storeInt32(views.ctrl, CtrlIndex.CMD_ARG0, arg0 | 0, views.isShared);
  storeInt32(views.ctrl, CtrlIndex.CMD_ARG1, arg1 | 0, views.isShared);
  storeInt32(views.ctrl, CtrlIndex.CMD_ARG2, arg2 | 0, views.isShared);
  storeInt32(views.ctrl, CtrlIndex.COMMAND_TYPE, commandType, views.isShared);
  const nextEpoch = addInt32(views.ctrl, CtrlIndex.COMMAND_EPOCH, 1, views.isShared) + 1;
  addInt32(views.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1, views.isShared);
  wakeCpuIfSleeping(views);
  return nextEpoch;
}

/**
 * Publishes a consistent CPU snapshot using a non-blocking Seqlock protocol.
 */
export function publishSnapshot(
  views: {
    readonly snapshotI32: Int32Array;
    readonly snapshotU64: BigUint64Array;
    readonly snapshotF64: Float64Array;
    readonly isShared: boolean;
  },
  data: CpuSnapshotWriteData,
): void {
  const { snapshotI32, snapshotU64, snapshotF64, isShared } = views;
  // Transition sequence to odd before mutating fields.
  addInt32(snapshotI32, SnapshotI32Index.SEQUENCE, 1, isShared);

  snapshotI32[SnapshotI32Index.REG_A] = data.regA;
  snapshotI32[SnapshotI32Index.REG_D] = data.regD;
  snapshotI32[SnapshotI32Index.REG_PC] = data.regPc;
  snapshotI32[SnapshotI32Index.REG_M] = data.regM;
  snapshotI32[SnapshotI32Index.REG_M_VALID] = data.regMValid ? 1 : 0;
  snapshotI32[SnapshotI32Index.CURRENT_OPCODE] = data.currentOpcode;
  snapshotI32[SnapshotI32Index.ACTUAL_MODE] = data.actualMode;

  snapshotU64[SnapshotU64Index.CYCLES] = data.cycles;
  snapshotU64[SnapshotU64Index.VRAM_WRITES] = data.vramWrites;

  snapshotF64[SnapshotF64Index.ELAPSED_MS] = data.elapsedMs;
  snapshotF64[SnapshotF64Index.INSTANT_HZ] = data.instantHz;
  snapshotF64[SnapshotF64Index.AVG_HZ] = data.avgHz;
  snapshotF64[SnapshotF64Index.INSTANT_VRAM_WRITES_PER_SEC] = data.instantVramWritesPerSec;
  snapshotF64[SnapshotF64Index.SEGMENT_AVG_HZ] = data.segmentAvgHz;
  snapshotF64[SnapshotF64Index.ACTIVE_BURST_HZ] = data.activeBurstHz;
  snapshotF64[SnapshotF64Index.ACTIVE_EXEC_MS] = data.activeExecMs;
  snapshotF64[SnapshotF64Index.THROTTLED_SLEEP_MS] = data.throttledSleepMs;
  snapshotF64[SnapshotF64Index.KBD_IDLE_MS] = data.kbdIdleMs;
  snapshotF64[SnapshotF64Index.STATS_EPOCH] = data.statsEpoch;

  // Transition sequence to even so readers observe a stable snapshot.
  addInt32(snapshotI32, SnapshotI32Index.SEQUENCE, 1, isShared);
}

/**
 * Reads a tear-free CPU snapshot using the Seqlock retry loop.
 */
export function readSnapshot(views: {
  readonly snapshotI32: Int32Array;
  readonly snapshotU64: BigUint64Array;
  readonly snapshotF64: Float64Array;
  readonly status: Int32Array;
  readonly isShared: boolean;
}): CpuSnapshot {
  const { snapshotI32, snapshotU64, snapshotF64, status, isShared } = views;

  for (let attempts = 0; attempts < 64; attempts++) {
    const seq1 = loadInt32(snapshotI32, SnapshotI32Index.SEQUENCE, isShared);
    if ((seq1 & 1) !== 0) {
      continue;
    }

    const regA = snapshotI32[SnapshotI32Index.REG_A] ?? 0;
    const regD = snapshotI32[SnapshotI32Index.REG_D] ?? 0;
    const regPc = snapshotI32[SnapshotI32Index.REG_PC] ?? 0;
    const regM = snapshotI32[SnapshotI32Index.REG_M] ?? 0;
    const regMValid = (snapshotI32[SnapshotI32Index.REG_M_VALID] ?? 0) !== 0;
    const currentOpcode = snapshotI32[SnapshotI32Index.CURRENT_OPCODE] ?? 0;
    const actualMode = snapshotI32[SnapshotI32Index.ACTUAL_MODE] ?? 0;

    const cycles = snapshotU64[SnapshotU64Index.CYCLES] ?? 0n;
    const vramWrites = snapshotU64[SnapshotU64Index.VRAM_WRITES] ?? 0n;

    const elapsedMs = snapshotF64[SnapshotF64Index.ELAPSED_MS] ?? 0;
    const instantHz = snapshotF64[SnapshotF64Index.INSTANT_HZ] ?? 0;
    const avgHz = snapshotF64[SnapshotF64Index.AVG_HZ] ?? 0;
    const instantVramWritesPerSec = snapshotF64[SnapshotF64Index.INSTANT_VRAM_WRITES_PER_SEC] ?? 0;
    const segmentAvgHz = snapshotF64[SnapshotF64Index.SEGMENT_AVG_HZ] ?? 0;
    const activeBurstHz = snapshotF64[SnapshotF64Index.ACTIVE_BURST_HZ] ?? 0;
    const activeExecMs = snapshotF64[SnapshotF64Index.ACTIVE_EXEC_MS] ?? 0;
    const throttledSleepMs = snapshotF64[SnapshotF64Index.THROTTLED_SLEEP_MS] ?? 0;
    const kbdIdleMs = snapshotF64[SnapshotF64Index.KBD_IDLE_MS] ?? 0;
    const statsEpoch = Math.trunc(snapshotF64[SnapshotF64Index.STATS_EPOCH] ?? 0);

    const seq2 = loadInt32(snapshotI32, SnapshotI32Index.SEQUENCE, isShared);
    if (seq1 === seq2) {
      return {
        regA,
        regD,
        regPc,
        regM,
        regMValid,
        currentOpcode,
        actualMode,
        cycles,
        vramWrites,
        elapsedMs,
        instantHz,
        avgHz,
        instantVramWritesPerSec,
        segmentAvgHz,
        activeBurstHz,
        activeExecMs,
        throttledSleepMs,
        kbdIdleMs,
        actualRunState: loadInt32(
          status,
          StatusIndex.ACTUAL_RUN_STATE,
          isShared,
        ) as ActualRunStateValue,
        errorCode: (loadInt32(status, StatusIndex.ERROR_CODE, isShared) ||
          ErrorCode.NONE) as ErrorCodeValue,
        errorPc: loadInt32(status, StatusIndex.ERROR_PC, isShared),
        errorAddr: loadInt32(status, StatusIndex.ERROR_ADDR, isShared),
        warningCount: loadInt32(status, StatusIndex.WARNING_COUNT, isShared),
        compiledRomWords: loadInt32(status, StatusIndex.COMPILED_ROM_WORDS, isShared),
        totalRomWords: loadInt32(status, StatusIndex.TOTAL_ROM_WORDS, isShared),
        safepointPollCycles: loadInt32(status, StatusIndex.SAFEPOINT_POLL_CYCLES, isShared),
        hostClockKhz: loadInt32(status, StatusIndex.HOST_CLOCK_KHZ, isShared),
        hostClockFlags: loadInt32(status, StatusIndex.HOST_CLOCK_FLAGS, isShared),
        hostClockRatioMilli: loadInt32(status, StatusIndex.HOST_CLOCK_RATIO_MILLI, isShared),
        hostClockSeq: loadInt32(status, StatusIndex.HOST_CLOCK_SEQ, isShared),
        statsEpoch,
      };
    }
  }

  // Fallback return if writer continuously contended.
  return {
    regA: snapshotI32[SnapshotI32Index.REG_A] ?? 0,
    regD: snapshotI32[SnapshotI32Index.REG_D] ?? 0,
    regPc: snapshotI32[SnapshotI32Index.REG_PC] ?? 0,
    regM: snapshotI32[SnapshotI32Index.REG_M] ?? 0,
    regMValid: (snapshotI32[SnapshotI32Index.REG_M_VALID] ?? 0) !== 0,
    currentOpcode: snapshotI32[SnapshotI32Index.CURRENT_OPCODE] ?? 0,
    actualMode: snapshotI32[SnapshotI32Index.ACTUAL_MODE] ?? 0,
    cycles: snapshotU64[SnapshotU64Index.CYCLES] ?? 0n,
    vramWrites: snapshotU64[SnapshotU64Index.VRAM_WRITES] ?? 0n,
    elapsedMs: snapshotF64[SnapshotF64Index.ELAPSED_MS] ?? 0,
    instantHz: snapshotF64[SnapshotF64Index.INSTANT_HZ] ?? 0,
    avgHz: snapshotF64[SnapshotF64Index.AVG_HZ] ?? 0,
    instantVramWritesPerSec: snapshotF64[SnapshotF64Index.INSTANT_VRAM_WRITES_PER_SEC] ?? 0,
    segmentAvgHz: snapshotF64[SnapshotF64Index.SEGMENT_AVG_HZ] ?? 0,
    activeBurstHz: snapshotF64[SnapshotF64Index.ACTIVE_BURST_HZ] ?? 0,
    activeExecMs: snapshotF64[SnapshotF64Index.ACTIVE_EXEC_MS] ?? 0,
    throttledSleepMs: snapshotF64[SnapshotF64Index.THROTTLED_SLEEP_MS] ?? 0,
    kbdIdleMs: snapshotF64[SnapshotF64Index.KBD_IDLE_MS] ?? 0,
    actualRunState: loadInt32(
      status,
      StatusIndex.ACTUAL_RUN_STATE,
      isShared,
    ) as ActualRunStateValue,
    errorCode: (loadInt32(status, StatusIndex.ERROR_CODE, isShared) ||
      ErrorCode.NONE) as ErrorCodeValue,
    errorPc: loadInt32(status, StatusIndex.ERROR_PC, isShared),
    errorAddr: loadInt32(status, StatusIndex.ERROR_ADDR, isShared),
    warningCount: loadInt32(status, StatusIndex.WARNING_COUNT, isShared),
    compiledRomWords: loadInt32(status, StatusIndex.COMPILED_ROM_WORDS, isShared),
    totalRomWords: loadInt32(status, StatusIndex.TOTAL_ROM_WORDS, isShared),
    safepointPollCycles: loadInt32(status, StatusIndex.SAFEPOINT_POLL_CYCLES, isShared),
    hostClockKhz: loadInt32(status, StatusIndex.HOST_CLOCK_KHZ, isShared),
    hostClockFlags: loadInt32(status, StatusIndex.HOST_CLOCK_FLAGS, isShared),
    hostClockRatioMilli: loadInt32(status, StatusIndex.HOST_CLOCK_RATIO_MILLI, isShared),
    hostClockSeq: loadInt32(status, StatusIndex.HOST_CLOCK_SEQ, isShared),
    statsEpoch: Math.trunc(snapshotF64[SnapshotF64Index.STATS_EPOCH] ?? 0),
  };
}

/** Sentinel returned by `tryPopPasteKey()` when no paste events are queued or streaming. */
export const PASTE_POP_EMPTY = -1;

/** Sentinel returned by `tryPopPasteKey()` when the ring is empty but more chunks are streaming. */
export const PASTE_POP_WAIT_REFILL = -2;

/** Minimal view slice required for SPSC Paste FIFO control operations. */
export interface PasteControlViews {
  readonly input: Int32Array;
  readonly isShared: boolean;
}

/** Minimal view slice required for SPSC Paste FIFO data operations. */
export interface PasteFifoViews extends PasteControlViews {
  readonly pasteFifo: Uint16Array;
}

/**
 * Consumer-only: applies any pending producer `PASTE_CLEAR_WORD` by advancing `PASTE_HEAD`
 * and acknowledging the clear generation. Preserves strict single-writer ownership.
 */
export function syncPasteClear(views: PasteControlViews): void {
  const clearWord = loadInt32(views.input, InputIndex.PASTE_CLEAR_WORD, views.isShared);
  const clearGen = (clearWord >>> 16) & 0xffff;
  const ackGen = loadInt32(views.input, InputIndex.PASTE_ACK_CLEAR_GEN, views.isShared) & 0xffff;
  if (clearGen === ackGen) {
    return;
  }
  const discardUpToTail = clearWord & PASTE_FIFO_MASK;
  storeInt32(views.input, InputIndex.PASTE_HEAD, discardUpToTail, views.isShared);
  storeInt32(views.input, InputIndex.PASTE_ACK_CLEAR_GEN, clearGen, views.isShared);
}

/**
 * Producer-only: enqueues up to available ring capacity from `keys[startIndex...]` into the
 * SPSC Paste FIFO. When `morePendingAfterKeys` is `true` or the slice overflows the ring,
 * `PASTE_STREAMING` is set to `1` before advancing `PASTE_TAIL`; otherwise `PASTE_STREAMING`
 * is cleared to `0` after advancing `PASTE_TAIL`. Returns the number of entries written.
 */
export function enqueuePasteSlice(
  views: PasteFifoViews,
  keys: Uint16Array | readonly number[],
  startIndex = 0,
  morePendingAfterKeys = false,
): number {
  const head = loadInt32(views.input, InputIndex.PASTE_HEAD, views.isShared) & PASTE_FIFO_MASK;
  let tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
  const remaining = Math.max(0, keys.length - startIndex);
  // Leave one slot empty to disambiguate full vs empty.
  const freeSlots = (head - tail - 1 + PASTE_FIFO_CAPACITY) & PASTE_FIFO_MASK;
  const toWrite = Math.min(freeSlots, remaining);
  const hasMore = morePendingAfterKeys || toWrite < remaining;

  if (hasMore) {
    storeInt32(views.input, InputIndex.PASTE_STREAMING, 1, views.isShared);
  }

  for (let i = 0; i < toWrite; i++) {
    views.pasteFifo[tail] = (keys[startIndex + i] ?? 0) & 0xffff;
    tail = (tail + 1) & PASTE_FIFO_MASK;
  }

  if (toWrite > 0) {
    storeInt32(views.input, InputIndex.PASTE_TAIL, tail, views.isShared);
  }

  if (!hasMore) {
    storeInt32(views.input, InputIndex.PASTE_STREAMING, 0, views.isShared);
  }

  if (toWrite > 0 || hasMore) {
    addInt32(views.input, InputIndex.INPUT_EPOCH, 1, views.isShared);
  }
  return toWrite;
}

/**
 * Consumer-only: pops one Hack keycode (`0..65535`) from the SPSC Paste FIFO.
 * Returns `PASTE_POP_WAIT_REFILL` when the ring is temporarily empty while streaming,
 * or `PASTE_POP_EMPTY` when no paste events remain.
 */
export function tryPopPasteKey(views: PasteFifoViews): number {
  syncPasteClear(views);
  const head = loadInt32(views.input, InputIndex.PASTE_HEAD, views.isShared) & PASTE_FIFO_MASK;
  let tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
  if (head === tail) {
    if (loadInt32(views.input, InputIndex.PASTE_STREAMING, views.isShared) !== 0) {
      return PASTE_POP_WAIT_REFILL;
    }
    // Re-read PASTE_TAIL after observing PASTE_STREAMING === 0 to close the final-chunk window.
    tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
    if (head === tail) {
      return PASTE_POP_EMPTY;
    }
  }
  const keycode = (views.pasteFifo[head] ?? 0) & 0xffff;
  const nextHead = (head + 1) & PASTE_FIFO_MASK;
  storeInt32(views.input, InputIndex.PASTE_HEAD, nextHead, views.isShared);
  return keycode;
}

/**
 * Consumer-only: pops one Hack keycode from the SPSC Paste FIFO, or `null` when none is ready.
 */
export function popPasteKey(views: PasteFifoViews): number | null {
  const res = tryPopPasteKey(views);
  return res >= 0 ? res : null;
}

/**
 * Producer-only: clears pending entries in the SPSC Paste FIFO without touching consumer-owned
 * `PASTE_HEAD`. Records a new generation and current `PASTE_TAIL` in `PASTE_CLEAR_WORD`.
 */
export function clearPasteFifo(views: PasteControlViews): void {
  storeInt32(views.input, InputIndex.PASTE_STREAMING, 0, views.isShared);
  const tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
  const prevClear = loadInt32(views.input, InputIndex.PASTE_CLEAR_WORD, views.isShared);
  const nextGen = ((prevClear >>> 16) + 1) & 0xffff;
  storeInt32(views.input, InputIndex.PASTE_CLEAR_WORD, (nextGen << 16) | tail | 0, views.isShared);
  addInt32(views.input, InputIndex.INPUT_EPOCH, 1, views.isShared);
}

/**
 * Returns `true` if the producer still has overflow paste chunks to stream beyond `PASTE_TAIL`.
 */
export function isPasteStreaming(views: PasteControlViews): boolean {
  return loadInt32(views.input, InputIndex.PASTE_STREAMING, views.isShared) !== 0;
}

/**
 * Returns the number of queued key events currently sitting in the SPSC Paste FIFO ring.
 * Uses strict `head`-before-`tail` loads and accounts for unacknowledged producer clears.
 */
export function getPasteQueueCount(views: PasteControlViews): number {
  for (let attempt = 0; attempt < 2; attempt++) {
    const ackGen = loadInt32(views.input, InputIndex.PASTE_ACK_CLEAR_GEN, views.isShared) & 0xffff;
    const head = loadInt32(views.input, InputIndex.PASTE_HEAD, views.isShared) & PASTE_FIFO_MASK;
    const clearWord = loadInt32(views.input, InputIndex.PASTE_CLEAR_WORD, views.isShared);
    const tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
    const clearGen = (clearWord >>> 16) & 0xffff;
    if (clearGen === ackGen) {
      return (tail - head + PASTE_FIFO_CAPACITY) & PASTE_FIFO_MASK;
    }
    const ackGenAfter =
      loadInt32(views.input, InputIndex.PASTE_ACK_CLEAR_GEN, views.isShared) & 0xffff;
    if (ackGenAfter !== clearGen) {
      const discardUpToTail = clearWord & PASTE_FIFO_MASK;
      return (tail - discardUpToTail + PASTE_FIFO_CAPACITY) & PASTE_FIFO_MASK;
    }
  }
  const clearWord = loadInt32(views.input, InputIndex.PASTE_CLEAR_WORD, views.isShared);
  const tail = loadInt32(views.input, InputIndex.PASTE_TAIL, views.isShared) & PASTE_FIFO_MASK;
  const discardUpToTail = clearWord & PASTE_FIFO_MASK;
  return (tail - discardUpToTail + PASTE_FIFO_CAPACITY) & PASTE_FIFO_MASK;
}

/**
 * Returns `true` while the SPSC Paste FIFO holds queued entries or overflow chunks are streaming.
 * Uses a Dekker re-check to close the producer's `PASTE_TAIL` -> `PASTE_STREAMING = 0` window.
 */
export function isPasteActive(views: PasteControlViews): boolean {
  if (getPasteQueueCount(views) > 0) {
    return true;
  }
  if (isPasteStreaming(views)) {
    return true;
  }
  return getPasteQueueCount(views) > 0;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/**
 * Writes a UTF-8 JSON plugin configuration string into the shared-memory plugin mailbox.
 * Returns `false` if the serialized payload exceeds `PLUGIN_CONFIG_MAX_BYTES`.
 */
export function writePluginConfigJson(
  views: {
    readonly pluginConfigHeader: Int32Array;
    readonly pluginConfigBytes: Uint8Array;
    readonly isShared: boolean;
  },
  json: string,
): boolean {
  const encoded = textEncoder.encode(json);
  if (encoded.byteLength > PLUGIN_CONFIG_MAX_BYTES) {
    return false;
  }
  views.pluginConfigBytes.set(encoded, 0);
  storeInt32(views.pluginConfigHeader, 0, encoded.byteLength, views.isShared);
  return true;
}

/**
 * Reads and decodes the UTF-8 JSON plugin configuration string from the shared-memory mailbox.
 * Copies out of `SharedArrayBuffer` before calling `TextDecoder.decode()` per Web API rules.
 */
export function readPluginConfigJson(views: {
  readonly pluginConfigHeader: Int32Array;
  readonly pluginConfigBytes: Uint8Array;
  readonly isShared: boolean;
}): string | null {
  const byteLen = loadInt32(views.pluginConfigHeader, 0, views.isShared);
  if (byteLen <= 0 || byteLen > PLUGIN_CONFIG_MAX_BYTES) {
    return null;
  }
  const copy = new Uint8Array(byteLen);
  copy.set(views.pluginConfigBytes.subarray(0, byteLen));
  return textDecoder.decode(copy);
}
