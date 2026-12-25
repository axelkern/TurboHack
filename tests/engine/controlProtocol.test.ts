/**
 * Purpose: Unit tests for Seqlock snapshots, epoch command issuance, and SPSC Paste FIFO.
 */

import { describe, expect, it } from 'vitest';
import {
  clearPasteFifo,
  enqueuePasteSlice,
  getPasteQueueCount,
  isPasteActive,
  isPasteStreaming,
  issueCommand,
  PASTE_POP_EMPTY,
  PASTE_POP_WAIT_REFILL,
  popPasteKey,
  publishSnapshot,
  readSnapshot,
  syncPasteClear,
  tryPopPasteKey,
  wakeCpuIfSleeping,
} from '../../src/engine/memory/controlProtocol.js';
import {
  ActualRunState,
  attachMemoryViews,
  CommandType,
  createSharedMemory,
  CtrlIndex,
  HostClockFlag,
  InputIndex,
  PASTE_FIFO_CAPACITY,
  StatusIndex,
} from '../../src/engine/memory/memoryLayout.js';

describe('controlProtocol', () => {
  it('publishes and reads consistent Seqlock snapshots', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.status[StatusIndex.ACTUAL_RUN_STATE] = ActualRunState.RUNNING;
    views.status[StatusIndex.TOTAL_ROM_WORDS] = 1234;
    views.status[StatusIndex.SAFEPOINT_POLL_CYCLES] = 262_144;
    views.status[StatusIndex.HOST_CLOCK_KHZ] = 3_550_000;
    views.status[StatusIndex.HOST_CLOCK_FLAGS] = HostClockFlag.VALID;
    views.status[StatusIndex.HOST_CLOCK_RATIO_MILLI] = 970;
    views.status[StatusIndex.HOST_CLOCK_SEQ] = 7;

    publishSnapshot(views, {
      regA: -42,
      regD: 1337,
      regPc: 512,
      regM: 99,
      regMValid: true,
      currentOpcode: 0xe308,
      actualMode: 0,
      cycles: 9876543210n,
      vramWrites: 4096n,
      elapsedMs: 123.45,
      instantHz: 45_000_000,
      avgHz: 80_000_000,
      instantVramWritesPerSec: 163_840,
      segmentAvgHz: 60_000_000,
      activeBurstHz: 1_250_000_000,
      activeExecMs: 100.5,
      throttledSleepMs: 22.95,
      kbdIdleMs: 500.0,
      statsEpoch: 3,
    });

    const snap = readSnapshot(views);
    expect(snap.regA).toBe(-42);
    expect(snap.regD).toBe(1337);
    expect(snap.regPc).toBe(512);
    expect(snap.regM).toBe(99);
    expect(snap.regMValid).toBe(true);
    expect(snap.currentOpcode).toBe(0xe308);
    expect(snap.cycles).toBe(9876543210n);
    expect(snap.vramWrites).toBe(4096n);
    expect(snap.elapsedMs).toBeCloseTo(123.45);
    expect(snap.instantVramWritesPerSec).toBeCloseTo(163_840);
    expect(snap.segmentAvgHz).toBeCloseTo(60_000_000);
    expect(snap.activeBurstHz).toBeCloseTo(1_250_000_000);
    expect(snap.activeExecMs).toBeCloseTo(100.5);
    expect(snap.throttledSleepMs).toBeCloseTo(22.95);
    expect(snap.kbdIdleMs).toBeCloseTo(500.0);
    expect(snap.totalRomWords).toBe(1234);
    expect(snap.safepointPollCycles).toBe(262_144);
    expect(snap.hostClockKhz).toBe(3_550_000);
    expect(snap.hostClockFlags).toBe(HostClockFlag.VALID);
    expect(snap.hostClockRatioMilli).toBe(970);
    expect(snap.hostClockSeq).toBe(7);
    expect(snap.statsEpoch).toBe(3);

    // Mutating the legacy StatusIndex.STATS_EPOCH slot out-of-band must not affect Seqlock reads.
    views.status[StatusIndex.STATS_EPOCH] = 999;
    expect(readSnapshot(views).statsEpoch).toBe(3);

    publishSnapshot(views, {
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
      statsEpoch: 4,
    });
    expect(readSnapshot(views).statsEpoch).toBe(4);
  });

  it('increments monotonic epochs when issuing commands', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    const e1 = issueCommand(views, CommandType.RESUME, 10, 20, 30);
    expect(e1).toBe(1);
    expect(views.ctrl[CtrlIndex.COMMAND_TYPE]).toBe(CommandType.RESUME);
    expect(views.ctrl[CtrlIndex.CMD_ARG0]).toBe(10);
    expect(views.ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH]).toBe(1);

    const e2 = issueCommand(views, CommandType.PAUSE);
    expect(e2).toBe(2);
    expect(views.ctrl[CtrlIndex.COMMAND_TYPE]).toBe(CommandType.PAUSE);
  });

  it('handles SPSC Paste FIFO wraparound, chunking, and clear', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    const payload = new Uint16Array(PASTE_FIFO_CAPACITY + 500);
    for (let i = 0; i < payload.length; i++) {
      payload[i] = (i % 90) + 32;
    }

    const written1 = enqueuePasteSlice(views, payload, 0);
    expect(written1).toBe(PASTE_FIFO_CAPACITY - 1);
    expect(isPasteStreaming(views)).toBe(true);
    expect(getPasteQueueCount(views)).toBe(PASTE_FIFO_CAPACITY - 1);
    expect(isPasteActive(views)).toBe(true);

    for (let i = 0; i < 600; i++) {
      expect(popPasteKey(views)).toBe(payload[i]);
    }
    expect(isPasteStreaming(views)).toBe(true);
    expect(getPasteQueueCount(views)).toBe(PASTE_FIFO_CAPACITY - 1 - 600);
    expect(isPasteActive(views)).toBe(true);

    const written2 = enqueuePasteSlice(views, payload, written1);
    expect(written1 + written2).toBe(payload.length);
    expect(isPasteStreaming(views)).toBe(false);
    expect(getPasteQueueCount(views)).toBe(payload.length - 600);

    for (let i = 600; i < payload.length; i++) {
      expect(popPasteKey(views)).toBe(payload[i]);
    }
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_EMPTY);
    expect(popPasteKey(views)).toBeNull();
    expect(getPasteQueueCount(views)).toBe(0);
    expect(isPasteActive(views)).toBe(false);

    enqueuePasteSlice(views, [65, 0, 66], 0);
    expect(getPasteQueueCount(views)).toBe(3);
    expect(isPasteActive(views)).toBe(true);
    const headBeforeClear = views.input[InputIndex.PASTE_HEAD];
    clearPasteFifo(views);
    // Strict single-writer ownership: producer must never mutate consumer-owned PASTE_HEAD.
    expect(views.input[InputIndex.PASTE_HEAD]).toBe(headBeforeClear);
    expect(getPasteQueueCount(views)).toBe(0);
    expect(isPasteActive(views)).toBe(false);
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_EMPTY);
    expect(views.input[InputIndex.PASTE_HEAD]).toBe(views.input[InputIndex.PASTE_TAIL]);
  });

  it('signals PASTE_POP_WAIT_REFILL while streaming and delivers all keys in order', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    enqueuePasteSlice(views, [65, 66], 0, true);
    expect(isPasteStreaming(views)).toBe(true);
    expect(tryPopPasteKey(views)).toBe(65);
    expect(tryPopPasteKey(views)).toBe(66);
    expect(getPasteQueueCount(views)).toBe(0);
    expect(isPasteActive(views)).toBe(true);
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_WAIT_REFILL);

    enqueuePasteSlice(views, [67], 0, false);
    expect(isPasteStreaming(views)).toBe(false);
    expect(isPasteActive(views)).toBe(true);
    expect(tryPopPasteKey(views)).toBe(67);
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_EMPTY);
    expect(isPasteActive(views)).toBe(false);
  });

  it('never replays canceled keys when clearPasteFifo is followed immediately by a new paste', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    enqueuePasteSlice(views, [10, 11, 12, 13], 0);
    // Simulate consumer popping one key in flight before producer clears.
    expect(tryPopPasteKey(views)).toBe(10);

    clearPasteFifo(views);
    expect(getPasteQueueCount(views)).toBe(0);
    expect(isPasteActive(views)).toBe(false);

    enqueuePasteSlice(views, [90, 91], 0);
    expect(getPasteQueueCount(views)).toBe(2);
    expect(isPasteActive(views)).toBe(true);

    // Consumer syncs clear generation first, discarding 11, 12, 13 and delivering only 90, 91.
    expect(tryPopPasteKey(views)).toBe(90);
    expect(tryPopPasteKey(views)).toBe(91);
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_EMPTY);
    expect(isPasteActive(views)).toBe(false);
  });

  it('keeps PASTE_STREAMING set when clearing a full ring and immediately restarting paste', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    const oldPayload = new Uint16Array(PASTE_FIFO_CAPACITY - 1);
    oldPayload.fill(65);
    expect(enqueuePasteSlice(views, oldPayload, 0)).toBe(PASTE_FIFO_CAPACITY - 1);

    clearPasteFifo(views);
    expect(getPasteQueueCount(views)).toBe(0);

    const newPayload = new Uint16Array([70, 71, 72]);
    // Ring is physically full until consumer acknowledges clearGen.
    expect(enqueuePasteSlice(views, newPayload, 0)).toBe(0);
    expect(isPasteStreaming(views)).toBe(true);
    expect(isPasteActive(views)).toBe(true);

    syncPasteClear(views);
    expect(enqueuePasteSlice(views, newPayload, 0)).toBe(3);
    expect(isPasteStreaming(views)).toBe(false);
    expect(tryPopPasteKey(views)).toBe(70);
    expect(tryPopPasteKey(views)).toBe(71);
    expect(tryPopPasteKey(views)).toBe(72);
    expect(tryPopPasteKey(views)).toBe(PASTE_POP_EMPTY);
  });

  it('wakes CPU worker cleanly from HALTED and WAITING_KBD as well as PAUSED', () => {
    const alloc = createSharedMemory(true);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    const prevWake = views.ctrl[CtrlIndex.WAKE_EPOCH] ?? 0;

    views.status[StatusIndex.ACTUAL_RUN_STATE] = ActualRunState.HALTED;
    wakeCpuIfSleeping(views);
    expect(views.ctrl[CtrlIndex.WAKE_EPOCH]).toBe(prevWake + 1);

    views.status[StatusIndex.ACTUAL_RUN_STATE] = ActualRunState.WAITING_KBD;
    wakeCpuIfSleeping(views);
    expect(views.ctrl[CtrlIndex.WAKE_EPOCH]).toBe(prevWake + 2);
  });
});
