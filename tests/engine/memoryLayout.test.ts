/**
 * Purpose: Unit tests verifying SharedMemoryLayout allocation, byte-offset non-overlap,
 * typed-array alignments, and fallback ArrayBuffer support.
 */

import { describe, expect, it } from 'vitest';
import {
  attachMemoryViews,
  createSharedMemory,
  CTRL_F64_OFFSET,
  CTRL_OFFSET,
  HIT_COUNTERS_OFFSET,
  INITIAL_MEMORY_BYTES,
  INPUT_OFFSET,
  JIT_LOG_ENTRIES_OFFSET,
  JIT_LOG_HEADER_OFFSET,
  KBD_WORD_OFFSET,
  PASTE_FIFO_OFFSET,
  RAM_OFFSET,
  ROM_OFFSET,
  SNAPSHOT_F64_OFFSET,
  SNAPSHOT_OFFSET,
  SNAPSHOT_U64_OFFSET,
  STATUS_OFFSET,
  VRAM_OFFSET,
  WARNING_LOG_ENTRIES_OFFSET,
  WARNING_LOG_HEADER_OFFSET,
  WARNING_LOG_MAX_ENTRIES,
  WARNING_LOG_STRIDE,
} from '../../src/engine/memory/memoryLayout.js';

describe('memoryLayout', () => {
  it('allocates at least 448 KiB and maps non-overlapping aligned regions', () => {
    const alloc = createSharedMemory(true);
    expect(alloc.buffer.byteLength).toBe(INITIAL_MEMORY_BYTES);
    expect(alloc.buffer.byteLength).toBe(458752);

    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    expect(views.ctrl.byteOffset).toBe(CTRL_OFFSET);
    expect(views.ctrlF64.byteOffset).toBe(CTRL_F64_OFFSET);
    expect(views.status.byteOffset).toBe(STATUS_OFFSET);
    expect(views.input.byteOffset).toBe(INPUT_OFFSET);
    expect(views.snapshotI32.byteOffset).toBe(SNAPSHOT_OFFSET);
    expect(views.snapshotU64.byteOffset).toBe(SNAPSHOT_U64_OFFSET);
    expect(views.snapshotF64.byteOffset).toBe(SNAPSHOT_F64_OFFSET);
    expect(views.snapshotF64.length).toBe(10);
    expect(views.snapshotF64.byteOffset + views.snapshotF64.byteLength).toBeLessThanOrEqual(
      0x00280,
    );
    expect(views.pasteFifo.byteOffset).toBe(PASTE_FIFO_OFFSET);
    expect(views.ram.byteOffset).toBe(RAM_OFFSET);
    expect(views.vramU8.byteOffset).toBe(VRAM_OFFSET);
    expect(views.rom.byteOffset).toBe(ROM_OFFSET);
    expect(views.hitCounters.byteOffset).toBe(HIT_COUNTERS_OFFSET);
    expect(views.warningLogHeader.byteOffset).toBe(WARNING_LOG_HEADER_OFFSET);
    expect(views.warningLogEntries.byteOffset).toBe(WARNING_LOG_ENTRIES_OFFSET);
    expect(views.warningLogEntries.length).toBe(WARNING_LOG_MAX_ENTRIES * WARNING_LOG_STRIDE);
    expect(views.warningLogEntries.byteOffset + views.warningLogEntries.byteLength).toBeLessThan(
      JIT_LOG_HEADER_OFFSET,
    );
    expect(views.jitLogHeader.byteOffset).toBe(JIT_LOG_HEADER_OFFSET);
    expect(views.jitLogEntries.byteOffset).toBe(JIT_LOG_ENTRIES_OFFSET);
    expect(views.jitLogEntries.byteOffset + views.jitLogEntries.byteLength).toBe(PASTE_FIFO_OFFSET);
    expect(views.pasteFifo.length).toBe(32768);
    expect(views.pasteFifo.byteOffset + views.pasteFifo.byteLength).toBe(INITIAL_MEMORY_BYTES);

    // 8-byte alignment for Float64 & BigUint64.
    expect(CTRL_F64_OFFSET % 8).toBe(0);
    expect(SNAPSHOT_U64_OFFSET % 8).toBe(0);
    expect(SNAPSHOT_F64_OFFSET % 8).toBe(0);

    // Writing to RAM[16384] must reflect immediately in vramU8 & vramU32.
    views.ram[16384] = 0x1234;
    expect(views.vramU8[0]).toBe(0x34);
    expect(views.vramU8[1]).toBe(0x12);

    // Writing to RAM[24576] sits at KBD_WORD_OFFSET without overlapping ROM.
    views.ram[KBD_WORD_OFFSET] = 131;
    expect(views.rom[0]).toBe(0);
  });

  it('supports unshared fallback explicitly using unshared WebAssembly.Memory when available', () => {
    const alloc = createSharedMemory(false);
    expect(alloc.isShared).toBe(false);
    expect(alloc.buffer).toBeInstanceOf(ArrayBuffer);
    if (typeof WebAssembly !== 'undefined') {
      expect(alloc.wasmMemory).toBeInstanceOf(WebAssembly.Memory);
      expect(alloc.wasmMemory?.buffer).toBe(alloc.buffer);
    } else {
      expect(alloc.wasmMemory).toBeNull();
    }
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    expect(views.isShared).toBe(false);
  });
});
