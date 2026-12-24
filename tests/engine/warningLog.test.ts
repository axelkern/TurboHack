/**
 * Purpose: Unit tests for the bounded shared-memory warning log (`src/engine/memory/warningLog.ts`),
 * verifying deduplication, 64-entry cap with overflow tracking, clear/sequence advancement, and
 * human-readable fault/warning formatting.
 */

import { describe, expect, it } from 'vitest';
import {
  attachMemoryViews,
  createSharedMemory,
  ErrorCode,
  WARNING_LOG_MAX_ENTRIES,
} from '../../src/engine/memory/memoryLayout.js';
import {
  clearWarningLog,
  formatErrorCodeName,
  formatFaultMessage,
  formatWarningEntry,
  readWarningLog,
  recordWarningEvent,
} from '../../src/engine/memory/warningLog.js';

describe('warningLog', () => {
  it('formats error codes, fault messages, and warning entries cleanly', () => {
    expect(formatErrorCodeName(ErrorCode.NONE)).toBe('NONE');
    expect(formatErrorCodeName(ErrorCode.ILLEGAL_RAM_READ)).toBe('ILLEGAL_RAM_READ');
    expect(formatErrorCodeName(ErrorCode.ILLEGAL_RAM_WRITE)).toBe('ILLEGAL_RAM_WRITE');
    expect(formatErrorCodeName(ErrorCode.ILLEGAL_PC)).toBe('ILLEGAL_PC');
    expect(formatErrorCodeName(ErrorCode.ILLEGAL_OPCODE)).toBe('ILLEGAL_OPCODE');

    expect(formatFaultMessage(ErrorCode.ILLEGAL_PC, 32765, 32765)).toBe('ILLEGAL_PC @ PC 32765');
    expect(formatFaultMessage(ErrorCode.ILLEGAL_PC, 120, 0x8064)).toBe(
      'ILLEGAL_PC @ PC 120 (jump target 32868 / 0x8064)',
    );
    expect(formatFaultMessage(ErrorCode.ILLEGAL_OPCODE, 42, 0xe050)).toBe(
      'ILLEGAL_OPCODE @ PC 42 (opcode 0xE050)',
    );
    expect(formatFaultMessage(ErrorCode.ILLEGAL_RAM_READ, 10, 24577)).toBe(
      'ILLEGAL_RAM_READ @ PC 10 (addr 24577)',
    );
    expect(
      formatWarningEntry({
        code: ErrorCode.ILLEGAL_RAM_WRITE,
        pc: 20,
        addr: 24576,
        count: 7,
      }),
    ).toBe('ILLEGAL_RAM_WRITE @ PC 20 (addr 24576) ×7');
  });

  it('deduplicates by (code, pc), caps at 64 unique sites, tracks overflow, and clears cleanly', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);

    expect(readWarningLog(views)).toEqual({ entries: [], overflowCount: 0, sequence: 0 });

    recordWarningEvent(views, ErrorCode.ILLEGAL_RAM_READ, 12, 24577);
    recordWarningEvent(views, ErrorCode.ILLEGAL_RAM_READ, 12, -1);
    recordWarningEvent(views, ErrorCode.ILLEGAL_RAM_WRITE, 12, 24576, 3);

    const firstSnap = readWarningLog(views);
    expect(firstSnap.entries).toEqual([
      { code: ErrorCode.ILLEGAL_RAM_READ, pc: 12, addr: 24577, count: 2 },
      { code: ErrorCode.ILLEGAL_RAM_WRITE, pc: 12, addr: 24576, count: 3 },
    ]);
    expect(firstSnap.overflowCount).toBe(0);
    expect(firstSnap.sequence).toBe(3);

    // Fill remaining slots up to WARNING_LOG_MAX_ENTRIES (64) and add overflow hits.
    for (let i = 2; i < WARNING_LOG_MAX_ENTRIES; i++) {
      recordWarningEvent(views, ErrorCode.ILLEGAL_PC, 32700 + i, 32700 + i);
    }
    recordWarningEvent(views, ErrorCode.ILLEGAL_OPCODE, 999, 0xe050);
    recordWarningEvent(views, ErrorCode.ILLEGAL_OPCODE, 1000, 0xe051, 4);
    // Existing entry still increments without counting as overflow.
    recordWarningEvent(views, ErrorCode.ILLEGAL_RAM_READ, 12, 24577);

    const fullSnap = readWarningLog(views);
    expect(fullSnap.entries.length).toBe(WARNING_LOG_MAX_ENTRIES);
    expect(fullSnap.entries[0]?.count).toBe(3);
    expect(fullSnap.overflowCount).toBe(5);
    expect(fullSnap.sequence).toBeGreaterThan(firstSnap.sequence);

    const seqBeforeClear = fullSnap.sequence;
    clearWarningLog(views);
    const cleared = readWarningLog(views);
    expect(cleared.entries).toEqual([]);
    expect(cleared.overflowCount).toBe(0);
    expect(cleared.sequence).toBeGreaterThan(seqBeforeClear);
  });
});
