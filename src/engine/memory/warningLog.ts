/**
 * Purpose: Lock-free bounded warning log stored in shared emulator memory (`0x57000..0x57410`),
 * deduplicating `(errorCode, pc)` fault sites up to 64 unique entries with overflow counting,
 * plus human-readable fault and warning formatting helpers.
 * Public API: WarningLogEntry, WarningLogSnapshot, EMPTY_WARNING_LOG, formatErrorCodeName(),
 * formatFaultMessage(), formatWarningEntry(), clearWarningLog(), recordWarningEvent(), readWarningLog().
 * Usage: recordWarningEvent(views, ErrorCode.ILLEGAL_RAM_READ, pc, addr); const snap = readWarningLog(views);
 */

import { addInt32, loadInt32, storeInt32 } from './controlProtocol.js';
import {
  ErrorCode,
  WARNING_LOG_MAX_ENTRIES,
  WARNING_LOG_STRIDE,
  WarningLogHeaderIndex,
  type ErrorCodeValue,
} from './memoryLayout.js';

/** Single deduplicated `(code, pc)` warning entry with sample address and hit count. */
export interface WarningLogEntry {
  readonly code: ErrorCodeValue;
  readonly pc: number;
  readonly addr: number;
  readonly count: number;
}

/** Snapshot of the bounded warning log read from shared or fallback memory. */
export interface WarningLogSnapshot {
  readonly entries: readonly WarningLogEntry[];
  readonly overflowCount: number;
  readonly sequence: number;
}

/** Empty warning log snapshot reused before any warnings occur. */
export const EMPTY_WARNING_LOG: WarningLogSnapshot = {
  entries: [],
  overflowCount: 0,
  sequence: 0,
};

interface WarningLogViews {
  readonly warningLogHeader: Int32Array;
  readonly warningLogEntries: Int32Array;
  readonly isShared: boolean;
}

/** Returns the human-readable identifier for a Hack fault/warning `ErrorCodeValue`. */
export function formatErrorCodeName(code: ErrorCodeValue): string {
  switch (code) {
    case ErrorCode.ILLEGAL_RAM_READ:
      return 'ILLEGAL_RAM_READ';
    case ErrorCode.ILLEGAL_RAM_WRITE:
      return 'ILLEGAL_RAM_WRITE';
    case ErrorCode.ILLEGAL_PC:
      return 'ILLEGAL_PC';
    case ErrorCode.ILLEGAL_OPCODE:
      return 'ILLEGAL_OPCODE';
    case ErrorCode.NONE:
    default:
      return 'NONE';
  }
}

/** Formats a fault or warning event into a concise human-readable diagnostic message. */
export function formatFaultMessage(code: ErrorCodeValue, pc: number, addr: number): string {
  if (code === ErrorCode.ILLEGAL_PC) {
    if ((addr & 0x8000) !== 0) {
      const target = addr & 0xffff;
      const hex = target.toString(16).toUpperCase().padStart(4, '0');
      return `ILLEGAL_PC @ PC ${pc} (jump target ${target} / 0x${hex})`;
    }
    return `ILLEGAL_PC @ PC ${pc}`;
  }
  if (code === ErrorCode.ILLEGAL_OPCODE) {
    const hex = (addr & 0xffff).toString(16).toUpperCase().padStart(4, '0');
    return `ILLEGAL_OPCODE @ PC ${pc} (opcode 0x${hex})`;
  }
  return `${formatErrorCodeName(code)} @ PC ${pc} (addr ${addr})`;
}

/** Formats a deduplicated warning log entry with its hit count. */
export function formatWarningEntry(entry: WarningLogEntry): string {
  return `${formatFaultMessage(entry.code, entry.pc, entry.addr)} ×${entry.count}`;
}

/** Clears all recorded warning entries and advances the log sequence counter. */
export function clearWarningLog(views: WarningLogViews): void {
  const { warningLogHeader, warningLogEntries, isShared } = views;
  storeInt32(warningLogHeader, WarningLogHeaderIndex.UNIQUE_COUNT, 0, isShared);
  storeInt32(warningLogHeader, WarningLogHeaderIndex.OVERFLOW_COUNT, 0, isShared);
  warningLogEntries.fill(0);
  addInt32(warningLogHeader, WarningLogHeaderIndex.SEQUENCE, 1, isShared);
}

/**
 * Records a warning event into the bounded 64-site table, deduplicating by `(code, pc)`.
 * Excess distinct sites increment the overflow counter without allocating or blocking.
 */
export function recordWarningEvent(
  views: WarningLogViews,
  code: ErrorCodeValue,
  pc: number,
  addr: number,
  countDelta = 1,
): void {
  const delta = Math.max(1, countDelta | 0);
  const { warningLogHeader, warningLogEntries, isShared } = views;
  const uniqueCount = Math.max(
    0,
    Math.min(
      WARNING_LOG_MAX_ENTRIES,
      loadInt32(warningLogHeader, WarningLogHeaderIndex.UNIQUE_COUNT, isShared),
    ),
  );
  const normPc = pc | 0;
  const normAddr = addr | 0;

  for (let i = 0; i < uniqueCount; i++) {
    const base = i * WARNING_LOG_STRIDE;
    if ((warningLogEntries[base] ?? 0) === code && (warningLogEntries[base + 1] ?? 0) === normPc) {
      const prev = warningLogEntries[base + 3] ?? 0;
      const next = prev >= 0x7fffffff - delta ? 0x7fffffff : prev + delta;
      warningLogEntries[base + 3] = next;
      addInt32(warningLogHeader, WarningLogHeaderIndex.SEQUENCE, 1, isShared);
      return;
    }
  }

  if (uniqueCount < WARNING_LOG_MAX_ENTRIES) {
    const base = uniqueCount * WARNING_LOG_STRIDE;
    warningLogEntries[base] = code;
    warningLogEntries[base + 1] = normPc;
    warningLogEntries[base + 2] = normAddr;
    warningLogEntries[base + 3] = delta;
    storeInt32(warningLogHeader, WarningLogHeaderIndex.UNIQUE_COUNT, uniqueCount + 1, isShared);
  } else {
    const prevOverflow = loadInt32(
      warningLogHeader,
      WarningLogHeaderIndex.OVERFLOW_COUNT,
      isShared,
    );
    const nextOverflow = prevOverflow >= 0x7fffffff - delta ? 0x7fffffff : prevOverflow + delta;
    storeInt32(warningLogHeader, WarningLogHeaderIndex.OVERFLOW_COUNT, nextOverflow, isShared);
  }

  addInt32(warningLogHeader, WarningLogHeaderIndex.SEQUENCE, 1, isShared);
}

/** Reads a snapshot copy of the bounded warning log entries and header counters. */
export function readWarningLog(views: WarningLogViews): WarningLogSnapshot {
  const { warningLogHeader, warningLogEntries, isShared } = views;
  const uniqueCount = Math.max(
    0,
    Math.min(
      WARNING_LOG_MAX_ENTRIES,
      loadInt32(warningLogHeader, WarningLogHeaderIndex.UNIQUE_COUNT, isShared),
    ),
  );
  const overflowCount = Math.max(
    0,
    loadInt32(warningLogHeader, WarningLogHeaderIndex.OVERFLOW_COUNT, isShared),
  );
  const sequence = loadInt32(warningLogHeader, WarningLogHeaderIndex.SEQUENCE, isShared);

  const entries: WarningLogEntry[] = [];
  for (let i = 0; i < uniqueCount; i++) {
    const base = i * WARNING_LOG_STRIDE;
    entries.push({
      code: (warningLogEntries[base] ?? 0) as ErrorCodeValue,
      pc: warningLogEntries[base + 1] ?? 0,
      addr: warningLogEntries[base + 2] ?? 0,
      count: warningLogEntries[base + 3] ?? 0,
    });
  }

  return { entries, overflowCount, sequence };
}
