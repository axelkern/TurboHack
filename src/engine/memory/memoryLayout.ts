/**
 * Purpose: Defines the unified 448 KiB WebAssembly.Memory / SharedArrayBuffer layout,
 * cache-line-aligned offsets, control enums, and typed-array views shared across threads.
 * Public API: createSharedMemory(), attachMemoryViews(), memory layout & control constants.
 * Usage: const alloc = createSharedMemory(true); const views = attachMemoryViews(alloc.buffer, alloc.isShared);
 */

import {
  HACK_KBD_ADDR,
  HACK_MAX_ROM_WORDS,
  HACK_VRAM_START,
  HACK_VRAM_WORDS,
} from '../../platforms/hack/isa.js';

export const WASM_PAGE_BYTES = 65536;
export const INITIAL_WASM_PAGES = 7;
export const MAX_WASM_PAGES = 16;
export const INITIAL_MEMORY_BYTES = INITIAL_WASM_PAGES * WASM_PAGE_BYTES; // 458,752 bytes (0x70000)

// Cache-line-padded control & communication regions (128-byte boundaries).
export const CTRL_OFFSET = 0x00000;
export const CTRL_INT32_LEN = 32;
export const CTRL_F64_OFFSET = 0x00040;
export const CTRL_F64_LEN = 2;

export const STATUS_OFFSET = 0x00080;
export const STATUS_INT32_LEN = 32;

export const INPUT_OFFSET = 0x00100;
export const INPUT_INT32_LEN = 32;

export const SNAPSHOT_OFFSET = 0x00180;
export const SNAPSHOT_I32_LEN = 8;
export const SNAPSHOT_U64_OFFSET = 0x001a0;
export const SNAPSHOT_U64_LEN = 2;
export const SNAPSHOT_F64_OFFSET = 0x001b0;
export const SNAPSHOT_F64_LEN = 10;

export const PASTE_FIFO_OFFSET = 0x60000;
export const PASTE_FIFO_CAPACITY = 32768;
export const PASTE_FIFO_MASK = PASTE_FIFO_CAPACITY - 1;

// Reserved plugin configuration mailbox inside `0x00400..0x00FFF` (Host -> CPU).
export const PLUGIN_CONFIG_OFFSET = 0x00400;
export const PLUGIN_CONFIG_HEADER_LEN = 1;
export const PLUGIN_CONFIG_BYTES_OFFSET = 0x00404;
export const PLUGIN_CONFIG_MAX_BYTES = 2044;

// Hack memory & execution tables (4 KiB aligned).
export const RAM_OFFSET = 0x01000;
export const RAM_PADDED_WORDS = 65536;
export const VRAM_WORD_OFFSET = HACK_VRAM_START;
export const VRAM_OFFSET = RAM_OFFSET + VRAM_WORD_OFFSET * 2; // 0x09000
export const VRAM_WORDS = HACK_VRAM_WORDS;
export const VRAM_BYTES = VRAM_WORDS * 2; // 16,384 bytes
export const VRAM_U32_WORDS = VRAM_BYTES / 4; // 4,096 uint32 words
export const KBD_WORD_OFFSET = HACK_KBD_ADDR;
export const KBD_OFFSET = RAM_OFFSET + KBD_WORD_OFFSET * 2; // 0x0D000

export const ROM_OFFSET = 0x21000;
export const MAX_ROM_WORDS = HACK_MAX_ROM_WORDS;

export const HIT_COUNTERS_OFFSET = 0x31000;
export const HIT_COUNTERS_WORDS = HACK_MAX_ROM_WORDS;

export const WASM_SCRATCH_OFFSET = 0x51000;
export const WASM_SCRATCH_VRAM_WRITES = WASM_SCRATCH_OFFSET + 0;
export const WASM_SCRATCH_FAST_HALT = WASM_SCRATCH_OFFSET + 4;
export const WASM_SCRATCH_SOURCE_PC = WASM_SCRATCH_OFFSET + 8;
export const WASM_SCRATCH_A = WASM_SCRATCH_OFFSET + 12;
export const WASM_SCRATCH_D = WASM_SCRATCH_OFFSET + 16;
export const WASM_SCRATCH_BUDGET = WASM_SCRATCH_OFFSET + 20;
export const WASM_SCRATCH_FAULT_CODE = WASM_SCRATCH_OFFSET + 24;
export const WASM_SCRATCH_FAULT_ADDR = WASM_SCRATCH_OFFSET + 28;
export const WASM_SCRATCH_WARNINGS = WASM_SCRATCH_OFFSET + 32;
export const WASM_SCRATCH_INT32_LEN = 12;

// Free space `0x52000..0x56FFF`: inline branch-bias, entry-D & cold-exit monitor counters.
export const BRANCH_PROFILE_OFFSET = 0x52000;
export const BRANCH_PROFILE_INT32_LEN = 2048; // 8 KiB (0x52000..0x53FFF)

export const WARNING_LOG_HEADER_OFFSET = 0x57000;
export const WARNING_LOG_HEADER_LEN = 4;
export const WARNING_LOG_ENTRIES_OFFSET = 0x57010;
export const WARNING_LOG_MAX_ENTRIES = 64;
export const WARNING_LOG_STRIDE = 4;

/** Indices into `views.warningLogHeader`. */
export const WarningLogHeaderIndex = {
  UNIQUE_COUNT: 0,
  OVERFLOW_COUNT: 1,
  SEQUENCE: 2,
} as const;

export const JIT_LOG_HEADER_OFFSET = 0x58000;
export const JIT_LOG_HEADER_LEN = 2;
export const JIT_LOG_ENTRIES_OFFSET = 0x58008;
export const JIT_LOG_MAX_ENTRIES = 16380;

/** Indices into `views.jitLogHeader`. */
export const JitLogHeaderIndex = {
  ENTRY_COUNT: 0,
  PROFILE_KEY: 1,
} as const;

/** Indices into `views.ctrl` (Cache Line 0, Host -> CPU). */
export const CtrlIndex = {
  COMMAND_EPOCH: 0,
  COMMAND_TYPE: 1,
  WAKE_EPOCH: 2,
  EXTERNAL_EVENT_EPOCH: 3,
  DESIRED_RUN_STATE: 4,
  TARGET_SPEED_HZ: 5,
  EXECUTION_MODE: 6,
  ILLEGAL_ACCESS_MODE: 7,
  TELEMETRY_FLAGS: 8,
  IRQ_FLAGS: 9,
  CMD_ARG0: 10,
  CMD_ARG1: 11,
  CMD_ARG2: 12,
  CPU_FEATURE_FLAGS: 13,
} as const;

/** Indices into `views.ctrlF64` (Cache Line 0 unused trailing space, Host -> CPU). */
export const CtrlF64Index = {
  TARGET_SPEED_HZ: 0,
} as const;

/** Command opcodes written to `CtrlIndex.COMMAND_TYPE`. */
export const CommandType = {
  NONE: 0,
  PAUSE: 1,
  RESUME: 2,
  /** Resets CPU/cycles with `CMD_ARG0` = `ResetRamModeValue` and optional `CMD_ARG1` = uint32 seed. */
  RESET: 3,
  /** Legacy alias for `RESET` with `ResetRamMode.CLEAR`. */
  FULL_RESET: 4,
  STEP: 5,
  SET_SPEED: 6,
  SET_MODE: 7,
  SET_ILLEGAL_MODE: 8,
  SET_REG: 9,
  SET_RAM: 10,
  SET_BREAKPOINTS: 11,
  RUN_CYCLES: 12,
  RUN_UNTIL_CYCLE: 13,
  LOAD_ROM: 14,
  /** Triggers an on-demand high-accuracy host CPU clock calibration burst (Max mode only). */
  CALIBRATE_HOST_CLOCK: 15,
  /** Reloads live MMIO plugin configuration from the shared-memory plugin config mailbox. */
  SET_PLUGINS_CONFIG: 16,
} as const;
export type CommandTypeValue = (typeof CommandType)[keyof typeof CommandType];

/** Free-RAM behavior applied on reset (`CtrlIndex.CMD_ARG0` for `CommandType.RESET`). */
export const ResetRamMode = {
  /** Preserves existing free RAM contents (registers and cycles reset). */
  KEEP: 0,
  /** Zeroes all free RAM and screen memory. */
  CLEAR: 1,
  /** Fills free RAM and screen memory with pseudorandom 16-bit words. */
  RANDOM: 2,
} as const;
export type ResetRamModeValue = (typeof ResetRamMode)[keyof typeof ResetRamMode];

/** Desired run state values (`CtrlIndex.DESIRED_RUN_STATE`). */
export const DesiredRunState = {
  PAUSED: 0,
  RUNNING: 1,
} as const;

/** Execution mode identifiers (`CtrlIndex.EXECUTION_MODE`). */
export const ExecutionMode = {
  INTERPRETER: 0,
  JS_JIT: 1,
  WASM_JIT: 2,
  PROFILER: 3,
  /** JS JIT falling back to exact single-cycle interpreter stepping for < 100 kHz targets. */
  JS_JIT_EXACT: 4,
  /** JS JIT falling back to exact single-cycle stepping while paste injection is active. */
  JS_JIT_PASTE: 5,
  /** Wasm JIT falling back to JS JIT in Stage 1 (Warn/Stop, active plugins, or no WebAssembly). */
  WASM_JIT_FALLBACK: 6,
} as const;
export type ExecutionModeValue = (typeof ExecutionMode)[keyof typeof ExecutionMode];

/** Illegal access handling modes (`CtrlIndex.ILLEGAL_ACCESS_MODE`). */
export const IllegalAccessMode = {
  IGNORE: 0,
  WARN: 1,
  STOP: 2,
} as const;
export type IllegalAccessModeValue = (typeof IllegalAccessMode)[keyof typeof IllegalAccessMode];

/** Bitflags for `CtrlIndex.TELEMETRY_FLAGS`. */
export const TelemetryFlag = {
  COUNT_VRAM_WRITES: 1 << 0,
  LIVE_SNAPSHOTS: 1 << 1,
  JIT_PC_SAMPLING: 1 << 2,
  MEASURE_HOST_CLOCK: 1 << 3,
} as const;

/** Bitflags for `StatusIndex.HOST_CLOCK_FLAGS`. */
export const HostClockFlag = {
  VALID: 1 << 0,
  LOW_CONFIDENCE: 1 << 1,
} as const;

/** Bitflags for `CtrlIndex.CPU_FEATURE_FLAGS`. */
export const CpuFeatureFlag = {
  HARDWARE_ALU: 1 << 0,
  DISABLE_SPECULATIVE_GUARDS: 1 << 1,
  DETECT_HALT: 1 << 2,
  SMART_KBD_IDLE: 1 << 3,
  ALLOW_HIGH_BIT_JUMP: 1 << 4,
} as const;

/** Indices into `views.status` (Cache Line 1, CPU -> Host). */
export const StatusIndex = {
  ACK_EPOCH: 0,
  ACTUAL_RUN_STATE: 1,
  COMPILED_ROM_WORDS: 2,
  TOTAL_ROM_WORDS: 3,
  ERROR_CODE: 4,
  ERROR_PC: 5,
  ERROR_ADDR: 6,
  WARNING_COUNT: 7,
  SAFEPOINT_POLL_CYCLES: 8,
  HOST_CLOCK_KHZ: 9,
  HOST_CLOCK_FLAGS: 10,
  HOST_CLOCK_RATIO_MILLI: 11,
  HOST_CLOCK_SEQ: 12,
  /** Legacy/unused: `statsEpoch` is now published atomically inside `SnapshotF64Index.STATS_EPOCH`. */
  STATS_EPOCH: 13,
} as const;

/** CPU worker runtime state (`StatusIndex.ACTUAL_RUN_STATE`). */
export const ActualRunState = {
  PAUSED: 0,
  RUNNING: 1,
  SLEEPING_THROTTLED: 2,
  STOPPED_ERROR: 3,
  STOPPED_BREAKPOINT: 4,
  HALTED: 5,
  WAITING_KBD: 6,
} as const;
export type ActualRunStateValue = (typeof ActualRunState)[keyof typeof ActualRunState];

/** Fault codes reported in `StatusIndex.ERROR_CODE`. */
export const ErrorCode = {
  NONE: 0,
  ILLEGAL_RAM_READ: 1,
  ILLEGAL_RAM_WRITE: 2,
  ILLEGAL_PC: 3,
  ILLEGAL_OPCODE: 4,
} as const;
export type ErrorCodeValue = (typeof ErrorCode)[keyof typeof ErrorCode];

/** Indices into `views.input` (Cache Line 2, Input & SPSC Paste). */
export const InputIndex = {
  INPUT_EPOCH: 0,
  KBD_KEYCODE: 1,
  /** Producer-owned: 1 while overflow chunks remain beyond PASTE_TAIL, else 0. */
  PASTE_STREAMING: 2,
  /** Consumer-owned: ring read cursor in `[0, PASTE_FIFO_CAPACITY - 1]`. */
  PASTE_HEAD: 3,
  /** Producer-owned: ring write cursor in `[0, PASTE_FIFO_CAPACITY - 1]`. */
  PASTE_TAIL: 4,
  /** Producer-owned: packed `(clearGen << 16) | discardUpToTail`. */
  PASTE_CLEAR_WORD: 5,
  /** Consumer-owned: last 16-bit `clearGen` acknowledged by advancing `PASTE_HEAD`. */
  PASTE_ACK_CLEAR_GEN: 6,
} as const;

/** Indices into `views.snapshotI32` (Cache Lines 3-4). */
export const SnapshotI32Index = {
  SEQUENCE: 0,
  REG_A: 1,
  REG_D: 2,
  REG_PC: 3,
  REG_M: 4,
  REG_M_VALID: 5,
  CURRENT_OPCODE: 6,
  ACTUAL_MODE: 7,
} as const;

/** Indices into `views.snapshotU64`. */
export const SnapshotU64Index = {
  CYCLES: 0,
  VRAM_WRITES: 1,
} as const;

/** Indices into `views.snapshotF64`. */
export const SnapshotF64Index = {
  ELAPSED_MS: 0,
  INSTANT_HZ: 1,
  AVG_HZ: 2,
  INSTANT_VRAM_WRITES_PER_SEC: 3,
  SEGMENT_AVG_HZ: 4,
  ACTIVE_BURST_HZ: 5,
  ACTIVE_EXEC_MS: 6,
  THROTTLED_SLEEP_MS: 7,
  KBD_IDLE_MS: 8,
  STATS_EPOCH: 9,
} as const;

/** Allocated backing memory for the emulator engine. */
export interface SharedMemoryAllocation {
  readonly wasmMemory: WebAssembly.Memory | null;
  readonly buffer: ArrayBufferLike;
  readonly isShared: boolean;
}

/** Typed views mapped over the unified 448 KiB memory buffer. */
export interface SharedMemoryViews {
  readonly buffer: ArrayBufferLike;
  readonly isShared: boolean;
  readonly ctrl: Int32Array;
  readonly ctrlF64: Float64Array;
  readonly status: Int32Array;
  readonly input: Int32Array;
  readonly snapshotI32: Int32Array;
  readonly snapshotU64: BigUint64Array;
  readonly snapshotF64: Float64Array;
  readonly pasteFifo: Uint16Array;
  readonly ram: Int16Array;
  readonly vramU8: Uint8Array;
  readonly vramU32: Uint32Array;
  readonly rom: Uint16Array;
  readonly hitCounters: Uint32Array;
  readonly branchProfile: Int32Array;
  readonly warningLogHeader: Int32Array;
  readonly warningLogEntries: Int32Array;
  readonly jitLogHeader: Int32Array;
  readonly jitLogEntries: Uint16Array;
  readonly pluginConfigHeader: Int32Array;
  readonly pluginConfigBytes: Uint8Array;
}

/**
 * Allocates the unified emulator memory. Always creates `WebAssembly.Memory({ shared: true })`
 * first when shared memory is requested and supported, falling back to `ArrayBuffer` otherwise.
 */
export function createSharedMemory(preferShared = true): SharedMemoryAllocation {
  const canShare =
    preferShared &&
    typeof SharedArrayBuffer !== 'undefined' &&
    typeof WebAssembly !== 'undefined' &&
    (typeof crossOriginIsolated === 'undefined' || crossOriginIsolated);

  if (canShare) {
    try {
      const wasmMemory = new WebAssembly.Memory({
        initial: INITIAL_WASM_PAGES,
        maximum: MAX_WASM_PAGES,
        shared: true,
      });
      if (wasmMemory.buffer instanceof SharedArrayBuffer) {
        return {
          wasmMemory,
          buffer: wasmMemory.buffer,
          isShared: true,
        };
      }
    } catch {
      // Fall through to standard ArrayBuffer fallback.
    }
  }

  if (typeof WebAssembly !== 'undefined') {
    try {
      const wasmMemory = new WebAssembly.Memory({
        initial: INITIAL_WASM_PAGES,
        maximum: MAX_WASM_PAGES,
      });
      return {
        wasmMemory,
        buffer: wasmMemory.buffer,
        isShared: false,
      };
    } catch {
      // Fall through to standard ArrayBuffer fallback.
    }
  }

  return {
    wasmMemory: null,
    buffer: new ArrayBuffer(INITIAL_MEMORY_BYTES),
    isShared: false,
  };
}

/**
 * Attaches typed views to an existing shared or unshared emulator buffer.
 */
export function attachMemoryViews(buffer: ArrayBufferLike, isShared: boolean): SharedMemoryViews {
  if (buffer.byteLength < INITIAL_MEMORY_BYTES) {
    throw new RangeError(
      `Buffer too small: expected >= ${INITIAL_MEMORY_BYTES} bytes, got ${buffer.byteLength}`,
    );
  }

  return {
    buffer,
    isShared,
    ctrl: new Int32Array(buffer, CTRL_OFFSET, CTRL_INT32_LEN),
    ctrlF64: new Float64Array(buffer, CTRL_F64_OFFSET, CTRL_F64_LEN),
    status: new Int32Array(buffer, STATUS_OFFSET, STATUS_INT32_LEN),
    input: new Int32Array(buffer, INPUT_OFFSET, INPUT_INT32_LEN),
    snapshotI32: new Int32Array(buffer, SNAPSHOT_OFFSET, SNAPSHOT_I32_LEN),
    snapshotU64: new BigUint64Array(buffer, SNAPSHOT_U64_OFFSET, SNAPSHOT_U64_LEN),
    snapshotF64: new Float64Array(buffer, SNAPSHOT_F64_OFFSET, SNAPSHOT_F64_LEN),
    pasteFifo: new Uint16Array(buffer, PASTE_FIFO_OFFSET, PASTE_FIFO_CAPACITY),
    ram: new Int16Array(buffer, RAM_OFFSET, RAM_PADDED_WORDS),
    vramU8: new Uint8Array(buffer, VRAM_OFFSET, VRAM_BYTES),
    vramU32: new Uint32Array(buffer, VRAM_OFFSET, VRAM_U32_WORDS),
    rom: new Uint16Array(buffer, ROM_OFFSET, MAX_ROM_WORDS),
    hitCounters: new Uint32Array(buffer, HIT_COUNTERS_OFFSET, HIT_COUNTERS_WORDS),
    branchProfile: new Int32Array(buffer, BRANCH_PROFILE_OFFSET, BRANCH_PROFILE_INT32_LEN),
    warningLogHeader: new Int32Array(buffer, WARNING_LOG_HEADER_OFFSET, WARNING_LOG_HEADER_LEN),
    warningLogEntries: new Int32Array(
      buffer,
      WARNING_LOG_ENTRIES_OFFSET,
      WARNING_LOG_MAX_ENTRIES * WARNING_LOG_STRIDE,
    ),
    jitLogHeader: new Int32Array(buffer, JIT_LOG_HEADER_OFFSET, JIT_LOG_HEADER_LEN),
    jitLogEntries: new Uint16Array(buffer, JIT_LOG_ENTRIES_OFFSET, JIT_LOG_MAX_ENTRIES),
    pluginConfigHeader: new Int32Array(buffer, PLUGIN_CONFIG_OFFSET, PLUGIN_CONFIG_HEADER_LEN),
    pluginConfigBytes: new Uint8Array(buffer, PLUGIN_CONFIG_BYTES_OFFSET, PLUGIN_CONFIG_MAX_BYTES),
  };
}
