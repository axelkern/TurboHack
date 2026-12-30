/**
 * Purpose: Step 2 WebAssembly Recompiler runtime managing a 32,768-slot `WebAssembly.Table`,
 * batched multi-region WASM module compilation, tail-call / loop-dispatcher execution over
 * zero-copy `WebAssembly.Memory`, `Ignore`/`Warn`/`Stop` safety parity, modular MMIO plugin
 * dispatch, guard/PIC specialization, and exact-cycle Interpreter tail handoff.
 * Public API: WasmJitRuntime, WasmJitRuntimeOptions.
 * Usage: const wasm = new WasmJitRuntime(views, cpu, wasmMemory); wasm.onRomLoaded(len); wasm.runCycles(budget);
 */

import { isPasteActive } from '../../engine/memory/controlProtocol.js';
import {
  BRANCH_PROFILE_INT32_LEN,
  CpuFeatureFlag,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  JIT_LOG_MAX_ENTRIES,
  JitLogHeaderIndex,
  MAX_ROM_WORDS,
  StatusIndex,
  TelemetryFlag,
  WASM_SCRATCH_INT32_LEN,
  WASM_SCRATCH_OFFSET,
  type ErrorCodeValue,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../../engine/memory/memoryLayout.js';
import { recordWarningEvent } from '../../engine/memory/warningLog.js';
import type { MmioBus } from '../../engine/plugins/mmioBus.js';
import { MMIO_UNMAPPED, MmioWriteResult } from '../../engine/plugins/types.js';
import {
  DEFAULT_SAFEPOINT_POLL_CYCLES,
  MAX_SAFEPOINT_POLL_CYCLES,
  MIN_SAFEPOINT_POLL_CYCLES,
} from '../../engine/runtime/pacing.js';
import type {
  HackInterpreter,
  InterpreterFault,
  StepRunResult,
} from '../../platforms/hack/interpreter.js';
import {
  analyzeRom,
  type RegionPlanOptions,
  type RomStaticAnalysis,
} from '../analyzer/staticAnalyzer.js';
import { LocalSlot } from '../ir/ssaIr.js';
import { compileRegion } from '../pipeline.js';
import { compileProfileKey, makeCompileProfile, type CompileProfile } from '../profile.js';
import {
  analyzeHotProfileCounters,
  BRANCH_PROFILE_MIN_IF_HITS,
  BRANCH_PROFILE_MIN_SAMPLES,
  BRANCH_PROFILE_SAMPLES,
  COLD_EXIT_CHECK_THRESHOLD,
  COLD_EXIT_HOT_WINDOW_CYCLES,
  collectHotProfileIfTargets,
  computeExactSafetyMargin,
  countPlanInstrs,
  countStructuredOps,
  formatRangeGuardSignature,
  GUARD_RECOMPILE_THRESHOLD,
  hasProfileableIndirectExit,
  hasSwitchPcNode,
  HotProfileState,
  INDIRECT_PROFILE_SAMPLES,
  IndirectState,
  isColdBranchSplitWorthwhile,
  MAX_ENTRY_D_PROFILE_PREDS,
  MAX_GUARD_MISS_BACKOFF,
  MAX_GUARD_RECOMPILES,
  MAX_PIC_TARGETS,
  MAX_PROFILE_CANDIDATE_BLOCKS,
  MAX_PROFILE_CANDIDATE_INSTRS,
  MAX_PROFILE_CANDIDATE_PREDS,
  PIC_MIN_TARGET_HITS,
  PIC_MIN_TOTAL_HITS,
  ProfileSlotAllocator,
  RETIRED_COLD_EXIT_COUNTER,
  TINY_ROM_PROFILE_HARVEST_CYCLES,
  type BranchIfArmSpec,
  type ColdExitMonitorAllocation,
  type ColdExitMonitorConfig,
  type HotProfileAllocation,
  type HotProfileEmitConfig,
  type IndirectProfileBucket,
} from '../runtimeUtils.js';
import type { StructuredNode } from '../structurer/structuredIr.js';
import {
  emitWasmDispatchModule,
  emitWasmMissStubModule,
  emitWasmRegionBatch,
  WasmExitTag,
  type WasmEmitOptions,
  type WasmRegionBatchItem,
} from './wasmEmitter.js';
import { detectWasmCapabilities } from './wasmEncoder.js';

/** Optional runtime configuration flags for `WasmJitRuntime` (testing & plugin dispatch). */
export interface WasmJitRuntimeOptions {
  readonly forceDisableTailCalls?: boolean;
  readonly forceDisableDirectCalls?: boolean;
  readonly mmioBus?: MmioBus | null;
  readonly enableBranchProfile?: boolean;
  readonly enableEntryDProfile?: boolean;
  readonly outOfLineGuardFallback?: boolean;
}

type WasmDispatchFn = (pc: number, a: number, d: number, budget: number) => number;

// Two-tier hot-working-set consolidation thresholds for eliminating cross-instance
// call_indirect overhead without resetting already-TurboFan-hot primary code on small trickles.
const MIN_FULL_LINK_REGIONS = 8;
const MAX_RELINK_REGIONS = 4096;
const RELINK_QUIET_CYCLES = 2_000_000;
const FULL_LINK_BURST_MIN = 256;
const MAX_FULL_RELINKS = 3;
const MAX_STALE_RELINKS = 2;
const DELTA_BATCH_QUIET_MIN = 16;
const DELTA_BATCH_BURST_MIN = 128;

// Int32 indices into `views.buffer` starting at `WASM_SCRATCH_OFFSET`.
const SCRATCH_VRAM_WRITES = 0;
const SCRATCH_FAST_HALT = 1;
const SCRATCH_SOURCE_PC = 2;
const SCRATCH_A = 3;
const SCRATCH_D = 4;
const SCRATCH_BUDGET = 5;
const SCRATCH_FAULT_CODE = 6;
const SCRATCH_FAULT_ADDR = 7;
const SCRATCH_WARNINGS = 8;

let cachedMissStubFn: WebAssembly.ExportValue | null = null;
const cachedDispatchModules = new Map<string, WebAssembly.Module>();

function getMissStubFn(): WebAssembly.ExportValue {
  if (cachedMissStubFn === null) {
    const mod = new WebAssembly.Module(emitWasmMissStubModule() as BufferSource);
    const inst = new WebAssembly.Instance(mod);
    const fn = inst.exports.m;
    if (typeof fn !== 'function') {
      throw new Error('Internal WASM compiler error: miss stub export "m" missing');
    }
    cachedMissStubFn = fn;
  }
  return cachedMissStubFn;
}

function getDispatchModule(isSharedMemory: boolean, useTailCalls: boolean): WebAssembly.Module {
  const key = `${isSharedMemory ? 1 : 0}:${useTailCalls ? 1 : 0}`;
  let mod = cachedDispatchModules.get(key);
  if (!mod) {
    mod = new WebAssembly.Module(
      emitWasmDispatchModule(isSharedMemory, useTailCalls) as BufferSource,
    );
    cachedDispatchModules.set(key, mod);
  }
  return mod;
}

function createFilledDispatchTable(missStub: WebAssembly.ExportValue): WebAssembly.Table {
  try {
    return new WebAssembly.Table({ initial: MAX_ROM_WORDS, element: 'anyfunc' }, missStub);
  } catch {
    const table = new WebAssembly.Table({ initial: MAX_ROM_WORDS, element: 'anyfunc' });
    for (let i = 0; i < MAX_ROM_WORDS; i++) {
      table.set(i, missStub);
    }
    return table;
  }
}

interface WasmProfileCache {
  readonly profileKey: number;
  readonly profile: CompileProfile;
  readonly table: WebAssembly.Table;
  readonly dispatch: WasmDispatchFn;
  readonly installedMask: Uint8Array;
  readonly compiledMask: Uint8Array;
  readonly compiledEntries: number[];
  readonly guardMissCounts: Uint16Array;
  readonly guardMissBackoff: Uint8Array;
  readonly recompileCounts: Uint8Array;
  readonly disabledRegEqMask: Uint8Array;
  readonly guardSignatures: Map<number, string>;
  readonly indirectState: Uint8Array;
  readonly indirectProfiles: Map<number, IndirectProfileBucket>;
  readonly guardMissTargets: Map<number, Map<number, number>>;
  readonly prevPicTargets: Map<number, readonly number[]>;
  readonly hotProfileState: Uint8Array;
  readonly hotProfileAllocs: Map<number, HotProfileAllocation>;
  readonly coldBranchPcs: Map<number, readonly number[]>;
  readonly coldExitMonitors: Map<number, ColdExitMonitorAllocation>;
  readonly blacklistedColdPcs: Map<number, Set<number>>;
  readonly retiredColdExitSlots: { readonly baseSlot: number; readonly slotCount: number }[];
  readonly profiledEntryD: Map<number, number>;
  readonly profileSlots: ProfileSlotAllocator;
  readonly hotItems: Map<number, WasmRegionBatchItem>;
  readonly pendingHotPcs: Set<number>;
  readonly directLinkedPcs: Set<number>;
  directTargetsDirty: boolean;
  staleRelinkCount: number;
  staleGuardFallbackHits: number;
  fullRelinkCount: number;
  cyclesSinceLastHotChange: number;
  lastLinkedCount: number;
  compiledWords: number;
  compiledRegions: number;
  bgQueueCursor: number;
}

interface CompiledCandidate {
  readonly structured: ReturnType<typeof compileRegion>['structured'];
  readonly guards: ReturnType<typeof compileRegion>['guards'];
  readonly emitOptions?: WasmEmitOptions;
  readonly profilingIndirect: boolean;
  readonly wasCapped: boolean;
  readonly hotProfileAlloc?: HotProfileAllocation;
}

/**
 * Dynamic WebAssembly recompilation engine executing `Ignore`, `Warn`, `Stop`, and MMIO-plugin
 * regions over zero-copy `WebAssembly.Memory` and synchronizing transparently with `HackInterpreter`.
 */
export class WasmJitRuntime {
  private readonly views: SharedMemoryViews;
  private readonly cpu: HackInterpreter;
  private readonly wasmMemory: WebAssembly.Memory;
  private readonly isSharedMemory: boolean;
  private readonly useTailCalls: boolean;
  private readonly enableDirectCalls: boolean;
  private readonly enableBranchProfile: boolean;
  private readonly enableEntryDProfile: boolean;
  private readonly outOfLineGuardFallback: boolean;
  private readonly scratch: Int32Array;
  private readonly caches = new Map<number, WasmProfileCache>();

  private readonly planOptions?: Partial<RegionPlanOptions>;
  private readonly exactSafetyMargin: number;
  private safepointPollCycles = DEFAULT_SAFEPOINT_POLL_CYCLES;
  private analysis: RomStaticAnalysis | null = null;
  private mmioBus: MmioBus | null = null;
  private readonly onWarnCallback: (code: number, pc: number, addr: number) => void;
  private readonly mmioReadCallback: (addr: number) => number;
  private readonly mmioWriteCallback: (addr: number, val: number) => number;

  jitCyclesExecuted = 0n;
  interpreterFallbackCycles = 0n;
  totalCompileTimeMs = 0;
  guardRecompileCount = 0;
  picRecompileCount = 0;
  branchProfileRecompileCount = 0;
  coldExitUnsplitCount = 0;
  entryDProfileRecompileCount = 0;
  hotRelinkCount = 0;
  deltaBatchLinkCount = 0;
  staleRelinkCount = 0;

  /**
   * Constructs a WASM JIT runtime sharing `wasmMemory` and CPU state with `cpu`.
   */
  constructor(
    views: SharedMemoryViews,
    cpu: HackInterpreter,
    wasmMemory: WebAssembly.Memory,
    planOptions?: Partial<RegionPlanOptions>,
    runtimeOptions?: WasmJitRuntimeOptions,
  ) {
    if (views.buffer !== wasmMemory.buffer) {
      throw new Error('WasmJitRuntime requires views.buffer === wasmMemory.buffer');
    }
    this.views = views;
    this.cpu = cpu;
    this.wasmMemory = wasmMemory;
    this.isSharedMemory =
      typeof SharedArrayBuffer !== 'undefined' && wasmMemory.buffer instanceof SharedArrayBuffer;
    this.useTailCalls = !runtimeOptions?.forceDisableTailCalls && detectWasmCapabilities().tailCall;
    this.enableDirectCalls = this.useTailCalls && !runtimeOptions?.forceDisableDirectCalls;
    this.enableBranchProfile = runtimeOptions?.enableBranchProfile === true;
    this.enableEntryDProfile = runtimeOptions?.enableEntryDProfile === true;
    this.outOfLineGuardFallback = runtimeOptions?.outOfLineGuardFallback !== false;
    this.scratch = new Int32Array(views.buffer, WASM_SCRATCH_OFFSET, WASM_SCRATCH_INT32_LEN);
    this.planOptions = planOptions;
    this.mmioBus = runtimeOptions?.mmioBus ?? null;
    this.exactSafetyMargin = computeExactSafetyMargin(planOptions);
    this.onWarnCallback = (code: number, pc: number, addr: number): void => {
      recordWarningEvent(this.views, code as ErrorCodeValue, pc, addr);
    };
    this.mmioReadCallback = (addr: number): number => this.mmioBus?.readFast(addr) ?? MMIO_UNMAPPED;
    this.mmioWriteCallback = (addr: number, val: number): number =>
      this.mmioBus?.writeFast(addr, val) ?? MmioWriteResult.UNMAPPED;
  }

  /** Attaches or detaches the live MMIO plugin dispatch bus. */
  setMmioBus(bus: MmioBus | null): void {
    this.mmioBus = bus;
    this.onPluginsConfigChanged();
  }

  /** Evicts plugin-enabled WASM caches so live plugin changes take effect immediately. */
  onPluginsConfigChanged(): void {
    for (const [key, cache] of this.caches) {
      if (cache.profile.pluginsEnabled) {
        this.caches.delete(key);
      }
    }
    if (this.analysis) {
      const activeCache = this.caches.get(compileProfileKey(this.getActiveProfile()));
      this.views.status[StatusIndex.COMPILED_ROM_WORDS] = activeCache?.compiledWords ?? 0;
    }
  }

  /** Returns `true` when tail-call chaining (`return_call_indirect`) is active. */
  isTailCallActive(): boolean {
    return this.useTailCalls;
  }

  /** Returns `true` when direct intra-module tail calls (`return_call`) are active. */
  isDirectCallActive(): boolean {
    return this.enableDirectCalls;
  }

  /** Returns the conservative trailing cycle margin delegated to `HackInterpreter` in exact mode. */
  getExactSafetyMargin(): number {
    return this.exactSafetyMargin;
  }

  /** Returns the active external-event safepoint poll quantum in cycles. */
  getSafepointPollCycles(): number {
    return this.safepointPollCycles;
  }

  /** Updates the external-event safepoint poll quantum, clamped to `[MIN, MAX]`. */
  setSafepointPollCycles(cycles: number): void {
    this.safepointPollCycles = Math.max(
      MIN_SAFEPOINT_POLL_CYCLES,
      Math.min(MAX_SAFEPOINT_POLL_CYCLES, cycles | 0),
    );
  }

  /** Re-analyzes the loaded ROM (or reuses `precomputedAnalysis`) and clears all compiled profile caches. */
  onRomLoaded(romLength: number, precomputedAnalysis?: RomStaticAnalysis): void {
    this.caches.clear();
    this.jitCyclesExecuted = 0n;
    this.interpreterFallbackCycles = 0n;
    this.totalCompileTimeMs = 0;
    this.guardRecompileCount = 0;
    this.picRecompileCount = 0;
    this.branchProfileRecompileCount = 0;
    this.coldExitUnsplitCount = 0;
    this.entryDProfileRecompileCount = 0;
    this.hotRelinkCount = 0;
    this.deltaBatchLinkCount = 0;
    this.staleRelinkCount = 0;
    this.views.branchProfile.fill(0);
    this.analysis = precomputedAnalysis ?? analyzeRom(this.views.rom, romLength);
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = 0;
    this.resetSharedJitLog();
  }

  /** Returns static analysis results for the currently loaded ROM, if available. */
  getAnalysis(): RomStaticAnalysis | null {
    return this.analysis;
  }

  /**
   * Reads current runtime settings to form the active `CompileProfile`.
   */
  getActiveProfile(): CompileProfile {
    const ctrl = this.views.ctrl;
    const illegalAccessMode = (ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] ??
      IllegalAccessMode.IGNORE) as IllegalAccessModeValue;
    const telemetry = ctrl[CtrlIndex.TELEMETRY_FLAGS] ?? 0;
    const features = ctrl[CtrlIndex.CPU_FEATURE_FLAGS] ?? 0;
    return makeCompileProfile(
      illegalAccessMode,
      (telemetry & TelemetryFlag.COUNT_VRAM_WRITES) !== 0,
      (features & CpuFeatureFlag.HARDWARE_ALU) !== 0,
      this.views.isShared,
      (features & CpuFeatureFlag.DISABLE_SPECULATIVE_GUARDS) === 0,
      (features & CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP) !== 0,
      this.mmioBus?.isActive() ?? false,
    );
  }

  /** Returns compiled ROM word count for the active compile profile. */
  getCompiledWordCount(): number {
    const cache = this.caches.get(compileProfileKey(this.getActiveProfile()));
    return cache?.compiledWords ?? 0;
  }

  /** Returns compiled entry PCs in compile order for the active compile profile. */
  getCompiledEntries(): readonly number[] {
    const cache = this.caches.get(compileProfileKey(this.getActiveProfile()));
    return cache?.compiledEntries ?? [];
  }

  /**
   * Background incremental compilation scheduler: compiles up to `maxRegions` uncompiled
   * priority entry points into a single batched multi-region WebAssembly module.
   */
  compileBackgroundBatch(maxRegions = 64): number {
    if (!this.analysis || this.cpu.romLength === 0 || maxRegions <= 0) {
      return 0;
    }
    const cache = this.getOrCreateCache(this.getActiveProfile());
    this.ensureJitLogSynced(cache);
    const entries = this.analysis.priorityEntryPcs;
    const items: WasmRegionBatchItem[] = [];
    const metas: { readonly entryPc: number; readonly candidate: CompiledCandidate }[] = [];
    const seen = new Set<number>();

    const t0 = performance.now();
    while (cache.bgQueueCursor < entries.length && items.length < maxRegions) {
      const entryPc = entries[cache.bgQueueCursor++];
      if (entryPc === undefined || entryPc >= this.cpu.romLength || seen.has(entryPc)) {
        continue;
      }
      if (cache.installedMask[entryPc] !== 0) {
        continue;
      }
      seen.add(entryPc);
      const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
      const candidate = this.compileWithSafetyFallback(
        cache,
        this.analysis,
        entryPc,
        cache.profile,
        {
          ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
          ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
          allowIndirectProfile:
            cache.profile.speculativeGuards &&
            (cache.indirectState[entryPc] ?? IndirectState.IDLE) === IndirectState.IDLE,
        },
      );
      items.push({
        entryPc,
        structured: candidate.structured,
        profile: cache.profile,
        ...(candidate.emitOptions ? { emitOptions: candidate.emitOptions } : {}),
      });
      metas.push({ entryPc, candidate });
    }

    if (items.length === 0) {
      return 0;
    }

    this.instantiateBatch(cache, items);
    this.totalCompileTimeMs += performance.now() - t0;

    for (const { entryPc, candidate } of metas) {
      this.registerCompiledMeta(cache, entryPc, candidate, true);
    }
    return metas.length;
  }

  /**
   * Consolidates all executed/demand-compiled regions for the active profile into a single
   * linked WebAssembly module (when >= 2 hot regions are pending), returning the linked count.
   */
  relinkHotRegions(): number {
    if (!this.analysis || this.cpu.romLength === 0) {
      return 0;
    }
    const cache = this.caches.get(compileProfileKey(this.getActiveProfile()));
    if (!cache || cache.pendingHotPcs.size === 0) {
      return 0;
    }
    return this.relinkCacheHotRegions(cache);
  }

  /**
   * Compiles the region starting at `entryPc` (if not already cached) and installs it into
   * the 32,768-slot `WebAssembly.Table`.
   */
  compileRegionForActiveProfile(entryPc: number): void {
    if (!this.analysis) {
      this.onRomLoaded(this.cpu.romLength);
    }
    const cache = this.getOrCreateCache(this.getActiveProfile());
    const pc = entryPc & 0x7fff;
    if (pc < this.cpu.romLength && cache.installedMask[pc] === 0) {
      this.compileSingleEntry(cache, pc);
    }
  }

  /**
   * Executes up to `budget` cycles via compiled WASM regions.
   * When `exactBudget` is `true`, delegates the trailing <= `exactSafetyMargin` cycles
   * to `HackInterpreter` so `cycles` stops on the exact requested count.
   * When `allowFastHalt` is `true` (and not `exactBudget`), static fast-halt regions return
   * `suspectHalt: true` on the exact first pass so the host can confirm and park immediately.
   */
  runCycles(budget: number, exactBudget = false, allowFastHalt = false): StepRunResult {
    if (budget <= 0) {
      return { cyclesExecuted: 0, fault: null };
    }

    if (this.cpu.romLength === 0 || isPasteActive(this.views)) {
      const res = this.cpu.runCycles(budget, false);
      this.interpreterFallbackCycles += BigInt(res.cyclesExecuted);
      return res;
    }

    if (!this.analysis) {
      this.onRomLoaded(this.cpu.romLength);
    }

    const cache = this.getOrCreateCache(this.getActiveProfile());
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = cache.compiledWords;
    this.ensureJitLogSynced(cache);
    this.cpu.syncKeyboardRegister();

    const jitBudget = exactBudget ? budget - this.exactSafetyMargin : budget;
    let totalExecuted = 0;

    if (jitBudget > 0) {
      const { ctrl, status, isShared, ram } = this.views;
      const scratch = this.scratch;
      const installedMask = cache.installedMask;
      const dispatch = cache.dispatch;
      const romLength = this.cpu.romLength;
      const expectedEpoch = isShared
        ? Atomics.load(ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH)
        : (ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] ?? 0);

      const pollQuantum = this.safepointPollCycles;
      let remainingTotal = jitBudget;
      let pendingCycles = 0;
      let sliceBudget = 0;
      let a = this.cpu.regA;
      let d = this.cpu.regD;
      let pc = this.cpu.regPc & 0x7fff;

      scratch[SCRATCH_VRAM_WRITES] = 0;
      scratch[SCRATCH_WARNINGS] = 0;
      scratch[SCRATCH_FAST_HALT] = allowFastHalt && !exactBudget ? 1 : 0;

      while (remainingTotal > 0) {
        sliceBudget = remainingTotal > pollQuantum ? pollQuantum : remainingTotal;
        let remBudget = sliceBudget;

        while (remBudget > 0) {
          if (pc >= romLength) {
            const ran = pendingCycles + (sliceBudget - remBudget);
            pendingCycles = 0;
            remainingTotal -= sliceBudget - remBudget;
            totalExecuted += this.commitStateDeltas(a, d, pc, status, ran);
            const stepFault = this.cpu.stepOne();
            if (stepFault) {
              return { cyclesExecuted: totalExecuted, fault: stepFault };
            }
            totalExecuted += 1;
            this.interpreterFallbackCycles += 1n;
            remainingTotal -= 1;
            remBudget -= 1;
            sliceBudget = remBudget;
            a = this.cpu.regA;
            d = this.cpu.regD;
            pc = this.cpu.regPc & 0x7fff;
            continue;
          }

          if (installedMask[pc] === 0) {
            this.compileSingleEntry(cache, pc, ram, a, d);
          }

          const tagPc = dispatch(pc, a, d, remBudget);
          a = scratch[SCRATCH_A] ?? 0;
          d = scratch[SCRATCH_D] ?? 0;
          remBudget = scratch[SCRATCH_BUDGET] ?? 0;
          const nextPc = tagPc & 0x7fff;
          const tag = tagPc >>> 16;

          if (tag === WasmExitTag.CONTINUE) {
            pc = nextPc;
            continue;
          }
          if (tag === WasmExitTag.SUSPECT_HALT) {
            totalExecuted += this.commitStateDeltas(
              a,
              d,
              nextPc,
              status,
              pendingCycles + (sliceBudget - remBudget),
            );
            this.cpu.syncKeyboardRegister();
            return { cyclesExecuted: totalExecuted, fault: null, suspectHalt: true };
          }
          if (tag === WasmExitTag.FAULT) {
            totalExecuted += this.commitStateDeltas(
              a,
              d,
              nextPc,
              status,
              pendingCycles + (sliceBudget - remBudget),
            );
            const faultCode = ((scratch[SCRATCH_FAULT_CODE] ?? ErrorCode.NONE) ||
              ErrorCode.ILLEGAL_PC) as ErrorCodeValue;
            const fault: InterpreterFault = {
              code: faultCode,
              pc: this.cpu.regPc,
              address: scratch[SCRATCH_FAULT_ADDR] ?? 0,
            };
            this.cpu.lastFault = fault;
            status[StatusIndex.ERROR_CODE] = fault.code;
            status[StatusIndex.ERROR_PC] = fault.pc;
            status[StatusIndex.ERROR_ADDR] = fault.address;
            this.cpu.syncKeyboardRegister();
            return { cyclesExecuted: totalExecuted, fault };
          }
          if (tag === WasmExitTag.COMPILE_MISS) {
            pc = nextPc;
            if (pc < romLength) {
              this.compileSingleEntry(cache, pc, ram, a, d);
            }
            continue;
          }
          const sourcePc = (scratch[SCRATCH_SOURCE_PC] ?? 0) & 0x7fff;
          pc = nextPc;
          if (tag === WasmExitTag.COLD_EXIT_CHECK) {
            const currentCycle =
              this.jitCyclesExecuted + BigInt(pendingCycles + (sliceBudget - remBudget));
            this.handleColdExitCheck(cache, sourcePc, nextPc, currentCycle);
          } else if (tag === WasmExitTag.BRANCH_PROFILE) {
            const currentCycle =
              this.jitCyclesExecuted + BigInt(pendingCycles + (sliceBudget - remBudget));
            this.finishHotProfile(cache, sourcePc, a, d, currentCycle);
          } else if (tag === WasmExitTag.INDIRECT_PROFILE) {
            this.recordIndirectSample(cache, sourcePc, nextPc);
          } else if (tag === WasmExitTag.GUARD_FALLBACK) {
            const currentCycle =
              this.jitCyclesExecuted + BigInt(pendingCycles + (sliceBudget - remBudget));
            this.handleGuardFallback(cache, sourcePc, nextPc, remBudget <= 0, currentCycle);
          }
        }

        const chunkRan = sliceBudget - remBudget;
        pendingCycles += chunkRan;
        remainingTotal -= chunkRan;
        cache.cyclesSinceLastHotChange += chunkRan;
        this.maybeRelinkHotRegions(cache, this.jitCyclesExecuted + BigInt(pendingCycles));
        if (remainingTotal <= 0) {
          break;
        }
        const currentEpoch = isShared
          ? Atomics.load(ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH)
          : (ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] ?? 0);
        if (currentEpoch !== expectedEpoch) {
          break;
        }
      }

      totalExecuted += this.commitStateDeltas(a, d, pc, status, pendingCycles);
      this.cpu.syncKeyboardRegister();
    }

    if (exactBudget && totalExecuted < budget) {
      const tail = budget - totalExecuted;
      const tailRes = this.cpu.runCycles(tail, false);
      this.interpreterFallbackCycles += BigInt(tailRes.cyclesExecuted);
      return {
        cyclesExecuted: totalExecuted + tailRes.cyclesExecuted,
        fault: tailRes.fault,
      };
    }

    return { cyclesExecuted: totalExecuted, fault: null };
  }

  private commitStateDeltas(
    a: number,
    d: number,
    pc: number,
    status: Int32Array,
    ran: number,
  ): number {
    this.cpu.regA = a;
    this.cpu.regD = d;
    this.cpu.regPc = pc & 0x7fff;
    if (ran !== 0) {
      this.cpu.cycles += BigInt(ran);
      this.jitCyclesExecuted += BigInt(ran);
    }
    const vramDelta = this.scratch[SCRATCH_VRAM_WRITES] ?? 0;
    if (vramDelta > 0) {
      this.cpu.vramWrites += BigInt(vramDelta);
      this.scratch[SCRATCH_VRAM_WRITES] = 0;
    }
    const warnDelta = this.scratch[SCRATCH_WARNINGS] ?? 0;
    if (warnDelta > 0) {
      this.cpu.warningCount += warnDelta;
      status[StatusIndex.WARNING_COUNT] =
        this.cpu.warningCount >= 0x7fffffff ? 0x7fffffff : this.cpu.warningCount;
      this.scratch[SCRATCH_WARNINGS] = 0;
    }
    return ran;
  }

  private getOrCreateCache(profile: CompileProfile): WasmProfileCache {
    const key = compileProfileKey(profile);
    let cache = this.caches.get(key);
    if (!cache) {
      const table = createFilledDispatchTable(getMissStubFn());
      const dispatchMod = getDispatchModule(this.isSharedMemory, this.useTailCalls);
      const dispatchInst = new WebAssembly.Instance(dispatchMod, {
        env: { mem: this.wasmMemory, tbl: table },
      });
      const dispatch = dispatchInst.exports.d as WasmDispatchFn;
      cache = {
        profileKey: key,
        profile,
        table,
        dispatch,
        installedMask: new Uint8Array(MAX_ROM_WORDS),
        compiledMask: new Uint8Array(MAX_ROM_WORDS),
        compiledEntries: [],
        guardMissCounts: new Uint16Array(MAX_ROM_WORDS),
        guardMissBackoff: new Uint8Array(MAX_ROM_WORDS),
        recompileCounts: new Uint8Array(MAX_ROM_WORDS),
        disabledRegEqMask: new Uint8Array(MAX_ROM_WORDS),
        guardSignatures: new Map<number, string>(),
        indirectState: new Uint8Array(MAX_ROM_WORDS),
        indirectProfiles: new Map<number, IndirectProfileBucket>(),
        guardMissTargets: new Map<number, Map<number, number>>(),
        prevPicTargets: new Map<number, readonly number[]>(),
        hotProfileState: new Uint8Array(MAX_ROM_WORDS),
        hotProfileAllocs: new Map<number, HotProfileAllocation>(),
        coldBranchPcs: new Map<number, readonly number[]>(),
        coldExitMonitors: new Map<number, ColdExitMonitorAllocation>(),
        blacklistedColdPcs: new Map<number, Set<number>>(),
        retiredColdExitSlots: [],
        profiledEntryD: new Map<number, number>(),
        profileSlots: new ProfileSlotAllocator(BRANCH_PROFILE_INT32_LEN),
        hotItems: new Map<number, WasmRegionBatchItem>(),
        pendingHotPcs: new Set<number>(),
        directLinkedPcs: new Set<number>(),
        directTargetsDirty: false,
        staleRelinkCount: 0,
        staleGuardFallbackHits: 0,
        fullRelinkCount: 0,
        cyclesSinceLastHotChange: 0,
        lastLinkedCount: 0,
        compiledWords: 0,
        compiledRegions: 0,
        bgQueueCursor: 0,
      };
      this.caches.set(key, cache);
    }
    return cache;
  }

  private instantiateBatch(
    cache: WasmProfileCache,
    items: readonly WasmRegionBatchItem[],
    allowDirectCalls = false,
  ): void {
    const binary = emitWasmRegionBatch(items, {
      isSharedMemory: this.isSharedMemory,
      useTailCalls: this.useTailCalls,
      enableDirectCalls: allowDirectCalls && this.enableDirectCalls,
      outOfLineGuardFallback: this.outOfLineGuardFallback,
      ...(this.analysis ? { killsA: this.analysis.killsA, killsD: this.analysis.killsD } : {}),
    });
    const mod = new WebAssembly.Module(binary as BufferSource);
    const env: WebAssembly.ModuleImports = { mem: this.wasmMemory, tbl: cache.table };
    if (cache.profile.illegalAccessMode === IllegalAccessMode.WARN) {
      env.onWarn = this.onWarnCallback;
    }
    if (cache.profile.pluginsEnabled) {
      env.mmioRead = this.mmioReadCallback;
      env.mmioWrite = this.mmioWriteCallback;
    }
    new WebAssembly.Instance(mod, { env });
  }

  private registerCompiledMeta(
    cache: WasmProfileCache,
    entryPc: number,
    candidate: CompiledCandidate,
    isNewEntry: boolean,
  ): void {
    cache.installedMask[entryPc] = 1;
    const sig = formatRangeGuardSignature(candidate.guards);
    if (sig.length > 0) {
      cache.guardSignatures.set(entryPc, sig);
    } else {
      cache.guardSignatures.delete(entryPc);
    }
    if (isNewEntry) {
      cache.compiledRegions++;
      cache.compiledEntries.push(entryPc);
      if (candidate.profilingIndirect) {
        cache.indirectState[entryPc] = IndirectState.PROFILING;
      }
    }
    if (candidate.hotProfileAlloc) {
      cache.hotProfileState[entryPc] = HotProfileState.PROFILING;
      cache.hotProfileAllocs.set(entryPc, candidate.hotProfileAlloc);
    }
    for (const pc of candidate.structured.coveredPcs) {
      if (cache.compiledMask[pc] === 0) {
        cache.compiledMask[pc] = 1;
        cache.compiledWords++;
      }
    }
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = cache.compiledWords;
    if (isNewEntry) {
      this.appendSharedJitLog(cache, entryPc);
    }
  }

  private resetSharedJitLog(): void {
    const { jitLogHeader, isShared } = this.views;
    if (isShared) {
      Atomics.store(jitLogHeader, JitLogHeaderIndex.ENTRY_COUNT, 0);
      Atomics.store(jitLogHeader, JitLogHeaderIndex.PROFILE_KEY, 0);
    } else {
      jitLogHeader[JitLogHeaderIndex.ENTRY_COUNT] = 0;
      jitLogHeader[JitLogHeaderIndex.PROFILE_KEY] = 0;
    }
  }

  private ensureJitLogSynced(cache: WasmProfileCache): void {
    const { jitLogHeader, jitLogEntries, isShared } = this.views;
    const currentKey = isShared
      ? Atomics.load(jitLogHeader, JitLogHeaderIndex.PROFILE_KEY)
      : (jitLogHeader[JitLogHeaderIndex.PROFILE_KEY] ?? 0);
    const currentCount = isShared
      ? Atomics.load(jitLogHeader, JitLogHeaderIndex.ENTRY_COUNT)
      : (jitLogHeader[JitLogHeaderIndex.ENTRY_COUNT] ?? 0);

    if (currentKey === cache.profileKey && currentCount === cache.compiledEntries.length) {
      return;
    }

    const len = Math.min(cache.compiledEntries.length, JIT_LOG_MAX_ENTRIES);
    for (let i = 0; i < len; i++) {
      jitLogEntries[i] = cache.compiledEntries[i] ?? 0;
    }
    if (isShared) {
      Atomics.store(jitLogHeader, JitLogHeaderIndex.PROFILE_KEY, cache.profileKey);
      Atomics.store(jitLogHeader, JitLogHeaderIndex.ENTRY_COUNT, len);
    } else {
      jitLogHeader[JitLogHeaderIndex.PROFILE_KEY] = cache.profileKey;
      jitLogHeader[JitLogHeaderIndex.ENTRY_COUNT] = len;
    }
  }

  private appendSharedJitLog(cache: WasmProfileCache, entryPc: number): void {
    this.ensureJitLogSynced(cache);
    const idx = cache.compiledEntries.length - 1;
    if (idx < 0 || idx >= JIT_LOG_MAX_ENTRIES) {
      return;
    }
    const { jitLogHeader, jitLogEntries, isShared } = this.views;
    jitLogEntries[idx] = entryPc & 0x7fff;
    if (isShared) {
      Atomics.store(jitLogHeader, JitLogHeaderIndex.ENTRY_COUNT, idx + 1);
    } else {
      jitLogHeader[JitLogHeaderIndex.ENTRY_COUNT] = idx + 1;
    }
  }

  private recordHotItem(cache: WasmProfileCache, item: WasmRegionBatchItem): void {
    if (cache.directLinkedPcs.has(item.entryPc)) {
      cache.directTargetsDirty = true;
    }
    cache.hotItems.set(item.entryPc, item);
    cache.pendingHotPcs.add(item.entryPc);
    cache.cyclesSinceLastHotChange = 0;
  }

  private relinkCacheHotRegions(
    cache: WasmProfileCache,
    currentCycle = this.jitCyclesExecuted,
  ): number {
    this.harvestActiveHotProfiles(cache, currentCycle);
    const count = cache.hotItems.size;
    if (count < 2 || count > MAX_RELINK_REGIONS) {
      cache.pendingHotPcs.clear();
      return 0;
    }
    const items = Array.from(cache.hotItems.values());
    const t0 = performance.now();
    this.instantiateBatch(cache, items, true);
    this.totalCompileTimeMs += performance.now() - t0;
    for (const retired of cache.retiredColdExitSlots) {
      cache.profileSlots.free(retired.baseSlot, retired.slotCount);
    }
    cache.retiredColdExitSlots.length = 0;
    cache.directLinkedPcs.clear();
    if (this.enableDirectCalls) {
      for (const item of items) {
        if (
          item.emitOptions?.profileIndirectExits !== true &&
          item.emitOptions?.hotProfile === undefined
        ) {
          cache.directLinkedPcs.add(item.entryPc);
        }
      }
    }
    cache.directTargetsDirty = false;
    cache.staleGuardFallbackHits = 0;
    cache.lastLinkedCount = count;
    cache.fullRelinkCount++;
    cache.pendingHotPcs.clear();
    cache.cyclesSinceLastHotChange = 0;
    this.hotRelinkCount++;
    return count;
  }

  private relinkPendingDeltaBatch(
    cache: WasmProfileCache,
    currentCycle = this.jitCyclesExecuted,
  ): number {
    this.harvestActiveHotProfiles(cache, currentCycle, cache.pendingHotPcs);
    const items: WasmRegionBatchItem[] = [];
    for (const pc of cache.pendingHotPcs) {
      const item = cache.hotItems.get(pc);
      if (item) {
        items.push(item);
      }
    }
    if (items.length < 2) {
      return 0;
    }
    const t0 = performance.now();
    this.instantiateBatch(cache, items, true);
    this.totalCompileTimeMs += performance.now() - t0;
    if (this.enableDirectCalls) {
      for (const item of items) {
        if (
          item.emitOptions?.profileIndirectExits !== true &&
          item.emitOptions?.hotProfile === undefined
        ) {
          cache.directLinkedPcs.add(item.entryPc);
        }
      }
    }
    cache.pendingHotPcs.clear();
    cache.cyclesSinceLastHotChange = 0;
    this.deltaBatchLinkCount++;
    return items.length;
  }

  private maybeRelinkHotRegions(
    cache: WasmProfileCache,
    currentCycle = this.jitCyclesExecuted,
  ): void {
    const pending = cache.pendingHotPcs.size;
    const totalHot = cache.hotItems.size;
    const quiet = cache.cyclesSinceLastHotChange >= RELINK_QUIET_CYCLES;

    if (pending > 0) {
      // Tier 1: Full primary consolidation on initial set or major >= 50% growth (capped at MAX_FULL_RELINKS).
      const canFullLink =
        totalHot >= MIN_FULL_LINK_REGIONS &&
        totalHot <= MAX_RELINK_REGIONS &&
        cache.fullRelinkCount < MAX_FULL_RELINKS;
      if (canFullLink) {
        const fullQuietThreshold =
          cache.lastLinkedCount === 0
            ? MIN_FULL_LINK_REGIONS
            : Math.max(MIN_FULL_LINK_REGIONS, cache.lastLinkedCount >>> 1);
        const fullBurstThreshold = Math.max(FULL_LINK_BURST_MIN, cache.lastLinkedCount);
        if ((quiet && pending >= fullQuietThreshold) || pending >= fullBurstThreshold) {
          this.relinkCacheHotRegions(cache, currentCycle);
          return;
        }
        if (pending >= fullQuietThreshold) {
          // Accumulating a major working-set shift; wait for quiet window or full burst instead of preempting with a delta batch.
          return;
        }
      }

      // Refresh direct intra-module callers once after a quiet window if a direct-linked callee recompiled.
      if (
        cache.directTargetsDirty &&
        quiet &&
        cache.staleRelinkCount < MAX_STALE_RELINKS &&
        totalHot >= 2 &&
        totalHot <= MAX_RELINK_REGIONS
      ) {
        cache.staleRelinkCount++;
        this.staleRelinkCount++;
        this.relinkCacheHotRegions(cache, currentCycle);
        return;
      }

      // Tier 2: Non-destructive delta-batch consolidation once a primary module exists.
      if (
        cache.lastLinkedCount > 0 &&
        pending <= MAX_RELINK_REGIONS &&
        ((quiet && pending >= DELTA_BATCH_QUIET_MIN) || pending >= DELTA_BATCH_BURST_MIN)
      ) {
        this.relinkPendingDeltaBatch(cache, currentCycle);
        return;
      }
    }

    // Tiny-ROM or post-relink small-trickle harvest so no region stays instrumented forever.
    if (cache.hotProfileAllocs.size > 0) {
      let shouldHarvest = false;
      if (totalHot < MIN_FULL_LINK_REGIONS) {
        if (cache.cyclesSinceLastHotChange >= TINY_ROM_PROFILE_HARVEST_CYCLES) {
          if (quiet) {
            shouldHarvest = true;
          } else {
            for (const alloc of cache.hotProfileAllocs.values()) {
              if ((this.views.branchProfile[alloc.baseSlot] ?? 0) >= BRANCH_PROFILE_MIN_IF_HITS) {
                shouldHarvest = true;
                break;
              }
            }
          }
        }
      } else if (quiet) {
        shouldHarvest = true;
      }
      if (shouldHarvest) {
        const harvestedPcs = this.harvestActiveHotProfiles(cache, currentCycle);
        const batch: WasmRegionBatchItem[] = [];
        for (const pc of harvestedPcs) {
          const item = cache.hotItems.get(pc);
          if (item) batch.push(item);
        }
        if (batch.length > 0) {
          const t0 = performance.now();
          this.instantiateBatch(
            cache,
            batch,
            totalHot < MIN_FULL_LINK_REGIONS || batch.length >= 2,
          );
          this.totalCompileTimeMs += performance.now() - t0;
          if (this.enableDirectCalls && (totalHot < MIN_FULL_LINK_REGIONS || batch.length >= 2)) {
            for (const item of batch) {
              if (
                item.emitOptions?.profileIndirectExits !== true &&
                item.emitOptions?.hotProfile === undefined
              ) {
                cache.directLinkedPcs.add(item.entryPc);
              }
            }
          }
        }
      }
    }
  }

  private compileSingleEntry(
    cache: WasmProfileCache,
    entryPc: number,
    liveRam?: Int16Array,
    liveA?: number,
    liveD?: number,
  ): void {
    const analysis = this.analysis;
    if (!analysis) return;
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    const t0 = performance.now();
    const candidate = this.compileWithSafetyFallback(cache, analysis, entryPc, cache.profile, {
      liveRam,
      ...(liveA !== undefined ? { liveA } : {}),
      ...(liveD !== undefined ? { liveD } : {}),
      ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
      ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
      allowIndirectProfile:
        cache.profile.speculativeGuards &&
        (cache.indirectState[entryPc] ?? IndirectState.IDLE) === IndirectState.IDLE,
      allowHotProfile:
        cache.profile.speculativeGuards &&
        (cache.hotProfileState[entryPc] ?? HotProfileState.IDLE) === HotProfileState.IDLE,
      excludedPcs: cache.coldBranchPcs.get(entryPc),
      profiledEntryD: cache.profiledEntryD.get(entryPc),
    });
    const item: WasmRegionBatchItem = {
      entryPc,
      structured: candidate.structured,
      profile: cache.profile,
      ...(candidate.emitOptions ? { emitOptions: candidate.emitOptions } : {}),
    };
    this.instantiateBatch(cache, [item]);
    this.totalCompileTimeMs += performance.now() - t0;
    this.recordHotItem(cache, item);
    this.registerCompiledMeta(cache, entryPc, candidate, true);
  }

  private recordIndirectSample(cache: WasmProfileCache, entryPc: number, targetPc: number): void {
    const analysis = this.analysis;
    if (!analysis || cache.indirectState[entryPc] !== IndirectState.PROFILING) {
      return;
    }
    let bucket = cache.indirectProfiles.get(entryPc);
    if (!bucket) {
      bucket = { total: 0, counts: new Map<number, number>() };
      cache.indirectProfiles.set(entryPc, bucket);
    }
    bucket.total++;
    bucket.counts.set(targetPc, (bucket.counts.get(targetPc) ?? 0) + 1);
    if (bucket.total < INDIRECT_PROFILE_SAMPLES) {
      return;
    }

    cache.indirectProfiles.delete(entryPc);
    const sorted = Array.from(bucket.counts.entries()).sort((a, b) => b[1] - a[1]);
    const hotTargets: number[] = [];
    let covered = 0;
    for (const [tPc, hits] of sorted) {
      if (hotTargets.length >= MAX_PIC_TARGETS || hits < PIC_MIN_TARGET_HITS) {
        break;
      }
      hotTargets.push(tPc);
      covered += hits;
    }

    if (covered < PIC_MIN_TOTAL_HITS || hotTargets.length === 0) {
      this.reinstallRegion(cache, entryPc, {
        liveRam: this.views.ram,
        allowIndirectProfile: false,
        skipStaticGuardEq: true,
      });
      cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
      cache.prevPicTargets.delete(entryPc);
      return;
    }

    const prevTargets = cache.prevPicTargets.get(entryPc);
    const unchangedSet =
      prevTargets !== undefined && hotTargets.every((tPc) => prevTargets.includes(tPc));
    const mergedTargets = unchangedSet ? [...prevTargets] : [...hotTargets];
    if (prevTargets && !unchangedSet) {
      for (const oldPc of prevTargets) {
        if (mergedTargets.length >= MAX_PIC_TARGETS) break;
        if (!mergedTargets.includes(oldPc)) {
          mergedTargets.push(oldPc);
        }
      }
    }

    const res = this.reinstallRegion(cache, entryPc, {
      liveRam: this.views.ram,
      observedIndirectTargets: mergedTargets,
      allowIndirectProfile: false,
    });
    if (res && (hasSwitchPcNode(res.structured.body) || res.guards.some((g) => g.kind === 'Eq'))) {
      cache.indirectState[entryPc] = IndirectState.SPECIALIZED;
      cache.prevPicTargets.set(entryPc, mergedTargets);
      cache.guardMissCounts[entryPc] = 0;
      if (unchangedSet) {
        cache.guardMissBackoff[entryPc] = Math.min(
          MAX_GUARD_MISS_BACKOFF,
          (cache.guardMissBackoff[entryPc] ?? 0) + 1,
        );
        const rc = cache.recompileCounts[entryPc] ?? 0;
        if (rc > 0) cache.recompileCounts[entryPc] = rc - 1;
      } else {
        cache.guardMissBackoff[entryPc] = 0;
        this.picRecompileCount++;
      }
    } else {
      cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
      cache.prevPicTargets.delete(entryPc);
    }
  }

  private releaseHotProfileSlot(cache: WasmProfileCache, entryPc: number): void {
    const alloc = cache.hotProfileAllocs.get(entryPc);
    if (!alloc) return;
    cache.hotProfileAllocs.delete(entryPc);
    cache.profileSlots.free(alloc.baseSlot, alloc.slotCount);
  }

  private retireColdExitMonitor(cache: WasmProfileCache, entryPc: number): void {
    const mon = cache.coldExitMonitors.get(entryPc);
    if (!mon) return;
    cache.coldExitMonitors.delete(entryPc);
    if (cache.directLinkedPcs.has(entryPc)) {
      this.views.branchProfile.fill(
        RETIRED_COLD_EXIT_COUNTER,
        mon.baseSlot,
        mon.baseSlot + mon.slotCount,
      );
      cache.retiredColdExitSlots.push({ baseSlot: mon.baseSlot, slotCount: mon.slotCount });
    } else {
      cache.profileSlots.free(mon.baseSlot, mon.slotCount);
    }
  }

  private attachColdExitMonitor(
    cache: WasmProfileCache,
    entryPc: number,
    coldPcs: readonly number[] | undefined,
    currentCycle: bigint,
  ): ColdExitMonitorConfig | undefined {
    this.retireColdExitMonitor(cache, entryPc);
    if (!coldPcs || coldPcs.length === 0) {
      return undefined;
    }
    const baseSlot = cache.profileSlots.allocate(coldPcs.length, this.views.branchProfile);
    if (baseSlot < 0) {
      return undefined;
    }
    const targetToSlot = new Map<number, number>();
    const lastCheckCycle = new Map<number, bigint>();
    for (let i = 0; i < coldPcs.length; i++) {
      const targetPc = (coldPcs[i] ?? 0) & 0x7fff;
      targetToSlot.set(targetPc, baseSlot + i);
      lastCheckCycle.set(targetPc, currentCycle);
    }
    cache.coldExitMonitors.set(entryPc, {
      baseSlot,
      slotCount: coldPcs.length,
      targetToSlot,
      lastCheckCycle,
    });
    return {
      coldTargetSlots: targetToSlot,
      checkThreshold: COLD_EXIT_CHECK_THRESHOLD,
    };
  }

  private withColdExitMonitor(
    emitOptions: WasmEmitOptions | undefined,
    coldExitMonitor: ColdExitMonitorConfig | undefined,
  ): WasmEmitOptions | undefined {
    if (!coldExitMonitor) {
      return emitOptions;
    }
    return {
      ...(emitOptions ?? {}),
      coldExitMonitor,
    };
  }

  private stripHotProfileItem(item: WasmRegionBatchItem): WasmRegionBatchItem {
    const emitOpts = item.emitOptions;
    if (!emitOpts?.hotProfile) {
      return item;
    }
    const restEmit: WasmEmitOptions | undefined =
      emitOpts.profileIndirectExits ||
      emitOpts.reportGuardFallback === false ||
      emitOpts.coldExitMonitor !== undefined
        ? {
            ...(emitOpts.profileIndirectExits ? { profileIndirectExits: true } : {}),
            ...(emitOpts.reportGuardFallback === false ? { reportGuardFallback: false } : {}),
            ...(emitOpts.coldExitMonitor ? { coldExitMonitor: emitOpts.coldExitMonitor } : {}),
          }
        : undefined;
    return {
      entryPc: item.entryPc,
      structured: item.structured,
      profile: item.profile,
      ...(restEmit ? { emitOptions: restEmit } : {}),
    };
  }

  private compileUninstrumentedProfileResult(
    cache: WasmProfileCache,
    pc: number,
    alloc: HotProfileAllocation,
    liveA: number | undefined,
    liveD: number | undefined,
  ): {
    readonly candidate: CompiledCandidate | null;
    readonly appliedAny: boolean;
    readonly appliedColdPcs: readonly number[] | undefined;
  } {
    const analysis = this.analysis;
    if (!analysis) {
      return { candidate: null, appliedAny: false, appliedColdPcs: undefined };
    }
    const { coldBranchPcs, profiledEntryD } = analyzeHotProfileCounters(
      this.views.branchProfile,
      alloc,
    );
    const blacklist = cache.blacklistedColdPcs.get(pc);
    const filteredCold = coldBranchPcs.filter(
      (cp) => !cache.hotItems.has(cp) && !blacklist?.has(cp),
    );
    const disabledMask = cache.disabledRegEqMask[pc] ?? 0;
    const tryEntryD = profiledEntryD !== null && (disabledMask & 2) === 0;
    if (filteredCold.length === 0 && !tryEntryD) {
      return { candidate: null, appliedAny: false, appliedColdPcs: undefined };
    }

    const effectiveEntryD = tryEntryD ? profiledEntryD : cache.profiledEntryD.get(pc);
    const existingCold = cache.coldBranchPcs.get(pc);
    const effectiveCold = filteredCold.length > 0 ? filteredCold : existingCold;

    const t0 = performance.now();
    let candidate = this.compileWithSafetyFallback(cache, analysis, pc, cache.profile, {
      liveRam: this.views.ram,
      ...(liveA !== undefined ? { liveA } : {}),
      ...(liveD !== undefined ? { liveD } : {}),
      ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
      ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
      excludedPcs: effectiveCold,
      profiledEntryD: effectiveEntryD,
      allowIndirectProfile: false,
      allowHotProfile: false,
    });
    let appliedCold = false;
    let appliedColdPcs: readonly number[] | undefined = existingCold;
    if (filteredCold.length > 0) {
      const splitOps = countStructuredOps(candidate.structured.body);
      const worthwhile = isColdBranchSplitWorthwhile(
        alloc.origOps,
        alloc.origGuards,
        alloc.origHasLoop,
        alloc.origWasCapped,
        splitOps,
        candidate.guards.length,
        candidate.structured.hasLoop,
        candidate.wasCapped,
      );
      if (worthwhile) {
        cache.coldBranchPcs.set(pc, filteredCold);
        this.branchProfileRecompileCount++;
        appliedCold = true;
        appliedColdPcs = filteredCold;
      } else {
        appliedColdPcs = existingCold;
        if (tryEntryD) {
          candidate = this.compileWithSafetyFallback(cache, analysis, pc, cache.profile, {
            liveRam: this.views.ram,
            ...(liveA !== undefined ? { liveA } : {}),
            ...(liveD !== undefined ? { liveD } : {}),
            ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
            ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
            excludedPcs: existingCold,
            profiledEntryD: effectiveEntryD,
            allowIndirectProfile: false,
            allowHotProfile: false,
          });
        }
      }
    }
    this.totalCompileTimeMs += performance.now() - t0;

    let appliedD = false;
    if (tryEntryD) {
      appliedD = candidate.guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.D);
      if (appliedD) {
        cache.profiledEntryD.set(pc, profiledEntryD);
        this.entryDProfileRecompileCount++;
      } else {
        cache.profiledEntryD.delete(pc);
      }
    }
    if (!appliedCold && !appliedD) {
      return { candidate: null, appliedAny: false, appliedColdPcs: undefined };
    }
    return { candidate, appliedAny: true, appliedColdPcs };
  }

  private harvestActiveHotProfiles(
    cache: WasmProfileCache,
    currentCycle: bigint,
    onlyPcs?: ReadonlySet<number>,
  ): number[] {
    if (cache.hotProfileAllocs.size === 0) return [];
    const targetPcs = onlyPcs ? Array.from(onlyPcs) : Array.from(cache.hotProfileAllocs.keys());
    const harvested: number[] = [];
    for (const pc of targetPcs) {
      const alloc = cache.hotProfileAllocs.get(pc);
      if (!alloc) continue;
      cache.hotProfileState[pc] = HotProfileState.DONE;
      const entryHits = this.views.branchProfile[alloc.baseSlot] ?? 0;
      const prev = cache.hotItems.get(pc);

      if (entryHits >= BRANCH_PROFILE_MIN_SAMPLES) {
        const { candidate, appliedAny, appliedColdPcs } = this.compileUninstrumentedProfileResult(
          cache,
          pc,
          alloc,
          alloc.origLiveA,
          alloc.origLiveD,
        );
        this.releaseHotProfileSlot(cache, pc);
        if (appliedAny && candidate) {
          const monitor = this.attachColdExitMonitor(cache, pc, appliedColdPcs, currentCycle);
          const emitOptions = this.withColdExitMonitor(candidate.emitOptions, monitor);
          const item: WasmRegionBatchItem = {
            entryPc: pc,
            structured: candidate.structured,
            profile: cache.profile,
            ...(emitOptions ? { emitOptions } : {}),
          };
          cache.hotItems.set(pc, item);
          if (cache.directLinkedPcs.has(pc)) {
            cache.directTargetsDirty = true;
          }
          this.registerCompiledMeta(cache, pc, candidate, false);
          harvested.push(pc);
          continue;
        }
      } else {
        this.releaseHotProfileSlot(cache, pc);
      }

      if (prev) {
        cache.hotItems.set(pc, this.stripHotProfileItem(prev));
        harvested.push(pc);
      }
    }
    return harvested;
  }

  private finishHotProfile(
    cache: WasmProfileCache,
    entryPc: number,
    liveA: number,
    liveD: number,
    currentCycle: bigint,
  ): void {
    const pc = entryPc & 0x7fff;
    const alloc = cache.hotProfileAllocs.get(pc);
    cache.hotProfileState[pc] = HotProfileState.DONE;
    const prev = cache.hotItems.get(pc);
    if (!alloc) {
      if (prev) {
        const stripped = this.stripHotProfileItem(prev);
        const t0 = performance.now();
        this.instantiateBatch(cache, [stripped]);
        this.totalCompileTimeMs += performance.now() - t0;
        this.recordHotItem(cache, stripped);
      }
      return;
    }

    const { candidate, appliedAny, appliedColdPcs } = this.compileUninstrumentedProfileResult(
      cache,
      pc,
      alloc,
      alloc.origLiveA ?? liveA,
      alloc.origLiveD ?? liveD,
    );
    this.releaseHotProfileSlot(cache, pc);

    let item: WasmRegionBatchItem;
    if (appliedAny && candidate) {
      const monitor = this.attachColdExitMonitor(cache, pc, appliedColdPcs, currentCycle);
      const emitOptions = this.withColdExitMonitor(candidate.emitOptions, monitor);
      item = {
        entryPc: pc,
        structured: candidate.structured,
        profile: cache.profile,
        ...(emitOptions ? { emitOptions } : {}),
      };
      this.registerCompiledMeta(cache, pc, candidate, false);
    } else if (prev) {
      item = this.stripHotProfileItem(prev);
    } else {
      return;
    }

    const t0 = performance.now();
    this.instantiateBatch(cache, [item]);
    this.totalCompileTimeMs += performance.now() - t0;
    this.recordHotItem(cache, item);
  }

  private handleColdExitCheck(
    cache: WasmProfileCache,
    sourcePc: number,
    coldPc: number,
    currentCycle: bigint,
  ): void {
    const pc = sourcePc & 0x7fff;
    const targetPc = coldPc & 0x7fff;
    const mon = cache.coldExitMonitors.get(pc);
    const slot = mon?.targetToSlot.get(targetPc);
    if (!mon || slot === undefined) {
      return;
    }
    const prevCycle = mon.lastCheckCycle.get(targetPc) ?? currentCycle;
    const elapsed = currentCycle - prevCycle;
    if (elapsed > BigInt(COLD_EXIT_HOT_WINDOW_CYCLES)) {
      this.views.branchProfile[slot] = 0;
      mon.lastCheckCycle.set(targetPc, currentCycle);
      return;
    }

    let blacklist = cache.blacklistedColdPcs.get(pc);
    if (!blacklist) {
      blacklist = new Set<number>();
      cache.blacklistedColdPcs.set(pc, blacklist);
    }
    blacklist.add(targetPc);

    const existingCold = cache.coldBranchPcs.get(pc);
    if (existingCold) {
      const remaining = existingCold.filter((cp) => cp !== targetPc);
      if (remaining.length > 0) {
        cache.coldBranchPcs.set(pc, remaining);
      } else {
        cache.coldBranchPcs.delete(pc);
      }
    }

    this.retireColdExitMonitor(cache, pc);
    this.coldExitUnsplitCount++;
    this.reinstallRegion(cache, pc, {
      liveRam: this.views.ram,
      allowIndirectProfile: false,
      allowHotProfile: false,
      currentCycle,
    });
  }

  private reinstallRegion(
    cache: WasmProfileCache,
    entryPc: number,
    options: {
      readonly liveRam?: Int16Array;
      readonly liveA?: number;
      readonly liveD?: number;
      readonly allowRegEq?: boolean;
      readonly allowRegEqA?: boolean;
      readonly allowRegEqD?: boolean;
      readonly observedIndirectTargets?: readonly number[];
      readonly allowIndirectProfile: boolean;
      readonly allowHotProfile?: boolean;
      readonly excludedPcs?: readonly number[];
      readonly profiledEntryD?: number;
      readonly skipStaticGuardEq?: boolean;
      readonly reportGuardFallback?: boolean;
      readonly currentCycle?: bigint;
    },
  ): CompiledCandidate | null {
    const analysis = this.analysis;
    if (!analysis) return null;
    this.releaseHotProfileSlot(cache, entryPc);
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    const effectiveCold = options.excludedPcs ?? cache.coldBranchPcs.get(entryPc);
    const effectiveOpts = {
      ...options,
      ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
      ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
      excludedPcs: effectiveCold,
      profiledEntryD:
        (disabledMask & 2) === 0
          ? (options.profiledEntryD ?? cache.profiledEntryD.get(entryPc))
          : undefined,
    };
    const t0 = performance.now();
    const candidate = this.compileWithSafetyFallback(
      cache,
      analysis,
      entryPc,
      cache.profile,
      effectiveOpts,
    );
    const monitor = this.attachColdExitMonitor(
      cache,
      entryPc,
      effectiveCold,
      options.currentCycle ?? this.jitCyclesExecuted,
    );
    const emitOptions = this.withColdExitMonitor(candidate.emitOptions, monitor);
    const item: WasmRegionBatchItem = {
      entryPc,
      structured: candidate.structured,
      profile: cache.profile,
      ...(emitOptions ? { emitOptions } : {}),
    };
    this.instantiateBatch(cache, [item]);
    this.totalCompileTimeMs += performance.now() - t0;
    this.recordHotItem(cache, item);
    this.registerCompiledMeta(cache, entryPc, candidate, false);
    return candidate;
  }

  private handleGuardFallback(
    cache: WasmProfileCache,
    entryPc: number,
    missedPc: number,
    exhaustedBudgetInFallback: boolean,
    currentCycle = this.jitCyclesExecuted,
  ): void {
    const analysis = this.analysis;
    if (!analysis || !cache.profile.speculativeGuards) {
      return;
    }
    const recompiles = cache.recompileCounts[entryPc] ?? 0;
    if (recompiles >= MAX_GUARD_RECOMPILES) {
      if (
        cache.directTargetsDirty &&
        cache.directLinkedPcs.has(entryPc) &&
        cache.staleRelinkCount < MAX_STALE_RELINKS &&
        cache.hotItems.size >= 2 &&
        cache.hotItems.size <= MAX_RELINK_REGIONS
      ) {
        cache.staleGuardFallbackHits++;
        if (cache.staleGuardFallbackHits >= GUARD_RECOMPILE_THRESHOLD) {
          cache.staleRelinkCount++;
          this.staleRelinkCount++;
          this.relinkCacheHotRegions(cache);
        }
      }
      return;
    }
    const prevSig = cache.guardSignatures.get(entryPc);
    const isIndirectSpec = cache.indirectState[entryPc] === IndirectState.SPECIALIZED;
    const threshold = GUARD_RECOMPILE_THRESHOLD << (cache.guardMissBackoff[entryPc] ?? 0);

    if (isIndirectSpec) {
      let missMap = cache.guardMissTargets.get(entryPc);
      if (!missMap) {
        missMap = new Map<number, number>();
        cache.guardMissTargets.set(entryPc, missMap);
      }
      missMap.set(missedPc, (missMap.get(missedPc) ?? 0) + 1);
    }
    const misses =
      exhaustedBudgetInFallback && prevSig !== undefined
        ? threshold
        : (cache.guardMissCounts[entryPc] ?? 0) + 1;
    if (misses < threshold) {
      cache.guardMissCounts[entryPc] = misses;
      return;
    }

    cache.guardMissCounts[entryPc] = 0;
    const missMap = cache.guardMissTargets.get(entryPc);
    cache.guardMissTargets.delete(entryPc);
    cache.recompileCounts[entryPc] = recompiles + 1;

    const hitRegA = prevSig?.includes('reg0=') === true;
    const hitRegD = prevSig?.includes('reg1=') === true;
    if (hitRegA) {
      cache.disabledRegEqMask[entryPc] = (cache.disabledRegEqMask[entryPc] ?? 0) | 1;
    }
    if (hitRegD) {
      cache.disabledRegEqMask[entryPc] = (cache.disabledRegEqMask[entryPc] ?? 0) | 2;
      cache.profiledEntryD.delete(entryPc);
    }
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    const coldPcs = cache.coldBranchPcs.get(entryPc);
    const profD = (disabledMask & 2) === 0 ? cache.profiledEntryD.get(entryPc) : undefined;

    let rangeCandidate: CompiledCandidate | null = null;
    if (prevSig) {
      this.releaseHotProfileSlot(cache, entryPc);
      const isFinalAttempt = recompiles + 1 >= MAX_GUARD_RECOMPILES;
      const t0 = performance.now();
      rangeCandidate = this.compileWithSafetyFallback(cache, analysis, entryPc, cache.profile, {
        liveRam: this.views.ram,
        ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
        ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
        observedIndirectTargets: cache.prevPicTargets.get(entryPc),
        excludedPcs: coldPcs,
        profiledEntryD: profD,
        allowIndirectProfile: false,
        allowHotProfile: false,
        reportGuardFallback: !isFinalAttempt,
      });
      const nextSig = formatRangeGuardSignature(rangeCandidate.guards);
      if (nextSig.length > 0 && nextSig !== prevSig) {
        const monitor = this.attachColdExitMonitor(cache, entryPc, coldPcs, currentCycle);
        const emitOptions = this.withColdExitMonitor(rangeCandidate.emitOptions, monitor);
        const item: WasmRegionBatchItem = {
          entryPc,
          structured: rangeCandidate.structured,
          profile: cache.profile,
          ...(emitOptions ? { emitOptions } : {}),
        };
        this.instantiateBatch(cache, [item]);
        this.totalCompileTimeMs += performance.now() - t0;
        this.recordHotItem(cache, item);
        this.registerCompiledMeta(cache, entryPc, rangeCandidate, false);
        this.guardRecompileCount++;
        return;
      }
      if (nextSig.length === 0 && !isIndirectSpec) {
        const monitor = this.attachColdExitMonitor(cache, entryPc, coldPcs, currentCycle);
        const emitOptions = this.withColdExitMonitor(rangeCandidate.emitOptions, monitor);
        const item: WasmRegionBatchItem = {
          entryPc,
          structured: rangeCandidate.structured,
          profile: cache.profile,
          ...(emitOptions ? { emitOptions } : {}),
        };
        this.instantiateBatch(cache, [item]);
        this.totalCompileTimeMs += performance.now() - t0;
        this.recordHotItem(cache, item);
        cache.recompileCounts[entryPc] = MAX_GUARD_RECOMPILES;
        this.registerCompiledMeta(cache, entryPc, rangeCandidate, false);
        this.guardRecompileCount++;
        return;
      }
      this.totalCompileTimeMs += performance.now() - t0;
    }

    if (isIndirectSpec) {
      const prevTargets = cache.prevPicTargets.get(entryPc);
      if (prevTargets && prevTargets.length < MAX_PIC_TARGETS && missMap && missMap.size > 0) {
        let totalMisses = 0;
        let topPc = -1;
        let topHits = 0;
        for (const [mPc, hits] of missMap) {
          totalMisses += hits;
          if (hits > topHits) {
            topHits = hits;
            topPc = mPc;
          }
        }
        if (
          topPc >= 0 &&
          !prevTargets.includes(topPc) &&
          totalMisses > 0 &&
          topHits * 4 >= totalMisses * 3
        ) {
          const extendedTargets = [topPc, ...prevTargets];
          const extRes = this.reinstallRegion(cache, entryPc, {
            liveRam: this.views.ram,
            observedIndirectTargets: extendedTargets,
            allowIndirectProfile: false,
            reportGuardFallback: recompiles + 1 < MAX_GUARD_RECOMPILES,
          });
          if (
            extRes &&
            (hasSwitchPcNode(extRes.structured.body) || extRes.guards.some((g) => g.kind === 'Eq'))
          ) {
            cache.indirectState[entryPc] = IndirectState.SPECIALIZED;
            cache.prevPicTargets.set(entryPc, extendedTargets);
            cache.guardMissBackoff[entryPc] = 0;
            this.picRecompileCount++;
            return;
          }
        }
      }
      if (recompiles + 1 >= MAX_GUARD_RECOMPILES) {
        this.reinstallRegion(cache, entryPc, {
          liveRam: this.views.ram,
          allowIndirectProfile: false,
          skipStaticGuardEq: true,
          reportGuardFallback: false,
        });
        cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
        cache.prevPicTargets.delete(entryPc);
        return;
      }
      const res = this.reinstallRegion(cache, entryPc, {
        liveRam: this.views.ram,
        allowIndirectProfile: true,
        skipStaticGuardEq: true,
      });
      if (res?.profilingIndirect) {
        cache.indirectState[entryPc] = IndirectState.PROFILING;
        cache.indirectProfiles.delete(entryPc);
      } else {
        cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
        cache.prevPicTargets.delete(entryPc);
      }
      return;
    }

    cache.recompileCounts[entryPc] = MAX_GUARD_RECOMPILES;
    if (rangeCandidate) {
      const t0 = performance.now();
      const monitor = this.attachColdExitMonitor(cache, entryPc, coldPcs, currentCycle);
      const emitOptions = this.withColdExitMonitor({ reportGuardFallback: false }, monitor);
      const item: WasmRegionBatchItem = {
        entryPc,
        structured: rangeCandidate.structured,
        profile: cache.profile,
        emitOptions,
      };
      this.instantiateBatch(cache, [item]);
      this.totalCompileTimeMs += performance.now() - t0;
      this.recordHotItem(cache, item);
      this.registerCompiledMeta(cache, entryPc, rangeCandidate, false);
    } else {
      this.reinstallRegion(cache, entryPc, {
        liveRam: this.views.ram,
        allowIndirectProfile: false,
        reportGuardFallback: false,
        currentCycle,
      });
    }
  }

  private compileWithSafetyFallback(
    cache: WasmProfileCache,
    analysis: RomStaticAnalysis,
    entryPc: number,
    profile: CompileProfile,
    options?: {
      readonly liveRam?: Int16Array;
      readonly liveA?: number;
      readonly liveD?: number;
      readonly allowRegEq?: boolean;
      readonly allowRegEqA?: boolean;
      readonly allowRegEqD?: boolean;
      readonly observedIndirectTargets?: readonly number[];
      readonly allowIndirectProfile?: boolean;
      readonly allowHotProfile?: boolean;
      readonly excludedPcs?: readonly number[];
      readonly profiledEntryD?: number;
      readonly skipStaticGuardEq?: boolean;
      readonly reportGuardFallback?: boolean;
    },
  ): CompiledCandidate {
    const compileOnce = (
      activeProfile: CompileProfile,
      planOptions?: Partial<RegionPlanOptions>,
      allowProfile = false,
      allowHotProf = false,
    ): CompiledCandidate => {
      const { plan, structured, guards, wasCapped, entryDUseKind } = compileRegion(
        this.views.rom,
        this.cpu.romLength,
        analysis,
        entryPc,
        activeProfile,
        {
          planOptions,
          ...(options?.liveRam ? { liveRam: options.liveRam } : {}),
          ...(options?.liveA !== undefined ? { liveA: options.liveA } : {}),
          ...(options?.liveD !== undefined ? { liveD: options.liveD } : {}),
          ...(options?.allowRegEq !== undefined ? { allowRegEq: options.allowRegEq } : {}),
          ...(options?.allowRegEqA !== undefined ? { allowRegEqA: options.allowRegEqA } : {}),
          ...(options?.allowRegEqD !== undefined ? { allowRegEqD: options.allowRegEqD } : {}),
          ...(options?.observedIndirectTargets
            ? { observedIndirectTargets: options.observedIndirectTargets }
            : {}),
          ...(options?.excludedPcs ? { excludedPcs: options.excludedPcs } : {}),
          ...(options?.profiledEntryD !== undefined
            ? { profiledEntryD: options.profiledEntryD }
            : {}),
        },
      );
      const entryStaticId = plan.blocks[0]?.staticBlockId ?? -1;
      const entryPreds =
        entryStaticId >= 0 ? (analysis.blocks[entryStaticId]?.preds.length ?? 0) : 0;
      const profilingIndirect =
        allowProfile &&
        activeProfile.speculativeGuards &&
        !structured.hasLoop &&
        !hasSwitchPcNode(structured.body) &&
        !guards.some((g) => g.kind === 'Eq') &&
        plan.blocks.length <= MAX_PROFILE_CANDIDATE_BLOCKS &&
        countPlanInstrs(plan) <= MAX_PROFILE_CANDIDATE_INSTRS &&
        entryPreds <= MAX_PROFILE_CANDIDATE_PREDS &&
        hasProfileableIndirectExit(structured.body);

      let hotProfile: HotProfileEmitConfig | undefined;
      let hotProfileAlloc: HotProfileAllocation | undefined;
      if (
        allowHotProf &&
        (this.enableBranchProfile || this.enableEntryDProfile) &&
        activeProfile.speculativeGuards &&
        !profilingIndirect &&
        !structured.hasLoop
      ) {
        const ifTargets =
          this.enableBranchProfile && wasCapped
            ? collectHotProfileIfTargets(structured.body, entryPc)
            : [];
        const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
        const wantEntryD =
          this.enableEntryDProfile &&
          (entryDUseKind === 'indirect' ||
            entryDUseKind === 'addr' ||
            entryDUseKind === 'branch') &&
          entryPreds <= MAX_ENTRY_D_PROFILE_PREDS &&
          (disabledMask & 2) === 0 &&
          options?.profiledEntryD === undefined &&
          !guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.D);
        if (ifTargets.length > 0 || wantEntryD) {
          const slotCount = 1 + (wantEntryD ? 2 : 0) + ifTargets.length * 2;
          const baseSlot = cache.profileSlots.allocate(slotCount, this.views.branchProfile);
          if (baseSlot >= 0) {
            const entryCountSlot = baseSlot;
            let cursor = baseSlot + 1;
            const entryDSlot = wantEntryD ? cursor : -1;
            if (wantEntryD) cursor += 2;
            const ifArmSlots = new Map<
              StructuredNode,
              { readonly thenSlot: number; readonly elseSlot: number }
            >();
            const arms: Omit<BranchIfArmSpec, 'node'>[] = [];
            for (const t of ifTargets) {
              const thenSlot = cursor;
              const elseSlot = cursor + 1;
              cursor += 2;
              ifArmSlots.set(t.node, { thenSlot, elseSlot });
              arms.push({
                thenPc: t.thenPc,
                elsePc: t.elsePc,
                thenOps: t.thenOps,
                elseOps: t.elseOps,
                thenSlot,
                elseSlot,
              });
            }
            hotProfile = {
              entryCountSlot,
              entryDSlot,
              ifArmSlots,
              sampleLimit: wantEntryD ? BRANCH_PROFILE_SAMPLES : 0,
            };
            hotProfileAlloc = {
              baseSlot,
              slotCount,
              entryDSlot,
              arms,
              origOps: countStructuredOps(structured.body),
              origGuards: guards.length,
              origHasLoop: structured.hasLoop,
              origWasCapped: wasCapped,
              ...(options?.liveA !== undefined ? { origLiveA: options.liveA } : {}),
              ...(options?.liveD !== undefined ? { origLiveD: options.liveD } : {}),
            };
          }
        }
      }

      const emitOptions: WasmEmitOptions | undefined =
        profilingIndirect || options?.reportGuardFallback === false || hotProfile !== undefined
          ? {
              ...(profilingIndirect ? { profileIndirectExits: true } : {}),
              ...(options?.reportGuardFallback === false ? { reportGuardFallback: false } : {}),
              ...(hotProfile ? { hotProfile } : {}),
            }
          : undefined;
      return {
        structured,
        guards,
        ...(emitOptions ? { emitOptions } : {}),
        profilingIndirect,
        wasCapped,
        ...(hotProfileAlloc ? { hotProfileAlloc } : {}),
      };
    };

    const primaryPlanOptions = options?.skipStaticGuardEq
      ? { ...this.planOptions, enableGuardedTracing: false }
      : this.planOptions;

    try {
      return compileOnce(
        profile,
        primaryPlanOptions,
        options?.allowIndirectProfile === true,
        options?.allowHotProfile === true,
      );
    } catch (err) {
      console.warn(
        `[TurboHack WASM JIT] Speculative compile fallback at PC ${entryPc}:`,
        err instanceof Error ? err.message : String(err),
      );
      const safeProfile = profile.speculativeGuards
        ? makeCompileProfile(
            profile.illegalAccessMode,
            profile.countVramWrites,
            profile.hardwareAlu,
            profile.isShared,
            false,
            profile.allowHighBitJump,
            profile.pluginsEnabled,
          )
        : profile;
      try {
        return compileOnce(safeProfile, this.planOptions, false, false);
      } catch {
        return compileOnce(
          safeProfile,
          {
            ...this.planOptions,
            maxAcyclicBlocks: 1,
            maxContinuationHops: 0,
            enableLinearFusion: false,
            enableGuardedPointerSsa: false,
            enableGuardedTracing: false,
            enableIndirectLoopClosing: false,
          },
          false,
          false,
        );
      }
    }
  }
}
