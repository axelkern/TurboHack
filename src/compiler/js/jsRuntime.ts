/**
 * Purpose: Step 1 JS Recompiler runtime managing the 32,768-slot direct PC dispatch table,
 * compile-profile caches, on-demand dynamic entry compilation, background compilation queue,
 * and exact-cycle handoff to the Reference Interpreter.
 * Public API: JsJitRuntime, EXACT_SAFETY_MARGIN, computeExactSafetyMargin.
 * Usage: const jit = new JsJitRuntime(views, cpu); jit.onRomLoaded(len); jit.runCycles(budget);
 */

import { isPasteActive } from '../../engine/memory/controlProtocol.js';
import type { MmioBus } from '../../engine/plugins/mmioBus.js';
import { MMIO_UNMAPPED, MmioWriteResult } from '../../engine/plugins/types.js';
import {
  DEFAULT_SAFEPOINT_POLL_CYCLES,
  MAX_SAFEPOINT_POLL_CYCLES,
  MIN_SAFEPOINT_POLL_CYCLES,
} from '../../engine/runtime/pacing.js';
import { recordWarningEvent } from '../../engine/memory/warningLog.js';
import {
  CpuFeatureFlag,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  JIT_LOG_MAX_ENTRIES,
  JitLogHeaderIndex,
  MAX_ROM_WORDS,
  StatusIndex,
  TelemetryFlag,
  type ErrorCodeValue,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../../engine/memory/memoryLayout.js';
import type {
  HackInterpreter,
  InterpreterFault,
  StepRunResult,
} from '../../platforms/hack/interpreter.js';
import {
  analyzeRom,
  DEFAULT_REGION_PLAN_OPTIONS,
  MAX_LOOP_REGION_INSTRS,
  type RegionPlanOptions,
  type RomStaticAnalysis,
} from '../analyzer/staticAnalyzer.js';
import { compileRegion } from '../pipeline.js';
import { compileProfileKey, makeCompileProfile, type CompileProfile } from '../profile.js';
import type { StructuredNode } from '../structurer/structuredIr.js';
import {
  BlockExitCode,
  emitJsRegion,
  type JsEmitOptions,
  StateIndex,
  type BlockFn,
} from './jsEmitter.js';

/** Default conservative cycle margin reserved for exact-cycle Interpreter tail completion. */
export const EXACT_SAFETY_MARGIN = 300;

const SAFETY_MARGIN_HEADROOM = 44;

/**
 * Computes the conservative cycle margin reserved for exact-cycle Interpreter tail completion
 * based on the active region instruction budget (never below `EXACT_SAFETY_MARGIN`).
 */
export function computeExactSafetyMargin(planOptions?: Partial<RegionPlanOptions>): number {
  const maxAcyclic = planOptions?.maxAcyclicInstrs ?? DEFAULT_REGION_PLAN_OPTIONS.maxAcyclicInstrs;
  const maxSingleRegion = Math.max(maxAcyclic, MAX_LOOP_REGION_INSTRS);
  return Math.max(EXACT_SAFETY_MARGIN, maxSingleRegion + SAFETY_MARGIN_HEADROOM);
}

const GUARD_RECOMPILE_THRESHOLD = 16;
const MAX_GUARD_RECOMPILES = 4;
const MAX_GUARD_MISS_BACKOFF = 8; // Up to 16 << 8 = 4096 misses before re-checking a rare-blip PIC
const INDIRECT_PROFILE_SAMPLES = 64;
const MAX_PIC_TARGETS = 3;
const PIC_MIN_TARGET_HITS = 3; // >= ~5% of 64 samples (captures 3rd hot jump-table arm like Life-128)
const PIC_MIN_TOTAL_HITS = 52; // >= ~81% cumulative coverage across top <= 3 targets
const MAX_PROFILE_CANDIDATE_BLOCKS = 3;
const MAX_PROFILE_CANDIDATE_INSTRS = 40;
const MAX_PROFILE_CANDIDATE_PREDS = 7;

const IndirectState = {
  IDLE: 0,
  PROFILING: 1,
  SPECIALIZED: 2,
  MEGAMORPHIC: 3,
} as const;

const compileMissStub: BlockFn = () => BlockExitCode.COMPILE_MISS;

function formatRangeGuardSignature(guards: ReturnType<typeof compileRegion>['guards']): string {
  const parts: string[] = [];
  for (const g of guards) {
    if (g.kind === 'Range') {
      parts.push(`${g.ramAddr}:${g.minInclusive}..${g.maxExclusive}`);
    } else if (g.kind === 'RegEq') {
      parts.push(`reg${g.slot}=${g.expectedValue}`);
    }
  }
  return parts.join(',');
}

function hasSwitchPcNode(node: StructuredNode): boolean {
  switch (node.kind) {
    case 'SwitchPc':
      return true;
    case 'Seq':
      return node.nodes.some(hasSwitchPcNode);
    case 'Loop':
      return hasSwitchPcNode(node.body);
    case 'If':
      return (
        hasSwitchPcNode(node.thenBranch) ||
        (node.elseBranch !== null && hasSwitchPcNode(node.elseBranch))
      );
    case 'Guard':
      return hasSwitchPcNode(node.fastBranch) || hasSwitchPcNode(node.fallbackBranch);
    case 'DispatchLoop':
      return node.cases.some((c) => hasSwitchPcNode(c.body));
    default:
      return false;
  }
}

function hasProfileableIndirectExit(node: StructuredNode): boolean {
  switch (node.kind) {
    case 'Exit':
      return node.target.kind === 'Indirect';
    case 'Seq':
      return node.nodes.some(hasProfileableIndirectExit);
    case 'If':
      return (
        hasProfileableIndirectExit(node.thenBranch) ||
        (node.elseBranch !== null && hasProfileableIndirectExit(node.elseBranch))
      );
    case 'Guard':
      // Only profile the hot fast path; guard fallbacks already return GUARD_FALLBACK.
      return hasProfileableIndirectExit(node.fastBranch);
    case 'Loop':
    case 'SwitchPc':
    case 'DispatchLoop':
    case 'ExitCond':
    default:
      return false;
  }
}

function countPlanInstrs(plan: ReturnType<typeof compileRegion>['plan']): number {
  let count = 0;
  for (const b of plan.blocks) {
    count += b.endPc - b.startPc;
  }
  return count;
}

interface IndirectProfileBucket {
  total: number;
  readonly counts: Map<number, number>;
}

interface ProfileCache {
  readonly profileKey: number;
  readonly profile: CompileProfile;
  readonly blocks: BlockFn[];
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
  compiledWords: number;
  compiledRegions: number;
  bgQueueCursor: number;
}

/**
 * Dynamic JS recompilation engine executing against `SharedMemoryViews` and synchronizing
 * transparently with `HackInterpreter`.
 */
export class JsJitRuntime {
  private readonly views: SharedMemoryViews;
  private readonly cpu: HackInterpreter;
  private readonly state = new Int32Array(9);
  private readonly caches = new Map<number, ProfileCache>();

  private readonly planOptions?: Partial<RegionPlanOptions>;
  private readonly exactSafetyMargin: number;
  private safepointPollCycles = DEFAULT_SAFEPOINT_POLL_CYCLES;
  private analysis: RomStaticAnalysis | null = null;
  private mmioBus: MmioBus | null = null;

  jitCyclesExecuted = 0n;
  interpreterFallbackCycles = 0n;
  totalCompileTimeMs = 0;
  guardRecompileCount = 0;
  picRecompileCount = 0;

  /**
   * Constructs a JS JIT runtime sharing memory and state with `cpu`.
   */
  constructor(
    views: SharedMemoryViews,
    cpu: HackInterpreter,
    planOptions?: Partial<RegionPlanOptions>,
    mmioBus?: MmioBus | null,
  ) {
    this.views = views;
    this.cpu = cpu;
    this.planOptions = planOptions;
    this.mmioBus = mmioBus ?? null;
    this.exactSafetyMargin = computeExactSafetyMargin(planOptions);
  }

  /** Attaches or detaches the live MMIO plugin dispatch bus. */
  setMmioBus(bus: MmioBus | null): void {
    this.mmioBus = bus;
    this.onPluginsConfigChanged();
  }

  /** Evicts plugin-enabled JIT caches so live plugin changes take effect immediately. */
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

  /**
   * Returns the conservative trailing cycle margin delegated to `HackInterpreter` in exact-budget mode.
   */
  getExactSafetyMargin(): number {
    return this.exactSafetyMargin;
  }

  /**
   * Returns the active external-event safepoint poll quantum in cycles.
   */
  getSafepointPollCycles(): number {
    return this.safepointPollCycles;
  }

  /**
   * Updates the external-event safepoint poll quantum, clamped to `[MIN, MAX]`.
   */
  setSafepointPollCycles(cycles: number): void {
    this.safepointPollCycles = Math.max(
      MIN_SAFEPOINT_POLL_CYCLES,
      Math.min(MAX_SAFEPOINT_POLL_CYCLES, cycles | 0),
    );
  }

  /**
   * Re-analyzes the loaded ROM and clears all compiled profile caches.
   */
  onRomLoaded(romLength: number): void {
    this.caches.clear();
    this.jitCyclesExecuted = 0n;
    this.interpreterFallbackCycles = 0n;
    this.totalCompileTimeMs = 0;
    this.guardRecompileCount = 0;
    this.picRecompileCount = 0;
    this.analysis = analyzeRom(this.views.rom, romLength);
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = 0;
    this.resetSharedJitLog();
  }

  /**
   * Returns static analysis results for the currently loaded ROM, if available.
   */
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

  /**
   * Returns compiled ROM word count for the active compile profile.
   */
  getCompiledWordCount(): number {
    const profile = this.getActiveProfile();
    const cache = this.caches.get(compileProfileKey(profile));
    return cache?.compiledWords ?? 0;
  }

  /**
   * Returns compiled entry PCs in hot-first compile order for the active compile profile.
   */
  getCompiledEntries(): readonly number[] {
    const profile = this.getActiveProfile();
    const cache = this.caches.get(compileProfileKey(profile));
    return cache?.compiledEntries ?? [];
  }

  /**
   * Background incremental compilation scheduler: compiles up to `maxRegions` uncompiled
   * priority entry points for the active compile profile.
   */
  compileBackgroundBatch(maxRegions = 4): number {
    if (!this.analysis || this.cpu.romLength === 0) {
      return 0;
    }
    const cache = this.getOrCreateCache(this.getActiveProfile());
    this.ensureJitLogSynced(cache);
    const entries = this.analysis.priorityEntryPcs;
    let compiledNow = 0;

    while (cache.bgQueueCursor < entries.length && compiledNow < maxRegions) {
      const entryPc = entries[cache.bgQueueCursor++];
      if (entryPc === undefined || entryPc >= this.cpu.romLength) {
        continue;
      }
      if (cache.blocks[entryPc] === compileMissStub) {
        this.compileEntry(cache, entryPc);
        compiledNow++;
      }
    }

    return compiledNow;
  }

  /**
   * Compiles the region starting at `entryPc` (if not already cached) and installs it into
   * the 32,768-slot dispatch table.
   */
  compileRegionForActiveProfile(entryPc: number): void {
    if (!this.analysis) {
      this.onRomLoaded(this.cpu.romLength);
    }
    const cache = this.getOrCreateCache(this.getActiveProfile());
    const pc = entryPc & 0x7fff;
    if (pc < this.cpu.romLength && cache.blocks[pc] === compileMissStub) {
      this.compileEntry(cache, pc);
    }
  }

  /**
   * Executes up to `budget` cycles via compiled JS blocks.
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
      const { ram, ctrl, status, isShared } = this.views;
      const blocks = cache.blocks;
      const state = this.state;
      const romLength = this.cpu.romLength;
      const expectedEpoch = isShared
        ? Atomics.load(ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH)
        : (ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] ?? 0);

      const pollQuantum = this.safepointPollCycles;
      let remainingTotal = jitBudget;
      let pendingCycles = 0;
      let sliceBudget = 0;
      state[StateIndex.A] = this.cpu.regA;
      state[StateIndex.D] = this.cpu.regD;
      state[StateIndex.PC] = this.cpu.regPc & 0x7fff;
      state[StateIndex.BUDGET] = 0;
      state[StateIndex.VRAM_WRITES] = 0;
      state[StateIndex.WARNINGS] = 0;
      state[StateIndex.FAULT_CODE] = ErrorCode.NONE;
      state[StateIndex.FAULT_ADDR] = 0;
      state[StateIndex.FAST_HALT_ENABLED] = allowFastHalt && !exactBudget ? 1 : 0;

      while (remainingTotal > 0) {
        sliceBudget = remainingTotal > pollQuantum ? pollQuantum : remainingTotal;
        state[StateIndex.BUDGET] = sliceBudget;

        while ((state[StateIndex.BUDGET] ?? 0) > 0) {
          const pc = (state[StateIndex.PC] ?? 0) & 0x7fff;
          if (pc >= romLength) {
            const remaining = state[StateIndex.BUDGET] ?? 0;
            const ran = pendingCycles + (sliceBudget - remaining);
            pendingCycles = 0;
            remainingTotal -= sliceBudget - remaining;
            totalExecuted += this.commitStateDeltas(state, status, ran);
            const stepFault = this.cpu.stepOne();
            if (stepFault) {
              return { cyclesExecuted: totalExecuted, fault: stepFault };
            }
            totalExecuted += 1;
            this.interpreterFallbackCycles += 1n;
            remainingTotal -= 1;
            sliceBudget = remaining - 1;
            state[StateIndex.A] = this.cpu.regA;
            state[StateIndex.D] = this.cpu.regD;
            state[StateIndex.PC] = this.cpu.regPc & 0x7fff;
            state[StateIndex.BUDGET] = sliceBudget;
            continue;
          }

          const fn = blocks[pc] ?? compileMissStub;
          const exitCode = fn(ram, state);

          if (exitCode === BlockExitCode.CONTINUE) {
            continue;
          }
          if (exitCode === BlockExitCode.EXTERNAL_EVENT) {
            const remaining = state[StateIndex.BUDGET] ?? 0;
            totalExecuted += this.commitStateDeltas(
              state,
              status,
              pendingCycles + (sliceBudget - remaining),
            );
            this.cpu.syncKeyboardRegister();
            return { cyclesExecuted: totalExecuted, fault: null };
          }
          if (exitCode === BlockExitCode.SUSPECT_HALT) {
            const remaining = state[StateIndex.BUDGET] ?? 0;
            totalExecuted += this.commitStateDeltas(
              state,
              status,
              pendingCycles + (sliceBudget - remaining),
            );
            this.cpu.syncKeyboardRegister();
            return { cyclesExecuted: totalExecuted, fault: null, suspectHalt: true };
          }
          if (exitCode === BlockExitCode.FAULT) {
            const remaining = state[StateIndex.BUDGET] ?? 0;
            totalExecuted += this.commitStateDeltas(
              state,
              status,
              pendingCycles + (sliceBudget - remaining),
            );
            const faultCode = ((state[StateIndex.FAULT_CODE] ?? ErrorCode.NONE) ||
              ErrorCode.ILLEGAL_PC) as ErrorCodeValue;
            const fault: InterpreterFault = {
              code: faultCode,
              pc: this.cpu.regPc,
              address: state[StateIndex.FAULT_ADDR] ?? 0,
            };
            this.cpu.lastFault = fault;
            status[StatusIndex.ERROR_CODE] = fault.code;
            status[StatusIndex.ERROR_PC] = fault.pc;
            status[StatusIndex.ERROR_ADDR] = fault.address;
            this.cpu.syncKeyboardRegister();
            return { cyclesExecuted: totalExecuted, fault };
          }
          this.handleRuntimeExit(cache, pc, exitCode);
        }

        const leftover = state[StateIndex.BUDGET] ?? 0;
        const chunkRan = sliceBudget - leftover;
        pendingCycles += chunkRan;
        remainingTotal -= chunkRan;
        sliceBudget = leftover;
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

      totalExecuted += this.commitStateDeltas(state, status, pendingCycles);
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

  private commitStateDeltas(state: Int32Array, status: Int32Array, ran: number): number {
    this.cpu.regA = state[StateIndex.A] ?? 0;
    this.cpu.regD = state[StateIndex.D] ?? 0;
    this.cpu.regPc = (state[StateIndex.PC] ?? 0) & 0x7fff;
    if (ran !== 0) {
      this.cpu.cycles += BigInt(ran);
      this.jitCyclesExecuted += BigInt(ran);
    }
    const vramDelta = state[StateIndex.VRAM_WRITES] ?? 0;
    if (vramDelta > 0) {
      this.cpu.vramWrites += BigInt(vramDelta);
      state[StateIndex.VRAM_WRITES] = 0;
    }
    const warnDelta = state[StateIndex.WARNINGS] ?? 0;
    if (warnDelta > 0) {
      this.cpu.warningCount += warnDelta;
      status[StatusIndex.WARNING_COUNT] =
        this.cpu.warningCount >= 0x7fffffff ? 0x7fffffff : this.cpu.warningCount;
      state[StateIndex.WARNINGS] = 0;
    }
    return ran;
  }

  private handleRuntimeExit(cache: ProfileCache, pc: number, exitCode: number): void {
    if (exitCode === BlockExitCode.INDIRECT_PROFILE) {
      this.recordIndirectSample(cache, pc, (this.state[StateIndex.PC] ?? 0) & 0x7fff);
    } else if (exitCode === BlockExitCode.GUARD_FALLBACK) {
      this.handleGuardFallback(cache, pc, (this.state[StateIndex.BUDGET] ?? 0) <= 0);
    } else if (exitCode === BlockExitCode.COMPILE_MISS) {
      this.compileEntry(
        cache,
        pc,
        this.views.ram,
        this.state[StateIndex.A],
        this.state[StateIndex.D],
      );
    }
  }

  private getOrCreateCache(profile: CompileProfile): ProfileCache {
    const key = compileProfileKey(profile);
    let cache = this.caches.get(key);
    if (!cache) {
      const blocks = new Array<BlockFn>(MAX_ROM_WORDS).fill(compileMissStub);
      cache = {
        profileKey: key,
        profile,
        blocks,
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
        compiledWords: 0,
        compiledRegions: 0,
        bgQueueCursor: 0,
      };
      this.caches.set(key, cache);
    }
    return cache;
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

  private ensureJitLogSynced(cache: ProfileCache): void {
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

  private appendSharedJitLog(cache: ProfileCache, entryPc: number): void {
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

  private compileEntry(
    cache: ProfileCache,
    entryPc: number,
    liveRam?: Int16Array,
    liveA?: number,
    liveD?: number,
  ): BlockFn {
    const analysis = this.analysis;
    if (!analysis) {
      return compileMissStub;
    }
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    const t0 = performance.now();
    const { structured, guards, emitted, profilingIndirect } = this.compileWithSafetyFallback(
      analysis,
      entryPc,
      cache.profile,
      {
        liveRam,
        ...(liveA !== undefined ? { liveA } : {}),
        ...(liveD !== undefined ? { liveD } : {}),
        ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
        ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
        allowIndirectProfile:
          cache.profile.speculativeGuards &&
          (cache.indirectState[entryPc] ?? IndirectState.IDLE) === IndirectState.IDLE,
      },
    );
    this.totalCompileTimeMs += performance.now() - t0;

    cache.blocks[entryPc] = emitted.fn;
    cache.compiledRegions++;
    cache.compiledEntries.push(entryPc);
    const sig = formatRangeGuardSignature(guards);
    if (sig.length > 0) {
      cache.guardSignatures.set(entryPc, sig);
    }
    if (profilingIndirect) {
      cache.indirectState[entryPc] = IndirectState.PROFILING;
    }
    for (const pc of structured.coveredPcs) {
      if (cache.compiledMask[pc] === 0) {
        cache.compiledMask[pc] = 1;
        cache.compiledWords++;
      }
    }
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = cache.compiledWords;
    this.appendSharedJitLog(cache, entryPc);
    return emitted.fn;
  }

  private recordIndirectSample(cache: ProfileCache, entryPc: number, targetPc: number): void {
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
      // Megamorphic indirect dispatcher: re-emit once without profiling overhead.
      this.reinstallRegion(cache, entryPc, {
        liveRam: this.views.ram,
        allowIndirectProfile: false,
        skipStaticGuardEq: true,
      });
      cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
      cache.prevPicTargets.delete(entryPc);
      return;
    }

    // If re-profiling after rare blips shows the existing PIC targets still cover the hot
    // traffic, keep them and exponentially back off future re-profile checks instead of
    // burning the recompile budget.
    const prevTargets = cache.prevPicTargets.get(entryPc);
    const unchangedSet =
      prevTargets !== undefined && hotTargets.every((tPc) => prevTargets.includes(tPc));

    // Merge previously specialized targets on phase shifts (up to MAX_PIC_TARGETS) so flip-backs hit immediately.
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

  private reinstallRegion(
    cache: ProfileCache,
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
      readonly skipStaticGuardEq?: boolean;
      readonly reportGuardFallback?: boolean;
    },
  ): {
    readonly structured: ReturnType<typeof compileRegion>['structured'];
    readonly guards: ReturnType<typeof compileRegion>['guards'];
  } | null {
    const analysis = this.analysis;
    if (!analysis) return null;
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    const effectiveOpts = {
      ...options,
      ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
      ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
    };
    const t0 = performance.now();
    const { structured, guards, emitted } = this.compileWithSafetyFallback(
      analysis,
      entryPc,
      cache.profile,
      effectiveOpts,
    );
    this.totalCompileTimeMs += performance.now() - t0;
    cache.blocks[entryPc] = emitted.fn;
    const sig = formatRangeGuardSignature(guards);
    if (sig.length > 0) {
      cache.guardSignatures.set(entryPc, sig);
    } else {
      cache.guardSignatures.delete(entryPc);
    }
    for (const pc of structured.coveredPcs) {
      if (cache.compiledMask[pc] === 0) {
        cache.compiledMask[pc] = 1;
        cache.compiledWords++;
      }
    }
    this.views.status[StatusIndex.COMPILED_ROM_WORDS] = cache.compiledWords;
    return { structured, guards };
  }

  private handleGuardFallback(
    cache: ProfileCache,
    entryPc: number,
    exhaustedBudgetInFallback: boolean,
  ): void {
    const analysis = this.analysis;
    if (!analysis || !cache.profile.speculativeGuards) {
      return;
    }
    const recompiles = cache.recompileCounts[entryPc] ?? 0;
    if (recompiles >= MAX_GUARD_RECOMPILES) {
      return;
    }
    const prevSig = cache.guardSignatures.get(entryPc);
    const isIndirectSpec = cache.indirectState[entryPc] === IndirectState.SPECIALIZED;

    const threshold = GUARD_RECOMPILE_THRESHOLD << (cache.guardMissBackoff[entryPc] ?? 0);
    if (isIndirectSpec) {
      const missedPc = (this.state[StateIndex.PC] ?? 0) & 0x7fff;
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

    // 1. Check whether live pointer values moved to a different constant-free RAM gap (P1 #4)
    // and permanently demote RegEq(A)/RegEq(D) when a register guard misses.
    const hitRegA = prevSig?.includes('reg0=') === true;
    const hitRegD = prevSig?.includes('reg1=') === true;
    if (hitRegA) {
      cache.disabledRegEqMask[entryPc] = (cache.disabledRegEqMask[entryPc] ?? 0) | 1;
    }
    if (hitRegD) {
      cache.disabledRegEqMask[entryPc] = (cache.disabledRegEqMask[entryPc] ?? 0) | 2;
    }
    const disabledMask = cache.disabledRegEqMask[entryPc] ?? 0;
    let rangeRecompiled: ReturnType<JsJitRuntime['compileWithSafetyFallback']> | null = null;
    if (prevSig) {
      const isFinalAttempt = recompiles + 1 >= MAX_GUARD_RECOMPILES;
      const t0 = performance.now();
      rangeRecompiled = this.compileWithSafetyFallback(analysis, entryPc, cache.profile, {
        liveRam: this.views.ram,
        ...((disabledMask & 1) !== 0 ? { allowRegEqA: false } : {}),
        ...((disabledMask & 2) !== 0 ? { allowRegEqD: false } : {}),
        observedIndirectTargets: cache.prevPicTargets.get(entryPc),
        allowIndirectProfile: false,
        reportGuardFallback: !isFinalAttempt,
      });
      this.totalCompileTimeMs += performance.now() - t0;

      const nextSig = formatRangeGuardSignature(rangeRecompiled.guards);
      if (nextSig.length > 0 && nextSig !== prevSig) {
        cache.blocks[entryPc] = rangeRecompiled.emitted.fn;
        cache.guardSignatures.set(entryPc, nextSig);
        this.guardRecompileCount++;
        return;
      }
      if (nextSig.length === 0 && !isIndirectSpec) {
        cache.blocks[entryPc] = rangeRecompiled.emitted.fn;
        cache.guardSignatures.delete(entryPc);
        cache.recompileCounts[entryPc] = MAX_GUARD_RECOMPILES;
        this.guardRecompileCount++;
        return;
      }
    }

    // 2. For specialized indirect exits (GuardEq / SwitchPc), directly extend when a dominant
    // new missed target fits within MAX_PIC_TARGETS (catching targets hidden behind inlined
    // continuations during initial profiling), otherwise re-profile on phase shift or demote.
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
      const res = this.compileWithSafetyFallback(analysis, entryPc, cache.profile, {
        liveRam: this.views.ram,
        allowIndirectProfile: true,
        skipStaticGuardEq: true,
      });
      cache.blocks[entryPc] = res.emitted.fn;
      if (res.profilingIndirect) {
        cache.indirectState[entryPc] = IndirectState.PROFILING;
        cache.indirectProfiles.delete(entryPc);
      } else {
        cache.indirectState[entryPc] = IndirectState.MEGAMORPHIC;
        cache.prevPicTargets.delete(entryPc);
      }
      return;
    }

    // Persistent unfixable guard fallback (e.g. overlapping Disjoint on 0-arg RET): cap retries
    // and silence future GUARD_FALLBACK returns so hot dispatch loops stay on exit code 0.
    cache.recompileCounts[entryPc] = MAX_GUARD_RECOMPILES;
    if (rangeRecompiled) {
      const silent = emitJsRegion(rangeRecompiled.structured, analysis, cache.profile, {
        reportGuardFallback: false,
      });
      cache.blocks[entryPc] = silent.fn;
    } else {
      this.reinstallRegion(cache, entryPc, {
        liveRam: this.views.ram,
        allowIndirectProfile: false,
        reportGuardFallback: false,
      });
    }
  }

  private compileWithSafetyFallback(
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
      readonly skipStaticGuardEq?: boolean;
      readonly reportGuardFallback?: boolean;
    },
  ): {
    readonly structured: ReturnType<typeof compileRegion>['structured'];
    readonly guards: ReturnType<typeof compileRegion>['guards'];
    readonly emitted: ReturnType<typeof emitJsRegion>;
    readonly profilingIndirect: boolean;
  } {
    const compileOnce = (
      activeProfile: CompileProfile,
      planOptions?: Partial<RegionPlanOptions>,
      allowProfile = false,
    ): {
      readonly structured: ReturnType<typeof compileRegion>['structured'];
      readonly guards: ReturnType<typeof compileRegion>['guards'];
      readonly emitted: ReturnType<typeof emitJsRegion>;
      readonly profilingIndirect: boolean;
    } => {
      const { plan, structured, guards } = compileRegion(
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
      const isWarnMode = activeProfile.illegalAccessMode === IllegalAccessMode.WARN;
      const pluginsEnabled = activeProfile.pluginsEnabled;
      const emitOpts: JsEmitOptions | undefined =
        profilingIndirect || options?.reportGuardFallback === false || isWarnMode || pluginsEnabled
          ? {
              ...(profilingIndirect ? { profileIndirectExits: true } : {}),
              ...(options?.reportGuardFallback === false ? { reportGuardFallback: false } : {}),
              ...(isWarnMode
                ? {
                    onWarn: (code: number, pc: number, addr: number) => {
                      recordWarningEvent(this.views, code as ErrorCodeValue, pc, addr);
                    },
                  }
                : {}),
              ...(pluginsEnabled
                ? {
                    mmioRead: (addr: number) =>
                      this.mmioBus ? this.mmioBus.readFast(addr) : MMIO_UNMAPPED,
                    mmioWrite: (addr: number, val: number) =>
                      this.mmioBus ? this.mmioBus.writeFast(addr, val) : MmioWriteResult.UNMAPPED,
                  }
                : {}),
            }
          : undefined;
      const emitted = emitJsRegion(structured, analysis, activeProfile, emitOpts);
      return { structured, guards, emitted, profilingIndirect };
    };

    const primaryPlanOptions = options?.skipStaticGuardEq
      ? { ...this.planOptions, enableGuardedTracing: false }
      : this.planOptions;

    try {
      return compileOnce(profile, primaryPlanOptions, options?.allowIndirectProfile === true);
    } catch (err) {
      console.warn(
        `[TurboHack JIT] Speculative compile fallback at PC ${entryPc}:`,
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
        return compileOnce(safeProfile, this.planOptions, false);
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
        );
      }
    }
  }
}
