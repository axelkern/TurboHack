/**
 * Purpose: Shared runtime constants and pure region-profiling helpers consumed by both
 * `JsJitRuntime` and `WasmJitRuntime` to keep guard/PIC/branch/entry-D heuristics consistent
 * across backends.
 * Public API: EXACT_SAFETY_MARGIN, computeExactSafetyMargin(), GUARD_RECOMPILE_THRESHOLD,
 * MAX_GUARD_RECOMPILES, MAX_GUARD_MISS_BACKOFF, INDIRECT_PROFILE_SAMPLES, MAX_PIC_TARGETS,
 * PIC_MIN_TARGET_HITS, PIC_MIN_TOTAL_HITS, MAX_PROFILE_CANDIDATE_BLOCKS,
 * MAX_PROFILE_CANDIDATE_INSTRS, MAX_PROFILE_CANDIDATE_PREDS, BRANCH_PROFILE_SAMPLES,
 * BRANCH_PROFILE_MIN_SAMPLES, BRANCH_PROFILE_MIN_IF_HITS, BRANCH_PROFILE_MIN_ARM_OPS,
 * ENTRY_D_BOYER_MOORE_MIN_NET, MAX_BRANCH_PROFILE_IFS, MAX_ENTRY_D_PROFILE_PREDS,
 * TINY_ROM_PROFILE_HARVEST_CYCLES, COLD_EXIT_CHECK_THRESHOLD, COLD_EXIT_HOT_WINDOW_CYCLES,
 * RETIRED_COLD_EXIT_COUNTER,
 * IndirectState, HotProfileState, IndirectProfileBucket, BranchIfArmSpec, HotProfileEmitConfig,
 * ColdExitMonitorConfig, ColdExitMonitorAllocation,
 * HotProfileAllocation, HotProfileAnalysis, ProfileSlotAllocator, formatRangeGuardSignature(),
 * hasSwitchPcNode(), hasProfileableIndirectExit(), countPlanInstrs(), countStructuredOps(),
 * isColdBranchSplitWorthwhile(), collectHotProfileIfTargets(), analyzeHotProfileCounters().
 * Usage: const margin = computeExactSafetyMargin(planOptions);
 */

import { toSigned16 } from '../platforms/hack/isa.js';
import {
  DEFAULT_REGION_PLAN_OPTIONS,
  MAX_LOOP_REGION_INSTRS,
  type RegionPlanOptions,
} from './analyzer/staticAnalyzer.js';
import type { compileRegion } from './pipeline.js';
import type { StructuredNode, StructuredRegion } from './structurer/structuredIr.js';

/** Default conservative cycle margin reserved for exact-cycle Interpreter tail completion. */
export const EXACT_SAFETY_MARGIN = 300;

// Covers 256 + 96 (loop epilogue medium stub) and 256 + 48 (acyclic terminal medium stub).
const SAFETY_MARGIN_HEADROOM = 104;

/**
 * Computes the conservative cycle margin reserved for exact-cycle Interpreter tail completion
 * based on the active region instruction budget (never below `EXACT_SAFETY_MARGIN`).
 */
export function computeExactSafetyMargin(planOptions?: Partial<RegionPlanOptions>): number {
  const maxAcyclic = planOptions?.maxAcyclicInstrs ?? DEFAULT_REGION_PLAN_OPTIONS.maxAcyclicInstrs;
  const maxSingleRegion = Math.max(maxAcyclic, MAX_LOOP_REGION_INSTRS);
  return Math.max(EXACT_SAFETY_MARGIN, maxSingleRegion + SAFETY_MARGIN_HEADROOM);
}

export const GUARD_RECOMPILE_THRESHOLD = 16;
export const MAX_GUARD_RECOMPILES = 4;
/** Up to `16 << 8 = 4096` misses before re-checking a rare-blip PIC. */
export const MAX_GUARD_MISS_BACKOFF = 8;
export const INDIRECT_PROFILE_SAMPLES = 64;
export const MAX_PIC_TARGETS = 3;
/** >= ~5% of 64 samples (captures 3rd hot jump-table arm like Life-128). */
export const PIC_MIN_TARGET_HITS = 3;
/** >= ~81% cumulative coverage across top <= 3 targets. */
export const PIC_MIN_TOTAL_HITS = 52;
export const MAX_PROFILE_CANDIDATE_BLOCKS = 3;
export const MAX_PROFILE_CANDIDATE_INSTRS = 40;
export const MAX_PROFILE_CANDIDATE_PREDS = 7;

/** Sample count for inline branch-bias and Boyer-Moore entry-`D` profiling. */
export const BRANCH_PROFILE_SAMPLES = 128;
/** Minimum entry samples required when flushing active profiles early at primary relink. */
export const BRANCH_PROFILE_MIN_SAMPLES = 64;
/** Minimum total hits across an `If`'s arms before marking either arm cold. */
export const BRANCH_PROFILE_MIN_IF_HITS = 64;
/** Minimum op count inside a branch arm to consider splitting it out-of-line. */
export const BRANCH_PROFILE_MIN_ARM_OPS = 12;
/** Boyer-Moore net count threshold at 128 samples (`104/128` => `>= 90.625%` monomorphic `D`). */
export const ENTRY_D_BOYER_MOORE_MIN_NET = 104;
/** Maximum instrumented `If` nodes per profiled capped region. */
export const MAX_BRANCH_PROFILE_IFS = 12;
/** Maximum static predecessors allowed for runtime entry-`D` profiling. */
export const MAX_ENTRY_D_PROFILE_PREDS = 16;
/** Minimum cycles before tiny-ROM (`< 8` hot regions) profile harvesting runs. */
export const TINY_ROM_PROFILE_HARVEST_CYCLES = 8_192;
/** Cold-exit hit count triggering a host rate check. */
export const COLD_EXIT_CHECK_THRESHOLD = 64;
/** Elapsed guest cycles window below which `COLD_EXIT_CHECK_THRESHOLD` hits trigger un-split. */
export const COLD_EXIT_HOT_WINDOW_CYCLES = 200_000;
/** Sentinel counter value preventing retired direct-call slots from re-triggering checks. */
export const RETIRED_COLD_EXIT_COUNTER = -0x3fffffff;

/** Lifecycle state for indirect-exit polymorphic inline cache (PIC) specialization. */
export const IndirectState = {
  IDLE: 0,
  PROFILING: 1,
  SPECIALIZED: 2,
  MEGAMORPHIC: 3,
} as const;

/** Lifecycle state for inline branch-bias & runtime entry-`D` profiling. */
export const HotProfileState = {
  IDLE: 0,
  PROFILING: 1,
  DONE: 2,
} as const;

/** Histogram bucket accumulating indirect jump target samples before specialization. */
export interface IndirectProfileBucket {
  total: number;
  readonly counts: Map<number, number>;
}

/** Counter-slot and metadata descriptor for one profiled `If` node. */
export interface BranchIfArmSpec {
  readonly node: StructuredNode;
  readonly thenPc: number | null;
  readonly elsePc: number | null;
  readonly thenOps: number;
  readonly elseOps: number;
  readonly thenSlot: number;
  readonly elseSlot: number;
}

/** Emitter-facing slot mapping for inline branch-bias and entry-`D` profiling. */
export interface HotProfileEmitConfig {
  readonly entryCountSlot: number;
  readonly entryDSlot: number;
  readonly ifArmSlots: ReadonlyMap<
    StructuredNode,
    { readonly thenSlot: number; readonly elseSlot: number }
  >;
  /** Optional entry sample limit; `0` accumulates silently without exiting mid-wave. */
  readonly sampleLimit?: number;
}

/** Emitter-facing cold-exit counter mapping emitted strictly on split cold exits. */
export interface ColdExitMonitorConfig {
  readonly coldTargetSlots: ReadonlyMap<number, number>;
  readonly checkThreshold: number;
}

/** Runtime-retained metadata for an active cold-exit rate monitor. */
export interface ColdExitMonitorAllocation {
  readonly baseSlot: number;
  readonly slotCount: number;
  readonly targetToSlot: ReadonlyMap<number, number>;
  readonly lastCheckCycle: Map<number, bigint>;
}

/** Runtime-retained profiling allocation metadata (released once profiling ends). */
export interface HotProfileAllocation {
  readonly baseSlot: number;
  readonly slotCount: number;
  readonly entryDSlot: number;
  readonly arms: readonly Omit<BranchIfArmSpec, 'node'>[];
  readonly origOps: number;
  readonly origGuards: number;
  readonly origHasLoop: boolean;
  readonly origWasCapped: boolean;
  readonly origLiveA?: number;
  readonly origLiveD?: number;
  readonly origStructured?: StructuredRegion;
  readonly origReportGuardFallback?: boolean;
}

/** Result of evaluating completed inline profiling counters. */
export interface HotProfileAnalysis {
  readonly coldBranchPcs: readonly number[];
  readonly profiledEntryD: number | null;
}

/** Contiguous first-fit allocator over a fixed `Int32` profiling counter buffer. */
export class ProfileSlotAllocator {
  private readonly used: Uint8Array;

  /** Creates an allocator managing `capacity` `Int32` counter slots. */
  constructor(capacity: number) {
    this.used = new Uint8Array(capacity);
  }

  /**
   * Reserves `count` contiguous free slots, zeroing the corresponding slice of `counters`
   * when provided. Returns the starting slot index, or `-1` if no run fits.
   */
  allocate(count: number, counters?: Int32Array): number {
    if (count <= 0 || count > this.used.length) {
      return -1;
    }
    let runStart = 0;
    let runLen = 0;
    for (let i = 0; i < this.used.length; i++) {
      if (this.used[i] === 0) {
        if (runLen === 0) runStart = i;
        runLen++;
        if (runLen === count) {
          this.used.fill(1, runStart, runStart + count);
          if (counters) {
            counters.fill(0, runStart, runStart + count);
          }
          return runStart;
        }
      } else {
        runLen = 0;
      }
    }
    return -1;
  }

  /** Releases a previously allocated contiguous slot range. */
  free(baseSlot: number, count: number): void {
    if (baseSlot < 0 || count <= 0) return;
    const end = Math.min(this.used.length, baseSlot + count);
    this.used.fill(0, baseSlot, end);
  }

  /** Marks all slots free. */
  reset(): void {
    this.used.fill(0);
  }
}

/** Formats the active `Range` / `RegEq` guards into a comparable signature string. */
export function formatRangeGuardSignature(
  guards: ReturnType<typeof compileRegion>['guards'],
): string {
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

/** Returns `true` if the structured tree contains any `SwitchPc` node. */
export function hasSwitchPcNode(node: StructuredNode): boolean {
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

/** Returns `true` if the structured tree has a hot `Indirect` exit suitable for PIC profiling. */
export function hasProfileableIndirectExit(node: StructuredNode): boolean {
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

/** Counts total ROM instructions covered by a region plan's block intervals. */
export function countPlanInstrs(plan: ReturnType<typeof compileRegion>['plan']): number {
  let count = 0;
  for (const b of plan.blocks) {
    count += b.endPc - b.startPc;
  }
  return count;
}

function firstStartPc(node: StructuredNode): number | null {
  switch (node.kind) {
    case 'Ops':
      return node.startPc ?? null;
    case 'Seq':
      for (const child of node.nodes) {
        const pc = firstStartPc(child);
        if (pc !== null) return pc;
      }
      return null;
    case 'Guard':
      return firstStartPc(node.fastBranch);
    case 'Loop':
      return firstStartPc(node.body);
    default:
      return null;
  }
}

function countSubtreeOps(node: StructuredNode): number {
  switch (node.kind) {
    case 'Ops':
      return node.ops.length;
    case 'Seq': {
      let sum = 0;
      for (const child of node.nodes) {
        sum += countSubtreeOps(child);
      }
      return sum;
    }
    case 'If':
      return (
        countSubtreeOps(node.thenBranch) +
        (node.elseBranch !== null ? countSubtreeOps(node.elseBranch) : 0)
      );
    case 'SelectIf':
      return node.thenOps.length + node.elseOps.length + node.assigns.length;
    case 'Loop':
      return countSubtreeOps(node.body);
    case 'Guard':
      return countSubtreeOps(node.fastBranch);
    case 'SwitchPc': {
      let sum = countSubtreeOps(node.fallbackBranch);
      for (const c of node.cases) {
        sum += countSubtreeOps(c.branch);
      }
      return sum;
    }
    default:
      return 0;
  }
}

/** Counts hot-path IR ops inside a `StructuredNode` tree. */
export function countStructuredOps(node: StructuredNode): number {
  return countSubtreeOps(node);
}

/**
 * Strict structural-unlock profitability gate: accepts a cold-branch split only if it preserves
 * all existing guards and loops AND either closes a new loop, strictly increases pointer guards,
 * or uncovers an uncapped region (`wasCapped: true -> false`) with `>= 20` ops & `>= 22%` cut.
 */
export function isColdBranchSplitWorthwhile(
  origOps: number,
  origGuards: number,
  origHasLoop: boolean,
  origWasCapped: boolean,
  splitOps: number,
  splitGuards: number,
  splitHasLoop: boolean,
  splitWasCapped: boolean,
): boolean {
  if (splitGuards < origGuards || (origHasLoop && !splitHasLoop)) {
    return false;
  }
  if (splitHasLoop && !origHasLoop) {
    return true;
  }
  if (splitGuards > origGuards) {
    return true;
  }
  return (
    origWasCapped &&
    !splitWasCapped &&
    origOps - splitOps >= 20 &&
    splitOps <= Math.floor(origOps * 0.78)
  );
}

/** Candidate `If` node extracted for inline branch-bias counter instrumentation. */
export interface HotProfileIfTarget {
  readonly node: StructuredNode;
  readonly thenPc: number | null;
  readonly elsePc: number | null;
  readonly thenOps: number;
  readonly elseOps: number;
}

/**
 * Collects up to `MAX_BRANCH_PROFILE_IFS` hot-path `If` nodes where at least one arm starts
 * at a distinct block PC (not `entryPc`) and contains `>= BRANCH_PROFILE_MIN_ARM_OPS` IR ops.
 */
export function collectHotProfileIfTargets(
  body: StructuredNode,
  entryPc: number,
): HotProfileIfTarget[] {
  const targets: HotProfileIfTarget[] = [];
  const rootPc = entryPc & 0x7fff;

  const visit = (node: StructuredNode): void => {
    if (targets.length >= MAX_BRANCH_PROFILE_IFS) {
      return;
    }
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) {
          visit(child);
          if (targets.length >= MAX_BRANCH_PROFILE_IFS) return;
        }
        break;
      case 'Guard':
        visit(node.fastBranch);
        break;
      case 'SwitchPc':
        for (const c of node.cases) {
          visit(c.branch);
          if (targets.length >= MAX_BRANCH_PROFILE_IFS) return;
        }
        break;
      case 'If': {
        const thenPc = firstStartPc(node.thenBranch);
        const elsePc = node.elseBranch !== null ? firstStartPc(node.elseBranch) : null;
        const thenOps = countSubtreeOps(node.thenBranch);
        const elseOps = node.elseBranch !== null ? countSubtreeOps(node.elseBranch) : 0;
        const validThen =
          thenPc !== null && thenPc !== rootPc && thenOps >= BRANCH_PROFILE_MIN_ARM_OPS;
        const validElse =
          elsePc !== null && elsePc !== rootPc && elseOps >= BRANCH_PROFILE_MIN_ARM_OPS;
        if (validThen || validElse) {
          targets.push({ node, thenPc, elsePc, thenOps, elseOps });
        }
        visit(node.thenBranch);
        if (node.elseBranch !== null) {
          visit(node.elseBranch);
        }
        break;
      }
      case 'Loop':
      case 'DispatchLoop':
      case 'SelectIf':
      default:
        break;
    }
  };

  visit(body);
  return targets;
}

/**
 * Evaluates completed (or early-flushed `>= BRANCH_PROFILE_MIN_SAMPLES`) branch-bias and
 * Boyer-Moore entry-`D` counters to derive cold branch PCs (`<= 1%`, `total >= 64`,
 * `armOps >= 12`) and a monomorphic entry `D` value (`>= 90.625%` dominance).
 */
export function analyzeHotProfileCounters(
  counters: Int32Array,
  alloc: HotProfileAllocation,
): HotProfileAnalysis {
  const entryHits = counters[alloc.baseSlot] ?? 0;
  const coldSet = new Set<number>();
  for (const arm of alloc.arms) {
    const thenHits = counters[arm.thenSlot] ?? 0;
    const elseHits = counters[arm.elseSlot] ?? 0;
    const total = thenHits + elseHits;
    if (total < BRANCH_PROFILE_MIN_IF_HITS) {
      continue;
    }
    if (
      arm.thenPc !== null &&
      arm.thenOps >= BRANCH_PROFILE_MIN_ARM_OPS &&
      thenHits * 100 <= total
    ) {
      coldSet.add(arm.thenPc & 0x7fff);
    }
    if (
      arm.elsePc !== null &&
      arm.elseOps >= BRANCH_PROFILE_MIN_ARM_OPS &&
      elseHits * 100 <= total
    ) {
      coldSet.add(arm.elsePc & 0x7fff);
    }
  }
  const coldBranchPcs = Array.from(coldSet).sort((a, b) => a - b);

  let profiledEntryD: number | null = null;
  if (alloc.entryDSlot >= 0 && entryHits >= BRANCH_PROFILE_MIN_SAMPLES) {
    const netCount = counters[alloc.entryDSlot + 1] ?? 0;
    if (netCount * 16 >= entryHits * 13) {
      profiledEntryD = toSigned16(counters[alloc.entryDSlot] ?? 0);
    }
  }

  return { coldBranchPcs, profiledEntryD };
}
