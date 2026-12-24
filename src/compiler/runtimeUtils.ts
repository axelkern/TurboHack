/**
 * Purpose: Shared runtime constants and pure region-profiling helpers consumed by both
 * `JsJitRuntime` and `WasmJitRuntime` to keep guard/PIC heuristics consistent across backends.
 * Public API: EXACT_SAFETY_MARGIN, computeExactSafetyMargin(), GUARD_RECOMPILE_THRESHOLD,
 * MAX_GUARD_RECOMPILES, MAX_GUARD_MISS_BACKOFF, INDIRECT_PROFILE_SAMPLES, MAX_PIC_TARGETS,
 * PIC_MIN_TARGET_HITS, PIC_MIN_TOTAL_HITS, MAX_PROFILE_CANDIDATE_BLOCKS,
 * MAX_PROFILE_CANDIDATE_INSTRS, MAX_PROFILE_CANDIDATE_PREDS, IndirectState,
 * IndirectProfileBucket, formatRangeGuardSignature(), hasSwitchPcNode(),
 * hasProfileableIndirectExit(), countPlanInstrs().
 * Usage: const margin = computeExactSafetyMargin(planOptions);
 */

import {
  DEFAULT_REGION_PLAN_OPTIONS,
  MAX_LOOP_REGION_INSTRS,
  type RegionPlanOptions,
} from './analyzer/staticAnalyzer.js';
import type { compileRegion } from './pipeline.js';
import type { StructuredNode } from './structurer/structuredIr.js';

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

/** Lifecycle state for indirect-exit polymorphic inline cache (PIC) specialization. */
export const IndirectState = {
  IDLE: 0,
  PROFILING: 1,
  SPECIALIZED: 2,
  MEGAMORPHIC: 3,
} as const;

/** Histogram bucket accumulating indirect jump target samples before specialization. */
export interface IndirectProfileBucket {
  total: number;
  readonly counts: Map<number, number>;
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
