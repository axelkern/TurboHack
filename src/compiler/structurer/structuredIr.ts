/**
 * Purpose: Defines the Structured Control-Flow IR shared between the Step 1 JS emitter (M2)
 * and the Step 2 WASM emitter (M4), mapping 1-to-1 to labeled blocks/loops and WASM control ops.
 * Public API: ColdExitValues, GuardCheck, PromotedLoopSlot, StructuredNode, StructuredRegion.
 * Usage: const structured = structureRegion(optimizedIr);
 */

import type { BranchCond, ExitTarget, IrOp, LocalSlotId, PcRange, ValId } from '../ir/ssaIr.js';

/** Cold-exit register values materialized only on safepoints or slice exits. */
export interface ColdExitValues {
  readonly exitA?: ValId | null;
  readonly exitConstA?: number | null;
  readonly exitD?: ValId | null;
  readonly exitConstD?: number | null;
}

/** Runtime guard predicate check on one or two constant RAM addresses. */
export type GuardCheck =
  | {
      readonly kind: 'Range';
      readonly ramAddr: number;
      readonly minInclusive: number;
      readonly maxExclusive: number;
    }
  | {
      readonly kind: 'Eq';
      readonly ramAddr: number;
      readonly expectedValue: number;
    }
  | {
      readonly kind: 'RegEq';
      readonly slot: LocalSlotId;
      readonly expectedValue: number;
    }
  | {
      readonly kind: 'Disjoint';
      readonly ramAddrA: number;
      readonly ramAddrB: number;
      readonly minOffA: number;
      readonly maxOffA: number;
      readonly minOffB: number;
      readonly maxOffB: number;
    };

/** Loop-invariant pure-RAM slot promoted to a local scalar for the duration of a `Loop`. */
export interface PromotedLoopSlot {
  readonly slot: number;
  readonly kind: 'ConstRam' | 'GuardedOffset';
  readonly ramAddr: number;
  readonly offset: number;
  readonly written: boolean;
}

/** One conditional register or promoted-scalar assignment inside a branchless `SelectIf`. */
export interface SelectAssign {
  readonly target:
    | { readonly kind: 'Local'; readonly slot: LocalSlotId }
    | { readonly kind: 'Promoted'; readonly slot: number };
  /** SSA value written when `cond` is true, or `null` to keep the pre-existing value. */
  readonly thenVal: ValId | null;
  /** SSA value written when `cond` is false, or `null` to keep the pre-existing value. */
  readonly elseVal: ValId | null;
}

/** Target-agnostic structured control-flow AST node. */
export type StructuredNode =
  | { readonly kind: 'Seq'; readonly nodes: readonly StructuredNode[] }
  | {
      readonly kind: 'Ops';
      readonly ops: readonly IrOp[];
      readonly blockId?: number;
      readonly startPc?: number;
      readonly endPc?: number;
      readonly pcRanges?: readonly PcRange[];
    }
  | {
      readonly kind: 'Loop';
      readonly label: string;
      readonly body: StructuredNode;
      readonly promotedSlots?: readonly PromotedLoopSlot[];
      readonly staticHalt?: boolean;
    }
  | {
      readonly kind: 'If';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      readonly thenBranch: StructuredNode;
      readonly elseBranch: StructuredNode | null;
    }
  | {
      readonly kind: 'SelectIf';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      /** Pure value-producing ops (no writes, memory, or faults) needed for `thenVal`s. */
      readonly thenOps: readonly IrOp[];
      /** Pure value-producing ops (no writes, memory, or faults) needed for `elseVal`s. */
      readonly elseOps: readonly IrOp[];
      readonly assigns: readonly SelectAssign[];
      readonly thenCycles: number;
      readonly elseCycles: number;
    }
  | {
      readonly kind: 'Guard';
      readonly checks: readonly GuardCheck[];
      readonly fastBranch: StructuredNode;
      readonly fallbackBranch: StructuredNode;
    }
  | { readonly kind: 'Br'; readonly label: string }
  | { readonly kind: 'Break'; readonly label: string }
  | { readonly kind: 'Safepoint'; readonly resumePc: number; readonly coldExit?: ColdExitValues }
  | { readonly kind: 'SetDispatch'; readonly targetBlock: number }
  | {
      readonly kind: 'DispatchLoop';
      readonly label: string;
      readonly cases: readonly { readonly blockId: number; readonly body: StructuredNode }[];
    }
  | {
      readonly kind: 'Exit';
      readonly target: ExitTarget;
      readonly coldExit?: ColdExitValues;
      readonly staticHalt?: boolean;
      readonly selfHaltPc?: number;
    }
  | {
      readonly kind: 'ExitCond';
      readonly condVal: ValId;
      readonly cond: BranchCond;
      readonly trueTarget: ExitTarget;
      readonly falseTarget: ExitTarget;
      readonly coldExit?: ColdExitValues;
    }
  | {
      readonly kind: 'SwitchPc';
      readonly targetVal: ValId;
      readonly cases: readonly { readonly targetPc: number; readonly branch: StructuredNode }[];
      readonly fallbackBranch: StructuredNode;
    };

/** Structured representation of a compiled Hack ROM region ready for JS or WASM emission. */
export interface StructuredRegion {
  readonly entryPc: number;
  readonly body: StructuredNode;
  readonly needsEntryA: boolean;
  readonly needsEntryD: boolean;
  readonly writesA: boolean;
  readonly writesD: boolean;
  readonly hasLoop: boolean;
  readonly coveredPcs: readonly number[];
}
