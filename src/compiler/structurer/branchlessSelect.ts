/**
 * Purpose: Target-agnostic branchless `If`-conversion pass operating on `StructuredRegion`
 * trees. Merges split tail `Safepoint; Br` patterns around pure ops into unified conditional
 * updates, and lowers small side-effect-free 1-sided and 2-sided `If` diamonds into `SelectIf`
 * nodes (emitted as native WASM `select` / JS ternary expressions with exact cycle accounting).
 * Public API: BranchlessSelectScope, BranchlessSelectOptions, lowerBranchlessSelects().
 * Usage: const lowered = lowerBranchlessSelects(structured, { scope: 'all' });
 */

import {
  LocalSlot,
  type BranchCond,
  type IrOp,
  type LocalSlotId,
  type ValId,
} from '../ir/ssaIr.js';
import type {
  ColdExitValues,
  SelectAssign,
  StructuredNode,
  StructuredRegion,
} from './structuredIr.js';

/** Controls where pure `If` diamonds are converted into branchless `SelectIf` nodes. */
export type BranchlessSelectScope = 'none' | 'loop' | 'all';

/** Options configuring `lowerBranchlessSelects()`. */
export interface BranchlessSelectOptions {
  readonly scope?: BranchlessSelectScope;
}

const MAX_SELECT_PURE_OPS = 10;
const MAX_SELECT_TARGETS = 4;
const MAX_SELECT_BRANCH_CYCLES = 32;

interface PureBranchInfo {
  readonly pureOps: readonly IrOp[];
  readonly defs: ReadonlySet<ValId>;
  readonly localWrites: ReadonlyMap<LocalSlotId, ValId>;
  readonly promotedWrites: ReadonlyMap<number, ValId>;
  readonly cycles: number;
}

const EMPTY_PURE_BRANCH: PureBranchInfo = {
  pureOps: [],
  defs: new Set<ValId>(),
  localWrites: new Map<LocalSlotId, ValId>(),
  promotedWrites: new Map<number, ValId>(),
  cycles: 0,
};

function invertBranchCond(cond: BranchCond): BranchCond {
  switch (cond) {
    case 'JEQ':
      return 'JNE';
    case 'JNE':
      return 'JEQ';
    case 'JLT':
      return 'JGE';
    case 'JGE':
      return 'JLT';
    case 'JGT':
      return 'JLE';
    case 'JLE':
      return 'JGT';
  }
}

function flattenSeq(node: StructuredNode, out: StructuredNode[]): void {
  if (node.kind === 'Seq') {
    for (const child of node.nodes) {
      flattenSeq(child, out);
    }
    return;
  }
  out.push(node);
}

function bumpUse(map: Map<ValId, number>, v: ValId): void {
  map.set(v, (map.get(v) ?? 0) + 1);
}

function addOpUses(op: IrOp, uses: Map<ValId, number>): void {
  switch (op.kind) {
    case 'Const16':
    case 'GetLocal':
    case 'GetGuardBase':
    case 'GetPromoted':
    case 'AddCycles':
      break;
    case 'SetLocal':
    case 'SetPromoted':
      bumpUse(uses, op.val);
      break;
    case 'AluUnary':
      bumpUse(uses, op.src);
      break;
    case 'AluBinary':
      bumpUse(uses, op.lhs);
      bumpUse(uses, op.rhs);
      break;
    case 'LoadRam':
      if (op.constAddr === null) bumpUse(uses, op.addr);
      if (op.fault) {
        bumpUse(uses, op.fault.preA);
        bumpUse(uses, op.fault.preD);
      }
      break;
    case 'StoreRam':
      if (op.constAddr === null) bumpUse(uses, op.addr);
      bumpUse(uses, op.val);
      if (op.fault) {
        bumpUse(uses, op.fault.preA);
        bumpUse(uses, op.fault.preD);
      }
      break;
    case 'IllegalOpcode':
      bumpUse(uses, op.fault.preA);
      bumpUse(uses, op.fault.preD);
      break;
    case 'CheckJumpTarget':
      if (op.constTarget === null) bumpUse(uses, op.target);
      if (op.condVal !== undefined) bumpUse(uses, op.condVal);
      if (op.fault) {
        bumpUse(uses, op.fault.preA);
        bumpUse(uses, op.fault.preD);
      }
      break;
  }
}

function addColdUses(cold: ColdExitValues | undefined, uses: Map<ValId, number>): void {
  if (!cold) return;
  if (cold.exitA !== undefined && cold.exitA !== null) bumpUse(uses, cold.exitA);
  if (cold.exitD !== undefined && cold.exitD !== null) bumpUse(uses, cold.exitD);
}

/**
 * Counts SSA value uses inside a single `Guard`-bounded scope without crossing into nested
 * `Guard` branches (which may reuse `ValId`s between fast and fallback paths).
 */
function collectScopedUseCounts(root: StructuredNode): Map<ValId, number> {
  const uses = new Map<ValId, number>();
  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        walk(node.body);
        break;
      case 'If':
        bumpUse(uses, node.condVal);
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        bumpUse(uses, node.condVal);
        for (const op of node.thenOps) addOpUses(op, uses);
        for (const op of node.elseOps) addOpUses(op, uses);
        for (const a of node.assigns) {
          if (a.thenVal !== null) bumpUse(uses, a.thenVal);
          if (a.elseVal !== null) bumpUse(uses, a.elseVal);
        }
        break;
      case 'Guard': {
        // Take per-branch max across fast/fallback so shared ValIds do not double-count,
        // while still catching any ValId defined outside the Guard and read inside either branch.
        const fastUses = collectScopedUseCounts(node.fastBranch);
        const fallbackUses = collectScopedUseCounts(node.fallbackBranch);
        const keys = new Set<ValId>([...fastUses.keys(), ...fallbackUses.keys()]);
        for (const k of keys) {
          const cnt = Math.max(fastUses.get(k) ?? 0, fallbackUses.get(k) ?? 0);
          if (cnt > 0) uses.set(k, (uses.get(k) ?? 0) + cnt);
        }
        break;
      }
      case 'SwitchPc':
        bumpUse(uses, node.targetVal);
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of node.ops) addOpUses(op, uses);
        break;
      case 'Safepoint':
        addColdUses(node.coldExit, uses);
        break;
      case 'Exit':
        if (node.target.kind === 'Indirect') bumpUse(uses, node.target.targetVal);
        addColdUses(node.coldExit, uses);
        break;
      case 'ExitCond':
        bumpUse(uses, node.condVal);
        if (node.trueTarget.kind === 'Indirect') bumpUse(uses, node.trueTarget.targetVal);
        if (node.falseTarget.kind === 'Indirect') bumpUse(uses, node.falseTarget.targetVal);
        addColdUses(node.coldExit, uses);
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
    }
  };
  walk(root);
  return uses;
}

function findMaxValId(root: StructuredNode): number {
  let maxId = 0;
  const note = (v: ValId | null | undefined): void => {
    if (v !== null && v !== undefined && v > maxId) maxId = v;
  };
  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const c of node.nodes) walk(c);
        break;
      case 'Loop':
        walk(node.body);
        break;
      case 'If':
        note(node.condVal);
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        note(node.condVal);
        for (const op of node.thenOps) {
          if ('dst' in op) note(op.dst);
        }
        for (const op of node.elseOps) {
          if ('dst' in op) note(op.dst);
        }
        for (const a of node.assigns) {
          note(a.thenVal);
          note(a.elseVal);
        }
        break;
      case 'Guard':
        walk(node.fastBranch);
        walk(node.fallbackBranch);
        break;
      case 'SwitchPc':
        note(node.targetVal);
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of node.ops) {
          if ('dst' in op) note(op.dst);
        }
        break;
      case 'Safepoint':
        note(node.coldExit?.exitA);
        note(node.coldExit?.exitD);
        break;
      case 'Exit':
        if (node.target.kind === 'Indirect') note(node.target.targetVal);
        note(node.coldExit?.exitA);
        note(node.coldExit?.exitD);
        break;
      case 'ExitCond':
        note(node.condVal);
        if (node.trueTarget.kind === 'Indirect') note(node.trueTarget.targetVal);
        if (node.falseTarget.kind === 'Indirect') note(node.falseTarget.targetVal);
        note(node.coldExit?.exitA);
        note(node.coldExit?.exitD);
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
    }
  };
  walk(root);
  return maxId;
}

function extractPureBranch(node: StructuredNode): PureBranchInfo | null {
  const flat: StructuredNode[] = [];
  flattenSeq(node, flat);
  const pureOps: IrOp[] = [];
  const defs = new Set<ValId>();
  const localWrites = new Map<LocalSlotId, ValId>();
  const promotedWrites = new Map<number, ValId>();
  let cycles = 0;

  for (const child of flat) {
    if (child.kind !== 'Ops') {
      return null;
    }
    for (const op of child.ops) {
      switch (op.kind) {
        case 'Const16':
        case 'GetGuardBase':
        case 'AluUnary':
        case 'AluBinary':
          pureOps.push(op);
          defs.add(op.dst);
          break;
        case 'GetLocal':
          // Reject read-after-write within the same branch since pureOps hoist before assigns.
          if (localWrites.has(op.slot)) return null;
          pureOps.push(op);
          defs.add(op.dst);
          break;
        case 'GetPromoted':
          if (promotedWrites.has(op.slot)) return null;
          pureOps.push(op);
          defs.add(op.dst);
          break;
        case 'SetLocal':
          localWrites.set(op.slot, op.val);
          break;
        case 'SetPromoted':
          promotedWrites.set(op.slot, op.val);
          break;
        case 'AddCycles':
          cycles += op.count;
          break;
        case 'LoadRam':
        case 'StoreRam':
        case 'IllegalOpcode':
        case 'CheckJumpTarget':
          return null;
      }
    }
  }

  return { pureOps, defs, localWrites, promotedWrites, cycles };
}

function hasDisjointDefs(a: ReadonlySet<ValId>, b: ReadonlySet<ValId>): boolean {
  for (const v of a) {
    if (b.has(v)) return false;
  }
  return true;
}

function noDefsEscape(
  defs: ReadonlySet<ValId>,
  localUses: ReadonlyMap<ValId, number>,
  scopedUses: ReadonlyMap<ValId, number>,
): boolean {
  for (const v of defs) {
    const total = scopedUses.get(v) ?? 0;
    const inside = localUses.get(v) ?? 0;
    if (total > inside) {
      return false;
    }
  }
  return true;
}

function buildSelectAssigns(
  thenLocal: ReadonlyMap<LocalSlotId, ValId>,
  elseLocal: ReadonlyMap<LocalSlotId, ValId>,
  thenPromoted: ReadonlyMap<number, ValId>,
  elsePromoted: ReadonlyMap<number, ValId>,
): SelectAssign[] {
  const assigns: SelectAssign[] = [];
  for (const slot of [LocalSlot.A, LocalSlot.D] as const) {
    const tv = thenLocal.get(slot) ?? null;
    const ev = elseLocal.get(slot) ?? null;
    if (tv !== null || ev !== null) {
      assigns.push({ target: { kind: 'Local', slot }, thenVal: tv, elseVal: ev });
    }
  }
  const promSlots = Array.from(
    new Set<number>([...thenPromoted.keys(), ...elsePromoted.keys()]),
  ).sort((a, b) => a - b);
  for (const slot of promSlots) {
    const tv = thenPromoted.get(slot) ?? null;
    const ev = elsePromoted.get(slot) ?? null;
    if (tv !== null || ev !== null) {
      assigns.push({ target: { kind: 'Promoted', slot }, thenVal: tv, elseVal: ev });
    }
  }
  return assigns;
}

function extractSafepointBrTail(node: StructuredNode): {
  readonly safepoint: Extract<StructuredNode, { kind: 'Safepoint' }>;
  readonly br: Extract<StructuredNode, { kind: 'Br' }>;
} | null {
  const flat: StructuredNode[] = [];
  flattenSeq(node, flat);
  if (flat.length !== 2) return null;
  const sp = flat[0];
  const br = flat[1];
  if (!sp || !br || sp.kind !== 'Safepoint' || br.kind !== 'Br') return null;
  return { safepoint: sp, br };
}

/**
 * Merges split tail `Safepoint; Br` around pure ops into `SelectIf(invertCond); Safepoint; Br`.
 */
function tryMergeTailSafepoint(
  ifNode: Extract<StructuredNode, { kind: 'If' }>,
  opsNode: StructuredNode,
  tailSp: Extract<StructuredNode, { kind: 'Safepoint' }>,
  tailBr: Extract<StructuredNode, { kind: 'Br' }>,
  scopedUses: ReadonlyMap<ValId, number>,
  allocValId: () => ValId,
): {
  readonly nodes: readonly StructuredNode[];
  readonly addedWritesA: boolean;
  readonly addedWritesD: boolean;
} | null {
  if (ifNode.elseBranch !== null) return null;
  const skipTail = extractSafepointBrTail(ifNode.thenBranch);
  if (!skipTail) return null;
  if (skipTail.safepoint.resumePc !== tailSp.resumePc || skipTail.br.label !== tailBr.label) {
    return null;
  }

  const pureInfo = extractPureBranch(opsNode);
  if (!pureInfo) return null;
  if (
    pureInfo.pureOps.length === 0 &&
    pureInfo.localWrites.size === 0 &&
    pureInfo.promotedWrites.size === 0 &&
    pureInfo.cycles === 0
  ) {
    return null;
  }

  // Verify no ValId defined inside `opsNode` escapes past `[opsNode, tailSp]`.
  const insideUses = new Map<ValId, number>();
  const rawOps = collectRawOps(opsNode);
  for (const op of rawOps) addOpUses(op, insideUses);
  addColdUses(tailSp.coldExit, insideUses);
  if (!noDefsEscape(pureInfo.defs, insideUses, scopedUses)) {
    return null;
  }

  const thenOps: IrOp[] = pureInfo.pureOps.slice();
  const elseOps: IrOp[] = [];
  const thenLocal = new Map<LocalSlotId, ValId>(pureInfo.localWrites);
  const elseLocal = new Map<LocalSlotId, ValId>();
  const coldSkip = skipTail.safepoint.coldExit;
  const coldExec = tailSp.coldExit;

  const reconcileReg = (
    slot: LocalSlotId,
  ): {
    readonly exitVal: ValId | null;
    readonly exitConst: number | null;
    readonly addedWrite: boolean;
  } => {
    const isA = slot === LocalSlot.A;
    const skipVal = isA ? (coldSkip?.exitA ?? null) : (coldSkip?.exitD ?? null);
    const skipConst = isA ? (coldSkip?.exitConstA ?? null) : (coldSkip?.exitConstD ?? null);
    const execVal = isA ? (coldExec?.exitA ?? null) : (coldExec?.exitD ?? null);
    const execConst = isA ? (coldExec?.exitConstA ?? null) : (coldExec?.exitConstD ?? null);
    const wrote = pureInfo.localWrites.has(slot);

    if (!wrote && skipVal === execVal && skipConst === execConst) {
      return { exitVal: execVal, exitConst: execConst, addedWrite: false };
    }

    if (execConst !== null) {
      const dst = allocValId();
      thenOps.push({ kind: 'Const16', dst, value: execConst });
      thenLocal.set(slot, dst);
    } else if (execVal !== null) {
      thenLocal.set(slot, execVal);
    }

    if (skipConst !== null) {
      const dst = allocValId();
      elseOps.push({ kind: 'Const16', dst, value: skipConst });
      elseLocal.set(slot, dst);
    } else if (skipVal !== null) {
      elseLocal.set(slot, skipVal);
    }

    return {
      exitVal: null,
      exitConst: null,
      addedWrite: thenLocal.has(slot) || elseLocal.has(slot),
    };
  };

  const recA = reconcileReg(LocalSlot.A);
  const recD = reconcileReg(LocalSlot.D);
  const mergedExitA = recA.exitVal;
  const mergedExitConstA = recA.exitConst;
  const mergedExitD = recD.exitVal;
  const mergedExitConstD = recD.exitConst;
  const addedWritesA = recA.addedWrite;
  const addedWritesD = recD.addedWrite;

  if (thenOps.length + elseOps.length > MAX_SELECT_PURE_OPS) {
    return null;
  }

  const assigns = buildSelectAssigns(
    thenLocal,
    elseLocal,
    pureInfo.promotedWrites,
    EMPTY_PURE_BRANCH.promotedWrites,
  );
  if (assigns.length > MAX_SELECT_TARGETS) {
    return null;
  }
  if (assigns.length === 0 && pureInfo.cycles === 0) {
    return null;
  }

  const mergedCold: ColdExitValues | undefined =
    mergedExitA !== null ||
    mergedExitConstA !== null ||
    mergedExitD !== null ||
    mergedExitConstD !== null
      ? {
          exitA: mergedExitA,
          exitConstA: mergedExitConstA,
          exitD: mergedExitD,
          exitConstD: mergedExitConstD,
        }
      : undefined;

  const selectNode: StructuredNode = {
    kind: 'SelectIf',
    condVal: ifNode.condVal,
    cond: invertBranchCond(ifNode.cond),
    thenOps,
    elseOps,
    assigns,
    thenCycles: pureInfo.cycles,
    elseCycles: 0,
  };
  const mergedSp: StructuredNode = mergedCold
    ? { kind: 'Safepoint', resumePc: tailSp.resumePc, coldExit: mergedCold }
    : { kind: 'Safepoint', resumePc: tailSp.resumePc };

  return {
    nodes: [selectNode, mergedSp, tailBr],
    addedWritesA,
    addedWritesD,
  };
}

function collectRawOps(node: StructuredNode): IrOp[] {
  const flat: StructuredNode[] = [];
  flattenSeq(node, flat);
  const out: IrOp[] = [];
  for (const child of flat) {
    if (child.kind === 'Ops') {
      for (const op of child.ops) out.push(op);
    }
  }
  return out;
}

function isConstOnlyBranch(info: PureBranchInfo): boolean {
  for (const op of info.pureOps) {
    if (op.kind !== 'Const16') return false;
  }
  return true;
}

function tryLowerPureIf(
  node: Extract<StructuredNode, { kind: 'If' }>,
  scopedUses: ReadonlyMap<ValId, number>,
): StructuredNode | null {
  const thenInfo = extractPureBranch(node.thenBranch);
  if (!thenInfo) return null;
  const elseInfo = node.elseBranch ? extractPureBranch(node.elseBranch) : EMPTY_PURE_BRANCH;
  if (!elseInfo) return null;

  // Reject constant-only `If`/`If-Else` diamonds (both 2-sided `D = -1 / 0` and 1-sided
  // `M = -1; if (D != 0) M = 0` / `D = M - D; if (D == 0) skip; D = -1` Jack VM boolean
  // materializations): keeping them as `If` lets V8 TurboFan jump-thread directly into the
  // following branch instead of inserting a `cmov` dependency chain.
  if (isConstOnlyBranch(thenInfo) && isConstOnlyBranch(elseInfo)) {
    return null;
  }

  if (Math.max(thenInfo.cycles, elseInfo.cycles) > MAX_SELECT_BRANCH_CYCLES) {
    return null;
  }
  if (!hasDisjointDefs(thenInfo.defs, elseInfo.defs)) {
    return null;
  }
  if (thenInfo.pureOps.length + elseInfo.pureOps.length > MAX_SELECT_PURE_OPS) {
    return null;
  }

  const assigns = buildSelectAssigns(
    thenInfo.localWrites,
    elseInfo.localWrites,
    thenInfo.promotedWrites,
    elseInfo.promotedWrites,
  );
  if (assigns.length > MAX_SELECT_TARGETS) {
    return null;
  }
  if (assigns.length === 0 && thenInfo.cycles === 0 && elseInfo.cycles === 0) {
    return null;
  }

  const combinedDefs = new Set<ValId>([...thenInfo.defs, ...elseInfo.defs]);
  const insideUses = new Map<ValId, number>();
  for (const op of collectRawOps(node.thenBranch)) addOpUses(op, insideUses);
  if (node.elseBranch) {
    for (const op of collectRawOps(node.elseBranch)) addOpUses(op, insideUses);
  }
  if (!noDefsEscape(combinedDefs, insideUses, scopedUses)) {
    return null;
  }

  return {
    kind: 'SelectIf',
    condVal: node.condVal,
    cond: node.cond,
    thenOps: thenInfo.pureOps,
    elseOps: elseInfo.pureOps,
    assigns,
    thenCycles: thenInfo.cycles,
    elseCycles: elseInfo.cycles,
  };
}

/**
 * Lowers pure, bounded `If` diamonds (and split tail `Safepoint; Br` patterns around pure ops)
 * into target-agnostic `SelectIf` nodes preserving exact register, RAM, fault, and cycle semantics.
 */
export function lowerBranchlessSelects(
  structured: StructuredRegion,
  options?: BranchlessSelectOptions,
): StructuredRegion {
  const scope: BranchlessSelectScope = options?.scope ?? 'all';
  if (scope === 'none') {
    return structured;
  }

  let nextValId = findMaxValId(structured.body);
  const allocValId = (): ValId => ++nextValId;
  const state = { changed: false, addedWritesA: false, addedWritesD: false };

  const visit = (
    node: StructuredNode,
    inLoop: boolean,
    scopedUses: ReadonlyMap<ValId, number>,
  ): StructuredNode => {
    switch (node.kind) {
      case 'Seq': {
        const flat: StructuredNode[] = [];
        flattenSeq(node, flat);
        const out: StructuredNode[] = [];
        let seqChanged = false;
        let i = 0;
        while (i < flat.length) {
          const cur = flat[i];
          if (!cur) {
            i++;
            continue;
          }
          // Step A: Try pure tail `Safepoint; Br` merge before recursing into `cur`.
          if (inLoop && cur.kind === 'If' && i + 3 < flat.length) {
            const opsN = flat[i + 1];
            const spN = flat[i + 2];
            const brN = flat[i + 3];
            if (opsN && spN && brN && spN.kind === 'Safepoint' && brN.kind === 'Br') {
              const merged = tryMergeTailSafepoint(cur, opsN, spN, brN, scopedUses, allocValId);
              if (merged) {
                if (merged.addedWritesA) state.addedWritesA = true;
                if (merged.addedWritesD) state.addedWritesD = true;
                for (const m of merged.nodes) out.push(m);
                seqChanged = true;
                state.changed = true;
                i += 4;
                continue;
              }
            }
          }
          const next = visit(cur, inLoop, scopedUses);
          if (next !== cur) seqChanged = true;
          out.push(next);
          i++;
        }
        return seqChanged ? { kind: 'Seq', nodes: out } : node;
      }
      case 'Loop': {
        const nextBody = visit(node.body, true, scopedUses);
        return nextBody !== node.body ? { ...node, body: nextBody } : node;
      }
      case 'If': {
        const allowLower = scope === 'all' || inLoop;
        if (allowLower) {
          const lowered = tryLowerPureIf(node, scopedUses);
          if (lowered) {
            state.changed = true;
            return lowered;
          }
        }
        const nextThen = visit(node.thenBranch, inLoop, scopedUses);
        const nextElse = node.elseBranch ? visit(node.elseBranch, inLoop, scopedUses) : null;
        if (nextThen !== node.thenBranch || nextElse !== node.elseBranch) {
          return { ...node, thenBranch: nextThen, elseBranch: nextElse };
        }
        return node;
      }
      case 'Guard': {
        // Compute independent use maps for fast/fallback because they may share ValIds.
        const fastUses = collectScopedUseCounts(node.fastBranch);
        const fallbackUses = collectScopedUseCounts(node.fallbackBranch);
        const nextFast = visit(node.fastBranch, inLoop, fastUses);
        const nextFallback = visit(node.fallbackBranch, inLoop, fallbackUses);
        if (nextFast !== node.fastBranch || nextFallback !== node.fallbackBranch) {
          return { ...node, fastBranch: nextFast, fallbackBranch: nextFallback };
        }
        return node;
      }
      case 'SwitchPc': {
        let casesChanged = false;
        const nextCases = node.cases.slice();
        for (let i = 0; i < nextCases.length; i++) {
          const c = nextCases[i];
          if (!c) continue;
          const nextBranch = visit(c.branch, inLoop, scopedUses);
          if (nextBranch !== c.branch) {
            nextCases[i] = { ...c, branch: nextBranch };
            casesChanged = true;
          }
        }
        const nextFallback = visit(node.fallbackBranch, inLoop, scopedUses);
        if (casesChanged || nextFallback !== node.fallbackBranch) {
          return {
            ...node,
            cases: casesChanged ? nextCases : node.cases,
            fallbackBranch: nextFallback,
          };
        }
        return node;
      }
      case 'DispatchLoop': {
        let casesChanged = false;
        const nextCases = node.cases.slice();
        for (let i = 0; i < nextCases.length; i++) {
          const c = nextCases[i];
          if (!c) continue;
          const nextBody = visit(c.body, inLoop, scopedUses);
          if (nextBody !== c.body) {
            nextCases[i] = { ...c, body: nextBody };
            casesChanged = true;
          }
        }
        return casesChanged ? { ...node, cases: nextCases } : node;
      }
      case 'Ops':
      case 'SelectIf':
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        return node;
    }
  };

  const topUses = collectScopedUseCounts(structured.body);
  const nextBody = visit(structured.body, false, topUses);
  if (!state.changed) {
    return structured;
  }

  const writesA = structured.writesA || state.addedWritesA;
  const writesD = structured.writesD || state.addedWritesD;
  // Flipping writesA/D from false -> true requires entry initialization so unmodified paths stay exact.
  const needsEntryA = structured.needsEntryA || (state.addedWritesA && !structured.writesA);
  const needsEntryD = structured.needsEntryD || (state.addedWritesD && !structured.writesD);
  return {
    ...structured,
    body: nextBody,
    writesA,
    writesD,
    needsEntryA,
    needsEntryD,
  };
}
