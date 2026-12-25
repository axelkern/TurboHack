/**
 * Purpose: Target-agnostic backward demand-driven 16-bit wrap elision pass operating on
 * `StructuredRegion` trees. Marks side-effect-free ALU ops with `noWrap16: true` whenever all
 * transitive consumers ignore the upper 16 bits (`StoreRam.val`, masked `IGNORE`-mode RAM
 * addresses, indirect exits, and promoted loop accumulators) or check equality to zero mod 2^16
 * (`JEQ`/`JNE` on `Sub`/`Inc`/`Dec`/`Neg`/`Add Const != -32768` with full-16 operands).
 * Public API: FusedEqSubInfo, FusedEqSubs, EMPTY_FUSED_EQ, elideDemandWraps(),
 * collectFusedEqSubs().
 * Usage: const elided = elideDemandWraps(structured, profile);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import { HACK_KBD_ADDR } from '../../platforms/hack/isa.js';
import type { IrOp, ValId } from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import type { ColdExitValues, StructuredNode, StructuredRegion } from './structuredIr.js';

const FLAG_REF = 1;
const FLAG_FULL16 = 2;

function isWrappableOp(op: IrOp): op is Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' }> {
  if (op.kind === 'AluUnary') {
    return op.op === 'Inc' || op.op === 'Dec' || op.op === 'Neg';
  }
  if (op.kind === 'AluBinary') {
    return op.op === 'Add' || op.op === 'Sub' || op.op === 'Shl';
  }
  return false;
}

function rewriteOps(ops: readonly IrOp[], valFlags: readonly number[]): readonly IrOp[] {
  let out: IrOp[] | null = null;
  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    if (!op) continue;
    if (isWrappableOp(op) && !op.noWrap16 && ((valFlags[op.dst] ?? 0) & FLAG_FULL16) === 0) {
      out ??= ops.slice(0, i);
      out.push({ ...op, noWrap16: true });
    } else if (out !== null) {
      out.push(op);
    }
  }
  return out ?? ops;
}

interface GuardRewritePair {
  readonly fast: StructuredNode;
  readonly fallback: StructuredNode;
}

interface RewriteScopeResult {
  readonly node: StructuredNode;
  readonly externalReads: ValId[] | null;
}

function rewriteScope(
  root: StructuredNode,
  profile: CompileProfile,
  collectExternalReads: boolean,
): RewriteScopeResult {
  const isIgnore = profile.illegalAccessMode === IllegalAccessMode.IGNORE;
  const pluginsOn = profile.pluginsEnabled;
  const countVram = profile.countVramWrites;

  const defs: (IrOp | undefined)[] = [];
  const valFlags: number[] = [];
  const touchedVals: ValId[] | null = collectExternalReads ? [] : null;
  const worklist: ValId[] = [];

  const state: {
    promWrites: Map<number, ValId[]> | null;
    declaredPromSlots: Set<number> | null;
    jeqUses: ValId[] | null;
    guardRewrites: Map<StructuredNode, GuardRewritePair> | null;
    hasCandidate: boolean;
    anyGuardChanged: boolean;
  } = {
    promWrites: null,
    declaredPromSlots: null,
    jeqUses: null,
    guardRewrites: null,
    hasCandidate: false,
    anyGuardChanged: false,
  };

  const noteRef = (v: ValId): void => {
    if (touchedVals === null) return;
    const prev = valFlags[v] ?? 0;
    if ((prev & FLAG_REF) === 0) {
      valFlags[v] = prev | FLAG_REF;
      touchedVals.push(v);
    }
  };

  const markFull = (v: ValId): void => {
    const prev = valFlags[v] ?? 0;
    const next = touchedVals !== null ? prev | FLAG_REF | FLAG_FULL16 : prev | FLAG_FULL16;
    if (next !== prev) {
      if (touchedVals !== null && (prev & FLAG_REF) === 0) {
        touchedVals.push(v);
      }
      valFlags[v] = next;
      if ((prev & FLAG_FULL16) === 0) {
        worklist.push(v);
      }
    }
  };

  const addPromWrite = (slot: number, v: ValId): void => {
    if (state.declaredPromSlots !== null && !state.declaredPromSlots.has(slot)) {
      markFull(v);
      return;
    }
    noteRef(v);
    state.promWrites ??= new Map();
    let list = state.promWrites.get(slot);
    if (!list) {
      list = [];
      state.promWrites.set(slot, list);
    }
    list.push(v);
  };

  const noteCond = (v: ValId, cond: string): void => {
    if (cond === 'JEQ' || cond === 'JNE') {
      noteRef(v);
      state.jeqUses ??= [];
      state.jeqUses.push(v);
    } else {
      markFull(v);
    }
  };

  const noteCold = (cold: ColdExitValues | undefined): void => {
    if (!cold) return;
    if (cold.exitA !== undefined && cold.exitA !== null) markFull(cold.exitA);
    if (cold.exitD !== undefined && cold.exitD !== null) markFull(cold.exitD);
  };

  const noteOp = (op: IrOp): void => {
    if ('dst' in op) {
      defs[op.dst] = op;
      if (!state.hasCandidate && isWrappableOp(op) && !op.noWrap16) {
        state.hasCandidate = true;
      }
    }
    switch (op.kind) {
      case 'Const16':
      case 'GetLocal':
      case 'GetGuardBase':
      case 'GetPromoted':
      case 'AddCycles':
        break;
      case 'SetLocal':
        markFull(op.val);
        break;
      case 'SetPromoted':
        addPromWrite(op.slot, op.val);
        break;
      case 'AluUnary':
        noteRef(op.src);
        break;
      case 'AluBinary':
        noteRef(op.lhs);
        if (op.op === 'Shl') {
          markFull(op.rhs);
        } else {
          noteRef(op.rhs);
        }
        break;
      case 'LoadRam': {
        if (op.constAddr === null) {
          const isMaskedIgnore =
            !op.pureRamGuardSafe && !op.vramGuardSafe && isIgnore && !pluginsOn;
          if (isMaskedIgnore) {
            noteRef(op.addr);
          } else {
            markFull(op.addr);
          }
        }
        if (op.fault) {
          markFull(op.fault.preA);
          markFull(op.fault.preD);
        }
        break;
      }
      case 'StoreRam': {
        if (op.constAddr === null) {
          const isMaskedIgnore =
            !op.pureRamGuardSafe && !op.vramGuardSafe && isIgnore && !pluginsOn && !countVram;
          if (isMaskedIgnore) {
            noteRef(op.addr);
          } else {
            markFull(op.addr);
          }
        }
        const mmioValPossible =
          pluginsOn && (op.constAddr === null || op.constAddr > HACK_KBD_ADDR);
        if (mmioValPossible) {
          markFull(op.val);
        } else {
          noteRef(op.val);
        }
        if (op.fault) {
          markFull(op.fault.preA);
          markFull(op.fault.preD);
        }
        break;
      }
      case 'IllegalOpcode':
        markFull(op.fault.preA);
        markFull(op.fault.preD);
        break;
      case 'CheckJumpTarget':
        if (op.constTarget === null) markFull(op.target);
        if (op.condVal !== undefined) markFull(op.condVal);
        if (op.fault) {
          markFull(op.fault.preA);
          markFull(op.fault.preD);
        }
        break;
    }
  };

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const c of node.nodes) walk(c);
        break;
      case 'Loop':
        if (node.promotedSlots && node.promotedSlots.length > 0) {
          state.declaredPromSlots ??= new Set();
          for (const s of node.promotedSlots) {
            state.declaredPromSlots.add(s.slot);
          }
        }
        walk(node.body);
        break;
      case 'If':
        noteCond(node.condVal, node.cond);
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        noteCond(node.condVal, node.cond);
        for (const op of node.thenOps) noteOp(op);
        for (const op of node.elseOps) noteOp(op);
        for (const a of node.assigns) {
          if (a.target.kind === 'Local') {
            if (a.thenVal !== null) markFull(a.thenVal);
            if (a.elseVal !== null) markFull(a.elseVal);
          } else {
            if (a.thenVal !== null) addPromWrite(a.target.slot, a.thenVal);
            if (a.elseVal !== null) addPromWrite(a.target.slot, a.elseVal);
          }
        }
        break;
      case 'Guard': {
        // Guard fast/fallback branches may reuse ValIds, so analyze & rewrite them once
        // as isolated scopes and require full 16-bit for any outer value read inside.
        const fast = rewriteScope(node.fastBranch, profile, true);
        const fallback = rewriteScope(node.fallbackBranch, profile, true);
        if (fast.node !== node.fastBranch || fallback.node !== node.fallbackBranch) {
          state.anyGuardChanged = true;
          state.guardRewrites ??= new Map();
          state.guardRewrites.set(node, { fast: fast.node, fallback: fallback.node });
        }
        if (fast.externalReads) {
          for (const v of fast.externalReads) markFull(v);
        }
        if (fallback.externalReads) {
          for (const v of fallback.externalReads) markFull(v);
        }
        break;
      }
      case 'SwitchPc':
        markFull(node.targetVal);
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of node.ops) noteOp(op);
        break;
      case 'Safepoint':
        noteCold(node.coldExit);
        break;
      case 'Exit':
        if (node.target.kind === 'Indirect') {
          if (isIgnore) noteRef(node.target.targetVal);
          else markFull(node.target.targetVal);
        }
        noteCold(node.coldExit);
        break;
      case 'ExitCond':
        noteCond(node.condVal, node.cond);
        if (node.trueTarget.kind === 'Indirect') {
          if (isIgnore) noteRef(node.trueTarget.targetVal);
          else markFull(node.trueTarget.targetVal);
        }
        if (node.falseTarget.kind === 'Indirect') {
          if (isIgnore) noteRef(node.falseTarget.targetVal);
          else markFull(node.falseTarget.targetVal);
        }
        noteCold(node.coldExit);
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
    }
  };

  walk(root);

  // If this is an isolated Guard scope, any promoted slot written here that was NOT declared
  // by a Loop inside this scope belongs to an outer Loop and must remain full 16-bit.
  if (collectExternalReads && state.promWrites !== null) {
    for (const [slot, writers] of state.promWrites) {
      if (!state.declaredPromSlots?.has(slot)) {
        for (const wv of writers) markFull(wv);
      }
    }
  }

  let externalReads: ValId[] | null = null;
  if (touchedVals !== null) {
    externalReads = [];
    for (const v of touchedVals) {
      if (defs[v] === undefined) {
        externalReads.push(v);
      }
    }
  }

  if (!state.hasCandidate && !state.anyGuardChanged) {
    return { node: root, externalReads };
  }

  if (state.hasCandidate) {
    // Non-transitive JEQ/JNE rule: `Sub(a, b)`, `Inc(a)`, `Dec(a)`, `Neg(a)`, and
    // `Add(a, Const != -32768)` only hit 0 mod 65536 at 0 when their operands are full signed 16-bit.
    if (state.jeqUses !== null) {
      for (const v of state.jeqUses) {
        const def = defs[v];
        if (!def) {
          markFull(v);
          continue;
        }
        if (def.kind === 'AluBinary' && def.op === 'Sub') {
          markFull(def.lhs);
          markFull(def.rhs);
          continue;
        }
        if (def.kind === 'AluUnary' && (def.op === 'Inc' || def.op === 'Dec' || def.op === 'Neg')) {
          markFull(def.src);
          continue;
        }
        if (def.kind === 'AluBinary' && def.op === 'Add') {
          const lhsDef = defs[def.lhs];
          const rhsDef = defs[def.rhs];
          const lhsC = lhsDef?.kind === 'Const16' ? lhsDef.value : undefined;
          const rhsC = rhsDef?.kind === 'Const16' ? rhsDef.value : undefined;
          if (
            (lhsC !== undefined && lhsC !== -32_768) ||
            (rhsC !== undefined && rhsC !== -32_768)
          ) {
            markFull(def.lhs);
            markFull(def.rhs);
            continue;
          }
        }
        markFull(v);
      }
    }

    let promNeedsFull16: Set<number> | null = null;
    while (worklist.length > 0) {
      const v = worklist.pop();
      if (v === undefined) break;
      const def = defs[v];
      if (!def) continue;
      if (def.kind === 'AluUnary') {
        markFull(def.src);
      } else if (def.kind === 'AluBinary') {
        markFull(def.lhs);
        markFull(def.rhs);
      } else if (def.kind === 'GetPromoted') {
        promNeedsFull16 ??= new Set();
        if (!promNeedsFull16.has(def.slot)) {
          promNeedsFull16.add(def.slot);
          const writers = state.promWrites?.get(def.slot);
          if (writers) {
            for (const wv of writers) markFull(wv);
          }
        }
      }
    }
  }

  const visit = (n: StructuredNode): StructuredNode => {
    switch (n.kind) {
      case 'Seq': {
        let out: StructuredNode[] | null = null;
        for (let i = 0; i < n.nodes.length; i++) {
          const c = n.nodes[i];
          if (!c) continue;
          const nc = visit(c);
          if (nc !== c) {
            out ??= n.nodes.slice(0, i);
            out.push(nc);
          } else if (out !== null) {
            out.push(c);
          }
        }
        return out !== null ? { ...n, nodes: out } : n;
      }
      case 'Loop': {
        const nextBody = visit(n.body);
        return nextBody !== n.body ? { ...n, body: nextBody } : n;
      }
      case 'If': {
        const nextThen = visit(n.thenBranch);
        const nextElse = n.elseBranch ? visit(n.elseBranch) : null;
        if (nextThen !== n.thenBranch || nextElse !== n.elseBranch) {
          return { ...n, thenBranch: nextThen, elseBranch: nextElse };
        }
        return n;
      }
      case 'SelectIf': {
        if (!state.hasCandidate) return n;
        const nextThenOps = rewriteOps(n.thenOps, valFlags);
        const nextElseOps = rewriteOps(n.elseOps, valFlags);
        if (nextThenOps !== n.thenOps || nextElseOps !== n.elseOps) {
          return { ...n, thenOps: nextThenOps, elseOps: nextElseOps };
        }
        return n;
      }
      case 'Guard': {
        const pair = state.guardRewrites?.get(n);
        if (!pair) return n;
        return { ...n, fastBranch: pair.fast, fallbackBranch: pair.fallback };
      }
      case 'SwitchPc': {
        let outCases: (typeof n.cases)[number][] | null = null;
        for (let i = 0; i < n.cases.length; i++) {
          const c = n.cases[i];
          if (!c) continue;
          const nb = visit(c.branch);
          if (nb !== c.branch) {
            outCases ??= n.cases.slice(0, i);
            outCases.push({ ...c, branch: nb });
          } else if (outCases !== null) {
            outCases.push(c);
          }
        }
        const nextFallback = visit(n.fallbackBranch);
        if (outCases !== null || nextFallback !== n.fallbackBranch) {
          return {
            ...n,
            cases: outCases ?? n.cases,
            fallbackBranch: nextFallback,
          };
        }
        return n;
      }
      case 'DispatchLoop': {
        let outCases: (typeof n.cases)[number][] | null = null;
        for (let i = 0; i < n.cases.length; i++) {
          const c = n.cases[i];
          if (!c) continue;
          const nb = visit(c.body);
          if (nb !== c.body) {
            outCases ??= n.cases.slice(0, i);
            outCases.push({ ...c, body: nb });
          } else if (outCases !== null) {
            outCases.push(c);
          }
        }
        return outCases !== null ? { ...n, cases: outCases } : n;
      }
      case 'Ops': {
        if (!state.hasCandidate) return n;
        const nextOps = rewriteOps(n.ops, valFlags);
        return nextOps !== n.ops ? { ...n, ops: nextOps } : n;
      }
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        return n;
    }
  };

  return { node: visit(root), externalReads };
}

/** Operand pair fused from a single-use `Sub(lhs, rhs) -> JEQ/JNE` sequence. */
export interface FusedEqSubInfo {
  readonly lhs: ValId;
  readonly rhs: ValId;
}

/** Node- and op-identity-keyed fusion sets (collision-free across `Guard` branches). */
export interface FusedEqSubs {
  readonly fusedSubOps: ReadonlySet<IrOp>;
  readonly fusedCondNodes: ReadonlyMap<StructuredNode, FusedEqSubInfo>;
}

/** Shared frozen empty result returned when a region contains no fusible `Sub -> JEQ/JNE` pair. */
export const EMPTY_FUSED_EQ: FusedEqSubs = Object.freeze({
  fusedSubOps: new Set<IrOp>(),
  fusedCondNodes: new Map<StructuredNode, FusedEqSubInfo>(),
});

function hasFusedEqCandidate(node: StructuredNode): boolean {
  switch (node.kind) {
    case 'Seq':
      for (let i = 0; i < node.nodes.length; i++) {
        const cur = node.nodes[i];
        if (!cur) continue;
        const next = node.nodes[i + 1];
        if (
          cur.kind === 'Ops' &&
          next &&
          (next.kind === 'If' || next.kind === 'ExitCond' || next.kind === 'SelectIf') &&
          (next.cond === 'JEQ' || next.cond === 'JNE')
        ) {
          const target = next.condVal;
          for (const op of cur.ops) {
            if (op.kind === 'AluBinary' && op.op === 'Sub' && op.noWrap16 && op.dst === target) {
              return true;
            }
          }
        }
        if (hasFusedEqCandidate(cur)) return true;
      }
      return false;
    case 'Loop':
      return hasFusedEqCandidate(node.body);
    case 'If':
      return (
        hasFusedEqCandidate(node.thenBranch) ||
        (node.elseBranch !== null && hasFusedEqCandidate(node.elseBranch))
      );
    case 'Guard':
      return hasFusedEqCandidate(node.fastBranch) || hasFusedEqCandidate(node.fallbackBranch);
    case 'SwitchPc':
      for (const c of node.cases) {
        if (hasFusedEqCandidate(c.branch)) return true;
      }
      return hasFusedEqCandidate(node.fallbackBranch);
    case 'DispatchLoop':
    case 'SelectIf':
    case 'Ops':
    case 'Br':
    case 'Break':
    case 'Safepoint':
    case 'SetDispatch':
    case 'Exit':
    case 'ExitCond':
      return false;
  }
}

function collectFusedEqScope(
  root: StructuredNode,
  fusedSubOps: Set<IrOp>,
  fusedCondNodes: Map<StructuredNode, FusedEqSubInfo>,
  collectExternalReads: boolean,
): ValId[] | null {
  const defined: number[] = [];
  const useCounts: number[] = [];
  const touchedVals: ValId[] | null = collectExternalReads ? [] : null;

  const bumpUse = (v: ValId): void => {
    const prev = useCounts[v] ?? 0;
    useCounts[v] = prev + 1;
    if (touchedVals !== null && prev === 0) {
      touchedVals.push(v);
    }
  };
  const bumpCold = (cold: ColdExitValues | undefined): void => {
    if (!cold) return;
    if (cold.exitA !== undefined && cold.exitA !== null) bumpUse(cold.exitA);
    if (cold.exitD !== undefined && cold.exitD !== null) bumpUse(cold.exitD);
  };
  const scanOp = (op: IrOp): void => {
    if ('dst' in op) defined[op.dst] = 1;
    switch (op.kind) {
      case 'SetLocal':
      case 'SetPromoted':
        bumpUse(op.val);
        break;
      case 'AluUnary':
        bumpUse(op.src);
        break;
      case 'AluBinary':
        bumpUse(op.lhs);
        bumpUse(op.rhs);
        break;
      case 'LoadRam':
        if (op.constAddr === null) bumpUse(op.addr);
        if (op.fault) {
          bumpUse(op.fault.preA);
          bumpUse(op.fault.preD);
        }
        break;
      case 'StoreRam':
        if (op.constAddr === null) bumpUse(op.addr);
        bumpUse(op.val);
        if (op.fault) {
          bumpUse(op.fault.preA);
          bumpUse(op.fault.preD);
        }
        break;
      case 'IllegalOpcode':
        bumpUse(op.fault.preA);
        bumpUse(op.fault.preD);
        break;
      case 'CheckJumpTarget':
        if (op.constTarget === null) bumpUse(op.target);
        if (op.condVal !== undefined) bumpUse(op.condVal);
        if (op.fault) {
          bumpUse(op.fault.preA);
          bumpUse(op.fault.preD);
        }
        break;
      case 'Const16':
      case 'GetLocal':
      case 'GetGuardBase':
      case 'GetPromoted':
      case 'AddCycles':
        break;
    }
  };

  const pairState: {
    pairs:
      | {
          readonly opsNode: Extract<StructuredNode, { kind: 'Ops' }>;
          readonly condNode: Extract<StructuredNode, { kind: 'If' | 'ExitCond' | 'SelectIf' }>;
        }[]
      | null;
  } = { pairs: null };

  const walk = (n: StructuredNode): void => {
    switch (n.kind) {
      case 'Seq':
        for (let i = 0; i < n.nodes.length; i++) {
          const cur = n.nodes[i];
          if (!cur) continue;
          const next = n.nodes[i + 1];
          if (
            cur.kind === 'Ops' &&
            next &&
            (next.kind === 'If' || next.kind === 'ExitCond' || next.kind === 'SelectIf') &&
            (next.cond === 'JEQ' || next.cond === 'JNE')
          ) {
            pairState.pairs ??= [];
            pairState.pairs.push({ opsNode: cur, condNode: next });
          }
          walk(cur);
        }
        break;
      case 'Loop':
        walk(n.body);
        break;
      case 'If':
        bumpUse(n.condVal);
        walk(n.thenBranch);
        if (n.elseBranch) walk(n.elseBranch);
        break;
      case 'SelectIf':
        bumpUse(n.condVal);
        for (const op of n.thenOps) scanOp(op);
        for (const op of n.elseOps) scanOp(op);
        for (const a of n.assigns) {
          if (a.thenVal !== null) bumpUse(a.thenVal);
          if (a.elseVal !== null) bumpUse(a.elseVal);
        }
        break;
      case 'Guard': {
        const fastExt = collectFusedEqScope(n.fastBranch, fusedSubOps, fusedCondNodes, true);
        const fallbackExt = collectFusedEqScope(
          n.fallbackBranch,
          fusedSubOps,
          fusedCondNodes,
          true,
        );
        if (fastExt) {
          for (const v of fastExt) bumpUse(v);
        }
        if (fallbackExt) {
          for (const v of fallbackExt) bumpUse(v);
        }
        break;
      }
      case 'SwitchPc':
        bumpUse(n.targetVal);
        for (const c of n.cases) walk(c.branch);
        walk(n.fallbackBranch);
        break;
      case 'DispatchLoop':
        // Skip fusing inside DispatchLoop so case bodies stay simple and independent.
        break;
      case 'Ops':
        for (const op of n.ops) scanOp(op);
        break;
      case 'Safepoint':
        bumpCold(n.coldExit);
        break;
      case 'Exit':
        if (n.target.kind === 'Indirect') bumpUse(n.target.targetVal);
        bumpCold(n.coldExit);
        break;
      case 'ExitCond':
        bumpUse(n.condVal);
        if (n.trueTarget.kind === 'Indirect') bumpUse(n.trueTarget.targetVal);
        if (n.falseTarget.kind === 'Indirect') bumpUse(n.falseTarget.targetVal);
        bumpCold(n.coldExit);
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
    }
  };

  walk(root);

  if (pairState.pairs !== null) {
    for (const pair of pairState.pairs) {
      if ((useCounts[pair.condNode.condVal] ?? 0) !== 1) continue;
      for (const op of pair.opsNode.ops) {
        if (
          op.kind === 'AluBinary' &&
          op.op === 'Sub' &&
          op.noWrap16 &&
          op.dst === pair.condNode.condVal
        ) {
          fusedSubOps.add(op);
          fusedCondNodes.set(pair.condNode, { lhs: op.lhs, rhs: op.rhs });
          break;
        }
      }
    }
  }

  if (touchedVals === null) {
    return null;
  }
  const extReads: ValId[] = [];
  for (const v of touchedVals) {
    if (defined[v] !== 1) {
      extReads.push(v);
    }
  }
  return extReads;
}

/**
 * Finds adjacent `Ops(Sub[noWrap16]) -> If/ExitCond/SelectIf(JEQ/JNE)` pairs where the `Sub`
 * result is used nowhere else in its `Guard` scope so emitters can fuse to direct equality.
 */
export function collectFusedEqSubs(root: StructuredNode): FusedEqSubs {
  if (!hasFusedEqCandidate(root)) {
    return EMPTY_FUSED_EQ;
  }
  const fusedSubOps = new Set<IrOp>();
  const fusedCondNodes = new Map<StructuredNode, FusedEqSubInfo>();
  collectFusedEqScope(root, fusedSubOps, fusedCondNodes, false);
  if (fusedSubOps.size === 0) {
    return EMPTY_FUSED_EQ;
  }
  return { fusedSubOps, fusedCondNodes };
}

/**
 * Elides redundant 16-bit sign-extension wraps (`noWrap16: true`) across a `StructuredRegion`
 * whenever all transitive consumers ignore the upper 16 bits or test `JEQ`/`JNE` zero directly.
 */
export function elideDemandWraps(
  structured: StructuredRegion,
  profile: CompileProfile,
): StructuredRegion {
  const { node: nextBody } = rewriteScope(structured.body, profile, false);
  if (nextBody === structured.body) {
    return structured;
  }
  return { ...structured, body: nextBody };
}
