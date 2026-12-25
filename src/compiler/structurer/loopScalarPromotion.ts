/**
 * Purpose: Target-agnostic bit- and cycle-exact loop scalar promotion pass operating on
 * `StructuredRegion` trees. Promotes non-aliasing loop-invariant pure-RAM slots (`ConstRam`
 * `< 16384` and hoisted `GuardedOffset` `GetGuardBase(r) + offset` `< 16384`) into loop-scoped
 * scalar locals (`GetPromoted` / `SetPromoted`) preloaded before `Loop` and flushed back to
 * `ram[...]` only on loop exit, `Break`, outer `Br`, `Safepoint` yield, and `STOP`-mode faults.
 * Public API: promoteLoopScalars().
 * Usage: const promoted = promoteLoopScalars(structured, profile);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import { HACK_RAM_SIZE } from '../../platforms/hack/isa.js';
import {
  GUARDED_PTR_MAX_OFFSET,
  GUARDED_PTR_MIN_OFFSET,
  type IrOp,
  type ValId,
} from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import type {
  ColdExitValues,
  GuardCheck,
  PromotedLoopSlot,
  StructuredNode,
  StructuredRegion,
} from './structuredIr.js';

const MAX_PROMOTED_SLOTS_PER_LOOP = 8;
const MAX_PROMOTED_SLOTS_PER_REGION = 24;

interface PureRangeBound {
  readonly minInclusive: number;
  readonly maxExclusive: number;
}

interface EnclosingGuardContext {
  readonly rangeByAddr: ReadonlyMap<number, PureRangeBound>;
  readonly disjoints: readonly Extract<GuardCheck, { kind: 'Disjoint' }>[];
}

interface GuardOrigin {
  readonly ramAddr: number;
  readonly offset: number;
}

interface GuardedAccessInfo {
  readonly ramAddr: number;
  readonly offset: number;
  hasLoad: boolean;
  hasStore: boolean;
}

interface CandidateStats {
  readonly key: string;
  readonly kind: 'ConstRam' | 'GuardedOffset';
  readonly ramAddr: number;
  readonly offset: number;
  readonly order: number;
  loads: number;
  stores: number;
  topLevelLoads: number;
  topLevelStores: number;
}

interface LoopScanResult {
  hasDispatchLoop: boolean;
  hasUnguardedDynStore: boolean;
  hasUnguardedDynLoad: boolean;
  hasUnknownStackStore: boolean;
  hasUnknownStackLoad: boolean;
  readonly guardOrigins: Map<ValId, GuardOrigin>;
  readonly innerGuardReadAddrs: Set<number>;
  readonly allConstPureRamAddrs: Set<number>;
  readonly allGuardedAccesses: Map<string, GuardedAccessInfo>;
  readonly candidates: Map<string, CandidateStats>;
}

const EMPTY_GUARD_CONTEXT: EnclosingGuardContext = {
  rangeByAddr: new Map(),
  disjoints: [],
};

function extendGuardContext(
  outer: EnclosingGuardContext,
  checks: readonly GuardCheck[],
): EnclosingGuardContext {
  let rangeByAddr: Map<number, PureRangeBound> | null = null;
  let disjoints: Extract<GuardCheck, { kind: 'Disjoint' }>[] | null = null;

  for (const chk of checks) {
    if (chk.kind === 'Range' && chk.maxExclusive <= HACK_RAM_SIZE) {
      rangeByAddr ??= new Map(outer.rangeByAddr);
      const prev = rangeByAddr.get(chk.ramAddr);
      rangeByAddr.set(
        chk.ramAddr,
        prev
          ? {
              minInclusive: Math.max(prev.minInclusive, chk.minInclusive),
              maxExclusive: Math.min(prev.maxExclusive, chk.maxExclusive),
            }
          : { minInclusive: chk.minInclusive, maxExclusive: chk.maxExclusive },
      );
    } else if (chk.kind === 'Disjoint') {
      disjoints ??= [...outer.disjoints];
      disjoints.push(chk);
    }
  }

  if (!rangeByAddr && !disjoints) {
    return outer;
  }
  return {
    rangeByAddr: rangeByAddr ?? outer.rangeByAddr,
    disjoints: disjoints ?? outer.disjoints,
  };
}

function areGuardedOffsetsDisjoint(
  rA: number,
  offA: number,
  rB: number,
  offB: number,
  ctx: EnclosingGuardContext,
): boolean {
  if (rA === rB) {
    return offA !== offB;
  }
  for (const d of ctx.disjoints) {
    if (
      d.ramAddrA === rA &&
      d.ramAddrB === rB &&
      offA >= d.minOffA &&
      offA <= d.maxOffA &&
      offB >= d.minOffB &&
      offB <= d.maxOffB
    ) {
      return true;
    }
    if (
      d.ramAddrA === rB &&
      d.ramAddrB === rA &&
      offB >= d.minOffA &&
      offB <= d.maxOffA &&
      offA >= d.minOffB &&
      offA <= d.maxOffB
    ) {
      return true;
    }
  }
  const bA = ctx.rangeByAddr.get(rA);
  const bB = ctx.rangeByAddr.get(rB);
  if (bA && bB) {
    if (bA.maxExclusive + offA <= bB.minInclusive + offB) return true;
    if (bB.maxExclusive + offB <= bA.minInclusive + offA) return true;
  }
  return false;
}

function isConstDisjointFromGuarded(
  k: number,
  r: number,
  offset: number,
  ctx: EnclosingGuardContext,
): boolean {
  const b = ctx.rangeByAddr.get(r);
  if (!b) return false;
  return k < b.minInclusive + offset || k >= b.maxExclusive + offset;
}

function isConstOutsideAllGuardedRangesConservative(
  k: number,
  ctx: EnclosingGuardContext,
): boolean {
  for (const b of ctx.rangeByAddr.values()) {
    if (
      k >= b.minInclusive + GUARDED_PTR_MIN_OFFSET &&
      k < b.maxExclusive + GUARDED_PTR_MAX_OFFSET
    ) {
      return false;
    }
  }
  return true;
}

function isGuardedOffsetInPureRam(r: number, offset: number, ctx: EnclosingGuardContext): boolean {
  const b = ctx.rangeByAddr.get(r);
  if (!b) return false;
  return b.minInclusive + offset >= 0 && b.maxExclusive + offset <= HACK_RAM_SIZE;
}

function collectGuardOriginsInLoop(
  root: StructuredNode,
  enclosing: EnclosingGuardContext,
): { readonly constVals: Map<ValId, number>; readonly guardOrigins: Map<ValId, GuardOrigin> } {
  const constVals = new Map<ValId, number>();
  const guardOrigins = new Map<ValId, GuardOrigin>();

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        walk(node.body);
        break;
      case 'If':
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        break;
      case 'SwitchPc':
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'Guard':
        // Do not cross nested Guard nodes so inner guard bases never leak outward.
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of node.ops) {
          if (op.kind === 'Const16') {
            constVals.set(op.dst, op.value);
          } else if (op.kind === 'GetGuardBase') {
            if (enclosing.rangeByAddr.has(op.ramAddr)) {
              guardOrigins.set(op.dst, { ramAddr: op.ramAddr, offset: 0 });
            }
          } else if (op.kind === 'AluUnary') {
            const orig = guardOrigins.get(op.src);
            if (orig && (op.op === 'Inc' || op.op === 'Dec')) {
              const nextOff = orig.offset + (op.op === 'Inc' ? 1 : -1);
              if (nextOff >= GUARDED_PTR_MIN_OFFSET && nextOff <= GUARDED_PTR_MAX_OFFSET) {
                guardOrigins.set(op.dst, { ramAddr: orig.ramAddr, offset: nextOff });
              }
            }
          } else if (op.kind === 'AluBinary') {
            const lhsOrigin = guardOrigins.get(op.lhs);
            const rhsOrigin = guardOrigins.get(op.rhs);
            const lhsConst = constVals.get(op.lhs);
            const rhsConst = constVals.get(op.rhs);
            let next: GuardOrigin | null = null;
            if (op.op === 'Add') {
              if (lhsOrigin && rhsConst !== undefined)
                next = { ramAddr: lhsOrigin.ramAddr, offset: lhsOrigin.offset + rhsConst };
              else if (rhsOrigin && lhsConst !== undefined)
                next = { ramAddr: rhsOrigin.ramAddr, offset: rhsOrigin.offset + lhsConst };
            } else if (op.op === 'Sub') {
              if (lhsOrigin && rhsConst !== undefined)
                next = { ramAddr: lhsOrigin.ramAddr, offset: lhsOrigin.offset - rhsConst };
            }
            if (
              next &&
              next.offset >= GUARDED_PTR_MIN_OFFSET &&
              next.offset <= GUARDED_PTR_MAX_OFFSET
            ) {
              guardOrigins.set(op.dst, next);
            }
          }
        }
        break;
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        break;
    }
  };

  walk(root);
  return { constVals, guardOrigins };
}

function isTerminalExitBranch(node: StructuredNode | null): boolean {
  if (!node) return false;
  switch (node.kind) {
    case 'Exit':
    case 'ExitCond':
    case 'Break':
      return true;
    case 'Seq':
      return (
        node.nodes.length > 0 && isTerminalExitBranch(node.nodes[node.nodes.length - 1] ?? null)
      );
    case 'If':
      return isTerminalExitBranch(node.thenBranch) && isTerminalExitBranch(node.elseBranch);
    default:
      return false;
  }
}

function scanLoopBody(root: StructuredNode, enclosing: EnclosingGuardContext): LoopScanResult {
  const { guardOrigins } = collectGuardOriginsInLoop(root, enclosing);
  const result: LoopScanResult = {
    hasDispatchLoop: false,
    hasUnguardedDynStore: false,
    hasUnguardedDynLoad: false,
    hasUnknownStackStore: false,
    hasUnknownStackLoad: false,
    guardOrigins,
    innerGuardReadAddrs: new Set(),
    allConstPureRamAddrs: new Set(),
    allGuardedAccesses: new Map(),
    candidates: new Map(),
  };
  let nextOrder = 0;

  const getCandidate = (
    key: string,
    kind: 'ConstRam' | 'GuardedOffset',
    ramAddr: number,
    offset: number,
  ): CandidateStats => {
    let c = result.candidates.get(key);
    if (!c) {
      c = {
        key,
        kind,
        ramAddr,
        offset,
        order: nextOrder++,
        loads: 0,
        stores: 0,
        topLevelLoads: 0,
        topLevelStores: 0,
      };
      result.candidates.set(key, c);
    }
    return c;
  };

  const recordGuardedAccess = (ramAddr: number, offset: number, isStore: boolean): string => {
    const key = `G:${ramAddr}:${offset}`;
    let info = result.allGuardedAccesses.get(key);
    if (!info) {
      info = { ramAddr, offset, hasLoad: false, hasStore: false };
      result.allGuardedAccesses.set(key, info);
    }
    if (isStore) info.hasStore = true;
    else info.hasLoad = true;
    return key;
  };

  const walk = (node: StructuredNode, inConditional: boolean, inInnerGuard: boolean): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child, inConditional, inInnerGuard);
        break;
      case 'Loop':
        walk(node.body, inConditional, inInnerGuard);
        break;
      case 'If': {
        const thenExits = isTerminalExitBranch(node.thenBranch);
        const elseExits = isTerminalExitBranch(node.elseBranch);
        walk(node.thenBranch, elseExits && !thenExits ? inConditional : true, inInnerGuard);
        if (node.elseBranch) {
          walk(node.elseBranch, thenExits && !elseExits ? inConditional : true, inInnerGuard);
        }
        break;
      }
      case 'SelectIf':
        break;
      case 'SwitchPc':
        for (const c of node.cases) walk(c.branch, true, inInnerGuard);
        walk(node.fallbackBranch, true, inInnerGuard);
        break;
      case 'Guard':
        for (const chk of node.checks) {
          if (chk.kind === 'Range' || chk.kind === 'Eq') {
            result.innerGuardReadAddrs.add(chk.ramAddr);
          } else if (chk.kind === 'Disjoint') {
            result.innerGuardReadAddrs.add(chk.ramAddrA);
            result.innerGuardReadAddrs.add(chk.ramAddrB);
          }
        }
        walk(node.fastBranch, true, true);
        walk(node.fallbackBranch, true, true);
        break;
      case 'DispatchLoop':
        result.hasDispatchLoop = true;
        for (const c of node.cases) walk(c.body, true, inInnerGuard);
        break;
      case 'Ops':
        for (const op of node.ops) {
          if (op.kind === 'LoadRam') {
            if (op.constAddr !== null) {
              if (op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
                result.allConstPureRamAddrs.add(op.constAddr);
                const c = getCandidate(`C:${op.constAddr}`, 'ConstRam', op.constAddr, 0);
                c.loads++;
                if (!inConditional) c.topLevelLoads++;
              }
            } else if (op.pureRamGuardSafe) {
              const orig = !inInnerGuard ? guardOrigins.get(op.addr) : undefined;
              if (orig && isGuardedOffsetInPureRam(orig.ramAddr, orig.offset, enclosing)) {
                const key = recordGuardedAccess(orig.ramAddr, orig.offset, false);
                const c = getCandidate(key, 'GuardedOffset', orig.ramAddr, orig.offset);
                c.loads++;
                if (!inConditional) c.topLevelLoads++;
              } else {
                result.hasUnknownStackLoad = true;
              }
            } else if (!op.vramGuardSafe) {
              result.hasUnguardedDynLoad = true;
            }
          } else if (op.kind === 'StoreRam') {
            if (op.constAddr !== null) {
              if (op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
                result.allConstPureRamAddrs.add(op.constAddr);
                const c = getCandidate(`C:${op.constAddr}`, 'ConstRam', op.constAddr, 0);
                c.stores++;
                if (!inConditional) c.topLevelStores++;
              }
            } else if (op.pureRamGuardSafe) {
              const orig = !inInnerGuard ? guardOrigins.get(op.addr) : undefined;
              if (orig && isGuardedOffsetInPureRam(orig.ramAddr, orig.offset, enclosing)) {
                const key = recordGuardedAccess(orig.ramAddr, orig.offset, true);
                const c = getCandidate(key, 'GuardedOffset', orig.ramAddr, orig.offset);
                c.stores++;
                if (!inConditional) c.topLevelStores++;
              } else {
                result.hasUnknownStackStore = true;
              }
            } else if (!op.vramGuardSafe) {
              result.hasUnguardedDynStore = true;
            }
          }
        }
        break;
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        break;
    }
  };

  walk(root, false, false);
  return result;
}

function selectPromotedCandidates(
  scan: LoopScanResult,
  enclosing: EnclosingGuardContext,
  maxSlots: number,
): CandidateStats[] {
  if (scan.hasDispatchLoop || scan.hasUnguardedDynStore || maxSlots <= 0) {
    return [];
  }

  const eligible: CandidateStats[] = [];
  for (const c of scan.candidates.values()) {
    const isReadWrite = c.loads >= 1 && c.stores >= 1;
    const isMultiStore = c.stores >= 2;
    const isTopLevelRo = c.stores === 0 && c.topLevelLoads >= 1;
    const isCondMultiRead = c.stores === 0 && c.loads >= 2;
    if (!isReadWrite && !isMultiStore && !isTopLevelRo && !isCondMultiRead) {
      continue;
    }

    if (c.stores > 0 && scan.hasUnguardedDynLoad) {
      continue;
    }

    if (c.kind === 'ConstRam') {
      if (c.stores > 0 && scan.innerGuardReadAddrs.has(c.ramAddr)) {
        continue;
      }
      if (
        (scan.hasUnknownStackStore || (c.stores > 0 && scan.hasUnknownStackLoad)) &&
        !isConstOutsideAllGuardedRangesConservative(c.ramAddr, enclosing)
      ) {
        continue;
      }
      let aliases = false;
      for (const ga of scan.allGuardedAccesses.values()) {
        if (
          (c.stores > 0 || ga.hasStore) &&
          !isConstDisjointFromGuarded(c.ramAddr, ga.ramAddr, ga.offset, enclosing)
        ) {
          aliases = true;
          break;
        }
      }
      if (aliases) continue;
    } else {
      if (scan.hasUnknownStackStore || (c.stores > 0 && scan.hasUnknownStackLoad)) {
        continue;
      }
      if (!isGuardedOffsetInPureRam(c.ramAddr, c.offset, enclosing)) {
        continue;
      }
      let aliases = false;
      for (const k of scan.allConstPureRamAddrs) {
        if (!isConstDisjointFromGuarded(k, c.ramAddr, c.offset, enclosing)) {
          aliases = true;
          break;
        }
      }
      if (aliases) continue;
      for (const k of scan.innerGuardReadAddrs) {
        if (!isConstDisjointFromGuarded(k, c.ramAddr, c.offset, enclosing)) {
          aliases = true;
          break;
        }
      }
      if (aliases) continue;
      for (const ga of scan.allGuardedAccesses.values()) {
        if (ga.ramAddr === c.ramAddr && ga.offset === c.offset) continue;
        if (
          (c.stores > 0 || ga.hasStore) &&
          !areGuardedOffsetsDisjoint(c.ramAddr, c.offset, ga.ramAddr, ga.offset, enclosing)
        ) {
          aliases = true;
          break;
        }
      }
      if (aliases) continue;
    }

    eligible.push(c);
  }

  eligible.sort((a, b) => {
    const score = (c: CandidateStats): number =>
      (c.loads >= 1 && c.stores >= 1 ? 100 : 0) +
      (c.topLevelLoads + c.topLevelStores) * 10 +
      (c.loads + c.stores) * 3 +
      (c.kind === 'GuardedOffset' ? 1 : 0);
    const diff = score(b) - score(a);
    return diff !== 0 ? diff : a.order - b.order;
  });

  return eligible.slice(0, Math.min(MAX_PROMOTED_SLOTS_PER_LOOP, maxSlots));
}

function rewriteLoopBodyPromoted(
  root: StructuredNode,
  slotByKey: ReadonlyMap<string, PromotedLoopSlot>,
  guardOrigins: ReadonlyMap<ValId, GuardOrigin>,
): StructuredNode {
  const rewrite = (node: StructuredNode, inInnerGuard: boolean): StructuredNode => {
    switch (node.kind) {
      case 'Seq':
        return { kind: 'Seq', nodes: node.nodes.map((child) => rewrite(child, inInnerGuard)) };
      case 'Loop':
        return { ...node, body: rewrite(node.body, inInnerGuard) };
      case 'If':
        return {
          ...node,
          thenBranch: rewrite(node.thenBranch, inInnerGuard),
          elseBranch: node.elseBranch ? rewrite(node.elseBranch, inInnerGuard) : null,
        };
      case 'SelectIf':
        return node;
      case 'SwitchPc':
        return {
          ...node,
          cases: node.cases.map((c) => ({
            ...c,
            branch: rewrite(c.branch, inInnerGuard),
          })),
          fallbackBranch: rewrite(node.fallbackBranch, inInnerGuard),
        };
      case 'Guard':
        return {
          ...node,
          fastBranch: rewrite(node.fastBranch, true),
          fallbackBranch: rewrite(node.fallbackBranch, true),
        };
      case 'DispatchLoop':
        return {
          ...node,
          cases: node.cases.map((c) => ({
            ...c,
            body: rewrite(c.body, inInnerGuard),
          })),
        };
      case 'Ops': {
        let modified = false;
        const newOps: IrOp[] = [];
        for (const op of node.ops) {
          if (op.kind === 'LoadRam') {
            if (op.constAddr !== null && op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
              const slot = slotByKey.get(`C:${op.constAddr}`);
              if (slot) {
                modified = true;
                newOps.push({ kind: 'GetPromoted', dst: op.dst, slot: slot.slot });
                continue;
              }
            } else if (!inInnerGuard && op.constAddr === null && op.pureRamGuardSafe) {
              const orig = guardOrigins.get(op.addr);
              if (orig) {
                const slot = slotByKey.get(`G:${orig.ramAddr}:${orig.offset}`);
                if (slot) {
                  modified = true;
                  newOps.push({ kind: 'GetPromoted', dst: op.dst, slot: slot.slot });
                  continue;
                }
              }
            }
          } else if (op.kind === 'StoreRam') {
            if (op.constAddr !== null && op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
              const slot = slotByKey.get(`C:${op.constAddr}`);
              if (slot) {
                modified = true;
                newOps.push({ kind: 'SetPromoted', slot: slot.slot, val: op.val });
                continue;
              }
            } else if (!inInnerGuard && op.constAddr === null && op.pureRamGuardSafe) {
              const orig = guardOrigins.get(op.addr);
              if (orig) {
                const slot = slotByKey.get(`G:${orig.ramAddr}:${orig.offset}`);
                if (slot) {
                  modified = true;
                  newOps.push({ kind: 'SetPromoted', slot: slot.slot, val: op.val });
                  continue;
                }
              }
            }
          }
          newOps.push(op);
        }
        return modified ? { ...node, ops: newOps } : node;
      }
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        return node;
    }
  };

  return rewrite(root, false);
}

function collectUsedValues(root: StructuredNode, isStopMode: boolean): Set<ValId> {
  const used = new Set<ValId>();
  const addCold = (cold: ColdExitValues | undefined): void => {
    if (!cold) return;
    if (cold.exitA !== null && cold.exitA !== undefined) used.add(cold.exitA);
    if (cold.exitD !== null && cold.exitD !== undefined) used.add(cold.exitD);
  };

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'Loop':
        walk(node.body);
        break;
      case 'If':
        used.add(node.condVal);
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'SelectIf':
        used.add(node.condVal);
        for (const a of node.assigns) {
          if (a.thenVal !== null) used.add(a.thenVal);
          if (a.elseVal !== null) used.add(a.elseVal);
        }
        break;
      case 'Guard':
        walk(node.fastBranch);
        walk(node.fallbackBranch);
        break;
      case 'SwitchPc':
        used.add(node.targetVal);
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of node.cases) walk(c.body);
        break;
      case 'Safepoint':
        addCold(node.coldExit);
        break;
      case 'Exit':
        if (node.target.kind === 'Indirect') used.add(node.target.targetVal);
        addCold(node.coldExit);
        break;
      case 'ExitCond':
        used.add(node.condVal);
        if (node.trueTarget.kind === 'Indirect') used.add(node.trueTarget.targetVal);
        if (node.falseTarget.kind === 'Indirect') used.add(node.falseTarget.targetVal);
        addCold(node.coldExit);
        break;
      case 'Ops':
        for (const op of node.ops) {
          switch (op.kind) {
            case 'Const16':
            case 'GetLocal':
            case 'GetGuardBase':
            case 'GetPromoted':
            case 'AddCycles':
              break;
            case 'SetLocal':
            case 'SetPromoted':
              used.add(op.val);
              break;
            case 'AluUnary':
              used.add(op.src);
              break;
            case 'AluBinary':
              used.add(op.lhs);
              used.add(op.rhs);
              break;
            case 'LoadRam':
              if (op.constAddr === null) used.add(op.addr);
              if (isStopMode && op.fault && !op.pureRamGuardSafe && !op.vramGuardSafe) {
                used.add(op.fault.preA);
                used.add(op.fault.preD);
              }
              break;
            case 'StoreRam':
              if (op.constAddr === null) used.add(op.addr);
              used.add(op.val);
              if (isStopMode && op.fault && !op.pureRamGuardSafe && !op.vramGuardSafe) {
                used.add(op.fault.preA);
                used.add(op.fault.preD);
              }
              break;
            case 'IllegalOpcode':
              if (isStopMode) {
                used.add(op.fault.preA);
                used.add(op.fault.preD);
              }
              break;
            case 'CheckJumpTarget':
              if (op.constTarget === null) used.add(op.target);
              if (op.condVal !== undefined) used.add(op.condVal);
              if (isStopMode && op.fault) {
                used.add(op.fault.preA);
                used.add(op.fault.preD);
              }
              break;
          }
        }
        break;
      case 'Br':
      case 'Break':
      case 'SetDispatch':
        break;
    }
  };

  walk(root);
  return used;
}

function pruneDeadPureOps(root: StructuredNode, isStopMode: boolean): StructuredNode {
  let cur = root;
  for (let round = 0; round < 4; round++) {
    const used = collectUsedValues(cur, isStopMode);
    const state = { droppedAny: false };

    const prune = (node: StructuredNode): StructuredNode => {
      switch (node.kind) {
        case 'Seq':
          return { kind: 'Seq', nodes: node.nodes.map(prune) };
        case 'Loop':
          return { ...node, body: prune(node.body) };
        case 'If':
          return {
            ...node,
            thenBranch: prune(node.thenBranch),
            elseBranch: node.elseBranch ? prune(node.elseBranch) : null,
          };
        case 'SelectIf':
          return node;
        case 'Guard':
          return {
            ...node,
            fastBranch: prune(node.fastBranch),
            fallbackBranch: prune(node.fallbackBranch),
          };
        case 'SwitchPc':
          return {
            ...node,
            cases: node.cases.map((c) => ({ ...c, branch: prune(c.branch) })),
            fallbackBranch: prune(node.fallbackBranch),
          };
        case 'DispatchLoop':
          return {
            ...node,
            cases: node.cases.map((c) => ({ ...c, body: prune(c.body) })),
          };
        case 'Ops': {
          const filtered = node.ops.filter((op) => {
            if (
              (op.kind === 'Const16' ||
                op.kind === 'GetGuardBase' ||
                op.kind === 'AluUnary' ||
                op.kind === 'AluBinary') &&
              !used.has(op.dst)
            ) {
              state.droppedAny = true;
              return false;
            }
            return true;
          });
          return filtered.length !== node.ops.length ? { ...node, ops: filtered } : node;
        }
        case 'Br':
        case 'Break':
        case 'Safepoint':
        case 'SetDispatch':
        case 'Exit':
        case 'ExitCond':
          return node;
      }
    };

    cur = prune(cur);
    if (!state.droppedAny) break;
  }
  return cur;
}

/**
 * Promotes provably non-aliasing loop-invariant pure-RAM slots (`ConstRam` `< 16384` and hoisted
 * `GuardedOffset` slots) into loop-scoped scalar locals inside a `StructuredRegion`.
 */
export function promoteLoopScalars(
  structured: StructuredRegion,
  profile: CompileProfile,
): StructuredRegion {
  if (!structured.hasLoop) {
    return structured;
  }

  const state = { nextSlotId: 0, promotedAny: false };

  const visit = (node: StructuredNode, enclosing: EnclosingGuardContext): StructuredNode => {
    switch (node.kind) {
      case 'Seq':
        return { kind: 'Seq', nodes: node.nodes.map((child) => visit(child, enclosing)) };
      case 'If':
        return {
          ...node,
          thenBranch: visit(node.thenBranch, enclosing),
          elseBranch: node.elseBranch ? visit(node.elseBranch, enclosing) : null,
        };
      case 'SelectIf':
        return node;
      case 'SwitchPc':
        return {
          ...node,
          cases: node.cases.map((c) => ({ ...c, branch: visit(c.branch, enclosing) })),
          fallbackBranch: visit(node.fallbackBranch, enclosing),
        };
      case 'Guard': {
        const fastCtx = extendGuardContext(enclosing, node.checks);
        return {
          ...node,
          fastBranch: visit(node.fastBranch, fastCtx),
          fallbackBranch: visit(node.fallbackBranch, enclosing),
        };
      }
      case 'DispatchLoop':
        return {
          ...node,
          cases: node.cases.map((c) => ({ ...c, body: visit(c.body, enclosing) })),
        };
      case 'Loop': {
        if (node.staticHalt) {
          return node;
        }
        const scan = scanLoopBody(node.body, enclosing);
        const chosen = selectPromotedCandidates(
          scan,
          enclosing,
          MAX_PROMOTED_SLOTS_PER_REGION - state.nextSlotId,
        );
        if (chosen.length === 0) {
          return { ...node, body: visit(node.body, enclosing) };
        }
        const promotedSlots: PromotedLoopSlot[] = [];
        const slotByKey = new Map<string, PromotedLoopSlot>();
        for (const c of chosen) {
          const slot: PromotedLoopSlot = {
            slot: state.nextSlotId++,
            kind: c.kind,
            ramAddr: c.ramAddr,
            offset: c.offset,
            written: c.stores > 0,
          };
          promotedSlots.push(slot);
          slotByKey.set(c.key, slot);
        }
        state.promotedAny = true;
        const rewrittenBody = rewriteLoopBodyPromoted(node.body, slotByKey, scan.guardOrigins);
        const mergedSlots = node.promotedSlots
          ? [...node.promotedSlots, ...promotedSlots]
          : promotedSlots;
        return {
          ...node,
          body: visit(rewrittenBody, enclosing),
          promotedSlots: mergedSlots,
        };
      }
      case 'Ops':
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
      case 'Exit':
      case 'ExitCond':
        return node;
    }
  };

  let body = visit(structured.body, EMPTY_GUARD_CONTEXT);
  if (!state.promotedAny) {
    return structured;
  }

  const isStopMode = profile.illegalAccessMode === IllegalAccessMode.STOP;
  // Prune per top-level Guard branch so shared ValIds in fallbackBranch never pin dead fast-path ops.
  if (body.kind === 'Guard') {
    body = {
      ...body,
      fastBranch: pruneDeadPureOps(body.fastBranch, isStopMode),
      fallbackBranch: pruneDeadPureOps(body.fallbackBranch, isStopMode),
    };
  } else {
    body = pruneDeadPureOps(body, isStopMode);
  }
  return { ...structured, body };
}
