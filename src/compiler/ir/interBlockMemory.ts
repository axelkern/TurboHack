/**
 * Purpose: Target-agnostic, alias-aware inter-block memory optimization pass (P4 #12) operating
 * on optimized SSA `IrRegion` CFGs before structuring. Performs dominator-aware pure-RAM load
 * forwarding and redundant-store elimination, backward inter-block dead-store elimination, and
 * cold-branch store sinking while preserving 100% bit-, cycle-, MMIO-, VRAM-, and fault-exactness.
 * Public API: InterBlockMemoryResult, runInterBlockMemoryPass().
 * Usage: const res = runInterBlockMemoryPass(ir, profile, pointers, entryLowRamConsts);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import { HACK_KBD_ADDR, HACK_RAM_SIZE, toSigned16 } from '../../platforms/hack/isa.js';
import type { CompileProfile } from '../profile.js';
import {
  GUARDED_PTR_MAX_OFFSET,
  GUARDED_PTR_MIN_OFFSET,
  isAddrInSafeIntervals,
  type ExitTarget,
  type FaultMeta,
  type IrBlock,
  type IrOp,
  type IrRegion,
  type IrTerm,
  type SafeRamInterval,
  type ValId,
} from './ssaIr.js';
import type { GuardedPointerRange } from './guardedPointerSsa.js';

const MAX_ROUNDS = 3;

/** Summary metrics returned by `runInterBlockMemoryPass()`. */
export interface InterBlockMemoryResult {
  readonly changed: boolean;
  readonly forwardedLoads: number;
  readonly eliminatedStores: number;
  readonly sunkStores: number;
}

interface RegionCfgInfo {
  readonly reachable: Uint8Array;
  readonly preds: readonly (readonly number[])[];
  readonly succs: readonly (readonly number[])[];
  readonly rpo: readonly number[];
  readonly idom: Int32Array;
  readonly reducible: boolean;
  readonly loopsOfBlock: readonly ReadonlySet<number>[];
  dominates(a: number, b: number): boolean;
  isBackEdge(from: number, to: number): boolean;
  isLexicallyVisible(defBlock: number, useBlock: number): boolean;
}

interface PtrOffset {
  readonly ramAddr: number;
  readonly offset: number;
}

type MemorySlot =
  | { readonly kind: 'ConstRam'; readonly key: string; readonly addr: number }
  | {
      readonly kind: 'GuardedPtr';
      readonly key: string;
      readonly ramAddr: number;
      readonly offset: number;
    };

type MemVal =
  | { readonly kind: 'Const'; readonly value: number }
  | { readonly kind: 'GuardBase'; readonly ramAddr: number; readonly offset: number }
  | { readonly kind: 'Val'; readonly val: ValId; readonly defBlock: number };

function getInternalSuccessors(term: IrTerm, n: number): number[] {
  const out: number[] = [];
  const add = (id: number): void => {
    if (id >= 0 && id < n && !out.includes(id)) out.push(id);
  };
  if (term.kind === 'Jump') {
    add(term.targetBlock);
  } else if (term.kind === 'Branch') {
    add(term.trueBlock);
    add(term.falseBlock);
  } else if (term.kind === 'BranchExit') {
    add(term.internalBlock);
  } else if (term.kind === 'PicSwitch') {
    for (const c of term.cases) {
      if (c.internalBlock !== null) add(c.internalBlock);
    }
  }
  return out;
}

function hasExternalExit(term: IrTerm): boolean {
  return (
    term.kind === 'Exit' ||
    term.kind === 'ExitCond' ||
    term.kind === 'BranchExit' ||
    term.kind === 'PicSwitch'
  );
}

function canOpFaultInProfile(op: IrOp, profile: CompileProfile): boolean {
  if (profile.illegalAccessMode !== IllegalAccessMode.STOP) {
    return false;
  }
  switch (op.kind) {
    case 'IllegalOpcode':
      return true;
    case 'CheckJumpTarget':
      return op.constTarget === null || op.constTarget < 0;
    case 'LoadRam':
      if (op.pureRamGuardSafe || op.vramGuardSafe) return false;
      return op.constAddr === null || op.constAddr < 0 || op.constAddr > HACK_KBD_ADDR;
    case 'StoreRam':
      if (op.pureRamGuardSafe || op.vramGuardSafe) return false;
      return op.constAddr === null || op.constAddr < 0 || op.constAddr >= HACK_KBD_ADDR;
    default:
      return false;
  }
}

function analyzeRegionCfg(blocks: readonly IrBlock[]): RegionCfgInfo {
  const n = blocks.length;
  const succs: number[][] = blocks.map((b) => getInternalSuccessors(b.term, n));
  const preds: number[][] = Array.from({ length: n }, () => []);
  const reachable = new Uint8Array(n);
  const postorder: number[] = [];

  const dfs = (u: number): void => {
    reachable[u] = 1;
    for (const v of succs[u] ?? []) {
      preds[v]?.push(u);
      if (reachable[v] === 0) dfs(v);
    }
    postorder.push(u);
  };
  if (n > 0) dfs(0);

  const rpo = postorder.reverse();
  const rpoIndex = new Int32Array(n).fill(-1);
  for (let i = 0; i < rpo.length; i++) {
    const id = rpo[i];
    if (id !== undefined) rpoIndex[id] = i;
  }

  const idom = new Int32Array(n).fill(-1);
  if (n > 0) idom[0] = 0;

  const intersect = (b1: number, b2: number): number => {
    let finger1 = b1;
    let finger2 = b2;
    while (finger1 !== finger2) {
      while ((rpoIndex[finger1] ?? -1) > (rpoIndex[finger2] ?? -1)) {
        finger1 = idom[finger1] ?? -1;
        if (finger1 < 0) return 0;
      }
      while ((rpoIndex[finger2] ?? -1) > (rpoIndex[finger1] ?? -1)) {
        finger2 = idom[finger2] ?? -1;
        if (finger2 < 0) return 0;
      }
    }
    return finger1;
  };

  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 1; i < rpo.length; i++) {
      const b = rpo[i];
      if (b === undefined) continue;
      let newIdom = -1;
      for (const p of preds[b] ?? []) {
        if ((idom[p] ?? -1) === -1) continue;
        newIdom = newIdom === -1 ? p : intersect(p, newIdom);
      }
      if (newIdom !== -1 && idom[b] !== newIdom) {
        idom[b] = newIdom;
        changed = true;
      }
    }
  }

  const dominates = (a: number, b: number): boolean => {
    if (reachable[a] === 0 || reachable[b] === 0) return false;
    let cur = b;
    while (cur !== a) {
      if (cur === 0) return false;
      const parent = idom[cur] ?? -1;
      if (parent < 0 || parent === cur) return false;
      cur = parent;
    }
    return true;
  };

  // Check reducibility: removing dominating back-edges must leave a DAG.
  const color = new Uint8Array(n);
  const dagState = { reducible: true };
  const checkDag = (u: number): void => {
    if (!dagState.reducible) return;
    color[u] = 1;
    for (const v of succs[u] ?? []) {
      if (dominates(v, u)) continue;
      if (color[v] === 1) {
        dagState.reducible = false;
        return;
      }
      if (color[v] === 0) checkDag(v);
    }
    color[u] = 2;
  };
  if (n > 0) checkDag(0);
  let reducible = dagState.reducible;

  const loopsOfBlock: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  if (reducible) {
    const backSourcesByHeader = new Map<number, number[]>();
    for (const u of rpo) {
      for (const h of succs[u] ?? []) {
        if (dominates(h, u)) {
          let list = backSourcesByHeader.get(h);
          if (!list) {
            list = [];
            backSourcesByHeader.set(h, list);
          }
          list.push(u);
        }
      }
    }
    for (const [header, sources] of backSourcesByHeader) {
      const body = new Set<number>([header]);
      const stack: number[] = [];
      for (const src of sources) {
        if (!body.has(src)) {
          body.add(src);
          stack.push(src);
        }
      }
      while (stack.length > 0) {
        const cur = stack.pop();
        if (cur === undefined) break;
        for (const p of preds[cur] ?? []) {
          if (reachable[p] === 1 && !body.has(p)) {
            body.add(p);
            stack.push(p);
          }
        }
      }
      for (const member of body) {
        if (!dominates(header, member)) {
          reducible = false;
          break;
        }
      }
      if (!reducible) break;
      for (const member of body) {
        loopsOfBlock[member]?.add(header);
      }
    }
  }

  const isBackEdge = (from: number, to: number): boolean =>
    reducible ? dominates(to, from) : to <= from;

  const isLexicallyVisible = (defBlock: number, useBlock: number): boolean => {
    if (defBlock === useBlock) return true;
    if (!reducible || !dominates(defBlock, useBlock)) return false;
    const defLoops = loopsOfBlock[defBlock];
    const useLoops = loopsOfBlock[useBlock];
    if (!defLoops || !useLoops) return false;
    for (const h of defLoops) {
      if (!useLoops.has(h)) return false;
    }
    return true;
  };

  return {
    reachable,
    preds,
    succs,
    rpo,
    idom,
    reducible,
    loopsOfBlock,
    dominates,
    isBackEdge,
    isLexicallyVisible,
  };
}

function collectValFacts(
  region: IrRegion,
  cfg: RegionCfgInfo,
  allPtrAddrs: ReadonlySet<number>,
): {
  readonly defBlockOfVal: Map<ValId, number>;
  readonly constVals: Map<ValId, number>;
  readonly guardBaseOffsets: Map<ValId, PtrOffset>;
} {
  const defBlockOfVal = new Map<ValId, number>();
  const constVals = new Map<ValId, number>();
  const guardBaseOffsets = new Map<ValId, PtrOffset>();

  for (const bIdx of cfg.rpo) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    for (const op of block.ops) {
      if ('dst' in op) {
        defBlockOfVal.set(op.dst, bIdx);
      }
      switch (op.kind) {
        case 'Const16':
          constVals.set(op.dst, op.value);
          break;
        case 'GetGuardBase':
          if (allPtrAddrs.has(op.ramAddr)) {
            guardBaseOffsets.set(op.dst, { ramAddr: op.ramAddr, offset: 0 });
          }
          break;
        case 'AluUnary': {
          if (!op.noWrap16 || (op.op !== 'Inc' && op.op !== 'Dec')) break;
          const srcDef = defBlockOfVal.get(op.src);
          const orig =
            srcDef !== undefined && cfg.isLexicallyVisible(srcDef, bIdx)
              ? guardBaseOffsets.get(op.src)
              : undefined;
          if (orig) {
            const nextOff = orig.offset + (op.op === 'Inc' ? 1 : -1);
            if (nextOff >= GUARDED_PTR_MIN_OFFSET && nextOff <= GUARDED_PTR_MAX_OFFSET) {
              guardBaseOffsets.set(op.dst, { ramAddr: orig.ramAddr, offset: nextOff });
            }
          }
          break;
        }
        case 'AluBinary': {
          if (!op.noWrap16 || (op.op !== 'Add' && op.op !== 'Sub')) break;
          const lhsOrigin = guardBaseOffsets.get(op.lhs);
          const rhsOrigin = guardBaseOffsets.get(op.rhs);
          const lhsConst = constVals.get(op.lhs);
          const rhsConst = constVals.get(op.rhs);
          let next: PtrOffset | null = null;
          if (op.op === 'Add') {
            if (lhsOrigin && rhsConst !== undefined) {
              const defL = defBlockOfVal.get(op.lhs);
              if (defL !== undefined && cfg.isLexicallyVisible(defL, bIdx)) {
                next = { ramAddr: lhsOrigin.ramAddr, offset: lhsOrigin.offset + rhsConst };
              }
            } else if (rhsOrigin && lhsConst !== undefined) {
              const defR = defBlockOfVal.get(op.rhs);
              if (defR !== undefined && cfg.isLexicallyVisible(defR, bIdx)) {
                next = { ramAddr: rhsOrigin.ramAddr, offset: rhsOrigin.offset + lhsConst };
              }
            }
          } else if (lhsOrigin && rhsConst !== undefined) {
            const defL = defBlockOfVal.get(op.lhs);
            if (defL !== undefined && cfg.isLexicallyVisible(defL, bIdx)) {
              next = { ramAddr: lhsOrigin.ramAddr, offset: lhsOrigin.offset - rhsConst };
            }
          }
          if (
            next &&
            next.offset >= GUARDED_PTR_MIN_OFFSET &&
            next.offset <= GUARDED_PTR_MAX_OFFSET
          ) {
            guardBaseOffsets.set(op.dst, next);
          }
          break;
        }
      }
    }
  }

  return { defBlockOfVal, constVals, guardBaseOffsets };
}

function resolveAlias(aliasMap: ReadonlyMap<ValId, ValId>, v: ValId): ValId {
  let cur = v;
  for (;;) {
    const next = aliasMap.get(cur);
    if (next === undefined || next === cur) return cur;
    cur = next;
  }
}

function rewriteFault(
  fault: FaultMeta | undefined,
  aliasMap: ReadonlyMap<ValId, ValId>,
): FaultMeta | undefined {
  if (!fault) return undefined;
  return {
    pc: fault.pc,
    preA: resolveAlias(aliasMap, fault.preA),
    preD: resolveAlias(aliasMap, fault.preD),
  };
}

function rewriteExitTarget(target: ExitTarget, aliasMap: ReadonlyMap<ValId, ValId>): ExitTarget {
  if (target.kind === 'Direct') return target;
  return { kind: 'Indirect', targetVal: resolveAlias(aliasMap, target.targetVal) };
}

function rewriteTerm(term: IrTerm, aliasMap: ReadonlyMap<ValId, ValId>): IrTerm {
  switch (term.kind) {
    case 'Jump':
      return term;
    case 'Branch':
      return { ...term, condVal: resolveAlias(aliasMap, term.condVal) };
    case 'BranchExit':
      return {
        ...term,
        condVal: resolveAlias(aliasMap, term.condVal),
        exitTarget: rewriteExitTarget(term.exitTarget, aliasMap),
      };
    case 'Exit':
      return { kind: 'Exit', target: rewriteExitTarget(term.target, aliasMap) };
    case 'ExitCond':
      return {
        ...term,
        condVal: resolveAlias(aliasMap, term.condVal),
        trueTarget: rewriteExitTarget(term.trueTarget, aliasMap),
        falseTarget: rewriteExitTarget(term.falseTarget, aliasMap),
      };
    case 'PicSwitch':
      return {
        ...term,
        targetVal: resolveAlias(aliasMap, term.targetVal),
        fallbackTarget: rewriteExitTarget(term.fallbackTarget, aliasMap),
      };
  }
}

function rewriteRegionAliases(region: IrRegion, aliasMap: ReadonlyMap<ValId, ValId>): void {
  if (aliasMap.size === 0) return;
  for (const block of region.blocks) {
    let mod = false;
    const nextOps: IrOp[] = [];
    for (const op of block.ops) {
      let nextOp = op;
      switch (op.kind) {
        case 'Const16':
        case 'GetLocal':
        case 'GetGuardBase':
        case 'GetPromoted':
        case 'AddCycles':
          break;
        case 'SetLocal':
        case 'SetPromoted': {
          const val = resolveAlias(aliasMap, op.val);
          if (val !== op.val) {
            mod = true;
            nextOp = { ...op, val };
          }
          break;
        }
        case 'AluUnary': {
          const src = resolveAlias(aliasMap, op.src);
          if (src !== op.src) {
            mod = true;
            nextOp = { ...op, src };
          }
          break;
        }
        case 'AluBinary': {
          const lhs = resolveAlias(aliasMap, op.lhs);
          const rhs = resolveAlias(aliasMap, op.rhs);
          if (lhs !== op.lhs || rhs !== op.rhs) {
            mod = true;
            nextOp = { ...op, lhs, rhs };
          }
          break;
        }
        case 'IllegalOpcode': {
          const fault = rewriteFault(op.fault, aliasMap) ?? op.fault;
          if (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD) {
            mod = true;
            nextOp = { ...op, fault };
          }
          break;
        }
        case 'CheckJumpTarget': {
          const target = resolveAlias(aliasMap, op.target);
          const condVal = op.condVal !== undefined ? resolveAlias(aliasMap, op.condVal) : undefined;
          const fault = rewriteFault(op.fault, aliasMap);
          if (
            target !== op.target ||
            condVal !== op.condVal ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            mod = true;
            nextOp = {
              ...op,
              target,
              ...(condVal !== undefined ? { condVal } : {}),
              ...(fault ? { fault } : {}),
            };
          }
          break;
        }
        case 'LoadRam': {
          const addr = resolveAlias(aliasMap, op.addr);
          const fault = rewriteFault(op.fault, aliasMap);
          if (
            addr !== op.addr ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            mod = true;
            nextOp = { ...op, addr, ...(fault ? { fault } : {}) };
          }
          break;
        }
        case 'StoreRam': {
          const addr = resolveAlias(aliasMap, op.addr);
          const val = resolveAlias(aliasMap, op.val);
          const fault = rewriteFault(op.fault, aliasMap);
          if (
            addr !== op.addr ||
            val !== op.val ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            mod = true;
            nextOp = { ...op, addr, val, ...(fault ? { fault } : {}) };
          }
          break;
        }
      }
      nextOps.push(nextOp);
    }
    if (mod) block.ops = nextOps;
    block.term = rewriteTerm(block.term, aliasMap);
    if (block.exitA !== null) block.exitA = resolveAlias(aliasMap, block.exitA);
    if (block.exitD !== null) block.exitD = resolveAlias(aliasMap, block.exitD);
  }
}

function memValsEqual(a: MemVal, b: MemVal): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'Const' && b.kind === 'Const') return a.value === b.value;
  if (a.kind === 'GuardBase' && b.kind === 'GuardBase') {
    return a.ramAddr === b.ramAddr && a.offset === b.offset;
  }
  return a.kind === 'Val' && b.kind === 'Val' && a.val === b.val;
}

function memMapsEqual(a: ReadonlyMap<string, MemVal>, b: ReadonlyMap<string, MemVal>): boolean {
  if (a.size !== b.size) return false;
  for (const [k, v] of a) {
    const bv = b.get(k);
    if (!bv || !memValsEqual(v, bv)) return false;
  }
  return true;
}

function meetMemMaps(
  acc: ReadonlyMap<string, MemVal> | null,
  incoming: ReadonlyMap<string, MemVal>,
): Map<string, MemVal> {
  if (acc === null) {
    return new Map(incoming);
  }
  const out = new Map<string, MemVal>();
  for (const [k, v] of acc) {
    const interval = incoming.get(k);
    if (interval && memValsEqual(v, interval)) {
      out.set(k, v);
    }
  }
  return out;
}

function setsEqual(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  if (a.size !== b.size) return false;
  for (const k of a) {
    if (!b.has(k)) return false;
  }
  return true;
}

function emitGuardBaseOffsetOps(
  region: IrRegion,
  dst: ValId | null,
  ramAddr: number,
  offset: number,
  outOps: IrOp[],
): ValId {
  const baseDst = dst !== null && offset === 0 ? dst : region.nextValId++;
  outOps.push({ kind: 'GetGuardBase', dst: baseDst, ramAddr });
  if (offset === 0) return baseDst;
  const resDst = dst ?? region.nextValId++;
  if (offset === 1) {
    outOps.push({ kind: 'AluUnary', dst: resDst, op: 'Inc', src: baseDst, noWrap16: true });
    return resDst;
  }
  if (offset === -1) {
    outOps.push({ kind: 'AluUnary', dst: resDst, op: 'Dec', src: baseDst, noWrap16: true });
    return resDst;
  }
  const cDst = region.nextValId++;
  outOps.push({ kind: 'Const16', dst: cDst, value: offset });
  outOps.push({
    kind: 'AluBinary',
    dst: resDst,
    op: 'Add',
    lhs: baseDst,
    rhs: cDst,
    noWrap16: true,
  });
  return resDst;
}

/**
 * Runs dominator-aware pure-RAM forwarding + redundant-store elimination, backward inter-block
 * dead-store elimination, and cold-branch store sinking to a bounded fixed point.
 */
export function runInterBlockMemoryPass(
  region: IrRegion,
  profile: CompileProfile,
  pointers?: readonly GuardedPointerRange[],
  entryLowRamConsts?: ReadonlyMap<number, number>,
): InterBlockMemoryResult {
  const n = region.blocks.length;
  if (n <= 1) {
    return { changed: false, forwardedLoads: 0, eliminatedStores: 0, sunkStores: 0 };
  }

  const allPtrAddrs = new Set<number>();
  const ptrByAddr = new Map<number, GuardedPointerRange>();
  if (pointers) {
    for (const p of pointers) {
      allPtrAddrs.add(p.ramAddr);
      if (p.kind !== 'VRAM' && p.accessCount > 0) {
        ptrByAddr.set(p.ramAddr, p);
      }
    }
  }
  const safeIntervals: readonly SafeRamInterval[] =
    region.guardSafeRanges ??
    (region.guardSafeLo !== undefined
      ? [{ lo: region.guardSafeLo, hi: region.guardSafeHi ?? HACK_RAM_SIZE }]
      : []);

  const parseSlotKey = (key: string): MemorySlot | null => {
    if (key.startsWith('C:')) {
      const addr = Number.parseInt(key.slice(2), 10);
      return Number.isFinite(addr) ? { kind: 'ConstRam', key, addr } : null;
    }
    if (key.startsWith('G:')) {
      const rest = key.slice(2);
      const sep = rest.indexOf(':');
      if (sep < 0) return null;
      const ramAddr = Number.parseInt(rest.slice(0, sep), 10);
      const offset = Number.parseInt(rest.slice(sep + 1), 10);
      return Number.isFinite(ramAddr) && Number.isFinite(offset)
        ? { kind: 'GuardedPtr', key, ramAddr, offset }
        : null;
    }
    return null;
  };

  const maySlotsAlias = (a: MemorySlot, b: MemorySlot): boolean => {
    if (a.kind === 'ConstRam' && b.kind === 'ConstRam') {
      return a.addr === b.addr;
    }
    if (a.kind === 'ConstRam' && b.kind === 'GuardedPtr') {
      const p = ptrByAddr.get(b.ramAddr);
      return !(p !== undefined && (a.addr < p.safeLo || a.addr >= p.safeHi));
    }
    if (a.kind === 'GuardedPtr' && b.kind === 'ConstRam') {
      const p = ptrByAddr.get(a.ramAddr);
      return !(p !== undefined && (b.addr < p.safeLo || b.addr >= p.safeHi));
    }
    if (a.kind === 'GuardedPtr' && b.kind === 'GuardedPtr') {
      if (a.ramAddr === b.ramAddr) {
        return a.offset === b.offset;
      }
      const ptrA = ptrByAddr.get(a.ramAddr);
      const ptrB = ptrByAddr.get(b.ramAddr);
      const disjoint =
        ptrA !== undefined &&
        ptrB !== undefined &&
        ptrA.kind !== 'VRAM' &&
        ptrB.kind !== 'VRAM' &&
        ptrA.accessCount > 0 &&
        ptrB.accessCount > 0 &&
        a.offset >= ptrA.minOffset &&
        a.offset <= ptrA.maxOffset &&
        b.offset >= ptrB.minOffset &&
        b.offset <= ptrB.maxOffset &&
        (ptrA.hasStore ||
          ptrB.hasStore ||
          ptrA.safeHi <= ptrB.safeLo ||
          ptrB.safeHi <= ptrA.safeLo);
      return !disjoint;
    }
    return true;
  };

  const removeAliasingKeys = (map: Map<string, MemVal>, target: MemorySlot): void => {
    for (const k of map.keys()) {
      const other = parseSlotKey(k);
      if (!other || maySlotsAlias(target, other)) {
        map.delete(k);
      }
    }
  };

  const removeAliasingSetKeys = (set: Set<string>, target: MemorySlot): void => {
    for (const k of set) {
      const other = parseSlotKey(k);
      if (!other || maySlotsAlias(target, other)) {
        set.delete(k);
      }
    }
  };

  const removeSafeIntervalKeys = (map: Map<string, MemVal>): void => {
    for (const k of map.keys()) {
      const other = parseSlotKey(k);
      if (
        !other ||
        other.kind === 'GuardedPtr' ||
        isAddrInSafeIntervals(other.addr, safeIntervals)
      ) {
        map.delete(k);
      }
    }
  };

  const removeSafeIntervalSetKeys = (set: Set<string>): void => {
    for (const k of set) {
      const other = parseSlotKey(k);
      if (
        !other ||
        other.kind === 'GuardedPtr' ||
        isAddrInSafeIntervals(other.addr, safeIntervals)
      ) {
        set.delete(k);
      }
    }
  };

  let totalForwarded = 0;
  let totalEliminated = 0;
  let totalSunk = 0;

  for (let round = 0; round < MAX_ROUNDS; round++) {
    let roundChanged = false;
    const cfg = analyzeRegionCfg(region.blocks);
    let facts = collectValFacts(region, cfg, allPtrAddrs);

    const getOpSlot = (op: Extract<IrOp, { kind: 'LoadRam' | 'StoreRam' }>): MemorySlot | null => {
      if (
        op.regionTag === 'RAM_CONST' &&
        op.constAddr !== null &&
        op.constAddr >= 0 &&
        op.constAddr < HACK_RAM_SIZE
      ) {
        return { kind: 'ConstRam', key: `C:${op.constAddr}`, addr: op.constAddr };
      }
      if (op.constAddr === null && op.pureRamGuardSafe) {
        const ptrOff = facts.guardBaseOffsets.get(op.addr);
        if (ptrOff) {
          const p = ptrByAddr.get(ptrOff.ramAddr);
          if (p && ptrOff.offset >= p.minOffset && ptrOff.offset <= p.maxOffset) {
            return {
              kind: 'GuardedPtr',
              key: `G:${ptrOff.ramAddr}:${ptrOff.offset}`,
              ramAddr: ptrOff.ramAddr,
              offset: ptrOff.offset,
            };
          }
        }
      }
      return null;
    };

    const classifyVal = (v: ValId, bIdx: number): MemVal => {
      const c = facts.constVals.get(v);
      if (c !== undefined) return { kind: 'Const', value: c };
      const gb = facts.guardBaseOffsets.get(v);
      if (gb && allPtrAddrs.has(gb.ramAddr)) {
        return { kind: 'GuardBase', ramAddr: gb.ramAddr, offset: gb.offset };
      }
      return { kind: 'Val', val: v, defBlock: facts.defBlockOfVal.get(v) ?? bIdx };
    };

    // --- Sub-pass 1: Dominator-aware forward load forwarding & redundant-store elimination ---
    const entryMem = new Map<string, MemVal>();
    if (pointers) {
      for (const p of pointers) {
        if (
          p.ramAddr >= 0 &&
          p.ramAddr < HACK_RAM_SIZE &&
          !isAddrInSafeIntervals(p.ramAddr, safeIntervals)
        ) {
          entryMem.set(`C:${p.ramAddr}`, { kind: 'GuardBase', ramAddr: p.ramAddr, offset: 0 });
        }
      }
    }
    if (entryLowRamConsts) {
      for (const [k, v] of entryLowRamConsts) {
        if (k >= 0 && k < HACK_RAM_SIZE) {
          entryMem.set(`C:${k}`, { kind: 'Const', value: toSigned16(v) });
        }
      }
    }

    const inMem = new Array<Map<string, MemVal> | null>(n).fill(null);
    const outMem = new Array<Map<string, MemVal> | null>(n).fill(null);
    inMem[0] = new Map(entryMem);

    const simulateForwardBlock = (
      bIdx: number,
      startMem: ReadonlyMap<string, MemVal>,
    ): Map<string, MemVal> => {
      const cur = new Map<string, MemVal>(startMem);
      const block = region.blocks[bIdx];
      if (!block) return cur;
      for (const op of block.ops) {
        if (op.kind === 'LoadRam') {
          const slot = getOpSlot(op);
          if (slot && op.effect === 'PURE_RAM' && !cur.has(slot.key)) {
            cur.set(slot.key, classifyVal(op.dst, bIdx));
          }
        } else if (op.kind === 'StoreRam') {
          const slot = getOpSlot(op);
          if (slot) {
            removeAliasingKeys(cur, slot);
            cur.set(slot.key, classifyVal(op.val, bIdx));
          } else if (op.pureRamGuardSafe) {
            removeSafeIntervalKeys(cur);
          } else if (op.regionTag === 'VRAM_CONST' || op.vramGuardSafe) {
            // VRAM writes never alias pure-RAM [0..16384).
          } else if (op.constAddr === null) {
            cur.clear();
          }
        }
      }
      return cur;
    };

    let fwdChanged = true;
    while (fwdChanged) {
      fwdChanged = false;
      for (const bIdx of cfg.rpo) {
        let nextIn: Map<string, MemVal> | null;
        if (bIdx === 0) {
          nextIn = new Map(entryMem);
          for (const p of cfg.preds[0] ?? []) {
            const pOut = outMem[p];
            if (pOut) nextIn = meetMemMaps(nextIn, pOut);
          }
        } else {
          nextIn = null;
          for (const p of cfg.preds[bIdx] ?? []) {
            const pOut = outMem[p];
            if (pOut) nextIn = meetMemMaps(nextIn, pOut);
          }
        }
        if (nextIn === null) continue;
        const prevIn = inMem[bIdx];
        const prevOut = outMem[bIdx];
        if (!prevIn || !prevOut || !memMapsEqual(prevIn, nextIn)) {
          inMem[bIdx] = nextIn;
          const nextOut = simulateForwardBlock(bIdx, nextIn);
          if (!prevOut || !memMapsEqual(prevOut, nextOut)) {
            outMem[bIdx] = nextOut;
            fwdChanged = true;
          }
        }
      }
    }

    const globalAliasMap = new Map<ValId, ValId>();
    for (const bIdx of cfg.rpo) {
      const block = region.blocks[bIdx];
      const startMem = inMem[bIdx];
      if (!block || !startMem) continue;

      const cur = new Map<string, MemVal>(startMem);
      const newOps: IrOp[] = [];
      let blockModified = false;

      for (const op of block.ops) {
        if (op.kind === 'LoadRam') {
          const slot = getOpSlot(op);
          if (slot && op.effect === 'PURE_RAM' && !canOpFaultInProfile(op, profile)) {
            const known = cur.get(slot.key);
            if (known?.kind === 'Const') {
              newOps.push({ kind: 'Const16', dst: op.dst, value: known.value });
              facts.constVals.set(op.dst, known.value);
              blockModified = true;
              totalForwarded++;
              roundChanged = true;
              continue;
            }
            if (known?.kind === 'GuardBase') {
              emitGuardBaseOffsetOps(region, op.dst, known.ramAddr, known.offset, newOps);
              facts.guardBaseOffsets.set(op.dst, { ramAddr: known.ramAddr, offset: known.offset });
              blockModified = true;
              totalForwarded++;
              roundChanged = true;
              continue;
            }
            if (known?.kind === 'Val') {
              const rv = resolveAlias(globalAliasMap, known.val);
              const defB = facts.defBlockOfVal.get(rv) ?? known.defBlock;
              if (rv !== op.dst && cfg.isLexicallyVisible(defB, bIdx)) {
                globalAliasMap.set(op.dst, rv);
                blockModified = true;
                totalForwarded++;
                roundChanged = true;
                continue;
              }
            }
            cur.set(slot.key, classifyVal(op.dst, bIdx));
          }
          newOps.push(op);
          continue;
        }

        if (op.kind === 'StoreRam') {
          const slot = getOpSlot(op);
          if (slot) {
            const resolvedVal = resolveAlias(globalAliasMap, op.val);
            const valClass = classifyVal(resolvedVal, bIdx);
            const known = cur.get(slot.key);
            if (
              !canOpFaultInProfile(op, profile) &&
              known !== undefined &&
              memValsEqual(known, valClass)
            ) {
              blockModified = true;
              totalEliminated++;
              roundChanged = true;
              continue;
            }
            removeAliasingKeys(cur, slot);
            cur.set(slot.key, valClass);
          } else if (op.pureRamGuardSafe) {
            removeSafeIntervalKeys(cur);
          } else if (op.regionTag === 'VRAM_CONST' || op.vramGuardSafe) {
            // VRAM writes never alias pure-RAM [0..16384).
          } else if (op.constAddr === null) {
            cur.clear();
          }
          newOps.push(op);
          continue;
        }

        newOps.push(op);
      }

      if (blockModified) {
        block.ops = newOps;
      }
    }

    if (globalAliasMap.size > 0) {
      rewriteRegionAliases(region, globalAliasMap);
      facts = collectValFacts(region, cfg, allPtrAddrs);
    }

    // --- Sub-pass 2: Backward inter-block dead-store elimination ---
    const computeMustOverwritten = (): {
      readonly inSets: (Set<string> | null)[];
      readonly outSets: Set<string>[];
    } => {
      const inSets = new Array<Set<string> | null>(n).fill(null);
      const outSets: Set<string>[] = Array.from({ length: n }, () => new Set<string>());

      const transferBack = (bIdx: number, outSet: ReadonlySet<string>): Set<string> => {
        const cur = new Set<string>(outSet);
        const block = region.blocks[bIdx];
        if (!block) return cur;
        for (let i = block.ops.length - 1; i >= 0; i--) {
          const op = block.ops[i];
          if (!op) continue;
          if (canOpFaultInProfile(op, profile)) {
            cur.clear();
            continue;
          }
          if (op.kind === 'LoadRam') {
            const slot = getOpSlot(op);
            if (slot) {
              removeAliasingSetKeys(cur, slot);
            } else if (
              op.regionTag === 'VRAM_CONST' ||
              op.vramGuardSafe ||
              op.regionTag === 'KBD_CONST'
            ) {
              // Cannot observe pure RAM [0..16384).
            } else if (op.pureRamGuardSafe) {
              removeSafeIntervalSetKeys(cur);
            } else {
              cur.clear();
            }
          } else if (op.kind === 'StoreRam') {
            const slot = getOpSlot(op);
            if (slot) {
              removeAliasingSetKeys(cur, slot);
              cur.add(slot.key);
            }
          }
        }
        return cur;
      };

      let bwdChanged = true;
      while (bwdChanged) {
        bwdChanged = false;
        for (let ri = cfg.rpo.length - 1; ri >= 0; ri--) {
          const bIdx = cfg.rpo[ri];
          if (bIdx === undefined) continue;
          const block = region.blocks[bIdx];
          if (!block) continue;

          const bSuccs = cfg.succs[bIdx] ?? [];
          let nextOut: Set<string>;
          if (
            hasExternalExit(block.term) ||
            bSuccs.length === 0 ||
            bSuccs.some((s) => cfg.isBackEdge(bIdx, s))
          ) {
            nextOut = new Set<string>();
          } else {
            let acc: Set<string> | null = null;
            for (const s of bSuccs) {
              const sIn = inSets[s];
              if (!sIn) {
                acc = new Set<string>();
                break;
              }
              if (acc === null) {
                acc = new Set(sIn);
              } else {
                for (const k of acc) {
                  if (!sIn.has(k)) acc.delete(k);
                }
              }
            }
            nextOut = acc ?? new Set<string>();
          }

          outSets[bIdx] = nextOut;
          const nextIn = transferBack(bIdx, nextOut);
          const prevIn = inSets[bIdx];
          if (!prevIn || !setsEqual(prevIn, nextIn)) {
            inSets[bIdx] = nextIn;
            bwdChanged = true;
          }
        }
      }
      return { inSets, outSets };
    };

    const bwd = computeMustOverwritten();
    let dseRemovedAny = false;
    for (const bIdx of cfg.rpo) {
      const block = region.blocks[bIdx];
      const outSet = bwd.outSets[bIdx];
      if (!block || !outSet) continue;

      const cur = new Set<string>(outSet);
      const keptRev: IrOp[] = [];
      let blockModified = false;

      for (let i = block.ops.length - 1; i >= 0; i--) {
        const op = block.ops[i];
        if (!op) continue;
        if (canOpFaultInProfile(op, profile)) {
          cur.clear();
          keptRev.push(op);
          continue;
        }
        if (op.kind === 'StoreRam') {
          const slot = getOpSlot(op);
          if (slot) {
            if (cur.has(slot.key)) {
              blockModified = true;
              dseRemovedAny = true;
              totalEliminated++;
              roundChanged = true;
              continue;
            }
            removeAliasingSetKeys(cur, slot);
            cur.add(slot.key);
          }
          keptRev.push(op);
          continue;
        }
        if (op.kind === 'LoadRam') {
          const slot = getOpSlot(op);
          if (slot) {
            removeAliasingSetKeys(cur, slot);
          } else if (
            op.regionTag === 'VRAM_CONST' ||
            op.vramGuardSafe ||
            op.regionTag === 'KBD_CONST'
          ) {
            // Cannot observe pure RAM [0..16384).
          } else if (op.pureRamGuardSafe) {
            removeSafeIntervalSetKeys(cur);
          } else {
            cur.clear();
          }
        }
        keptRev.push(op);
      }

      if (blockModified) {
        keptRev.reverse();
        block.ops = keptRev;
      }
    }

    // --- Sub-pass 3: Cold-branch store sinking ---
    const bwdSink = dseRemovedAny ? computeMustOverwritten() : bwd;
    const inDegree = new Int32Array(n);
    for (const bIdx of cfg.rpo) {
      for (const s of cfg.succs[bIdx] ?? []) {
        inDegree[s] = (inDegree[s] ?? 0) + 1;
      }
    }

    const canPlaceOperandInSucc = (v: ValId, bIdx: number, succId: number): boolean => {
      if (facts.constVals.has(v)) return true;
      const gb = facts.guardBaseOffsets.get(v);
      if (gb && allPtrAddrs.has(gb.ramAddr)) return true;
      const defB = facts.defBlockOfVal.get(v) ?? bIdx;
      return cfg.isLexicallyVisible(defB, succId);
    };

    const materializeOperandInSucc = (v: ValId, prefixOps: IrOp[]): ValId => {
      const c = facts.constVals.get(v);
      if (c !== undefined) {
        const dst = region.nextValId++;
        prefixOps.push({ kind: 'Const16', dst, value: c });
        facts.constVals.set(dst, c);
        return dst;
      }
      const gb = facts.guardBaseOffsets.get(v);
      if (gb && allPtrAddrs.has(gb.ramAddr)) {
        const dst = emitGuardBaseOffsetOps(region, null, gb.ramAddr, gb.offset, prefixOps);
        facts.guardBaseOffsets.set(dst, gb);
        return dst;
      }
      return v;
    };

    for (const bIdx of cfg.rpo) {
      const block = region.blocks[bIdx];
      if (
        block?.term.kind !== 'Branch' ||
        block.term.trueBlock === block.term.falseBlock ||
        cfg.isBackEdge(bIdx, block.term.trueBlock) ||
        cfg.isBackEdge(bIdx, block.term.falseBlock)
      ) {
        continue;
      }

      const pairs: readonly [number, number][] = [
        [block.term.falseBlock, block.term.trueBlock],
        [block.term.trueBlock, block.term.falseBlock],
      ];

      for (const [liveSuccId, deadSuccId] of pairs) {
        if ((inDegree[liveSuccId] ?? 0) !== 1) continue;
        const deadOver = bwdSink.inSets[deadSuccId];
        const liveOver = bwdSink.inSets[liveSuccId];
        const liveSucc = region.blocks[liveSuccId];
        if (!deadOver || deadOver.size === 0 || !liveOver || !liveSucc) continue;

        const blocked = new Set<string>();
        let blockSafeStack = false;
        const isSlotBlocked = (slot: MemorySlot): boolean => {
          if (blockSafeStack) {
            if (slot.kind === 'GuardedPtr' || isAddrInSafeIntervals(slot.addr, safeIntervals)) {
              return true;
            }
          }
          for (const bk of blocked) {
            const other = parseSlotKey(bk);
            if (!other || maySlotsAlias(slot, other)) return true;
          }
          return false;
        };

        const sunkRev: Extract<IrOp, { kind: 'StoreRam' }>[] = [];
        const keptRev: IrOp[] = [];
        let stopScanning = false;

        for (let i = block.ops.length - 1; i >= 0; i--) {
          const op = block.ops[i];
          if (!op) continue;
          if (stopScanning) {
            keptRev.push(op);
            continue;
          }
          if (canOpFaultInProfile(op, profile)) {
            stopScanning = true;
            keptRev.push(op);
            continue;
          }
          if (op.kind === 'LoadRam') {
            const slot = getOpSlot(op);
            if (slot) {
              blocked.add(slot.key);
            } else if (
              op.regionTag === 'VRAM_CONST' ||
              op.vramGuardSafe ||
              op.regionTag === 'KBD_CONST'
            ) {
              // Cannot observe pure RAM [0..16384).
            } else if (op.pureRamGuardSafe) {
              blockSafeStack = true;
            } else {
              stopScanning = true;
            }
            keptRev.push(op);
            continue;
          }
          if (op.kind === 'StoreRam') {
            const slot = getOpSlot(op);
            if (!slot) {
              if (op.regionTag === 'VRAM_CONST' || op.vramGuardSafe) {
                // Independent VRAM store.
              } else if (op.pureRamGuardSafe) {
                blockSafeStack = true;
              } else {
                stopScanning = true;
              }
              keptRev.push(op);
              continue;
            }

            if (
              !isSlotBlocked(slot) &&
              deadOver.has(slot.key) &&
              !liveOver.has(slot.key) &&
              canPlaceOperandInSucc(op.val, bIdx, liveSuccId) &&
              (op.constAddr !== null || canPlaceOperandInSucc(op.addr, bIdx, liveSuccId))
            ) {
              sunkRev.push(op);
              totalSunk++;
              roundChanged = true;
              continue;
            }

            blocked.add(slot.key);
            keptRev.push(op);
            continue;
          }
          keptRev.push(op);
        }

        if (sunkRev.length > 0) {
          keptRev.reverse();
          block.ops = keptRev;
          sunkRev.reverse();
          const prefixOps: IrOp[] = [];
          for (const st of sunkRev) {
            const addr =
              st.constAddr !== null ? st.addr : materializeOperandInSucc(st.addr, prefixOps);
            const val = materializeOperandInSucc(st.val, prefixOps);
            prefixOps.push({ ...st, addr, val });
          }
          liveSucc.ops = [...prefixOps, ...liveSucc.ops];
          for (const pOp of prefixOps) {
            if ('dst' in pOp) {
              facts.defBlockOfVal.set(pOp.dst, liveSuccId);
            }
          }
        }
      }
    }

    if (!roundChanged) {
      break;
    }
  }

  return {
    changed: totalForwarded > 0 || totalEliminated > 0 || totalSunk > 0,
    forwardedLoads: totalForwarded,
    eliminatedStores: totalEliminated,
    sunkStores: totalSunk,
  };
}
