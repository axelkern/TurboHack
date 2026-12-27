/**
 * Purpose: Layout-agnostic guarded pointer SSA and value-specialized indirect-exit analysis:
 * automatically discovers pure-RAM base pointers accessed via constant offsets, derives the
 * widest constant-free safe pure-RAM interval `[safeLo..safeHi)` without assuming Hack memory
 * conventions, supports up to 3 disjoint pure-RAM pointers (including read-only and
 * DSE-unblocking pointers) plus up to 4 VRAM pointers (`16384..24576`) without pairwise VRAM
 * disjointness checks, forwards constants and entry guard bases across forward blocks, and
 * detects entry RAM indirect jumps.
 * Public API: GuardedPointerKind, GuardedPointerRange, GuardedPointerSsaResult, EntryDUseKind,
 * cloneIrRegion(), hasGuardedPointerCandidate(), entryBlockDerefsDynamicRamA(), classifyEntryDUse(),
 * runGuardedPointerSsaPass(), detectEntryRamIndirectExitInfo(), detectEntryRamIndirectExit(),
 * checkBackEdgePreservesLowRamConst(), checkBackEdgePreservesRegConst(), areGuardsLoopInvariant().
 * Usage: const stackRes = runGuardedPointerSsaPass(ir, profile, entryConsts);
 */

import {
  HACK_KBD_ADDR,
  HACK_RAM_SIZE,
  HACK_VRAM_START,
  toSigned16,
} from '../../platforms/hack/isa.js';
import type { CompileProfile } from '../profile.js';
import type { GuardCheck } from '../structurer/structuredIr.js';
import {
  GUARDED_PTR_MAX_OFFSET,
  GUARDED_PTR_MIN_OFFSET,
  isAddrInSafeIntervals,
  LocalSlot,
  type ExitTarget,
  type FaultMeta,
  type IrBlock,
  type IrOp,
  type IrRegion,
  type IrTerm,
  type LocalSlotId,
  type SafeRamInterval,
  type ValId,
} from './ssaIr.js';

const MIN_SAFE_INTERVAL_WORDS = 16;
const MAX_GUARDED_PURE_PTRS = 3;
const MAX_GUARDED_VRAM_PTRS = 4;

/** Address-space domain classification for a guarded base pointer. */
export type GuardedPointerKind = 'PURE_RAM' | 'VRAM';

/** Guarded interval bounds and access summary for a single discovered base pointer. */
export interface GuardedPointerRange {
  readonly ramAddr: number;
  readonly kind?: GuardedPointerKind;
  readonly safeLo: number;
  readonly safeHi: number;
  readonly minOffset: number;
  readonly maxOffset: number;
  readonly minInclusive: number;
  readonly maxExclusive: number;
  readonly accessCount: number;
  readonly hasStore: boolean;
}

/** Summary metrics returned by `runGuardedPointerSsaPass()`. */
export interface GuardedPointerSsaResult {
  readonly guarded: boolean;
  readonly safeLo: number;
  readonly safeHi: number;
  readonly pointers: readonly GuardedPointerRange[];
  readonly eliminatedMemOps: number;
  readonly forwardedLowRamConsts: number;
  readonly newlyGuardedOps: number;
}

/**
 * Deep-clones an `IrRegion` (`blocks`, `ops`, `pcRanges`, `term`) so guarded specialization
 * never mutates an unguarded fallback IR tree.
 */
export function cloneIrRegion(region: IrRegion): IrRegion {
  return {
    entryPc: region.entryPc,
    blocks: region.blocks.map((b) => ({
      id: b.id,
      startPc: b.startPc,
      endPc: b.endPc,
      ...(b.pcRanges ? { pcRanges: [...b.pcRanges] } : {}),
      ops: b.ops.map((op) => ({ ...op })),
      term:
        b.term.kind === 'PicSwitch'
          ? { ...b.term, cases: b.term.cases.map((c) => ({ ...c })) }
          : { ...b.term },
      exitA: b.exitA,
      exitD: b.exitD,
      exitConstA: b.exitConstA,
      exitConstD: b.exitConstD,
    })),
    isLoopRegion: region.isLoopRegion,
    loopHeaderId: region.loopHeaderId,
    nextValId: region.nextValId,
    ...(region.guardSafeLo !== undefined ? { guardSafeLo: region.guardSafeLo } : {}),
    ...(region.guardSafeHi !== undefined ? { guardSafeHi: region.guardSafeHi } : {}),
    ...(region.guardSafeRanges
      ? { guardSafeRanges: region.guardSafeRanges.map((interval) => ({ ...interval })) }
      : {}),
    ...(region.guardSafeByPtr ? { guardSafeByPtr: new Map(region.guardSafeByPtr) } : {}),
  };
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

function rewriteExitTarget(
  target: ExitTarget,
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): ExitTarget {
  if (target.kind === 'Direct') return target;
  const v = resolveAlias(aliasMap, target.targetVal);
  const c = constMap.get(v);
  if (c !== undefined) {
    return { kind: 'Direct', nextPc: c & 0x7fff };
  }
  return { kind: 'Indirect', targetVal: v };
}

function rewriteTermRefs(
  term: IrTerm,
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): IrTerm {
  switch (term.kind) {
    case 'Jump':
      return term;
    case 'Branch':
      return { ...term, condVal: resolveAlias(aliasMap, term.condVal) };
    case 'Exit':
      return { kind: 'Exit', target: rewriteExitTarget(term.target, aliasMap, constMap) };
    case 'ExitCond':
      return {
        ...term,
        condVal: resolveAlias(aliasMap, term.condVal),
        trueTarget: rewriteExitTarget(term.trueTarget, aliasMap, constMap),
        falseTarget: rewriteExitTarget(term.falseTarget, aliasMap, constMap),
      };
    case 'BranchExit':
      return {
        ...term,
        condVal: resolveAlias(aliasMap, term.condVal),
        exitTarget: rewriteExitTarget(term.exitTarget, aliasMap, constMap),
      };
    case 'PicSwitch': {
      const targetVal = resolveAlias(aliasMap, term.targetVal);
      const c = constMap.get(targetVal);
      if (c !== undefined) {
        const targetPc = c & 0x7fff;
        const matched = term.cases.find((item) => item.targetPc === targetPc);
        if (matched?.internalBlock !== null && matched?.internalBlock !== undefined) {
          return { kind: 'Jump', targetBlock: matched.internalBlock };
        }
        return { kind: 'Exit', target: { kind: 'Direct', nextPc: targetPc } };
      }
      return {
        ...term,
        targetVal,
        fallbackTarget: rewriteExitTarget(term.fallbackTarget, aliasMap, constMap),
      };
    }
  }
}

interface BlockExitSnapshot {
  readonly exitA: ValId | null;
  readonly exitD: ValId | null;
  readonly exitConstA: number | null;
  readonly exitConstD: number | null;
}

interface StagedBlockUpdate {
  readonly ops: IrOp[];
  readonly term: IrTerm;
  readonly exit: BlockExitSnapshot;
}

function computeBlockExitRefs(
  block: IrBlock,
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): BlockExitSnapshot {
  let exitA = block.exitA;
  let exitConstA = block.exitConstA;
  if (exitA !== null) {
    const ra = resolveAlias(aliasMap, exitA);
    const ca = constMap.get(ra);
    if (ca !== undefined) {
      exitConstA = ca;
      exitA = null;
    } else {
      exitA = ra;
    }
  }
  let exitD = block.exitD;
  let exitConstD = block.exitConstD;
  if (exitD !== null) {
    const rd = resolveAlias(aliasMap, exitD);
    const cd = constMap.get(rd);
    if (cd !== undefined) {
      exitConstD = cd;
      exitD = null;
    } else {
      exitD = rd;
    }
  }
  return { exitA, exitD, exitConstA, exitConstD };
}

/**
 * Computes all maximal contiguous pure-RAM intervals `[lo, hi)` of width `>= MIN_SAFE_INTERVAL_WORDS`
 * inside `[boundLo..boundHi)` that contain none of the constant pure-RAM addresses accessed in
 * `region` or fixed by `entryLowRamConsts`.
 */
function computeConstantFreeGaps(
  region: IrRegion,
  entryLowRamConsts?: ReadonlyMap<number, number>,
): SafeRamInterval[] {
  const excluded = new Set<number>();
  if (entryLowRamConsts) {
    for (const k of entryLowRamConsts.keys()) {
      if (k >= 0 && k < HACK_RAM_SIZE) {
        excluded.add(k);
      }
    }
  }
  for (const b of region.blocks) {
    for (const op of b.ops) {
      if (op.kind === 'GetGuardBase') {
        if (op.ramAddr >= 0 && op.ramAddr < HACK_RAM_SIZE) {
          excluded.add(op.ramAddr);
        }
      } else if (
        (op.kind === 'LoadRam' || op.kind === 'StoreRam') &&
        op.constAddr !== null &&
        op.constAddr >= 0 &&
        op.constAddr < HACK_RAM_SIZE
      ) {
        excluded.add(op.constAddr);
      }
    }
  }

  const boundLo = region.guardSafeLo ?? 0;
  const boundHi = region.guardSafeHi ?? HACK_RAM_SIZE;
  if (boundHi - boundLo < MIN_SAFE_INTERVAL_WORDS) {
    return [];
  }

  const sorted = Array.from(excluded).sort((a, b) => a - b);
  const gaps: SafeRamInterval[] = [];
  let cur = boundLo;

  for (const c of sorted) {
    if (c < boundLo) continue;
    if (c >= boundHi) break;
    if (c - cur >= MIN_SAFE_INTERVAL_WORDS) {
      gaps.push({ lo: cur, hi: c });
    }
    cur = c + 1;
  }
  if (boundHi - cur >= MIN_SAFE_INTERVAL_WORDS) {
    gaps.push({ lo: cur, hi: boundHi });
  }
  return gaps;
}

/**
 * Selects a constant-free safe pure-RAM interval for `ramAddr`, monotonically shrinking
 * `prevInterval` across continuation hops and preferring the gap containing the live runtime
 * pointer `liveRam[ramAddr]` when available (falling back to the widest valid gap).
 */
function selectSafeIntervalForPointer(
  ramAddr: number,
  gaps: readonly SafeRamInterval[],
  prevInterval?: SafeRamInterval,
  liveRam?: Int16Array,
): SafeRamInterval | null {
  let candidates: SafeRamInterval[];
  if (prevInterval) {
    candidates = [];
    for (const g of gaps) {
      const lo = Math.max(g.lo, prevInterval.lo);
      const hi = Math.min(g.hi, prevInterval.hi);
      if (hi - lo >= MIN_SAFE_INTERVAL_WORDS) {
        candidates.push({ lo, hi });
      }
    }
  } else {
    candidates = gaps as SafeRamInterval[];
  }

  if (candidates.length === 0) {
    return null;
  }

  if (liveRam && ramAddr >= 0 && ramAddr < liveRam.length) {
    const liveVal = liveRam[ramAddr];
    if (liveVal !== undefined) {
      for (const g of candidates) {
        if (liveVal >= g.lo && liveVal < g.hi) {
          return g;
        }
      }
      if (liveVal < 0 || liveVal >= HACK_RAM_SIZE) {
        return null;
      }
    }
  }

  let widest = candidates[0] ?? null;
  for (let i = 1; i < candidates.length; i++) {
    const g = candidates[i];
    if (g && widest && g.hi - g.lo > widest.hi - widest.lo) {
      widest = g;
    }
  }
  return widest;
}

function deduplicateIntervals(intervals: readonly SafeRamInterval[]): SafeRamInterval[] {
  const out: SafeRamInterval[] = [];
  for (const interval of intervals) {
    if (!out.some((e) => e.lo === interval.lo && e.hi === interval.hi)) {
      out.push(interval);
    }
  }
  return out;
}

interface PtrCandidateStats {
  derefScore: number;
  loadCount: number;
  storeCount: number;
  selfUpdateCount: number;
  unblocksDse: boolean;
  hasGuardBase: boolean;
}

interface DiscoveredPointerCandidate {
  readonly ramAddr: number;
  readonly kind: GuardedPointerKind;
}

/**
 * Discovers up to `MAX_GUARDED_PURE_PTRS` pure-RAM pointers and up to `MAX_GUARDED_VRAM_PTRS`
 * live VRAM pointers (`[16384..24576)`) dereferenced via constant offsets `ram[r] + k`
 * (`k in [-64..64]`) anywhere in `region`, including read-only and DSE-unblocking pointers.
 */
function discoverBasePointers(
  region: IrRegion,
  entryLowRamConsts?: ReadonlyMap<number, number>,
  liveRam?: Int16Array,
  existingByPtr?: ReadonlyMap<number, SafeRamInterval>,
): DiscoveredPointerCandidate[] {
  const stats = new Map<number, PtrCandidateStats>();
  const getStats = (addr: number): PtrCandidateStats => {
    let s = stats.get(addr);
    if (!s) {
      s = {
        derefScore: 0,
        loadCount: 0,
        storeCount: 0,
        selfUpdateCount: 0,
        unblocksDse: false,
        hasGuardBase: false,
      };
      stats.set(addr, s);
    }
    return s;
  };

  let loopBodyIds: Set<number> | null = null;
  if (region.isLoopRegion && region.loopHeaderId !== null) {
    const header = region.loopHeaderId;
    const preds: number[][] = Array.from({ length: region.blocks.length }, () => []);
    const backEdgeSources: number[] = [];
    for (let i = 0; i < region.blocks.length; i++) {
      const block = region.blocks[i];
      if (!block) continue;
      const t = block.term;
      const addEdge = (to: number): void => {
        if (to === header) {
          backEdgeSources.push(i);
        } else if (to >= 0 && to < region.blocks.length) {
          preds[to]?.push(i);
        }
      };
      if (t.kind === 'Jump') addEdge(t.targetBlock);
      else if (t.kind === 'Branch') {
        addEdge(t.trueBlock);
        addEdge(t.falseBlock);
      } else if (t.kind === 'BranchExit') addEdge(t.internalBlock);
      else if (t.kind === 'PicSwitch') {
        for (const c of t.cases) {
          if (c.internalBlock !== null) addEdge(c.internalBlock);
        }
      }
    }
    loopBodyIds = new Set<number>([header]);
    const work = [...backEdgeSources];
    while (work.length > 0) {
      const cur = work.pop();
      if (cur === undefined || loopBodyIds.has(cur)) continue;
      loopBodyIds.add(cur);
      for (const p of preds[cur] ?? []) {
        if (!loopBodyIds.has(p)) work.push(p);
      }
    }
  }

  for (const b of region.blocks) {
    // Exclude post-loop exit epilogues so they never add guards or evict hot loop pointers.
    if (loopBodyIds && !loopBodyIds.has(b.id)) continue;
    const constVals = new Map<ValId, number>();
    const ptrOrigins = new Map<ValId, { readonly ramAddr: number; readonly offset: number }>();
    const firstDynStoreIdx = new Map<number, number>();
    const lastDynStoreIdx = new Map<number, number>();
    const firstConstStoreIdx = new Map<number, number>();
    const lastConstStoreIdx = new Map<number, number>();
    const dynLoads: { readonly idx: number; readonly ramAddr: number }[] = [];

    for (let opIdx = 0; opIdx < b.ops.length; opIdx++) {
      const op = b.ops[opIdx];
      if (!op) continue;
      switch (op.kind) {
        case 'Const16':
          constVals.set(op.dst, op.value);
          break;
        case 'GetGuardBase':
          if (!entryLowRamConsts?.has(op.ramAddr)) {
            ptrOrigins.set(op.dst, { ramAddr: op.ramAddr, offset: 0 });
            getStats(op.ramAddr).hasGuardBase = true;
          }
          break;
        case 'AluUnary': {
          const orig = ptrOrigins.get(op.src);
          if (orig && (op.op === 'Inc' || op.op === 'Dec')) {
            const nextOff = orig.offset + (op.op === 'Inc' ? 1 : -1);
            if (nextOff >= GUARDED_PTR_MIN_OFFSET && nextOff <= GUARDED_PTR_MAX_OFFSET) {
              ptrOrigins.set(op.dst, { ramAddr: orig.ramAddr, offset: nextOff });
            }
          }
          break;
        }
        case 'AluBinary': {
          const lhsOrigin = ptrOrigins.get(op.lhs);
          const rhsOrigin = ptrOrigins.get(op.rhs);
          const lhsConst = constVals.get(op.lhs);
          const rhsConst = constVals.get(op.rhs);
          let next: { readonly ramAddr: number; readonly offset: number } | null = null;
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
            ptrOrigins.set(op.dst, next);
          }
          break;
        }
        case 'LoadRam': {
          const cAddr = op.constAddr;
          if (cAddr !== null) {
            if (cAddr >= 0 && cAddr < HACK_RAM_SIZE && !entryLowRamConsts?.has(cAddr)) {
              ptrOrigins.set(op.dst, { ramAddr: cAddr, offset: 0 });
            }
          } else {
            const orig = ptrOrigins.get(op.addr);
            if (orig) {
              const s = getStats(orig.ramAddr);
              s.derefScore += 1;
              s.loadCount += 1;
              dynLoads.push({ idx: opIdx, ramAddr: orig.ramAddr });
            }
          }
          break;
        }
        case 'StoreRam': {
          const cAddr = op.constAddr;
          if (cAddr !== null) {
            if (cAddr >= 0 && cAddr < HACK_RAM_SIZE) {
              if (!firstConstStoreIdx.has(cAddr)) firstConstStoreIdx.set(cAddr, opIdx);
              lastConstStoreIdx.set(cAddr, opIdx);
              const orig = ptrOrigins.get(op.val);
              if (orig?.ramAddr === cAddr) {
                getStats(cAddr).selfUpdateCount += 1;
              }
            }
          } else {
            const orig = ptrOrigins.get(op.addr);
            if (orig) {
              const s = getStats(orig.ramAddr);
              s.derefScore += 2;
              s.storeCount += 1;
              if (!firstDynStoreIdx.has(orig.ramAddr)) firstDynStoreIdx.set(orig.ramAddr, opIdx);
              lastDynStoreIdx.set(orig.ramAddr, opIdx);
            }
          }
          break;
        }
      }
    }

    if (dynLoads.length > 0 && (firstDynStoreIdx.size > 0 || firstConstStoreIdx.size > 0)) {
      for (const dl of dynLoads) {
        const st = getStats(dl.ramAddr);
        if (st.unblocksDse) continue;
        let unblocks = false;
        for (const [pAddr, firstIdx] of firstDynStoreIdx) {
          if (pAddr === dl.ramAddr) continue;
          const lastIdx = lastDynStoreIdx.get(pAddr) ?? -1;
          if (firstIdx < dl.idx && dl.idx < lastIdx) {
            unblocks = true;
            break;
          }
        }
        if (!unblocks) {
          for (const [cAddr, firstIdx] of firstConstStoreIdx) {
            const lastIdx = lastConstStoreIdx.get(cAddr) ?? -1;
            if (firstIdx < dl.idx && dl.idx < lastIdx) {
              unblocks = true;
              break;
            }
          }
        }
        if (unblocks) {
          st.unblocksDse = true;
        }
      }
    }
  }

  const ranked = Array.from(stats.entries())
    .filter(([, s]) => s.hasGuardBase || s.derefScore >= 1)
    .sort((a, b) => {
      const sa = a[1];
      const staticBlock = b[1];
      if (sa.hasGuardBase !== staticBlock.hasGuardBase) return sa.hasGuardBase ? -1 : 1;
      const weightA = sa.derefScore + (sa.selfUpdateCount > 0 ? 1 : 0);
      const weightB = staticBlock.derefScore + (staticBlock.selfUpdateCount > 0 ? 1 : 0);
      if (weightA !== weightB) return weightB - weightA;
      return a[0] - b[0];
    });

  const selected: DiscoveredPointerCandidate[] = [];
  let pureCount = 0;
  let vramCount = 0;
  for (const [addr, s] of ranked) {
    const prevIv = existingByPtr?.get(addr);
    const liveVal = liveRam && addr >= 0 && addr < liveRam.length ? liveRam[addr] : undefined;
    const isVram = prevIv
      ? prevIv.lo >= HACK_VRAM_START
      : liveVal !== undefined && liveVal >= HACK_VRAM_START && liveVal < HACK_KBD_ADDR;

    if (isVram) {
      if (
        vramCount < MAX_GUARDED_VRAM_PTRS &&
        (s.hasGuardBase || s.storeCount >= 1 || s.loadCount >= 2 || s.selfUpdateCount >= 1)
      ) {
        selected.push({ ramAddr: addr, kind: 'VRAM' });
        vramCount++;
      }
    } else if (pureCount === 0) {
      selected.push({ ramAddr: addr, kind: 'PURE_RAM' });
      pureCount++;
    } else if (pureCount === 1) {
      if (
        s.hasGuardBase ||
        s.storeCount >= 1 ||
        s.loadCount >= 2 ||
        s.selfUpdateCount >= 1 ||
        s.unblocksDse
      ) {
        selected.push({ ramAddr: addr, kind: 'PURE_RAM' });
        pureCount++;
      }
    } else if (pureCount < MAX_GUARDED_PURE_PTRS) {
      if (
        s.hasGuardBase ||
        s.unblocksDse ||
        (region.isLoopRegion && (s.storeCount >= 1 || s.loadCount >= 2 || s.selfUpdateCount >= 1))
      ) {
        selected.push({ ramAddr: addr, kind: 'PURE_RAM' });
        pureCount++;
      }
    }
    if (pureCount >= MAX_GUARDED_PURE_PTRS && vramCount >= MAX_GUARDED_VRAM_PTRS) {
      break;
    }
  }
  return selected;
}

interface BlockOutState {
  readonly ptrOffsets: readonly (number | null)[];
  readonly constRamConsts: ReadonlyMap<number, number>;
  readonly ptrSlotConsts: ReadonlyMap<string, number>;
}

interface PtrTrackInfo {
  readonly slot: number;
  readonly offset: number;
}

interface PtrRangeAcc {
  accessCount: number;
  hasStore: boolean;
  minOffset: number;
  maxOffset: number;
}

interface StagedPassResult {
  readonly stagedBlocks: readonly (StagedBlockUpdate | undefined)[];
  readonly stagedNextValId: number;
  readonly pointers: readonly GuardedPointerRange[];
  readonly pointerBoundsValid: boolean;
  readonly invalidBoundAddrs: readonly number[];
  readonly eliminatedMemOps: number;
  readonly forwardedLowRamConsts: number;
  readonly newlyGuardedOps: number;
}

function commitStagedPass(
  region: IrRegion,
  staged: StagedPassResult,
  ptrIntervals?: ReadonlyMap<number, SafeRamInterval>,
): void {
  for (let bIdx = 0; bIdx < region.blocks.length; bIdx++) {
    const block = region.blocks[bIdx];
    const upd = staged.stagedBlocks[bIdx];
    if (!block || !upd) continue;
    block.ops = upd.ops;
    block.term = upd.term;
    block.exitA = upd.exit.exitA;
    block.exitD = upd.exit.exitD;
    block.exitConstA = upd.exit.exitConstA;
    block.exitConstD = upd.exit.exitConstD;
  }
  region.nextValId = staged.stagedNextValId;
  if (ptrIntervals && ptrIntervals.size > 0) {
    const mergedByPtr = new Map<number, SafeRamInterval>(region.guardSafeByPtr);
    for (const [addr, interval] of ptrIntervals) {
      const prev = mergedByPtr.get(addr);
      mergedByPtr.set(
        addr,
        prev
          ? { lo: Math.max(prev.lo, interval.lo), hi: Math.min(prev.hi, interval.hi) }
          : interval,
      );
    }
    region.guardSafeByPtr = mergedByPtr;
    region.guardSafeRanges = deduplicateIntervals(
      Array.from(mergedByPtr.values()).filter((interval) => interval.hi <= HACK_RAM_SIZE),
    );
  }
}

function stageGuardedPass(
  region: IrRegion,
  ptrIntervals: readonly SafeRamInterval[],
  basePtrs: readonly number[],
  ptrKinds: readonly GuardedPointerKind[],
  entryLowRamConsts?: ReadonlyMap<number, number>,
): StagedPassResult {
  const blocks = region.blocks;
  const n = blocks.length;
  const numPtrs = basePtrs.length;
  // Strictly track pure-RAM intervals only; VRAM intervals never alias pure-RAM accesses.
  const activeSafeRanges = deduplicateIntervals(
    ptrIntervals.filter((_, idx) => ptrKinds[idx] !== 'VRAM'),
  );
  let stagedNextValId = region.nextValId;

  const ptrSlotByAddr = new Map<number, number>();
  for (let i = 0; i < numPtrs; i++) {
    const addr = basePtrs[i];
    if (addr !== undefined) ptrSlotByAddr.set(addr, i);
  }

  const preds: number[][] = Array.from({ length: n }, () => []);
  const hasBackEdgeTo = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const t = blocks[i]?.term;
    if (!t) continue;
    const addEdge = (to: number): void => {
      if (to >= n || to < 0) return;
      if (to > i) {
        preds[to]?.push(i);
      } else if (to > 0) {
        // Non-header back-edge (`from >= to`): block can execute without re-entering Guard.
        hasBackEdgeTo[to] = 1;
      }
    };
    if (t.kind === 'Jump') addEdge(t.targetBlock);
    else if (t.kind === 'Branch') {
      addEdge(t.trueBlock);
      addEdge(t.falseBlock);
    } else if (t.kind === 'BranchExit') {
      addEdge(t.internalBlock);
    } else if (t.kind === 'PicSwitch') {
      for (const c of t.cases) {
        if (c.internalBlock !== null) addEdge(c.internalBlock);
      }
    }
  }

  const blockOuts = new Array<BlockOutState | undefined>(n);
  const stagedBlocks = new Array<StagedBlockUpdate | undefined>(n);
  const ptrAcc: PtrRangeAcc[] = Array.from({ length: numPtrs }, () => ({
    accessCount: 0,
    hasStore: false,
    minOffset: Infinity,
    maxOffset: -Infinity,
  }));

  let eliminatedMemOps = 0;
  let forwardedLowRamConsts = 0;
  let newlyGuardedOps = 0;

  // Phase A: Forward symbolic `basePtr[slot] + offset` & constant propagation across forward blocks.
  for (let bIdx = 0; bIdx < n; bIdx++) {
    const block = blocks[bIdx];
    if (!block) continue;

    const curPtrOffset = new Array<number | null>(numPtrs).fill(null);
    const knownConstRamConst = new Map<number, number>();
    const knownPtrConst = new Map<string, number>();

    if (bIdx === 0) {
      curPtrOffset.fill(0);
      if (entryLowRamConsts) {
        for (const [k, v] of entryLowRamConsts) {
          if (k >= 0 && k < HACK_RAM_SIZE) {
            knownConstRamConst.set(k, toSigned16(v));
          }
        }
      }
    } else {
      const pList = preds[bIdx] ?? [];
      if (pList.length > 0 && hasBackEdgeTo[bIdx] === 0) {
        let allValid = true;
        const commonOffsets: (number | null | undefined)[] = new Array<number | null | undefined>(
          numPtrs,
        ).fill(undefined);
        let commonRamMap: Map<number, number> | null = null;
        let commonPtrMap: Map<string, number> | null = null;

        for (const p of pList) {
          const pOut = blockOuts[p];
          if (!pOut) {
            allValid = false;
            break;
          }
          for (let s = 0; s < numPtrs; s++) {
            const o = pOut.ptrOffsets[s] ?? null;
            if (commonOffsets[s] === undefined) {
              commonOffsets[s] = o;
            } else if (commonOffsets[s] !== o) {
              commonOffsets[s] = null;
            }
          }
          if (!commonRamMap) {
            commonRamMap = new Map<number, number>(pOut.constRamConsts);
          } else {
            for (const [k, val] of commonRamMap) {
              if (pOut.constRamConsts.get(k) !== val) {
                commonRamMap.delete(k);
              }
            }
          }
          if (!commonPtrMap) {
            commonPtrMap = new Map<string, number>(pOut.ptrSlotConsts);
          } else {
            for (const [k, val] of commonPtrMap) {
              if (pOut.ptrSlotConsts.get(k) !== val) {
                commonPtrMap.delete(k);
              }
            }
          }
        }

        if (allValid) {
          for (let s = 0; s < numPtrs; s++) {
            curPtrOffset[s] = commonOffsets[s] ?? null;
          }
          if (commonRamMap) {
            for (const [k, val] of commonRamMap) knownConstRamConst.set(k, val);
          }
          if (commonPtrMap) {
            for (const [k, val] of commonPtrMap) knownPtrConst.set(k, val);
          }
        }
      }
    }

    const constVals = new Map<ValId, number>();
    const valPtrOffset = new Map<ValId, PtrTrackInfo>();
    const ptrAccessByAddr = new Map<ValId, PtrTrackInfo>();
    const knownConstRamVal = new Map<number, ValId>();
    const knownPtrVal = new Map<string, ValId>();
    const blockGuardBaseVal = new Array<ValId | undefined>(numPtrs).fill(undefined);
    const aliasMap = new Map<ValId, ValId>();
    const newOps: IrOp[] = [];

    const notePtrAccess = (slot: number, offset: number, isStore: boolean): void => {
      const acc = ptrAcc[slot];
      if (!acc) return;
      acc.accessCount++;
      if (isStore) acc.hasStore = true;
      if (offset < acc.minOffset) acc.minOffset = offset;
      if (offset > acc.maxOffset) acc.maxOffset = offset;
    };

    const ensureBlockGuardBase = (slot: number): ValId => {
      const existing = blockGuardBaseVal[slot];
      if (existing !== undefined) return existing;
      const ramAddr = basePtrs[slot] ?? 0;
      const baseId = stagedNextValId++;
      newOps.push({ kind: 'GetGuardBase', dst: baseId, ramAddr });
      blockGuardBaseVal[slot] = baseId;
      valPtrOffset.set(baseId, { slot, offset: 0 });
      return baseId;
    };

    const emitPtrOffsetValue = (dst: ValId, slot: number, offset: number): void => {
      if (offset === 0) {
        const existing = blockGuardBaseVal[slot];
        if (existing !== undefined) {
          const resolved = resolveAlias(aliasMap, existing);
          aliasMap.set(dst, resolved);
          return;
        }
        const ramAddr = basePtrs[slot] ?? 0;
        newOps.push({ kind: 'GetGuardBase', dst, ramAddr });
        blockGuardBaseVal[slot] = dst;
        valPtrOffset.set(dst, { slot, offset: 0 });
        return;
      }

      const baseId = ensureBlockGuardBase(slot);
      if (offset === 1) {
        newOps.push({ kind: 'AluUnary', dst, op: 'Inc', src: baseId, noWrap16: true });
      } else if (offset === -1) {
        newOps.push({ kind: 'AluUnary', dst, op: 'Dec', src: baseId, noWrap16: true });
      } else {
        const cId = stagedNextValId++;
        newOps.push({ kind: 'Const16', dst: cId, value: offset });
        constVals.set(cId, offset);
        newOps.push({
          kind: 'AluBinary',
          dst,
          op: 'Add',
          lhs: baseId,
          rhs: cId,
          noWrap16: true,
        });
      }
      valPtrOffset.set(dst, { slot, offset });
    };

    for (const op of block.ops) {
      switch (op.kind) {
        case 'Const16': {
          constVals.set(op.dst, op.value);
          newOps.push(op);
          break;
        }
        case 'GetLocal':
        case 'GetPromoted':
        case 'AddCycles': {
          newOps.push(op);
          break;
        }
        case 'GetGuardBase': {
          const slot = ptrSlotByAddr.get(op.ramAddr);
          if (slot !== undefined) {
            valPtrOffset.set(op.dst, { slot, offset: 0 });
            blockGuardBaseVal[slot] ??= op.dst;
          }
          newOps.push(op);
          break;
        }
        case 'SetLocal': {
          const val = resolveAlias(aliasMap, op.val);
          newOps.push({ ...op, val });
          break;
        }
        case 'SetPromoted': {
          const val = resolveAlias(aliasMap, op.val);
          newOps.push({ ...op, val });
          break;
        }
        case 'IllegalOpcode': {
          const fault = rewriteFault(op.fault, aliasMap) ?? op.fault;
          newOps.push({ ...op, fault });
          break;
        }
        case 'CheckJumpTarget': {
          const target = resolveAlias(aliasMap, op.target);
          const condVal = op.condVal !== undefined ? resolveAlias(aliasMap, op.condVal) : undefined;
          const fault = rewriteFault(op.fault, aliasMap);
          newOps.push({
            ...op,
            target,
            ...(condVal !== undefined ? { condVal } : {}),
            ...(fault ? { fault } : {}),
          });
          break;
        }
        case 'AluUnary': {
          const src = resolveAlias(aliasMap, op.src);
          const pInfo = valPtrOffset.get(src);
          let noWrap16 = op.noWrap16;
          if (pInfo !== undefined) {
            const nextOff =
              op.op === 'Inc' ? pInfo.offset + 1 : op.op === 'Dec' ? pInfo.offset - 1 : null;
            if (
              nextOff !== null &&
              nextOff >= GUARDED_PTR_MIN_OFFSET &&
              nextOff <= GUARDED_PTR_MAX_OFFSET
            ) {
              valPtrOffset.set(op.dst, { slot: pInfo.slot, offset: nextOff });
              noWrap16 = true;
            }
          }
          newOps.push({ ...op, src, ...(noWrap16 ? { noWrap16: true } : {}) });
          break;
        }
        case 'AluBinary': {
          const lhs = resolveAlias(aliasMap, op.lhs);
          const rhs = resolveAlias(aliasMap, op.rhs);
          const lhsPtr = valPtrOffset.get(lhs);
          const rhsPtr = valPtrOffset.get(rhs);
          const lhsConst = constVals.get(lhs);
          const rhsConst = constVals.get(rhs);

          let nextPtr: PtrTrackInfo | null = null;
          if (op.op === 'Add') {
            if (lhsPtr !== undefined && rhsConst !== undefined) {
              nextPtr = { slot: lhsPtr.slot, offset: lhsPtr.offset + rhsConst };
            } else if (rhsPtr !== undefined && lhsConst !== undefined) {
              nextPtr = { slot: rhsPtr.slot, offset: rhsPtr.offset + lhsConst };
            }
          } else if (op.op === 'Sub') {
            if (lhsPtr !== undefined && rhsConst !== undefined) {
              nextPtr = { slot: lhsPtr.slot, offset: lhsPtr.offset - rhsConst };
            }
          }
          let noWrap16 = op.noWrap16;
          if (
            nextPtr !== null &&
            nextPtr.offset >= GUARDED_PTR_MIN_OFFSET &&
            nextPtr.offset <= GUARDED_PTR_MAX_OFFSET
          ) {
            valPtrOffset.set(op.dst, nextPtr);
            noWrap16 = true;
          }

          newOps.push({ ...op, lhs, rhs, ...(noWrap16 ? { noWrap16: true } : {}) });
          break;
        }
        case 'LoadRam': {
          const addr = resolveAlias(aliasMap, op.addr);
          const fault = rewriteFault(op.fault, aliasMap);
          const cAddr = op.constAddr;

          if (cAddr !== null && cAddr >= 0 && cAddr < HACK_RAM_SIZE) {
            const cachedConst = knownConstRamConst.get(cAddr);
            if (cachedConst !== undefined) {
              constVals.set(op.dst, cachedConst);
              newOps.push({ kind: 'Const16', dst: op.dst, value: cachedConst });
              forwardedLowRamConsts++;
              eliminatedMemOps++;
              break;
            }
            const cachedVal = knownConstRamVal.get(cAddr);
            if (cachedVal !== undefined) {
              const resolved = resolveAlias(aliasMap, cachedVal);
              aliasMap.set(op.dst, resolved);
              const pCached = valPtrOffset.get(resolved);
              if (pCached !== undefined) valPtrOffset.set(op.dst, pCached);
              const cCached = constVals.get(resolved);
              if (cCached !== undefined) constVals.set(op.dst, cCached);
              eliminatedMemOps++;
              break;
            }
            const ptrSlot = ptrSlotByAddr.get(cAddr);
            const curOff = ptrSlot !== undefined ? (curPtrOffset[ptrSlot] ?? null) : null;
            if (ptrSlot !== undefined && curOff !== null) {
              emitPtrOffsetValue(op.dst, ptrSlot, curOff);
              knownConstRamVal.set(cAddr, op.dst);
              eliminatedMemOps++;
              newlyGuardedOps++;
              break;
            }

            newOps.push({ ...op, addr, ...(fault ? { fault } : {}) });
            knownConstRamVal.set(cAddr, op.dst);
            break;
          }

          const pInfo = cAddr === null ? valPtrOffset.get(addr) : undefined;
          if (pInfo !== undefined) {
            const ptrKind = ptrKinds[pInfo.slot] ?? 'PURE_RAM';
            notePtrAccess(pInfo.slot, pInfo.offset, false);
            if (ptrKind === 'VRAM') {
              // VRAM reads never alias-forward/cache against each other (no pairwise Disjoint).
              if (!op.vramGuardSafe) newlyGuardedOps++;
              newOps.push({
                kind: 'LoadRam',
                dst: op.dst,
                addr,
                regionTag: op.regionTag,
                effect: 'PURE_RAM',
                constAddr: null,
                ...(op.warnPc !== undefined ? { warnPc: op.warnPc } : {}),
                vramGuardSafe: true,
              });
              break;
            }
            const ptrKey = `${pInfo.slot}:${pInfo.offset}`;
            const cachedPtrConst = knownPtrConst.get(ptrKey);
            if (cachedPtrConst !== undefined) {
              constVals.set(op.dst, cachedPtrConst);
              newOps.push({ kind: 'Const16', dst: op.dst, value: cachedPtrConst });
              eliminatedMemOps++;
              break;
            }
            const cachedPtrVal = knownPtrVal.get(ptrKey);
            if (cachedPtrVal !== undefined) {
              const resolved = resolveAlias(aliasMap, cachedPtrVal);
              aliasMap.set(op.dst, resolved);
              const cCached = constVals.get(resolved);
              if (cCached !== undefined) constVals.set(op.dst, cCached);
              eliminatedMemOps++;
              break;
            }
            if (!op.pureRamGuardSafe) newlyGuardedOps++;
            newOps.push({
              kind: 'LoadRam',
              dst: op.dst,
              addr,
              regionTag: op.regionTag,
              effect: 'PURE_RAM',
              constAddr: null,
              ...(op.warnPc !== undefined ? { warnPc: op.warnPc } : {}),
              pureRamGuardSafe: true,
            });
            ptrAccessByAddr.set(addr, pInfo);
            knownPtrVal.set(ptrKey, op.dst);
            break;
          }

          newOps.push({ ...op, addr, ...(fault ? { fault } : {}) });
          break;
        }
        case 'StoreRam': {
          const addr = resolveAlias(aliasMap, op.addr);
          const val = resolveAlias(aliasMap, op.val);
          const fault = rewriteFault(op.fault, aliasMap);
          const cAddr = op.constAddr;

          if (cAddr !== null && cAddr >= 0 && cAddr < HACK_RAM_SIZE) {
            const cVal = constVals.get(val);
            if (cVal !== undefined && knownConstRamConst.get(cAddr) === cVal) {
              eliminatedMemOps++;
              break;
            }
            const ptrSlot = ptrSlotByAddr.get(cAddr);
            if (ptrSlot !== undefined) {
              const valPtr = valPtrOffset.get(val);
              curPtrOffset[ptrSlot] = valPtr?.slot === ptrSlot ? valPtr.offset : null;
            }
            newOps.push({ ...op, addr, val, ...(fault ? { fault } : {}) });
            knownConstRamVal.set(cAddr, val);
            if (cVal !== undefined) {
              knownConstRamConst.set(cAddr, cVal);
            } else {
              knownConstRamConst.delete(cAddr);
            }
            break;
          }

          const pInfo = cAddr === null ? valPtrOffset.get(addr) : undefined;
          if (pInfo !== undefined) {
            const ptrKind = ptrKinds[pInfo.slot] ?? 'PURE_RAM';
            notePtrAccess(pInfo.slot, pInfo.offset, true);
            if (ptrKind === 'VRAM') {
              // VRAM writes remain observable and never alias pure-RAM [0..16384) or guard caches.
              if (!op.vramGuardSafe) newlyGuardedOps++;
              newOps.push({
                kind: 'StoreRam',
                addr,
                val,
                regionTag: op.regionTag,
                effect: 'PURE_RAM',
                constAddr: null,
                ...(op.warnPc !== undefined ? { warnPc: op.warnPc } : {}),
                vramGuardSafe: true,
              });
              break;
            }
            const ptrKey = `${pInfo.slot}:${pInfo.offset}`;
            const valConst = constVals.get(val);
            const prevVal = knownPtrVal.get(ptrKey);
            const prevConst = knownPtrConst.get(ptrKey);
            if (
              (prevVal !== undefined && resolveAlias(aliasMap, prevVal) === val) ||
              (valConst !== undefined && prevConst === valConst)
            ) {
              eliminatedMemOps++;
              break;
            }
            if (!op.pureRamGuardSafe) newlyGuardedOps++;
            newOps.push({
              kind: 'StoreRam',
              addr,
              val,
              regionTag: op.regionTag,
              effect: 'PURE_RAM',
              constAddr: null,
              ...(op.warnPc !== undefined ? { warnPc: op.warnPc } : {}),
              pureRamGuardSafe: true,
            });
            ptrAccessByAddr.set(addr, pInfo);
            knownPtrVal.set(ptrKey, val);
            if (valConst !== undefined) {
              knownPtrConst.set(ptrKey, valConst);
            } else {
              knownPtrConst.delete(ptrKey);
            }
            break;
          }

          newOps.push({ ...op, addr, val, ...(fault ? { fault } : {}) });
          if (cAddr === null) {
            // Truly unknown dynamic pointer write can alias pure RAM constants and guarded regions.
            knownConstRamVal.clear();
            knownConstRamConst.clear();
            knownPtrVal.clear();
            knownPtrConst.clear();
            curPtrOffset.fill(null);
          }
          break;
        }
      }
    }

    // Phase B: Intra-block dead overwritten guarded-pointer store elimination at identical (slot, offset).
    const overwrittenPtrSlot = new Set<string>();
    const keptRev: IrOp[] = [];
    for (let i = newOps.length - 1; i >= 0; i--) {
      const op = newOps[i];
      if (!op) continue;
      if (op.kind === 'StoreRam') {
        if (op.pureRamGuardSafe) {
          const pInfo = ptrAccessByAddr.get(op.addr);
          if (pInfo !== undefined) {
            const key = `${pInfo.slot}:${pInfo.offset}`;
            if (overwrittenPtrSlot.has(key)) {
              eliminatedMemOps++;
              continue;
            }
            overwrittenPtrSlot.add(key);
          } else {
            overwrittenPtrSlot.clear();
          }
        } else if (op.vramGuardSafe) {
          // Guarded VRAM writes stay observable and cannot alias pure-RAM slots.
        } else if (op.constAddr === null || isAddrInSafeIntervals(op.constAddr, activeSafeRanges)) {
          overwrittenPtrSlot.clear();
        }
        keptRev.push(op);
        continue;
      }

      if (op.kind === 'LoadRam') {
        if (op.pureRamGuardSafe) {
          const pInfo = ptrAccessByAddr.get(op.addr);
          if (pInfo !== undefined) overwrittenPtrSlot.delete(`${pInfo.slot}:${pInfo.offset}`);
          else overwrittenPtrSlot.clear();
        } else if (op.vramGuardSafe) {
          // Guarded VRAM reads cannot observe pure-RAM slots.
        } else if (op.constAddr === null || isAddrInSafeIntervals(op.constAddr, activeSafeRanges)) {
          overwrittenPtrSlot.clear();
        }
      }
      keptRev.push(op);
    }
    keptRev.reverse();

    stagedBlocks[bIdx] = {
      ops: keptRev,
      term: rewriteTermRefs(block.term, aliasMap, constVals),
      exit: computeBlockExitRefs(block, aliasMap, constVals),
    };

    blockOuts[bIdx] = {
      ptrOffsets: curPtrOffset,
      constRamConsts: knownConstRamConst,
      ptrSlotConsts: knownPtrConst,
    };
  }

  const pointers: GuardedPointerRange[] = [];
  const invalidBoundAddrs: number[] = [];
  let pointerBoundsValid = true;
  for (let s = 0; s < numPtrs; s++) {
    const acc = ptrAcc[s];
    const ramAddr = basePtrs[s];
    const kind = ptrKinds[s] ?? 'PURE_RAM';
    const interval = ptrIntervals[s];
    if (!acc || ramAddr === undefined || !interval || acc.accessCount === 0) continue;
    const upperLimit = kind === 'VRAM' ? HACK_KBD_ADDR : HACK_RAM_SIZE;
    const minInclusive = Math.max(0, interval.lo - acc.minOffset);
    const maxExclusive = Math.min(upperLimit, interval.hi - acc.maxOffset);
    if (minInclusive >= maxExclusive) {
      pointerBoundsValid = false;
      invalidBoundAddrs.push(ramAddr);
      continue;
    }
    pointers.push({
      ramAddr,
      kind,
      safeLo: interval.lo,
      safeHi: interval.hi,
      minOffset: acc.minOffset,
      maxOffset: acc.maxOffset,
      minInclusive,
      maxExclusive,
      accessCount: acc.accessCount,
      hasStore: acc.hasStore,
    });
  }

  return {
    stagedBlocks,
    stagedNextValId,
    pointers,
    pointerBoundsValid,
    invalidBoundAddrs,
    eliminatedMemOps,
    forwardedLowRamConsts,
    newlyGuardedOps,
  };
}

/**
 * Validates compiled pointer bounds and pairwise `Disjoint` assumptions against runtime `liveRam`
 * (when provided), returning the lowest-priority conflicting unlocked pointer address to prune so
 * adding 3rd or read-only pointers never introduces guaranteed `GUARD_FALLBACK` misses.
 */
function findConflictingPointerAddr(
  pointers: readonly GuardedPointerRange[],
  validPtrs: readonly number[],
  lockedAddrs: ReadonlySet<number>,
  invalidBoundAddrs: readonly number[],
  liveRam?: Int16Array,
): number | 'ABORT' | null {
  if (invalidBoundAddrs.length > 0) {
    for (let i = validPtrs.length - 1; i >= 0; i--) {
      const addr = validPtrs[i];
      if (addr !== undefined && invalidBoundAddrs.includes(addr) && !lockedAddrs.has(addr)) {
        return addr;
      }
    }
    return 'ABORT';
  }

  if (!liveRam) {
    return null;
  }

  const rankOf = (addr: number): number => {
    const idx = validPtrs.indexOf(addr);
    return idx >= 0 ? idx : validPtrs.length;
  };

  for (let i = validPtrs.length - 1; i >= 0; i--) {
    const addr = validPtrs[i];
    if (addr === undefined) continue;
    const p = pointers.find((item) => item.ramAddr === addr);
    if (!p) continue;
    const liveVal = addr >= 0 && addr < liveRam.length ? liveRam[addr] : undefined;
    if (liveVal === undefined || liveVal < p.minInclusive || liveVal >= p.maxExclusive) {
      return lockedAddrs.has(addr) ? 'ABORT' : addr;
    }
  }

  for (let i = 0; i < pointers.length; i++) {
    const ptrA = pointers[i];
    if (!ptrA) continue;
    const liveA =
      ptrA.ramAddr >= 0 && ptrA.ramAddr < liveRam.length ? liveRam[ptrA.ramAddr] : undefined;
    if (liveA === undefined) continue;
    for (let j = i + 1; j < pointers.length; j++) {
      const ptrB = pointers[j];
      if (
        !ptrB ||
        ptrA.kind === 'VRAM' ||
        ptrB.kind === 'VRAM' ||
        (!ptrA.hasStore && !ptrB.hasStore)
      ) {
        continue;
      }
      if (ptrA.safeHi <= ptrB.safeLo || ptrB.safeHi <= ptrA.safeLo) continue;
      const liveB =
        ptrB.ramAddr >= 0 && ptrB.ramAddr < liveRam.length ? liveRam[ptrB.ramAddr] : undefined;
      if (liveB === undefined) continue;
      const disjoint =
        liveA + ptrA.maxOffset < liveB + ptrB.minOffset ||
        liveB + ptrB.maxOffset < liveA + ptrA.minOffset;
      if (!disjoint) {
        const rankA = rankOf(ptrA.ramAddr);
        const rankB = rankOf(ptrB.ramAddr);
        const lowerAddr = rankA >= rankB ? ptrA.ramAddr : ptrB.ramAddr;
        const higherAddr = rankA >= rankB ? ptrB.ramAddr : ptrA.ramAddr;
        if (!lockedAddrs.has(lowerAddr)) return lowerAddr;
        if (!lockedAddrs.has(higherAddr)) return higherAddr;
        return 'ABORT';
      }
    }
  }

  return null;
}

/**
 * Promotes symbolic `ptr[slot] + k` accesses under derived per-pointer constant-free pure-RAM
 * intervals `[safeLo..safeHi)` (guided by live runtime pointer values when available, with
 * symmetric pairwise `Disjoint` checks for overlapping intervals), propagates pure constants and
 * `GetGuardBase` across forward blocks, and drops redundant ops atomically after validation.
 */
export function runGuardedPointerSsaPass(
  region: IrRegion,
  _profile: CompileProfile,
  entryLowRamConsts?: ReadonlyMap<number, number>,
  liveRam?: Int16Array,
): GuardedPointerSsaResult {
  const emptyResult: GuardedPointerSsaResult = {
    guarded: false,
    safeLo: 0,
    safeHi: 0,
    pointers: [],
    eliminatedMemOps: 0,
    forwardedLowRamConsts: 0,
    newlyGuardedOps: 0,
  };
  if (region.blocks.length === 0) {
    return emptyResult;
  }

  const gaps = computeConstantFreeGaps(region, entryLowRamConsts);
  const candidatePtrs = discoverBasePointers(
    region,
    entryLowRamConsts,
    liveRam,
    region.guardSafeByPtr,
  );

  if (candidatePtrs.length > 0) {
    const validPtrs: number[] = [];
    const ptrKinds: GuardedPointerKind[] = [];
    const ptrIntervals: SafeRamInterval[] = [];
    let allPrevValid = true;
    for (const cand of candidatePtrs) {
      const prevIv = region.guardSafeByPtr?.get(cand.ramAddr);
      let selected: SafeRamInterval | null = null;
      if (cand.kind === 'VRAM') {
        if (prevIv) {
          const lo = Math.max(HACK_VRAM_START, prevIv.lo);
          const hi = Math.min(HACK_KBD_ADDR, prevIv.hi);
          selected = hi - lo >= MIN_SAFE_INTERVAL_WORDS ? { lo, hi } : null;
        } else {
          selected = { lo: HACK_VRAM_START, hi: HACK_KBD_ADDR };
        }
      } else {
        selected =
          gaps.length > 0
            ? selectSafeIntervalForPointer(cand.ramAddr, gaps, prevIv, liveRam)
            : null;
      }
      if (!selected) {
        if (prevIv) {
          allPrevValid = false;
          break;
        }
        continue;
      }
      validPtrs.push(cand.ramAddr);
      ptrKinds.push(cand.kind);
      ptrIntervals.push(selected);
    }

    const lockedAddrs = new Set<number>(region.guardSafeByPtr ? region.guardSafeByPtr.keys() : []);
    while (allPrevValid && validPtrs.length > 0) {
      const staged = stageGuardedPass(region, ptrIntervals, validPtrs, ptrKinds, entryLowRamConsts);
      const conflict = findConflictingPointerAddr(
        staged.pointers,
        validPtrs,
        lockedAddrs,
        staged.invalidBoundAddrs,
        liveRam,
      );
      if (conflict === 'ABORT') {
        break;
      }
      if (conflict !== null) {
        const dropIdx = validPtrs.indexOf(conflict);
        if (dropIdx < 0) break;
        validPtrs.splice(dropIdx, 1);
        ptrKinds.splice(dropIdx, 1);
        ptrIntervals.splice(dropIdx, 1);
        continue;
      }
      if (staged.pointerBoundsValid && staged.pointers.length > 0) {
        const ptrIntervalMap = new Map<number, SafeRamInterval>();
        for (let i = 0; i < validPtrs.length; i++) {
          const addr = validPtrs[i];
          const interval = ptrIntervals[i];
          if (addr !== undefined && interval) ptrIntervalMap.set(addr, interval);
        }
        commitStagedPass(region, staged, ptrIntervalMap);
        const primary = staged.pointers[0];
        return {
          guarded: true,
          safeLo: primary?.safeLo ?? 0,
          safeHi: primary?.safeHi ?? 0,
          pointers: staged.pointers,
          eliminatedMemOps: staged.eliminatedMemOps,
          forwardedLowRamConsts: staged.forwardedLowRamConsts,
          newlyGuardedOps: staged.newlyGuardedOps,
        };
      }
      break;
    }
  }

  // If pointer guarding did not apply or failed validation, still allow clean entry-constant
  // forwarding (e.g. `GuardEq` threaded PC) without emitting any `GetGuardBase`/`pureRamGuardSafe`.
  if (entryLowRamConsts && entryLowRamConsts.size > 0) {
    const constOnly = stageGuardedPass(region, [], [], [], entryLowRamConsts);
    if (constOnly.forwardedLowRamConsts > 0 || constOnly.eliminatedMemOps > 0) {
      commitStagedPass(region, constOnly);
      return {
        guarded: false,
        safeLo: 0,
        safeHi: 0,
        pointers: [],
        eliminatedMemOps: constOnly.eliminatedMemOps,
        forwardedLowRamConsts: constOnly.forwardedLowRamConsts,
        newlyGuardedOps: 0,
      };
    }
  }

  return emptyResult;
}

/**
 * Fast O(ops) pre-filter returning whether `region` has sufficient pointer-offset activity or an
 * indirect exit combined with dynamic memory access to warrant a Guarded Pointer SSA pass.
 */
export function hasGuardedPointerCandidate(region: IrRegion): boolean {
  let constPtrLoadCount = 0;
  let constPtrStoreCount = 0;
  let dynamicMemCount = 0;
  let hasGuardBase = false;
  let hasIndirectExit = false;

  for (const block of region.blocks) {
    const t = block.term;
    if (
      (t.kind === 'Exit' && t.target.kind === 'Indirect') ||
      (t.kind === 'BranchExit' && t.exitTarget.kind === 'Indirect') ||
      (t.kind === 'PicSwitch' && t.fallbackTarget.kind === 'Indirect') ||
      (t.kind === 'ExitCond' &&
        (t.trueTarget.kind === 'Indirect' || t.falseTarget.kind === 'Indirect'))
    ) {
      hasIndirectExit = true;
    }
    for (const op of block.ops) {
      if (op.kind === 'GetGuardBase') {
        hasGuardBase = true;
      } else if (op.kind === 'LoadRam') {
        if (op.constAddr !== null && op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
          constPtrLoadCount++;
        } else if (op.constAddr === null) {
          dynamicMemCount++;
        }
      } else if (op.kind === 'StoreRam') {
        if (op.constAddr !== null && op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
          constPtrStoreCount++;
        } else if (op.constAddr === null) {
          dynamicMemCount++;
        }
      }
    }
  }

  return (
    (hasGuardBase || constPtrLoadCount >= 1) &&
    (dynamicMemCount >= 2 ||
      (hasIndirectExit && dynamicMemCount >= 1) ||
      (constPtrLoadCount + constPtrStoreCount >= 3 && dynamicMemCount >= 1))
  );
}

/** Entry pure-RAM cell and constant offset feeding an unresolved indirect exit. */
export interface EntryRamIndirectExitInfo {
  readonly ramAddr: number;
  readonly offset: number;
}

/**
 * Inspects an optimized `IrRegion` for an unresolved indirect jump whose target computes
 * cleanly from a pure-RAM entry load `ram[r] + offset` unmodified before the load.
 * When `allowZeroOffset` is `false` (default), plain `offset === 0` returns are skipped.
 */
export function detectEntryRamIndirectExitInfo(
  region: IrRegion,
  allowZeroOffset = false,
): EntryRamIndirectExitInfo | null {
  for (let bIdx = 0; bIdx < region.blocks.length; bIdx++) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    const t = block.term;
    const indirectVals: ValId[] = [];
    if (t.kind === 'Exit' && t.target.kind === 'Indirect') {
      indirectVals.push(t.target.targetVal);
    } else if (t.kind === 'BranchExit' && t.exitTarget.kind === 'Indirect') {
      indirectVals.push(t.exitTarget.targetVal);
    } else if (t.kind === 'ExitCond') {
      if (t.trueTarget.kind === 'Indirect') indirectVals.push(t.trueTarget.targetVal);
      if (t.falseTarget.kind === 'Indirect') indirectVals.push(t.falseTarget.targetVal);
    }
    if (indirectVals.length === 0) continue;

    const defs = new Map<ValId, { readonly op: IrOp; readonly index: number }>();
    const constVals = new Map<ValId, number>();
    for (let i = 0; i < block.ops.length; i++) {
      const op = block.ops[i];
      if (!op) continue;
      if (op.kind === 'Const16') constVals.set(op.dst, op.value);
      if ('dst' in op) defs.set(op.dst, { op, index: i });
    }

    const traceRamAddr = (
      startVal: ValId,
    ): { readonly ramAddr: number; readonly offset: number; readonly loadIdx: number } | null => {
      let cur = startVal;
      let offsetSum = 0;
      for (let depth = 0; depth < 6; depth++) {
        const entry = defs.get(cur);
        if (!entry) return null;
        const { op, index } = entry;
        if (
          op.kind === 'LoadRam' &&
          op.constAddr !== null &&
          op.constAddr >= 0 &&
          op.constAddr < HACK_RAM_SIZE
        ) {
          const signedOff = toSigned16(offsetSum);
          if (!allowZeroOffset && signedOff === 0) return null;
          return { ramAddr: op.constAddr, offset: signedOff, loadIdx: index };
        }
        if (op.kind === 'AluUnary' && (op.op === 'Inc' || op.op === 'Dec')) {
          offsetSum += op.op === 'Inc' ? 1 : -1;
          cur = op.src;
          continue;
        }
        if (op.kind === 'AluBinary' && (op.op === 'Add' || op.op === 'Sub')) {
          const rhsConst = constVals.get(op.rhs);
          if (rhsConst !== undefined) {
            offsetSum += op.op === 'Add' ? rhsConst : -rhsConst;
            cur = op.lhs;
            continue;
          }
          const lhsConst = constVals.get(op.lhs);
          if (op.op === 'Add' && lhsConst !== undefined) {
            offsetSum += lhsConst;
            cur = op.rhs;
            continue;
          }
        }
        return null;
      }
      return null;
    };

    for (const val of indirectVals) {
      const found = traceRamAddr(val);
      if (!found) continue;

      let clobbered = false;
      for (let prev = 0; prev < bIdx; prev++) {
        const prevBlock = region.blocks[prev];
        if (!prevBlock) continue;
        for (const op of prevBlock.ops) {
          if (op.kind === 'StoreRam' && op.constAddr === found.ramAddr) {
            clobbered = true;
            break;
          }
        }
        if (clobbered) break;
      }
      if (!clobbered) {
        for (let idx = 0; idx < found.loadIdx; idx++) {
          const op = block.ops[idx];
          if (op?.kind === 'StoreRam' && op.constAddr === found.ramAddr) {
            clobbered = true;
            break;
          }
        }
      }
      if (!clobbered) {
        return { ramAddr: found.ramAddr, offset: found.offset };
      }
    }
  }
  return null;
}

/**
 * Convenience wrapper returning the pure-RAM address of an entry-RAM non-zero-offset indirect exit.
 */
export function detectEntryRamIndirectExit(region: IrRegion): number | null {
  return detectEntryRamIndirectExitInfo(region, false)?.ramAddr ?? null;
}

/**
 * Verifies that every block targeting `targetPc` (the upcoming loop header `0`) leaves
 * `ram[ramAddr] === expectedValue` intact on the back-edge (either by an explicit trailing
 * constant store or by proving nothing in the region writes `ram[ramAddr]` or unknown pointers).
 */
export function checkBackEdgePreservesLowRamConst(
  region: IrRegion,
  ramAddr: number,
  expectedValue: number,
): boolean {
  const targetVal = toSigned16(expectedValue);
  let anyClobberInRegion = false;

  for (const b of region.blocks) {
    for (const op of b.ops) {
      if (
        op.kind === 'StoreRam' &&
        ((op.constAddr === null && !op.pureRamGuardSafe && !op.vramGuardSafe) ||
          op.constAddr === ramAddr)
      ) {
        anyClobberInRegion = true;
        break;
      }
    }
    if (anyClobberInRegion) break;
  }

  for (const b of region.blocks) {
    const t = b.term;
    const isBackEdge =
      (t.kind === 'Jump' && t.targetBlock === 0) ||
      (t.kind === 'Branch' && (t.trueBlock === 0 || t.falseBlock === 0)) ||
      (t.kind === 'BranchExit' &&
        (t.internalBlock === 0 ||
          (t.exitTarget.kind === 'Direct' && t.exitTarget.nextPc === region.entryPc))) ||
      (t.kind === 'Exit' && t.target.kind === 'Direct' && t.target.nextPc === region.entryPc) ||
      (t.kind === 'ExitCond' &&
        ((t.trueTarget.kind === 'Direct' && t.trueTarget.nextPc === region.entryPc) ||
          (t.falseTarget.kind === 'Direct' && t.falseTarget.nextPc === region.entryPc))) ||
      (t.kind === 'PicSwitch' &&
        t.cases.some((c) => c.internalBlock === 0 || c.targetPc === region.entryPc));

    if (!isBackEdge) continue;
    if (!anyClobberInRegion) continue;

    const constVals = new Map<ValId, number>();
    for (const op of b.ops) {
      if (op.kind === 'Const16') constVals.set(op.dst, op.value);
    }

    let preservedAtEnd = false;
    for (let i = b.ops.length - 1; i >= 0; i--) {
      const op = b.ops[i];
      if (op?.kind !== 'StoreRam') continue;
      if (op.constAddr === ramAddr) {
        preservedAtEnd = constVals.get(op.val) === targetVal;
        break;
      }
      if (op.constAddr === null && !op.pureRamGuardSafe && !op.vramGuardSafe) {
        preservedAtEnd = false;
        break;
      }
    }
    if (!preservedAtEnd) {
      return false;
    }
  }

  return true;
}

/**
 * Returns `true` when the region's entry block dereferences the incoming register `A` directly
 * as a dynamic RAM address (`LoadRam` / `StoreRam` with `constAddr === null`) before overwriting `A`.
 */
export function entryBlockDerefsDynamicRamA(region: IrRegion): boolean {
  const b0 = region.blocks[0];
  if (!b0) return false;
  const entryAIds = new Set<ValId>();
  for (const op of b0.ops) {
    if (op.kind === 'SetLocal' && op.slot === LocalSlot.A) {
      break;
    }
    if (op.kind === 'GetLocal' && op.slot === LocalSlot.A) {
      entryAIds.add(op.dst);
      continue;
    }
    if (
      (op.kind === 'LoadRam' || op.kind === 'StoreRam') &&
      op.constAddr === null &&
      entryAIds.has(op.addr)
    ) {
      return true;
    }
  }
  return false;
}

/** Classification of how a region's entry block consumes the incoming `D` register. */
export type EntryDUseKind = 'none' | 'addr' | 'indirect' | 'branch' | 'data';

/**
 * Classifies how the region's entry block uses incoming register `D` (prior to overwriting `D`),
 * distinguishing indirect jump targets, unguarded dynamic memory address computation, branch
 * conditions, and plain data reads.
 */
export function classifyEntryDUse(region: IrRegion): EntryDUseKind {
  const b0 = region.blocks[0];
  if (!b0) return 'none';
  const dVals = new Set<ValId>();
  const dStoredConstAddrs = new Set<number>();
  let sawEntryD = false;
  let stoppedCollectingD = false;
  let hasAddrUse = false;

  for (const op of b0.ops) {
    if (op.kind === 'SetLocal' && op.slot === LocalSlot.D) {
      stoppedCollectingD = true;
      continue;
    }
    if (!stoppedCollectingD && op.kind === 'GetLocal' && op.slot === LocalSlot.D) {
      dVals.add(op.dst);
      sawEntryD = true;
      continue;
    }
    if (!sawEntryD) continue;
    if (
      op.kind === 'StoreRam' &&
      op.constAddr !== null &&
      op.constAddr >= 0 &&
      op.constAddr < HACK_RAM_SIZE
    ) {
      if (dVals.has(op.val)) {
        dStoredConstAddrs.add(op.constAddr);
      } else {
        dStoredConstAddrs.delete(op.constAddr);
      }
    } else if (
      op.kind === 'LoadRam' &&
      op.constAddr !== null &&
      dStoredConstAddrs.has(op.constAddr)
    ) {
      dVals.add(op.dst);
    } else if (op.kind === 'AluUnary' && dVals.has(op.src)) {
      dVals.add(op.dst);
    } else if (op.kind === 'AluBinary' && (dVals.has(op.lhs) || dVals.has(op.rhs))) {
      dVals.add(op.dst);
    } else if (
      (op.kind === 'LoadRam' || op.kind === 'StoreRam') &&
      op.constAddr === null &&
      !op.pureRamGuardSafe &&
      !op.vramGuardSafe &&
      dVals.has(op.addr)
    ) {
      hasAddrUse = true;
    }
  }

  if (!sawEntryD) {
    return 'none';
  }
  const t = b0.term;
  const usesIndirectD =
    (t.kind === 'Exit' && t.target.kind === 'Indirect' && dVals.has(t.target.targetVal)) ||
    (t.kind === 'BranchExit' &&
      t.exitTarget.kind === 'Indirect' &&
      dVals.has(t.exitTarget.targetVal)) ||
    (t.kind === 'ExitCond' &&
      ((t.trueTarget.kind === 'Indirect' && dVals.has(t.trueTarget.targetVal)) ||
        (t.falseTarget.kind === 'Indirect' && dVals.has(t.falseTarget.targetVal)))) ||
    (t.kind === 'PicSwitch' &&
      t.fallbackTarget.kind === 'Indirect' &&
      dVals.has(t.fallbackTarget.targetVal));
  if (usesIndirectD) {
    return 'indirect';
  }
  if (hasAddrUse) {
    return 'addr';
  }
  if (
    (t.kind === 'Branch' || t.kind === 'BranchExit' || t.kind === 'ExitCond') &&
    dVals.has(t.condVal)
  ) {
    return 'branch';
  }
  return 'data';
}

/**
 * Verifies via optimistic forward dataflow over `region` that every back-edge returning to
 * loop header `0` (or exiting directly to `region.entryPc`) preserves `slot === expectedValue`.
 */
export function checkBackEdgePreservesRegConst(
  region: IrRegion,
  slot: LocalSlotId,
  expectedValue: number,
): boolean {
  const blocks = region.blocks;
  const n = blocks.length;
  if (n === 0) return false;
  const targetVal = toSigned16(expectedValue);

  const succs: number[][] = blocks.map((b) => {
    const t = b.term;
    if (t.kind === 'Jump') return [t.targetBlock];
    if (t.kind === 'Branch') return [t.trueBlock, t.falseBlock];
    if (t.kind === 'BranchExit') return [t.internalBlock];
    if (t.kind === 'PicSwitch') {
      const targets: number[] = [];
      for (const c of t.cases) {
        if (c.internalBlock !== null) targets.push(c.internalBlock);
      }
      return targets;
    }
    return [];
  });

  const preds: number[][] = Array.from({ length: n }, () => []);
  const backEdgeSources: number[] = [];
  const addBackEdge = (src: number): void => {
    if (!backEdgeSources.includes(src)) {
      backEdgeSources.push(src);
    }
  };
  for (let i = 0; i < n; i++) {
    const b = blocks[i];
    if (!b) continue;
    for (const s of succs[i] ?? []) {
      if (s === 0) {
        addBackEdge(i);
      } else if (s > 0 && s < n) {
        preds[s]?.push(i);
      }
    }
    const t = b.term;
    if (
      (t.kind === 'Exit' && t.target.kind === 'Direct' && t.target.nextPc === region.entryPc) ||
      (t.kind === 'BranchExit' &&
        t.exitTarget.kind === 'Direct' &&
        t.exitTarget.nextPc === region.entryPc) ||
      (t.kind === 'ExitCond' &&
        ((t.trueTarget.kind === 'Direct' && t.trueTarget.nextPc === region.entryPc) ||
          (t.falseTarget.kind === 'Direct' && t.falseTarget.nextPc === region.entryPc))) ||
      (t.kind === 'PicSwitch' &&
        t.cases.some((c) => c.internalBlock === null && c.targetPc === region.entryPc))
    ) {
      addBackEdge(i);
    }
  }
  if (backEdgeSources.length === 0) {
    return false;
  }

  // Lattice: 0 = TOP (unvisited), 1 = PRESERVED (=== targetVal), 2 = CLOBBERED.
  const inState = new Uint8Array(n);
  const outState = new Uint8Array(n);
  inState[0] = 1;

  const transfer = (bIdx: number): boolean => {
    const b = blocks[bIdx];
    if (!b) return false;
    let cur = inState[bIdx] ?? 0;
    const constVals = new Map<ValId, number>();
    let sawSetLocal = false;

    for (const op of b.ops) {
      if (op.kind === 'Const16') {
        constVals.set(op.dst, op.value);
      } else if (op.kind === 'SetLocal' && op.slot === slot) {
        sawSetLocal = true;
        cur = constVals.get(op.val) === targetVal ? 1 : 2;
      }
    }

    if (!sawSetLocal) {
      const exitConst = slot === LocalSlot.A ? b.exitConstA : b.exitConstD;
      const exitVal = slot === LocalSlot.A ? b.exitA : b.exitD;
      if (exitConst !== null) {
        cur = exitConst === targetVal ? 1 : 2;
      } else if (exitVal !== null) {
        cur = 2;
      }
    }

    if (outState[bIdx] !== cur) {
      outState[bIdx] = cur;
      return true;
    }
    return false;
  };

  let changed = true;
  while (changed) {
    changed = false;
    if (transfer(0)) changed = true;
    for (let i = 1; i < n; i++) {
      let meet = 0;
      for (const p of preds[i] ?? []) {
        const pv = outState[p] ?? 0;
        if (pv === 2) {
          meet = 2;
          break;
        }
        if (pv === 1) {
          meet = 1;
        }
      }
      if (inState[i] !== meet) {
        inState[i] = meet;
        changed = true;
      }
      if (meet !== 0 && transfer(i)) {
        changed = true;
      }
    }
  }

  for (const src of backEdgeSources) {
    if (outState[src] !== 1) return false;
  }
  return true;
}

/**
 * Verifies via optimistic forward dataflow over `region` that all `guards` hold identically
 * on every back-edge returning to loop header block `0` (either unmodified or explicitly
 * restored), allowing `Guard` checks to be hoisted outside `L0: for (;;)`.
 */
export function areGuardsLoopInvariant(region: IrRegion, guards: readonly GuardCheck[]): boolean {
  const blocks = region.blocks;
  const n = blocks.length;
  if (n === 0 || guards.length === 0) {
    return false;
  }

  for (const g of guards) {
    if (g.kind === 'RegEq' && !checkBackEdgePreservesRegConst(region, g.slot, g.expectedValue)) {
      return false;
    }
  }

  interface GuardReq {
    readonly ramAddr: number;
    readonly mode: 'base' | 'eq';
    readonly eqVal: number;
  }

  const reqs: GuardReq[] = [];
  const reqIdxByAddr = new Map<number, number>();
  const addReq = (ramAddr: number, mode: 'base' | 'eq', eqVal: number): boolean => {
    const existingIdx = reqIdxByAddr.get(ramAddr);
    if (existingIdx !== undefined) {
      const prev = reqs[existingIdx];
      if (!prev) return false;
      if (prev.mode !== mode || (mode === 'eq' && prev.eqVal !== eqVal)) {
        // Conflicting requirements on the same RAM address cannot both be invariant.
        return mode === 'eq' && prev.mode === 'base';
      }
      return true;
    }
    reqIdxByAddr.set(ramAddr, reqs.length);
    reqs.push({ ramAddr, mode, eqVal });
    return true;
  };

  for (const g of guards) {
    if (g.kind === 'RegEq') {
      continue;
    }
    if (g.kind === 'Eq') {
      const eqVal = toSigned16(g.expectedValue);
      const prevIdx = reqIdxByAddr.get(g.ramAddr);
      if (prevIdx !== undefined) {
        const prev = reqs[prevIdx];
        if (prev?.mode === 'eq' && prev.eqVal !== eqVal) return false;
        reqs[prevIdx] = { ramAddr: g.ramAddr, mode: 'eq', eqVal };
      } else {
        addReq(g.ramAddr, 'eq', eqVal);
      }
    } else if (g.kind === 'Range') {
      addReq(g.ramAddr, 'base', 0);
    } else {
      addReq(g.ramAddrA, 'base', 0);
      addReq(g.ramAddrB, 'base', 0);
    }
  }

  const k = reqs.length;
  if (k === 0) return true;

  const safeIntervals: readonly SafeRamInterval[] = region.guardSafeRanges ?? [
    { lo: region.guardSafeLo ?? 0, hi: region.guardSafeHi ?? HACK_RAM_SIZE },
  ];

  const succs: number[][] = blocks.map((b) => {
    const t = b.term;
    if (t.kind === 'Jump') return [t.targetBlock];
    if (t.kind === 'Branch') return [t.trueBlock, t.falseBlock];
    if (t.kind === 'BranchExit') return [t.internalBlock];
    if (t.kind === 'PicSwitch') {
      const targets: number[] = [];
      for (const c of t.cases) {
        if (c.internalBlock !== null) targets.push(c.internalBlock);
      }
      return targets;
    }
    return [];
  });

  const preds: number[][] = Array.from({ length: n }, () => []);
  const backEdgeSources: number[] = [];
  for (let i = 0; i < n; i++) {
    for (const s of succs[i] ?? []) {
      if (s === 0) {
        if (!backEdgeSources.includes(i)) backEdgeSources.push(i);
      } else if (s > 0 && s < n) {
        preds[s]?.push(i);
      }
    }
  }
  if (backEdgeSources.length === 0) {
    return false;
  }

  // Lattice per tracked address: 0 = TOP (unvisited), 1 = PRESERVED, 2 = UNKNOWN/MODIFIED.
  const inState = Array.from({ length: n }, () => new Uint8Array(k));
  const outState = Array.from({ length: n }, () => new Uint8Array(k));
  inState[0]?.fill(1);

  const transfer = (bIdx: number): boolean => {
    const b = blocks[bIdx];
    const inArr = inState[bIdx];
    const outArr = outState[bIdx];
    if (!b || !inArr || !outArr) return false;

    const cur = new Uint8Array(inArr);
    const baseVals = Array.from({ length: k }, () => new Set<ValId>());
    const constVals = new Map<ValId, number>();

    for (const op of b.ops) {
      if (op.kind === 'Const16') {
        constVals.set(op.dst, op.value);
      } else if (op.kind === 'GetGuardBase') {
        const idx = reqIdxByAddr.get(op.ramAddr);
        const req = idx !== undefined ? reqs[idx] : undefined;
        if (idx !== undefined && req?.mode === 'base') {
          baseVals[idx]?.add(op.dst);
        }
      } else if (op.kind === 'LoadRam' && op.constAddr !== null) {
        const addr = op.constAddr & 0xffff;
        const idx = reqIdxByAddr.get(addr);
        const req = idx !== undefined ? reqs[idx] : undefined;
        if (idx !== undefined && cur[idx] === 1 && req?.mode === 'base') {
          baseVals[idx]?.add(op.dst);
        }
      } else if (op.kind === 'StoreRam') {
        if (op.constAddr !== null) {
          const addr = op.constAddr & 0xffff;
          const idx = reqIdxByAddr.get(addr);
          const req = idx !== undefined ? reqs[idx] : undefined;
          if (idx !== undefined && req) {
            if (req.mode === 'base') {
              cur[idx] = baseVals[idx]?.has(op.val) ? 1 : 2;
            } else {
              cur[idx] = constVals.get(op.val) === req.eqVal ? 1 : 2;
            }
          }
        } else if (op.pureRamGuardSafe) {
          for (let j = 0; j < k; j++) {
            const req = reqs[j];
            if (req && isAddrInSafeIntervals(req.ramAddr, safeIntervals)) {
              cur[j] = 2;
            }
          }
        } else if (op.vramGuardSafe) {
          // Guarded VRAM [16384..24576) stores cannot modify pure-RAM guard cells [< 16384].
        } else {
          cur.fill(2);
        }
      }
    }

    let changed = false;
    for (let j = 0; j < k; j++) {
      const v = cur[j] ?? 2;
      if (outArr[j] !== v) {
        outArr[j] = v;
        changed = true;
      }
    }
    return changed;
  };

  let changed = true;
  while (changed) {
    changed = false;
    if (transfer(0)) changed = true;

    for (let i = 1; i < n; i++) {
      const inArr = inState[i];
      if (!inArr) continue;
      let inChanged = false;
      let hasVisitedPred = false;
      for (let j = 0; j < k; j++) {
        let meet = 0;
        for (const p of preds[i] ?? []) {
          const pv = outState[p]?.[j] ?? 0;
          if (pv === 2) {
            meet = 2;
            break;
          }
          if (pv === 1) {
            meet = 1;
          }
        }
        if (meet !== 0) hasVisitedPred = true;
        if (inArr[j] !== meet) {
          inArr[j] = meet;
          inChanged = true;
        }
      }
      if (inChanged) changed = true;
      if (hasVisitedPred && transfer(i)) {
        changed = true;
      }
    }
  }

  for (const src of backEdgeSources) {
    const outArr = outState[src];
    if (!outArr) return false;
    for (let j = 0; j < k; j++) {
      if (outArr[j] !== 1) return false;
    }
  }
  return true;
}
