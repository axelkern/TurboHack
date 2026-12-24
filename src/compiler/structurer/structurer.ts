/**
 * Purpose: Converts an SSA `IrRegion` CFG into a target-agnostic `StructuredRegion`
 * with recursive reducible multi-block nested `Loop`s, exact post-dominator `If`/`Else`
 * structuring, guaranteed loop-back safepoints, and universal `DispatchLoop` fallback for
 * irreducible CFGs.
 * Public API: GuardSpec, wrapGuardedRegion(), structureRegion().
 * Usage: const structured = structureRegion(optimizedIr);
 */

import { invertCond, LocalSlot, type IrBlock, type IrRegion, type IrTerm } from '../ir/ssaIr.js';
import type {
  ColdExitValues,
  GuardCheck,
  StructuredNode,
  StructuredRegion,
} from './structuredIr.js';

function makeOpsNode(block: IrBlock): StructuredNode {
  return {
    kind: 'Ops',
    ops: block.ops,
    blockId: block.id,
    startPc: block.startPc,
    endPc: block.endPc,
    ...(block.pcRanges ? { pcRanges: block.pcRanges } : {}),
  };
}

function isEmptyNode(node: StructuredNode | null): boolean {
  return node === null || (node.kind === 'Seq' && node.nodes.length === 0);
}

function makeColdExit(block: IrBlock): ColdExitValues | undefined {
  if (
    block.exitA === null &&
    block.exitConstA === null &&
    block.exitD === null &&
    block.exitConstD === null
  ) {
    return undefined;
  }
  return {
    exitA: block.exitA,
    exitConstA: block.exitConstA,
    exitD: block.exitD,
    exitConstD: block.exitConstD,
  };
}

function checkSlotWrite(region: IrRegion, slot: typeof LocalSlot.A | typeof LocalSlot.D): boolean {
  for (const b of region.blocks) {
    for (const op of b.ops) {
      if (op.kind === 'SetLocal' && op.slot === slot) return true;
    }
  }
  return false;
}

function checkEntrySlotNeed(
  region: IrRegion,
  slot: typeof LocalSlot.A | typeof LocalSlot.D,
  writesSlot: boolean,
): boolean {
  if (region.blocks.length === 1) {
    const b0 = region.blocks[0];
    if (!b0) return false;
    for (const op of b0.ops) {
      if (op.kind === 'GetLocal' && op.slot === slot) return true;
      if (op.kind === 'SetLocal' && op.slot === slot) return false;
    }
    return false;
  }
  if (writesSlot) {
    return true;
  }
  for (const b of region.blocks) {
    for (const op of b.ops) {
      if (op.kind === 'GetLocal' && op.slot === slot) return true;
    }
  }
  return false;
}

function collectCoveredPcs(region: IrRegion): number[] {
  const pcs: number[] = [];
  const seen = new Set<number>();
  for (const block of region.blocks) {
    const ranges = block.pcRanges ?? [{ startPc: block.startPc, endPc: block.endPc }];
    for (const range of ranges) {
      for (let pc = range.startPc; pc < range.endPc; pc++) {
        if (!seen.has(pc)) {
          seen.add(pc);
          pcs.push(pc);
        }
      }
    }
  }
  return pcs;
}

function getInternalSuccessors(block: IrBlock): number[] {
  const t = block.term;
  if (t.kind === 'Jump') return [t.targetBlock];
  if (t.kind === 'Branch') {
    return t.trueBlock === t.falseBlock ? [t.trueBlock] : [t.trueBlock, t.falseBlock];
  }
  if (t.kind === 'BranchExit') return [t.internalBlock];
  if (t.kind === 'PicSwitch') {
    const out: number[] = [];
    for (const c of t.cases) {
      if (c.internalBlock !== null && !out.includes(c.internalBlock)) {
        out.push(c.internalBlock);
      }
    }
    return out;
  }
  return [];
}

function hasExternalExitTerm(block: IrBlock): boolean {
  const t = block.term;
  if (t.kind === 'Exit' || t.kind === 'ExitCond' || t.kind === 'BranchExit') return true;
  if (t.kind === 'PicSwitch') return true;
  return false;
}

interface DominatorInfo {
  readonly rpo: readonly number[];
  readonly rpoIndex: Int32Array;
  readonly idom: Int32Array;
  readonly preds: readonly (readonly number[])[];
  readonly succs: readonly (readonly number[])[];
  dominates(a: number, b: number): boolean;
}

function computeDominators(blocks: readonly IrBlock[]): DominatorInfo {
  const n = blocks.length;
  const succs: number[][] = blocks.map((b) => getInternalSuccessors(b));
  const preds: number[][] = Array.from({ length: n }, () => []);
  const visited = new Uint8Array(n);
  const postorder: number[] = [];

  const dfs = (u: number): void => {
    visited[u] = 1;
    for (const v of succs[u] ?? []) {
      if (v >= 0 && v < n) {
        preds[v]?.push(u);
        if (visited[v] === 0) dfs(v);
      }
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
    if ((rpoIndex[b] ?? -1) < 0) return false;
    let cur = b;
    while (cur !== a) {
      if (cur === 0) return false;
      const parent = idom[cur] ?? -1;
      if (parent < 0 || parent === cur) return false;
      cur = parent;
    }
    return true;
  };

  return { rpo, rpoIndex, idom, preds, succs, dominates };
}

interface NaturalLoopInfo {
  readonly header: number;
  readonly body: Set<number>;
  parentHeader: number | null;
  readonly childHeaders: number[];
}

interface ReducibleLoopTree {
  readonly dom: DominatorInfo;
  readonly loops: Map<number, NaturalLoopInfo>;
  readonly rootChildHeaders: number[];
}

function analyzeReducibleLoops(blocks: readonly IrBlock[]): ReducibleLoopTree | null {
  const n = blocks.length;
  const dom = computeDominators(blocks);

  // Check reducibility: removing dominating back-edges must leave a pure DAG from entry 0.
  const color = new Uint8Array(n); // 0=white, 1=gray, 2=black
  const checkAcyclicForward = (u: number): boolean => {
    color[u] = 1;
    for (const v of dom.succs[u] ?? []) {
      if (v < 0 || v >= n || dom.dominates(v, u)) continue;
      if (color[v] === 1) return false;
      if (color[v] === 0 && !checkAcyclicForward(v)) return false;
    }
    color[u] = 2;
    return true;
  };
  if (n > 0 && !checkAcyclicForward(0)) {
    return null;
  }

  // Group back-edges by loop header and construct each natural loop body.
  const backEdgeSourcesByHeader = new Map<number, number[]>();
  for (const u of dom.rpo) {
    for (const h of dom.succs[u] ?? []) {
      if (dom.dominates(h, u)) {
        let sources = backEdgeSourcesByHeader.get(h);
        if (!sources) {
          sources = [];
          backEdgeSourcesByHeader.set(h, sources);
        }
        sources.push(u);
      }
    }
  }

  const loops = new Map<number, NaturalLoopInfo>();
  for (const [header, sources] of backEdgeSourcesByHeader) {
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
      for (const p of dom.preds[cur] ?? []) {
        if ((dom.rpoIndex[p] ?? -1) >= 0 && !body.has(p)) {
          body.add(p);
          stack.push(p);
        }
      }
    }
    // Single-entry defensive invariant: header must dominate every block in its natural loop body.
    for (const member of body) {
      if (!dom.dominates(header, member)) {
        return null;
      }
    }
    loops.set(header, { header, body, parentHeader: null, childHeaders: [] });
  }

  const rootChildHeaders: number[] = [];
  for (const loop of loops.values()) {
    let bestParent: NaturalLoopInfo | null = null;
    for (const cand of loops.values()) {
      if (cand.header === loop.header) continue;
      if (cand.body.has(loop.header)) {
        if (!bestParent || cand.body.size < bestParent.body.size) {
          bestParent = cand;
        }
      }
    }
    if (bestParent) {
      loop.parentHeader = bestParent.header;
      bestParent.childHeaders.push(loop.header);
    } else {
      rootChildHeaders.push(loop.header);
    }
  }

  return { dom, loops, rootChildHeaders };
}

interface ScopeDagInfo {
  readonly childOwnExit: ReadonlyMap<number, number | null>;
  readonly childExtraNodes: ReadonlyMap<number, ReadonlySet<number>>;
  readonly directNodes: ReadonlySet<number>;
  readonly topoOrder: readonly number[];
  readonly topoIndex: ReadonlyMap<number, number>;
  readonly dagSuccs: ReadonlyMap<number, readonly number[]>;
  readonly hasScopeExit: ReadonlySet<number>;
  readonly ipdom: ReadonlyMap<number, number | null>;
}

function collectAcyclicPureTail(
  startId: number,
  tree: ReducibleLoopTree,
  forbidBody: ReadonlySet<number>,
  allowedNodes: ReadonlySet<number>,
  continueMap: ReadonlyMap<number, string>,
  breakMap: ReadonlyMap<number, string>,
  maxSize = 24,
): Set<number> | null {
  if (
    continueMap.has(startId) ||
    breakMap.has(startId) ||
    forbidBody.has(startId) ||
    !allowedNodes.has(startId) ||
    tree.loops.has(startId)
  ) {
    return null;
  }
  const tail = new Set<number>([startId]);
  const stack: number[] = [startId];
  while (stack.length > 0) {
    const u = stack.pop();
    if (u === undefined) break;
    for (const v of tree.dom.succs[u] ?? []) {
      if (continueMap.has(v) || breakMap.has(v)) continue;
      if (forbidBody.has(v) || !allowedNodes.has(v) || tree.loops.has(v)) return null;
      if (!tail.has(v)) {
        tail.add(v);
        if (tail.size > maxSize) return null;
        stack.push(v);
      }
    }
  }
  return tail;
}

function setsDisjoint(a: ReadonlySet<number>, b: ReadonlySet<number>): boolean {
  for (const x of a) {
    if (b.has(x)) return false;
  }
  return true;
}

function buildScopeDag(
  blocks: readonly IrBlock[],
  tree: ReducibleLoopTree,
  scopeHeader: number | null,
  extraScopeNodes: ReadonlySet<number>,
  continueMap: ReadonlyMap<number, string>,
  breakMap: ReadonlyMap<number, string>,
): ScopeDagInfo | null {
  const scopeBody: Set<number> =
    scopeHeader === null
      ? new Set(tree.dom.rpo)
      : new Set([...(tree.loops.get(scopeHeader)?.body ?? []), ...extraScopeNodes]);
  const childHeaders =
    scopeHeader === null
      ? tree.rootChildHeaders
      : (tree.loops.get(scopeHeader)?.childHeaders ?? []);

  const childLoopByHeader = new Map<number, NaturalLoopInfo>();
  const directNodes = new Set<number>(scopeBody);
  for (const ch of childHeaders) {
    const chLoop = tree.loops.get(ch);
    if (!chLoop) continue;
    childLoopByHeader.set(ch, chLoop);
    for (const member of chLoop.body) {
      if (member !== ch) directNodes.delete(member);
    }
  }

  // Check if any node outside `chLoop` in `directNodes` jumps into `tailSet`.
  const hasExternalIncoming = (tailSet: ReadonlySet<number>, selfCh: number): boolean => {
    for (const u of directNodes) {
      if (u === selfCh || tailSet.has(u)) continue;
      const chLoop = childLoopByHeader.get(u);
      const srcs = chLoop ? chLoop.body : [u];
      for (const s of srcs) {
        for (const v of tree.dom.succs[s] ?? []) {
          if (tailSet.has(v)) return true;
        }
      }
    }
    return false;
  };

  const childOwnExit = new Map<number, number | null>();
  const childExtraNodes = new Map<number, ReadonlySet<number>>();
  const childHasOuterExit = new Set<number>();
  for (const [ch, chLoop] of childLoopByHeader) {
    const unresolvedExits = new Set<number>();
    let hasOuter = false;
    for (const u of chLoop.body) {
      const block = blocks[u];
      if (block && hasExternalExitTerm(block)) {
        hasOuter = true;
      }
      for (const v of tree.dom.succs[u] ?? []) {
        if (chLoop.body.has(v)) continue;
        if (continueMap.has(v) || breakMap.has(v)) {
          hasOuter = true;
        } else {
          unresolvedExits.add(v);
        }
      }
    }

    if (unresolvedExits.size <= 1) {
      const ownExit = unresolvedExits.values().next().value ?? null;
      if (ownExit !== null && !directNodes.has(ownExit)) {
        return null;
      }
      childOwnExit.set(ch, ownExit);
      childExtraNodes.set(ch, new Set());
      if (hasOuter) childHasOuterExit.add(ch);
      continue;
    }

    // Multiple exits from `ch`: inline pure loop-free exit tails inside `ch` so at most 1
    // post-loop continuation remains as `Break`.
    const tails = new Map<number, Set<number> | null>();
    const nonPure: number[] = [];
    for (const exitId of unresolvedExits) {
      const t = collectAcyclicPureTail(
        exitId,
        tree,
        chLoop.body,
        directNodes,
        continueMap,
        breakMap,
      );
      // Only absorb an exit tail into `ch` if no node outside `ch` jumps into it.
      if (t !== null && !hasExternalIncoming(t, ch)) {
        tails.set(exitId, t);
      } else {
        tails.set(exitId, null);
        nonPure.push(exitId);
      }
    }

    let ownExit: number | null = null;
    if (nonPure.length > 1) {
      return null;
    }
    if (nonPure.length === 1) {
      ownExit = nonPure[0] ?? null;
      if (ownExit === null || !directNodes.has(ownExit)) return null;
      const ownReach = collectAcyclicPureTail(
        ownExit,
        tree,
        chLoop.body,
        directNodes,
        continueMap,
        breakMap,
        64,
      );
      for (const [exitId, t] of tails) {
        if (exitId === ownExit || !t) continue;
        if (t.has(ownExit) || (ownReach && !setsDisjoint(ownReach, t))) {
          return null;
        }
      }
    }

    const extra = new Set<number>();
    for (const [exitId, t] of tails) {
      if (exitId === ownExit || !t) continue;
      for (const nodeId of t) {
        if (extra.size >= 32) return null;
        extra.add(nodeId);
      }
    }
    for (const nodeId of extra) {
      directNodes.delete(nodeId);
    }
    childOwnExit.set(ch, ownExit);
    childExtraNodes.set(ch, extra);
    if (hasOuter || extra.size > 0) {
      childHasOuterExit.add(ch);
    }
  }

  const dagSuccs = new Map<number, number[]>();
  const inDegree = new Map<number, number>();
  const hasScopeExit = new Set<number>();
  for (const u of directNodes) {
    dagSuccs.set(u, []);
    inDegree.set(u, 0);
  }

  const addDagEdge = (u: number, v: number): void => {
    const list = dagSuccs.get(u);
    if (!list || list.includes(v)) return;
    list.push(v);
    inDegree.set(v, (inDegree.get(v) ?? 0) + 1);
  };

  for (const u of directNodes) {
    const chLoop = childLoopByHeader.get(u);
    if (chLoop) {
      if (childHasOuterExit.has(u)) {
        hasScopeExit.add(u);
      }
      const ownExit = childOwnExit.get(u) ?? null;
      if (ownExit !== null) {
        if (continueMap.has(ownExit) || breakMap.has(ownExit)) {
          hasScopeExit.add(u);
        } else if (directNodes.has(ownExit)) {
          addDagEdge(u, ownExit);
        } else {
          hasScopeExit.add(u);
        }
      }
      continue;
    }

    const block = blocks[u];
    if (!block || hasExternalExitTerm(block)) {
      hasScopeExit.add(u);
    }
    for (const v of tree.dom.succs[u] ?? []) {
      if (continueMap.has(v) || breakMap.has(v)) {
        hasScopeExit.add(u);
      } else if (directNodes.has(v)) {
        addDagEdge(u, v);
      } else {
        hasScopeExit.add(u);
      }
    }
  }

  const topoOrder: number[] = [];
  const queue: number[] = [];
  for (const [u, deg] of inDegree) {
    if (deg === 0) queue.push(u);
  }
  let qHead = 0;
  while (qHead < queue.length) {
    const u = queue[qHead++];
    if (u === undefined) break;
    topoOrder.push(u);
    for (const v of dagSuccs.get(u) ?? []) {
      const nextDeg = (inDegree.get(v) ?? 0) - 1;
      inDegree.set(v, nextDeg);
      if (nextDeg === 0) queue.push(v);
    }
  }
  if (topoOrder.length !== directNodes.size) {
    return null;
  }

  const topoIndex = new Map<number, number>();
  for (let i = 0; i < topoOrder.length; i++) {
    const id = topoOrder[i];
    if (id !== undefined) topoIndex.set(id, i);
  }

  const ipdom = new Map<number, number | null>();
  const pIdx = (id: number | null): number =>
    id === null ? Number.POSITIVE_INFINITY : (topoIndex.get(id) ?? Number.POSITIVE_INFINITY);

  const intersectPostDom = (a: number | null, b: number | null): number | null => {
    let finger1 = a;
    let finger2 = b;
    while (finger1 !== finger2) {
      while (pIdx(finger1) < pIdx(finger2)) {
        finger1 = finger1 === null ? null : (ipdom.get(finger1) ?? null);
      }
      while (pIdx(finger2) < pIdx(finger1)) {
        finger2 = finger2 === null ? null : (ipdom.get(finger2) ?? null);
      }
    }
    return finger1;
  };

  for (let i = topoOrder.length - 1; i >= 0; i--) {
    const u = topoOrder[i];
    if (u === undefined) continue;
    const succs = dagSuccs.get(u) ?? [];
    if (hasScopeExit.has(u) || succs.length === 0) {
      ipdom.set(u, null);
      continue;
    }
    let acc: number | null = succs[0] ?? null;
    for (let j = 1; j < succs.length; j++) {
      acc = intersectPostDom(acc, succs[j] ?? null);
      if (acc === null) break;
    }
    ipdom.set(u, acc);
  }

  return {
    childOwnExit,
    childExtraNodes,
    directNodes,
    topoOrder,
    topoIndex,
    dagSuccs,
    hasScopeExit,
    ipdom,
  };
}

function reachableWithinStop(
  dag: ScopeDagInfo,
  startId: number,
  stopAtId: number | null,
): Set<number> {
  const visited = new Set<number>();
  if (startId === stopAtId || !dag.directNodes.has(startId)) return visited;
  const stack: number[] = [startId];
  visited.add(startId);
  while (stack.length > 0) {
    const u = stack.pop();
    if (u === undefined) break;
    for (const v of dag.dagSuccs.get(u) ?? []) {
      if (v !== stopAtId && !visited.has(v)) {
        visited.add(v);
        stack.push(v);
      }
    }
  }
  return visited;
}

function reachableWithout(
  dag: ScopeDagInfo,
  startId: number,
  forbidId: number,
  stopAtId: number | null,
): Set<number> {
  const visited = new Set<number>();
  if (startId === forbidId || !dag.directNodes.has(startId)) return visited;
  visited.add(startId);
  if (startId === stopAtId) return visited;
  const stack: number[] = [startId];
  while (stack.length > 0) {
    const u = stack.pop();
    if (u === undefined) break;
    for (const v of dag.dagSuccs.get(u) ?? []) {
      if (v === forbidId || visited.has(v)) continue;
      visited.add(v);
      if (v !== stopAtId) {
        stack.push(v);
      }
    }
  }
  return visited;
}

function findBranchMerge(
  dag: ScopeDagInfo,
  blockId: number,
  trueBlock: number,
  falseBlock: number,
  stopAtId: number | null,
): number | null {
  if (
    trueBlock === stopAtId ||
    falseBlock === stopAtId ||
    !dag.directNodes.has(trueBlock) ||
    !dag.directNodes.has(falseBlock)
  ) {
    return null;
  }

  // 1. Standard immediate post-dominator when within current branch stop.
  const p = dag.ipdom.get(blockId) ?? null;
  if (p !== null && p !== stopAtId) {
    if (
      stopAtId === null ||
      (!reachableWithout(dag, trueBlock, p, stopAtId).has(stopAtId) &&
        !reachableWithout(dag, falseBlock, p, stopAtId).has(stopAtId))
    ) {
      return p;
    }
  }

  // 2. Early-exit zero-bypass merge: pick earliest common node before `stopAtId` with no bypass.
  const reachT = reachableWithinStop(dag, trueBlock, stopAtId);
  const reachF = reachableWithinStop(dag, falseBlock, stopAtId);
  const common: number[] = [];
  for (const id of reachT) {
    if (reachF.has(id)) common.push(id);
  }
  if (common.length === 0) return null;

  common.sort((a, b) => (dag.topoIndex.get(a) ?? 0) - (dag.topoIndex.get(b) ?? 0));
  for (const m of common) {
    const beforeT = reachableWithout(dag, trueBlock, m, stopAtId);
    const beforeF = reachableWithout(dag, falseBlock, m, stopAtId);
    if (stopAtId !== null && (beforeT.has(stopAtId) || beforeF.has(stopAtId))) {
      continue;
    }
    const afterM = reachableWithinStop(dag, m, stopAtId);
    afterM.delete(m);
    let bypassed = false;
    for (const x of afterM) {
      if (beforeT.has(x) || beforeF.has(x)) {
        bypassed = true;
        break;
      }
    }
    if (!bypassed) {
      return m;
    }
  }
  return null;
}

function tryStructureReducible(
  blocks: readonly IrBlock[],
): { readonly body: StructuredNode; readonly hasLoop: boolean } | null {
  const tree = analyzeReducibleLoops(blocks);
  if (!tree) return null;

  let nextLabelId = 0;
  const steps = { count: Math.max(64, blocks.length * 4) };

  const structureScope = (
    startId: number,
    scopeHeader: number | null,
    extraScopeNodes: ReadonlySet<number>,
    curLoopLabel: string | null,
    continueMap: ReadonlyMap<number, string>,
    breakMap: ReadonlyMap<number, string>,
  ): StructuredNode | null => {
    const dag = buildScopeDag(blocks, tree, scopeHeader, extraScopeNodes, continueMap, breakMap);
    if (!dag) return null;

    const active = new Set<number>();

    const buildEdge = (
      fromBlock: IrBlock,
      targetId: number,
      stopAtId: number | null,
    ): StructuredNode | null => {
      const contLabel = continueMap.get(targetId);
      if (contLabel !== undefined) {
        const coldExit = makeColdExit(fromBlock);
        const resumePc = blocks[targetId]?.startPc ?? 0;
        return {
          kind: 'Seq',
          nodes: [
            { kind: 'Safepoint', resumePc, ...(coldExit ? { coldExit } : {}) },
            { kind: 'Br', label: contLabel },
          ],
        };
      }
      const brkLabel = breakMap.get(targetId);
      if (brkLabel !== undefined) {
        return { kind: 'Break', label: brkLabel };
      }
      if (targetId === stopAtId) {
        return { kind: 'Seq', nodes: [] };
      }
      return buildNode(targetId, stopAtId);
    };

    const buildNode = (blockId: number, stopAtId: number | null): StructuredNode | null => {
      if (blockId === stopAtId) {
        return { kind: 'Seq', nodes: [] };
      }
      if (active.has(blockId) || steps.count <= 0) {
        return null;
      }

      // If `blockId` is a child loop header (not currently inside itself), structure it recursively.
      if (blockId !== scopeHeader && dag.childOwnExit.has(blockId)) {
        const childLabel = `L${nextLabelId++}`;
        const ownExit = dag.childOwnExit.get(blockId) ?? null;
        const extra = dag.childExtraNodes.get(blockId) ?? new Set<number>();
        const childCont = new Map(continueMap);
        childCont.set(blockId, childLabel);
        const childBrk = new Map(breakMap);
        if (ownExit !== null) {
          childBrk.set(ownExit, childLabel);
        }

        const innerBody = structureScope(blockId, blockId, extra, childLabel, childCont, childBrk);
        if (!innerBody) return null;
        const loopNode: StructuredNode = { kind: 'Loop', label: childLabel, body: innerBody };

        if (ownExit === null || ownExit === stopAtId) {
          return loopNode;
        }
        const cont = buildNode(ownExit, stopAtId);
        if (!cont) return null;
        return isEmptyNode(cont) ? loopNode : { kind: 'Seq', nodes: [loopNode, cont] };
      }

      const block = blocks[blockId];
      if (!block) return null;

      steps.count--;
      active.add(blockId);

      const coldExit = makeColdExit(block);
      const term = block.term;
      let out: StructuredNode | null = null;

      switch (term.kind) {
        case 'Exit':
          out = {
            kind: 'Seq',
            nodes: [
              makeOpsNode(block),
              { kind: 'Exit', target: term.target, ...(coldExit ? { coldExit } : {}) },
            ],
          };
          break;
        case 'ExitCond':
          out = {
            kind: 'Seq',
            nodes: [
              makeOpsNode(block),
              {
                kind: 'ExitCond',
                condVal: term.condVal,
                cond: term.cond,
                trueTarget: term.trueTarget,
                falseTarget: term.falseTarget,
                ...(coldExit ? { coldExit } : {}),
              },
            ],
          };
          break;
        case 'Jump': {
          const cont = buildEdge(block, term.targetBlock, stopAtId);
          if (cont) {
            out = isEmptyNode(cont)
              ? makeOpsNode(block)
              : { kind: 'Seq', nodes: [makeOpsNode(block), cont] };
          }
          break;
        }
        case 'BranchExit': {
          if (
            scopeHeader !== null &&
            curLoopLabel !== null &&
            term.internalBlock === scopeHeader &&
            stopAtId === null
          ) {
            const exitCond = term.internalOnTrue ? invertCond(term.cond) : term.cond;
            out = {
              kind: 'Seq',
              nodes: [
                makeOpsNode(block),
                {
                  kind: 'If',
                  condVal: term.condVal,
                  cond: exitCond,
                  thenBranch: {
                    kind: 'Exit',
                    target: term.exitTarget,
                    ...(coldExit ? { coldExit } : {}),
                  },
                  elseBranch: null,
                },
                {
                  kind: 'Safepoint',
                  resumePc: blocks[scopeHeader]?.startPc ?? 0,
                  ...(coldExit ? { coldExit } : {}),
                },
                { kind: 'Br', label: curLoopLabel },
              ],
            };
            break;
          }
          const internalNode = buildEdge(block, term.internalBlock, stopAtId);
          if (internalNode) {
            const cond = term.internalOnTrue ? term.cond : invertCond(term.cond);
            out = {
              kind: 'Seq',
              nodes: [
                makeOpsNode(block),
                {
                  kind: 'If',
                  condVal: term.condVal,
                  cond,
                  thenBranch: internalNode,
                  elseBranch: {
                    kind: 'Exit',
                    target: term.exitTarget,
                    ...(coldExit ? { coldExit } : {}),
                  },
                },
              ],
            };
          }
          break;
        }
        case 'Branch': {
          const mergeId = findBranchMerge(dag, blockId, term.trueBlock, term.falseBlock, stopAtId);
          if (
            mergeId === null &&
            stopAtId === null &&
            scopeHeader !== null &&
            curLoopLabel !== null
          ) {
            if (term.trueBlock === scopeHeader && term.falseBlock !== scopeHeader) {
              const exitBranch = buildEdge(block, term.falseBlock, null);
              if (exitBranch) {
                out = {
                  kind: 'Seq',
                  nodes: [
                    makeOpsNode(block),
                    {
                      kind: 'If',
                      condVal: term.condVal,
                      cond: invertCond(term.cond),
                      thenBranch: exitBranch,
                      elseBranch: null,
                    },
                    {
                      kind: 'Safepoint',
                      resumePc: blocks[scopeHeader]?.startPc ?? 0,
                      ...(coldExit ? { coldExit } : {}),
                    },
                    { kind: 'Br', label: curLoopLabel },
                  ],
                };
              }
              break;
            }
            if (term.falseBlock === scopeHeader && term.trueBlock !== scopeHeader) {
              const exitBranch = buildEdge(block, term.trueBlock, null);
              if (exitBranch) {
                out = {
                  kind: 'Seq',
                  nodes: [
                    makeOpsNode(block),
                    {
                      kind: 'If',
                      condVal: term.condVal,
                      cond: term.cond,
                      thenBranch: exitBranch,
                      elseBranch: null,
                    },
                    {
                      kind: 'Safepoint',
                      resumePc: blocks[scopeHeader]?.startPc ?? 0,
                      ...(coldExit ? { coldExit } : {}),
                    },
                    { kind: 'Br', label: curLoopLabel },
                  ],
                };
              }
              break;
            }
          }

          const branchStop = mergeId ?? stopAtId;
          const thenNode = buildEdge(block, term.trueBlock, branchStop);
          const elseNode = buildEdge(block, term.falseBlock, branchStop);
          if (thenNode && elseNode) {
            const nodes: StructuredNode[] = [makeOpsNode(block)];
            const thenEmpty = isEmptyNode(thenNode);
            const elseEmpty = isEmptyNode(elseNode);
            if (!thenEmpty && !elseEmpty) {
              nodes.push({
                kind: 'If',
                condVal: term.condVal,
                cond: term.cond,
                thenBranch: thenNode,
                elseBranch: elseNode,
              });
            } else if (!thenEmpty) {
              nodes.push({
                kind: 'If',
                condVal: term.condVal,
                cond: term.cond,
                thenBranch: thenNode,
                elseBranch: null,
              });
            } else if (!elseEmpty) {
              nodes.push({
                kind: 'If',
                condVal: term.condVal,
                cond: invertCond(term.cond),
                thenBranch: elseNode,
                elseBranch: null,
              });
            }
            if (mergeId !== null && mergeId !== stopAtId) {
              const tail = buildNode(mergeId, stopAtId);
              if (!tail) {
                active.delete(blockId);
                return null;
              }
              if (!isEmptyNode(tail)) nodes.push(tail);
            }
            out = { kind: 'Seq', nodes };
          }
          break;
        }
        case 'PicSwitch': {
          const builtCases: { readonly targetPc: number; readonly branch: StructuredNode }[] = [];
          let allOk = true;
          for (const c of term.cases) {
            if (c.internalBlock === null) {
              builtCases.push({
                targetPc: c.targetPc,
                branch: {
                  kind: 'Exit',
                  target: { kind: 'Direct', nextPc: c.targetPc },
                  ...(coldExit ? { coldExit } : {}),
                },
              });
            } else {
              const branch = buildEdge(block, c.internalBlock, stopAtId);
              if (!branch) {
                allOk = false;
                break;
              }
              builtCases.push({ targetPc: c.targetPc, branch });
            }
          }
          if (allOk) {
            out = {
              kind: 'Seq',
              nodes: [
                makeOpsNode(block),
                {
                  kind: 'SwitchPc',
                  targetVal: term.targetVal,
                  cases: builtCases,
                  fallbackBranch: {
                    kind: 'Exit',
                    target: term.fallbackTarget,
                    ...(coldExit ? { coldExit } : {}),
                  },
                },
              ],
            };
          }
          break;
        }
      }

      active.delete(blockId);
      return out;
    };

    return buildNode(startId, null);
  };

  const body = structureScope(0, null, new Set(), null, new Map(), new Map());
  if (!body) return null;
  return { body, hasLoop: nextLabelId > 0 };
}

function buildDispatchTransition(
  blocks: readonly IrBlock[],
  fromBlock: IrBlock,
  targetBlockId: number,
  loopLabel: string,
): StructuredNode {
  const isBackEdge = targetBlockId <= fromBlock.id;
  const targetStartPc = blocks[targetBlockId]?.startPc ?? 0;
  const coldExit = makeColdExit(fromBlock);
  const nodes: StructuredNode[] = [];
  if (isBackEdge) {
    nodes.push({ kind: 'Safepoint', resumePc: targetStartPc, ...(coldExit ? { coldExit } : {}) });
  }
  nodes.push({ kind: 'SetDispatch', targetBlock: targetBlockId }, { kind: 'Br', label: loopLabel });
  return { kind: 'Seq', nodes };
}

function buildDispatchCaseBody(
  blocks: readonly IrBlock[],
  block: IrBlock,
  loopLabel: string,
): StructuredNode {
  const opsNode: StructuredNode = makeOpsNode(block);
  const coldExit = makeColdExit(block);
  const term: IrTerm = block.term;

  switch (term.kind) {
    case 'Jump':
      return {
        kind: 'Seq',
        nodes: [opsNode, buildDispatchTransition(blocks, block, term.targetBlock, loopLabel)],
      };
    case 'Exit':
      return {
        kind: 'Seq',
        nodes: [opsNode, { kind: 'Exit', target: term.target, ...(coldExit ? { coldExit } : {}) }],
      };
    case 'ExitCond':
      return {
        kind: 'Seq',
        nodes: [
          opsNode,
          {
            kind: 'ExitCond',
            condVal: term.condVal,
            cond: term.cond,
            trueTarget: term.trueTarget,
            falseTarget: term.falseTarget,
            ...(coldExit ? { coldExit } : {}),
          },
        ],
      };
    case 'Branch':
      return {
        kind: 'Seq',
        nodes: [
          opsNode,
          {
            kind: 'If',
            condVal: term.condVal,
            cond: term.cond,
            thenBranch: buildDispatchTransition(blocks, block, term.trueBlock, loopLabel),
            elseBranch: buildDispatchTransition(blocks, block, term.falseBlock, loopLabel),
          },
        ],
      };
    case 'BranchExit': {
      const cond = term.internalOnTrue ? term.cond : invertCond(term.cond);
      return {
        kind: 'Seq',
        nodes: [
          opsNode,
          {
            kind: 'If',
            condVal: term.condVal,
            cond,
            thenBranch: buildDispatchTransition(blocks, block, term.internalBlock, loopLabel),
            elseBranch: {
              kind: 'Exit',
              target: term.exitTarget,
              ...(coldExit ? { coldExit } : {}),
            },
          },
        ],
      };
    }
    case 'PicSwitch': {
      return {
        kind: 'Seq',
        nodes: [
          opsNode,
          {
            kind: 'SwitchPc',
            targetVal: term.targetVal,
            cases: term.cases.map((c) => ({
              targetPc: c.targetPc,
              branch:
                c.internalBlock !== null
                  ? buildDispatchTransition(blocks, block, c.internalBlock, loopLabel)
                  : {
                      kind: 'Exit',
                      target: { kind: 'Direct', nextPc: c.targetPc },
                      ...(coldExit ? { coldExit } : {}),
                    },
            })),
            fallbackBranch: {
              kind: 'Exit',
              target: term.fallbackTarget,
              ...(coldExit ? { coldExit } : {}),
            },
          },
        ],
      };
    }
  }
}

/** Runtime guard descriptor wrapping a specialized `StructuredRegion`. */
export type GuardSpec = GuardCheck;

/**
 * Combines a specialized `fast` structured region with an unoptimized `fallback`
 * structured region under a unified `Guard` node so `fallback` is emitted once.
 */
export function wrapGuardedRegion(
  guards: readonly GuardSpec[],
  fast: StructuredRegion,
  fallback: StructuredRegion,
  hoistLoopGuards = false,
): StructuredRegion {
  if (guards.length === 0) {
    return fast;
  }

  const guardNeedsA = guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.A);
  const guardNeedsD = guards.some((g) => g.kind === 'RegEq' && g.slot === LocalSlot.D);
  const writesA = fast.writesA || fallback.writesA;
  const writesD = fast.writesD || fallback.writesD;
  const needsEntryA =
    guardNeedsA ||
    fast.needsEntryA ||
    fallback.needsEntryA ||
    (writesA && (!fast.writesA || !fallback.writesA));
  const needsEntryD =
    guardNeedsD ||
    fast.needsEntryD ||
    fallback.needsEntryD ||
    (writesD && (!fast.writesD || !fallback.writesD));
  const hasLoop = fast.hasLoop || fallback.hasLoop;

  const coveredSet = new Set<number>();
  const coveredPcs: number[] = [];
  for (const pc of fast.coveredPcs) {
    if (!coveredSet.has(pc)) {
      coveredSet.add(pc);
      coveredPcs.push(pc);
    }
  }
  for (const pc of fallback.coveredPcs) {
    if (!coveredSet.has(pc)) {
      coveredSet.add(pc);
      coveredPcs.push(pc);
    }
  }

  let body: StructuredNode;
  if (
    !hoistLoopGuards &&
    fast.body.kind === 'Loop' &&
    (fallback.body.kind === 'Loop' || (!fallback.hasLoop && fallback.body.kind !== 'DispatchLoop'))
  ) {
    const fallbackInner = fallback.body.kind === 'Loop' ? fallback.body.body : fallback.body;
    body = {
      kind: 'Loop',
      label: fast.body.label,
      body: {
        kind: 'Guard',
        checks: guards,
        fastBranch: fast.body.body,
        fallbackBranch: fallbackInner,
      },
    };
  } else {
    body = {
      kind: 'Guard',
      checks: guards,
      fastBranch: fast.body,
      fallbackBranch: fallback.body,
    };
  }

  return {
    entryPc: fast.entryPc,
    body,
    needsEntryA,
    needsEntryD,
    writesA,
    writesD,
    hasLoop,
    coveredPcs,
  };
}

/**
 * Lowers an optimized SSA `IrRegion` into a `StructuredRegion` suitable for
 * JavaScript or WebAssembly emission.
 */
export function structureRegion(region: IrRegion): StructuredRegion {
  const writesA = checkSlotWrite(region, LocalSlot.A);
  const writesD = checkSlotWrite(region, LocalSlot.D);
  const needsEntryA = checkEntrySlotNeed(region, LocalSlot.A, writesA);
  const needsEntryD = checkEntrySlotNeed(region, LocalSlot.D, writesD);
  const coveredPcs = collectCoveredPcs(region);

  const finish = (body: StructuredNode, hasLoop: boolean): StructuredRegion => ({
    entryPc: region.entryPc,
    body,
    needsEntryA,
    needsEntryD,
    writesA,
    writesD,
    hasLoop,
    coveredPcs,
  });

  if (region.blocks.length === 1) {
    const b0 = region.blocks[0];
    if (!b0) {
      return {
        entryPc: region.entryPc,
        body: { kind: 'Exit', target: { kind: 'Direct', nextPc: region.entryPc } },
        needsEntryA: true,
        needsEntryD: true,
        writesA: false,
        writesD: false,
        hasLoop: false,
        coveredPcs,
      };
    }

    const coldExit = makeColdExit(b0);
    const t = b0.term;
    if (t.kind === 'Exit') {
      return finish(
        {
          kind: 'Seq',
          nodes: [
            makeOpsNode(b0),
            { kind: 'Exit', target: t.target, ...(coldExit ? { coldExit } : {}) },
          ],
        },
        false,
      );
    }

    if (t.kind === 'ExitCond') {
      return finish(
        {
          kind: 'Seq',
          nodes: [
            makeOpsNode(b0),
            {
              kind: 'ExitCond',
              condVal: t.condVal,
              cond: t.cond,
              trueTarget: t.trueTarget,
              falseTarget: t.falseTarget,
              ...(coldExit ? { coldExit } : {}),
            },
          ],
        },
        false,
      );
    }

    if (
      (t.kind === 'Jump' && t.targetBlock === 0) ||
      (t.kind === 'Branch' && t.trueBlock === 0 && t.falseBlock === 0)
    ) {
      return finish(
        {
          kind: 'Loop',
          label: 'L0',
          body: {
            kind: 'Seq',
            nodes: [
              makeOpsNode(b0),
              { kind: 'Safepoint', resumePc: b0.startPc, ...(coldExit ? { coldExit } : {}) },
            ],
          },
        },
        true,
      );
    }

    if (t.kind === 'BranchExit' && t.internalBlock === 0) {
      const exitCond = t.internalOnTrue ? invertCond(t.cond) : t.cond;
      return finish(
        {
          kind: 'Loop',
          label: 'L0',
          body: {
            kind: 'Seq',
            nodes: [
              makeOpsNode(b0),
              {
                kind: 'If',
                condVal: t.condVal,
                cond: exitCond,
                thenBranch: {
                  kind: 'Exit',
                  target: t.exitTarget,
                  ...(coldExit ? { coldExit } : {}),
                },
                elseBranch: null,
              },
              { kind: 'Safepoint', resumePc: b0.startPc, ...(coldExit ? { coldExit } : {}) },
            ],
          },
        },
        true,
      );
    }
    if (t.kind === 'PicSwitch') {
      const hasSelfLoop = t.cases.some((c) => c.internalBlock === 0);
      const switchNode: StructuredNode = {
        kind: 'SwitchPc',
        targetVal: t.targetVal,
        cases: t.cases.map((c) => ({
          targetPc: c.targetPc,
          branch:
            c.internalBlock === 0
              ? {
                  kind: 'Seq',
                  nodes: [
                    { kind: 'Safepoint', resumePc: b0.startPc, ...(coldExit ? { coldExit } : {}) },
                    { kind: 'Br', label: 'L0' },
                  ],
                }
              : {
                  kind: 'Exit',
                  target: { kind: 'Direct', nextPc: c.targetPc },
                  ...(coldExit ? { coldExit } : {}),
                },
        })),
        fallbackBranch: {
          kind: 'Exit',
          target: t.fallbackTarget,
          ...(coldExit ? { coldExit } : {}),
        },
      };
      const body: StructuredNode = {
        kind: 'Seq',
        nodes: [makeOpsNode(b0), switchNode],
      };
      return hasSelfLoop ? finish({ kind: 'Loop', label: 'L0', body }, true) : finish(body, false);
    }
  }

  const structured = tryStructureReducible(region.blocks);
  if (structured) {
    return finish(structured.body, structured.hasLoop);
  }

  // General structured loop dispatcher for multi-block loops and complex CFGs.
  const cases = region.blocks.map((b) => ({
    blockId: b.id,
    body: buildDispatchCaseBody(region.blocks, b, 'L0'),
  }));

  return finish(
    {
      kind: 'DispatchLoop',
      label: 'L0',
      cases,
    },
    true,
  );
}
