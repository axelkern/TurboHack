/**
 * Purpose: Whole-ROM static analyzer performing basic-block discovery, CFG construction,
 * bit-level A/D register liveness, Cooper-Harvey-Kennedy dominators, natural loop detection,
 * and bounded region planning (including dynamic mid-block suffix entries).
 * Public API: analyzeRom(), planRegionAt(), resolveEffectiveMaxAcyclicBlocks(), BasicBlock, NaturalLoop, RegionPlan, RomStaticAnalysis.
 * Usage: const analysis = analyzeRom(rom, romLength); const plan = planRegionAt(rom, analysis, pc);
 */

import {
  HACK_COMP_FIELD_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_A,
  HACK_DEST_D,
  HACK_DEST_M,
  HACK_INSTR_C_BIT,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_MASK,
  HACK_MAX_ROM_WORDS,
  HACK_RAM_SIZE,
  isARead,
  isDRead,
  toSigned16,
} from '../../platforms/hack/isa.js';

import type { BranchlessSelectScope } from '../structurer/branchlessSelect.js';

export const MAX_BLOCK_INSTRS = 128;
export const MAX_LOOP_REGION_BLOCKS = 24;
export const MAX_LOOP_REGION_INSTRS = 256;
export const MAX_ACYCLIC_REGION_BLOCKS = 8;
export const MAX_ACYCLIC_REGION_INSTRS = 128;
export const ADAPTIVE_DENSE_MAX_ACYCLIC_BLOCKS = 64;
export const ADAPTIVE_DENSE_MAX_AVG_BLOCK_INSTRS = 6;
export const ADAPTIVE_DENSE_MAX_STATIC_BLOCKS = 6000;
export const NO_CONST_A = 0x7fffffff;
export const NO_CONST_D = NO_CONST_A;

/** Static basic block within a Hack ROM. */
export interface BasicBlock {
  readonly id: number;
  readonly startPc: number;
  readonly endPc: number;
  readonly succDirect: number[];
  readonly preds: number[];
  hasIndirectExit: boolean;
  hasOutOfRomExit: boolean;
  liveInA: boolean;
  liveInD: boolean;
  liveOutA: boolean;
  liveOutD: boolean;
}

/** Natural loop identified by back-edge(s) targeting `headerId`. */
export interface NaturalLoop {
  readonly headerId: number;
  readonly blockIds: ReadonlySet<number>;
  readonly backEdgeSources: ReadonlySet<number>;
}

/** Local block descriptor inside a compiled region. */
export interface RegionBlockSpec {
  readonly id: number;
  readonly startPc: number;
  readonly endPc: number;
  readonly staticBlockId: number | null;
}

/** Configurable region planning, inlining, and fusion heuristics. */
export interface RegionPlanOptions {
  readonly maxAcyclicBlocks: number;
  readonly maxAcyclicInstrs: number;
  readonly maxContinuationHops: number;
  readonly smallHelperMaxInstrs: number;
  readonly highFanInThreshold: number;
  readonly enableLinearFusion: boolean;
  readonly enableGuardedPointerSsa: boolean;
  readonly enableGuardedTracing: boolean;
  readonly enableIndirectLoopClosing: boolean;
  readonly enableAdaptiveAcyclicBlocks?: boolean;
  readonly branchlessSelectScope?: BranchlessSelectScope;
}

/** Balanced defaults empirically tuned across all benchmarked ROMs for high throughput and fast compilation. */
export const DEFAULT_REGION_PLAN_OPTIONS: RegionPlanOptions = {
  maxAcyclicBlocks: 32,
  maxAcyclicInstrs: 256,
  maxContinuationHops: 10,
  smallHelperMaxInstrs: 64,
  highFanInThreshold: 6,
  enableLinearFusion: true,
  enableGuardedPointerSsa: true,
  enableGuardedTracing: true,
  enableIndirectLoopClosing: true,
  enableAdaptiveAcyclicBlocks: true,
  branchlessSelectScope: 'all',
};

/** Bounded CFG region selected for SSA lifting and recompilation. */
export interface RegionPlan {
  readonly entryPc: number;
  readonly blocks: readonly RegionBlockSpec[];
  readonly pcToLocalBlock: ReadonlyMap<number, number>;
  readonly isLoopRegion: boolean;
  readonly loopHeaderLocalId: number | null;
  readonly wasCapped?: boolean;
}

/** Whole-ROM static analysis artifacts cached per loaded ROM. */
export interface RomStaticAnalysis {
  readonly romLength: number;
  readonly blocks: readonly BasicBlock[];
  readonly pcToBlockId: Int32Array;
  readonly idom: Int32Array;
  readonly loopsByHeader: ReadonlyMap<number, NaturalLoop>;
  readonly liveInA: Uint8Array;
  readonly liveInD: Uint8Array;
  readonly killsA: Uint8Array;
  readonly killsD: Uint8Array;
  readonly entryConstA: Int32Array;
  readonly entryConstD: Int32Array;
  readonly dominantIndirectExitA: number | null;
  readonly dominantIndirectExitDByRamAddr: ReadonlyMap<number, number>;
  readonly priorityEntryPcs: readonly number[];
}

function stepConstA(instr: number, prevConstA: number | null): number | null {
  if ((instr & HACK_INSTR_C_BIT) === 0) {
    return instr;
  }
  if ((instr & HACK_DEST_A) === 0) {
    return prevConstA;
  }
  const compField = (instr >>> HACK_COMP_SHIFT) & HACK_COMP_FIELD_MASK;
  switch (compField) {
    case 0b0101010:
      return 0;
    case 0b0111111:
      return 1;
    case 0b0111010:
      return -1;
    case 0b0110000:
      return prevConstA;
    case 0b0110111:
      return prevConstA !== null ? toSigned16(prevConstA + 1) : null;
    case 0b0110010:
      return prevConstA !== null ? toSigned16(prevConstA - 1) : null;
    default:
      return null;
  }
}

function evalPureComp(
  instr: number,
  prevConstD: number | null,
  prevConstA: number | null,
): number | null {
  if ((instr & HACK_INSTR_MEM_READ_BIT) !== 0) {
    return null;
  }
  const comp = (instr >>> 6) & 0x3f;
  switch (comp) {
    case 0x2a:
      return 0;
    case 0x3f:
      return 1;
    case 0x3a:
      return -1;
    case 0x0c:
      return prevConstD;
    case 0x30:
      return prevConstA;
    case 0x0d:
      return prevConstD !== null ? toSigned16(~prevConstD) : null;
    case 0x31:
      return prevConstA !== null ? toSigned16(~prevConstA) : null;
    case 0x0f:
      return prevConstD !== null ? toSigned16(-prevConstD) : null;
    case 0x33:
      return prevConstA !== null ? toSigned16(-prevConstA) : null;
    case 0x1f:
      return prevConstD !== null ? toSigned16(prevConstD + 1) : null;
    case 0x37:
      return prevConstA !== null ? toSigned16(prevConstA + 1) : null;
    case 0x0e:
      return prevConstD !== null ? toSigned16(prevConstD - 1) : null;
    case 0x32:
      return prevConstA !== null ? toSigned16(prevConstA - 1) : null;
    case 0x02:
      return prevConstD !== null && prevConstA !== null
        ? toSigned16(prevConstD + prevConstA)
        : null;
    case 0x13:
      return prevConstD !== null && prevConstA !== null
        ? toSigned16(prevConstD - prevConstA)
        : null;
    case 0x07:
      return prevConstD !== null && prevConstA !== null
        ? toSigned16(prevConstA - prevConstD)
        : null;
    case 0x00:
      return prevConstD !== null && prevConstA !== null
        ? toSigned16(prevConstD & prevConstA)
        : null;
    case 0x15:
      return prevConstD !== null && prevConstA !== null
        ? toSigned16(prevConstD | prevConstA)
        : null;
    default:
      return null;
  }
}

function evalJumpCond(jumpBits: number, value: number): boolean {
  if ((jumpBits & 0b100) !== 0 && value < 0) return true;
  if ((jumpBits & 0b010) !== 0 && value === 0) return true;
  if ((jumpBits & 0b001) !== 0 && value > 0) return true;
  return false;
}

function stepConstD(
  instr: number,
  prevConstD: number | null,
  prevConstA: number | null,
): number | null {
  if ((instr & HACK_INSTR_C_BIT) === 0 || (instr & HACK_DEST_D) === 0) {
    return prevConstD;
  }
  return evalPureComp(instr, prevConstD, prevConstA);
}

function discoverLeaders(rom: Uint16Array, romLength: number): Uint8Array {
  const leaders = new Uint8Array(romLength);
  if (romLength <= 0) {
    return leaders;
  }
  leaders[0] = 1;

  for (let pass = 0; pass < 2; pass++) {
    let constA: number | null = null;
    for (let pc = 0; pc < romLength; pc++) {
      if (pass > 0 && leaders[pc] === 1) {
        constA = null;
      }
      const instr = rom[pc] ?? 0;
      if ((instr & HACK_INSTR_C_BIT) === 0) {
        constA = instr;
        continue;
      }

      const preA = constA;
      const jmp = instr & HACK_JUMP_MASK;
      if (jmp !== 0) {
        if (preA !== null) {
          const target = preA & 0x7fff;
          if (target < romLength) {
            leaders[target] = 1;
          }
        }
        if (pc + 1 < romLength) {
          leaders[pc + 1] = 1;
        }
        constA = null;
        continue;
      }

      constA = stepConstA(instr, preA);
    }
  }

  return leaders;
}

function buildBasicBlocks(
  rom: Uint16Array,
  romLength: number,
  leaders: Uint8Array,
): { readonly blocks: BasicBlock[]; readonly pcToBlockId: Int32Array } {
  const blocks: BasicBlock[] = [];
  const pcToBlockId = new Int32Array(HACK_MAX_ROM_WORDS).fill(-1);
  if (romLength <= 0) {
    return { blocks, pcToBlockId };
  }

  let pc = 0;
  while (pc < romLength) {
    const startPc = pc;
    let count = 0;
    while (pc < romLength && count < MAX_BLOCK_INSTRS) {
      if (count > 0 && leaders[pc] === 1) {
        break;
      }
      const instr = rom[pc] ?? 0;
      pc++;
      count++;
      if ((instr & HACK_INSTR_C_BIT) !== 0 && (instr & HACK_JUMP_MASK) !== 0) {
        break;
      }
    }

    const id = blocks.length;
    pcToBlockId[startPc] = id;
    blocks.push({
      id,
      startPc,
      endPc: pc,
      succDirect: [],
      preds: [],
      hasIndirectExit: false,
      hasOutOfRomExit: false,
      liveInA: true,
      liveInD: true,
      liveOutA: true,
      liveOutD: true,
    });
  }

  for (const block of blocks) {
    let constA: number | null = null;
    for (let cur = block.startPc; cur < block.endPc - 1; cur++) {
      constA = stepConstA(rom[cur] ?? 0, constA);
    }
    const lastInstr = rom[block.endPc - 1] ?? 0;
    const fallPc = block.endPc & 0x7fff;
    const isJump = (lastInstr & HACK_INSTR_C_BIT) !== 0 && (lastInstr & HACK_JUMP_MASK) !== 0;

    const addDirectPc = (targetPc: number): void => {
      if (targetPc < romLength) {
        const targetId = pcToBlockId[targetPc] ?? -1;
        if (targetId >= 0) {
          if (!block.succDirect.includes(targetId)) {
            block.succDirect.push(targetId);
          }
          return;
        }
      }
      block.hasOutOfRomExit = true;
    };

    if (!isJump) {
      if (block.endPc < romLength) {
        addDirectPc(fallPc);
      } else {
        block.hasOutOfRomExit = true;
      }
      continue;
    }

    const jmp = lastInstr & HACK_JUMP_MASK;
    if (jmp !== HACK_JUMP_MASK) {
      if (block.endPc < romLength) {
        addDirectPc(fallPc);
      } else {
        block.hasOutOfRomExit = true;
      }
    }

    if (constA !== null) {
      addDirectPc(constA & 0x7fff);
    } else {
      block.hasIndirectExit = true;
    }
  }

  for (const block of blocks) {
    for (const succId of block.succDirect) {
      blocks[succId]?.preds.push(block.id);
    }
  }

  return { blocks, pcToBlockId };
}

function computeLiveness(
  rom: Uint16Array,
  blocks: readonly BasicBlock[],
  liveInA: Uint8Array,
  liveInD: Uint8Array,
  killsA: Uint8Array,
  killsD: Uint8Array,
): void {
  const n = blocks.length;
  const useA = new Uint8Array(n);
  const useD = new Uint8Array(n);
  const defA = new Uint8Array(n);
  const defD = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const b = blocks[i];
    if (!b) continue;
    let bUseA = false;
    let bUseD = false;
    let bDefA = false;
    let bDefD = false;

    for (let pc = b.startPc; pc < b.endPc; pc++) {
      const instr = rom[pc] ?? 0;
      if ((instr & HACK_INSTR_C_BIT) === 0) {
        bDefA = true;
        continue;
      }
      const readsA = isARead(instr) || (instr & HACK_INSTR_MEM_READ_BIT) !== 0;
      const readsD = isDRead(instr);
      if (readsA && !bDefA) bUseA = true;
      if (readsD && !bDefD) bUseD = true;
      if ((instr & HACK_DEST_A) !== 0) bDefA = true;
      if ((instr & HACK_DEST_D) !== 0) bDefD = true;
    }

    useA[i] = bUseA ? 1 : 0;
    useD[i] = bUseD ? 1 : 0;
    defA[i] = bDefA ? 1 : 0;
    defD[i] = bDefD ? 1 : 0;

    const hasBackEdge = b.succDirect.some((sId) => sId <= i);
    const exitNeedsRegs = b.hasIndirectExit || b.hasOutOfRomExit || hasBackEdge;
    b.liveOutA = exitNeedsRegs;
    b.liveOutD = exitNeedsRegs;
    b.liveInA = bUseA || (b.liveOutA && !bDefA);
    b.liveInD = bUseD || (b.liveOutD && !bDefD);
  }

  let changed = true;
  while (changed) {
    changed = false;
    for (let i = n - 1; i >= 0; i--) {
      const b = blocks[i];
      if (!b) continue;
      const hasBackEdge = b.succDirect.some((sId) => sId <= i);
      let outA = b.hasIndirectExit || b.hasOutOfRomExit || hasBackEdge;
      let outD = b.hasIndirectExit || b.hasOutOfRomExit || hasBackEdge;
      for (const sId of b.succDirect) {
        const s = blocks[sId];
        if (!s) continue;
        if (s.liveInA) outA = true;
        if (s.liveInD) outD = true;
      }

      const inA = useA[i] === 1 || (outA && defA[i] === 0);
      const inD = useD[i] === 1 || (outD && defD[i] === 0);
      if (inA !== b.liveInA || inD !== b.liveInD || outA !== b.liveOutA || outD !== b.liveOutD) {
        b.liveOutA = outA;
        b.liveOutD = outD;
        b.liveInA = inA;
        b.liveInD = inD;
        changed = true;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const b = blocks[i];
    if (!b) continue;
    liveInA[b.startPc] = b.liveInA ? 1 : 0;
    liveInD[b.startPc] = b.liveInD ? 1 : 0;
    killsA[b.startPc] = defA[i] === 1 && useA[i] === 0 ? 1 : 0;
    killsD[b.startPc] = defD[i] === 1 && useD[i] === 0 ? 1 : 0;
  }
}

function computeDominatorsAndLoops(blocks: readonly BasicBlock[]): {
  readonly idom: Int32Array;
  readonly loopsByHeader: Map<number, NaturalLoop>;
} {
  const n = blocks.length;
  const loopsByHeader = new Map<number, NaturalLoop>();
  if (n === 0) {
    return { idom: new Int32Array(0), loopsByHeader };
  }

  // Multi-root DFS using a virtual super-root `n` so indirectly called functions & isolated
  // cycles also receive valid dominators and full natural-loop detection.
  const superRoot = n;
  const visited = new Uint8Array(n);
  const rootSet = new Uint8Array(n);
  const postorder: number[] = [];

  const dfsPostorder = (startId: number): void => {
    const stack: { id: number; nextIdx: number }[] = [{ id: startId, nextIdx: 0 }];
    visited[startId] = 1;
    while (stack.length > 0) {
      const top = stack[stack.length - 1];
      if (!top) break;
      const b = blocks[top.id];
      if (!b || top.nextIdx >= b.succDirect.length) {
        stack.pop();
        postorder.push(top.id);
        continue;
      }
      const succId = b.succDirect[top.nextIdx] ?? -1;
      top.nextIdx++;
      if (succId >= 0 && succId < n && visited[succId] === 0) {
        visited[succId] = 1;
        stack.push({ id: succId, nextIdx: 0 });
      }
    }
  };

  rootSet[0] = 1;
  dfsPostorder(0);
  for (let i = 1; i < n; i++) {
    const b = blocks[i];
    if (b?.preds.length === 0 && visited[i] === 0) {
      rootSet[i] = 1;
      dfsPostorder(i);
    }
  }
  for (let i = 0; i < n; i++) {
    if (visited[i] === 0) {
      rootSet[i] = 1;
      dfsPostorder(i);
    }
  }
  postorder.push(superRoot);

  const rpo = postorder.slice().reverse();
  const rpoIndex = new Int32Array(n + 1).fill(-1);
  for (let i = 0; i < rpo.length; i++) {
    const id = rpo[i];
    if (id !== undefined) rpoIndex[id] = i;
  }

  const idom = new Int32Array(n + 1).fill(-1);
  idom[superRoot] = superRoot;
  const intersect = (aInit: number, bInit: number): number => {
    let finger1 = aInit;
    let finger2 = bInit;
    while (finger1 !== finger2) {
      while ((rpoIndex[finger1] ?? 0) > (rpoIndex[finger2] ?? 0)) {
        const next = idom[finger1] ?? -1;
        if (next < 0 || next === finger1) break;
        finger1 = next;
      }
      while ((rpoIndex[finger2] ?? 0) > (rpoIndex[finger1] ?? 0)) {
        const next = idom[finger2] ?? -1;
        if (next < 0 || next === finger2) break;
        finger2 = next;
      }
    }
    return finger1;
  };

  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 1; i < rpo.length; i++) {
      const bId = rpo[i];
      if (bId === undefined || bId === superRoot) continue;
      const b = blocks[bId];
      if (!b) continue;
      let newIdom = rootSet[bId] === 1 ? superRoot : -1;
      for (const p of b.preds) {
        if ((idom[p] ?? -1) !== -1) {
          newIdom = newIdom === -1 ? p : intersect(p, newIdom);
        }
      }
      if (newIdom !== -1 && idom[bId] !== newIdom) {
        idom[bId] = newIdom;
        changed = true;
      }
    }
  }

  const dominates = (h: number, node: number): boolean => {
    let cur = node;
    while (cur !== -1) {
      if (cur === h) return true;
      if (cur === superRoot) return false;
      const next = idom[cur] ?? -1;
      if (next === cur) break;
      cur = next;
    }
    return false;
  };

  const addLoopEdge = (tailId: number, headerId: number): void => {
    let loop = loopsByHeader.get(headerId);
    let bodySet: Set<number>;
    let sourcesSet: Set<number>;
    if (!loop) {
      bodySet = new Set<number>([headerId]);
      sourcesSet = new Set<number>();
      loop = { headerId, blockIds: bodySet, backEdgeSources: sourcesSet };
      loopsByHeader.set(headerId, loop);
    } else {
      bodySet = loop.blockIds as Set<number>;
      sourcesSet = loop.backEdgeSources as Set<number>;
    }
    sourcesSet.add(tailId);
    if (!bodySet.has(tailId)) {
      const work: number[] = [tailId];
      bodySet.add(tailId);
      while (work.length > 0) {
        const cur = work.pop();
        if (cur === undefined) break;
        const curBlock = blocks[cur];
        if (!curBlock) continue;
        for (const p of curBlock.preds) {
          if (!bodySet.has(p) && dominates(headerId, p)) {
            bodySet.add(p);
            work.push(p);
          }
        }
      }
    }
  };

  for (const b of blocks) {
    for (const sId of b.succDirect) {
      if (sId === b.id) {
        addLoopEdge(b.id, sId);
      } else if ((idom[b.id] ?? -1) !== -1 && (idom[sId] ?? -1) !== -1 && dominates(sId, b.id)) {
        addLoopEdge(b.id, sId);
      }
    }
  }

  const outIdom = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const d = idom[i] ?? -1;
    outIdom[i] = d === superRoot ? i : d;
  }
  return { idom: outIdom, loopsByHeader };
}

/**
 * Analyzes a loaded Hack ROM once to discover basic blocks, CFG edges, bit-level A/D liveness,
 * dominators, natural loops, and background compilation priority order.
 */
export function analyzeRom(rom: Uint16Array, romLength: number): RomStaticAnalysis {
  const clampedLen = Math.max(0, Math.min(HACK_MAX_ROM_WORDS, romLength));
  const leaders = discoverLeaders(rom, clampedLen);
  const { blocks, pcToBlockId } = buildBasicBlocks(rom, clampedLen, leaders);
  const liveInA = new Uint8Array(HACK_MAX_ROM_WORDS).fill(1);
  const liveInD = new Uint8Array(HACK_MAX_ROM_WORDS).fill(1);
  const killsA = new Uint8Array(HACK_MAX_ROM_WORDS);
  const killsD = new Uint8Array(HACK_MAX_ROM_WORDS);

  computeLiveness(rom, blocks, liveInA, liveInD, killsA, killsD);
  const { idom, loopsByHeader } = computeDominatorsAndLoops(blocks);

  // Compute unanimous static entry A/D values and dominant constant-A/D indirect exit values.
  const exitConstA = new Int32Array(blocks.length).fill(NO_CONST_A);
  const exitConstD = new Int32Array(blocks.length).fill(NO_CONST_D);
  const indirectACounts = new Map<number, number>();
  const indirectDByRamAddr = new Map<number, { total: number; dCounts: Map<number, number> }>();
  let totalIndirectBlocks = 0;

  for (const b of blocks) {
    let constA: number | null = null;
    let constD: number | null = null;
    let jumpSourceRamAddr: number | null = null;
    let preLastJumpSourceRamAddr: number | null = null;
    for (let pc = b.startPc; pc < b.endPc; pc++) {
      const instr = rom[pc] ?? 0;
      if (pc === b.endPc - 1) {
        // Hack jumps to pre-update A, so e.g. `@13; A=M; A=D;JMP` still dispatches via ram[13].
        preLastJumpSourceRamAddr = jumpSourceRamAddr;
      }
      if ((instr & HACK_INSTR_C_BIT) === 0) {
        jumpSourceRamAddr = null;
      } else if ((instr & HACK_DEST_A) !== 0) {
        if (
          constA !== null &&
          constA >= 0 &&
          constA < HACK_RAM_SIZE &&
          ((instr & HACK_INSTR_MEM_READ_BIT) !== 0 || (instr & HACK_DEST_M) !== 0)
        ) {
          jumpSourceRamAddr = constA;
        } else {
          jumpSourceRamAddr = null;
        }
      }
      const nextA = stepConstA(instr, constA);
      const nextD = stepConstD(instr, constD, constA);
      constA = nextA;
      constD = nextD;
    }
    if (constA !== null) {
      exitConstA[b.id] = constA;
    }
    if (constD !== null) {
      exitConstD[b.id] = constD;
    }
    if (b.hasIndirectExit) {
      totalIndirectBlocks++;
      const lastInstr = rom[b.endPc - 1] ?? 0;
      if ((lastInstr & HACK_INSTR_C_BIT) !== 0 && (lastInstr & HACK_DEST_A) !== 0) {
        const c = stepConstA(lastInstr, null);
        if (c !== null && c >= 0 && c < HACK_RAM_SIZE) {
          indirectACounts.set(c, (indirectACounts.get(c) ?? 0) + 1);
        }
      }
      if (preLastJumpSourceRamAddr !== null) {
        let rec = indirectDByRamAddr.get(preLastJumpSourceRamAddr);
        if (!rec) {
          rec = { total: 0, dCounts: new Map<number, number>() };
          indirectDByRamAddr.set(preLastJumpSourceRamAddr, rec);
        }
        rec.total++;
        if (constD !== null) {
          rec.dCounts.set(constD, (rec.dCounts.get(constD) ?? 0) + 1);
        }
      }
    }
  }

  const entryConstA = new Int32Array(HACK_MAX_ROM_WORDS).fill(NO_CONST_A);
  const entryConstD = new Int32Array(HACK_MAX_ROM_WORDS).fill(NO_CONST_D);
  for (const b of blocks) {
    if (b.preds.length === 0) continue;
    let commonA = NO_CONST_A;
    let allMatchA = true;
    let commonD = NO_CONST_D;
    let allMatchD = true;
    for (const p of b.preds) {
      const valA = exitConstA[p] ?? NO_CONST_A;
      if (valA === NO_CONST_A || valA < 0 || valA >= HACK_RAM_SIZE) {
        allMatchA = false;
      } else if (commonA === NO_CONST_A) {
        commonA = valA;
      } else if (commonA !== valA) {
        allMatchA = false;
      }

      const valD = exitConstD[p] ?? NO_CONST_D;
      if (valD === NO_CONST_D) {
        allMatchD = false;
      } else if (commonD === NO_CONST_D) {
        commonD = valD;
      } else if (commonD !== valD) {
        allMatchD = false;
      }
    }
    if (allMatchA && commonA !== NO_CONST_A) {
      entryConstA[b.startPc] = commonA;
    }
    if (allMatchD && commonD !== NO_CONST_D) {
      entryConstD[b.startPc] = commonD;
    }
  }

  let dominantIndirectExitA: number | null = null;
  let bestCount = 0;
  for (const [val, count] of indirectACounts) {
    if (count > bestCount) {
      bestCount = count;
      dominantIndirectExitA = val;
    }
  }
  if (dominantIndirectExitA === null || bestCount < 2 || bestCount * 2 < totalIndirectBlocks) {
    dominantIndirectExitA = null;
  }

  const dominantIndirectExitDByRamAddr = new Map<number, number>();
  for (const [ramAddr, rec] of indirectDByRamAddr) {
    let bestVal: number | null = null;
    let bestDCount = 0;
    for (const [val, count] of rec.dCounts) {
      if (count > bestDCount) {
        bestDCount = count;
        bestVal = val;
      }
    }
    if (bestVal !== null && bestDCount >= 2 && bestDCount * 5 >= rec.total * 4) {
      dominantIndirectExitDByRamAddr.set(ramAddr, bestVal);
    }
  }

  const priorityEntryPcs: number[] = [];
  const seen = new Set<number>();
  if (clampedLen > 0) {
    priorityEntryPcs.push(0);
    seen.add(0);
  }
  const loopHeaders = Array.from(loopsByHeader.keys()).sort((a, b) => {
    return (blocks[a]?.startPc ?? 0) - (blocks[b]?.startPc ?? 0);
  });
  for (const hId of loopHeaders) {
    const startPc = blocks[hId]?.startPc;
    if (startPc !== undefined && !seen.has(startPc)) {
      priorityEntryPcs.push(startPc);
      seen.add(startPc);
    }
  }
  for (const b of blocks) {
    if (!seen.has(b.startPc)) {
      priorityEntryPcs.push(b.startPc);
      seen.add(b.startPc);
    }
  }

  return {
    romLength: clampedLen,
    blocks,
    pcToBlockId,
    idom,
    loopsByHeader,
    liveInA,
    liveInD,
    killsA,
    killsD,
    entryConstA,
    entryConstD,
    dominantIndirectExitA,
    dominantIndirectExitDByRamAddr,
    priorityEntryPcs,
  };
}

/**
 * Returns whether a static successor block is eligible for tail-duplication / inlining.
 */
export function shouldInlineSuccessor(
  analysis: RomStaticAnalysis,
  succId: number,
  opts: RegionPlanOptions = DEFAULT_REGION_PLAN_OPTIONS,
): boolean {
  if (analysis.loopsByHeader.has(succId)) {
    return false;
  }
  const succ = analysis.blocks[succId];
  if (!succ) {
    return false;
  }
  const len = succ.endPc - succ.startPc;
  return len <= opts.smallHelperMaxInstrs || succ.preds.length < opts.highFanInThreshold;
}

function canReachInSubgraph(
  startId: number,
  targetId: number,
  allowed: ReadonlySet<number>,
  blocks: readonly BasicBlock[],
): boolean {
  if (startId === targetId) return true;
  if (!allowed.has(startId)) return false;
  const visited = new Set<number>([startId]);
  const queue: number[] = [startId];
  while (queue.length > 0 && visited.size <= 32) {
    const id = queue.shift();
    if (id === undefined) break;
    const b = blocks[id];
    if (!b) continue;
    for (const s of b.succDirect) {
      if (s === targetId) return true;
      if (allowed.has(s) && !visited.has(s)) {
        visited.add(s);
        queue.push(s);
      }
    }
  }
  return false;
}

/**
 * Returns `true` when `blockId` is a tiny, shared acyclic indirect-exit stub
 * (`2..12` instructions, `>= 2` static predecessors, not a loop header) safe to re-inline.
 */
export function isSmallIndirectHelperBlock(analysis: RomStaticAnalysis, blockId: number): boolean {
  if (blockId < 0 || analysis.loopsByHeader.has(blockId)) {
    return false;
  }
  const b = analysis.blocks[blockId];
  if (!b || !b.hasIndirectExit || b.preds.length < 2) {
    return false;
  }
  const len = b.endPc - b.startPc;
  return len >= 2 && len <= 12;
}

/**
 * Returns `true` when `blockId` is a terminal shared acyclic indirect-exit stub
 * (`13..56` instructions, no direct successors, `>= 2` static predecessors, not a loop header),
 * such as a VM `CALL`/`RETURN` trampoline eligible for bounded tail duplication.
 */
export function isMediumIndirectStubBlock(analysis: RomStaticAnalysis, blockId: number): boolean {
  if (blockId < 0 || analysis.loopsByHeader.has(blockId)) {
    return false;
  }
  const b = analysis.blocks[blockId];
  if (!b || !b.hasIndirectExit || b.succDirect.length !== 0 || b.preds.length < 2) {
    return false;
  }
  const len = b.endPc - b.startPc;
  return len >= 13 && len <= 56;
}

/** Trip-count metadata for a tiny 1-block constant-`D` self-loop eligible for unrolling. */
export interface ConstantTripLoopInfo {
  readonly trips: number;
  readonly fallthroughPc: number;
  readonly block: BasicBlock;
}

/**
 * Simulates a 1-block self-loop (`<= 10` instructions, conditional jump to itself) with a known
 * entry `D` value to detect small exact constant trip counts (`1 <= trips <= maxTrips`).
 */
export function analyzeConstantTripSelfLoop(
  rom: Uint16Array,
  analysis: RomStaticAnalysis,
  loopStartPc: number,
  entryConstD: number,
  maxTrips = 8,
): ConstantTripLoopInfo | null {
  const pc = loopStartPc & 0x7fff;
  const hId = analysis.pcToBlockId[pc] ?? -1;
  if (hId < 0) return null;
  const loop = analysis.loopsByHeader.get(hId);
  if (loop?.blockIds.size !== 1) return null;
  const block = analysis.blocks[hId];
  if (
    !block ||
    block.endPc - block.startPc > 10 ||
    block.hasIndirectExit ||
    !block.succDirect.includes(hId)
  ) {
    return null;
  }
  const lastInstr = rom[block.endPc - 1] ?? 0;
  if ((lastInstr & HACK_INSTR_C_BIT) === 0) return null;
  const jumpBits = lastInstr & HACK_JUMP_MASK;
  if (jumpBits === 0 || jumpBits === HACK_JUMP_MASK) return null;

  let constD: number | null = toSigned16(entryConstD);
  let constA: number | null = null;
  for (let iter = 1; iter <= maxTrips; iter++) {
    for (let i = block.startPc; i < block.endPc - 1; i++) {
      const instr = rom[i] ?? 0;
      const prevA = constA;
      constA = stepConstA(instr, prevA);
      constD = stepConstD(instr, constD, prevA);
    }
    if (constA !== block.startPc) {
      return null;
    }
    const aluOut = evalPureComp(lastInstr, constD, constA);
    if (aluOut === null) {
      return null;
    }
    const jumpTaken = evalJumpCond(jumpBits, aluOut);
    const prevA = constA;
    constA = stepConstA(lastInstr, prevA);
    constD = stepConstD(lastInstr, constD, prevA);
    if (!jumpTaken) {
      return { trips: iter, fallthroughPc: block.endPc, block };
    }
  }
  return null;
}

function expandAcyclicPlan(
  analysis: RomStaticAnalysis,
  entryPc: number,
  startId: number,
  excludedStaticIds: ReadonlySet<number>,
  maxBlocks: number,
  maxInstrs: number,
  opts: RegionPlanOptions,
  allowBackEdgeToStaticId: number | null = null,
  coldStaticIds?: ReadonlySet<number>,
): RegionPlan | null {
  const entryBlock = analysis.blocks[startId];
  if (!entryBlock || maxBlocks <= 0) {
    return null;
  }

  const selectedStaticIds: number[] = [startId];
  const included = new Set<number>([startId]);
  let totalInstrs = entryBlock.endPc - entryBlock.startPc;
  let wasCapped = false;

  const isProperDiamondMerge = (curId: number, cur: BasicBlock, nextId: number): boolean => {
    if (canReachInSubgraph(nextId, curId, included, analysis.blocks)) {
      return false;
    }
    for (const p of selectedStaticIds) {
      if (p === curId || cur.succDirect.includes(p)) continue;
      if (analysis.blocks[p]?.succDirect.includes(nextId)) {
        return false;
      }
    }
    return true;
  };

  // Breadth-first expansion of eligible direct acyclic successors that do not close cycles.
  // Keep `coldStaticIds` separate from `excludedStaticIds` so predecessors branching to cold
  // arms remain eligible while the cold arm itself stays out-of-line.
  let cursor = 0;
  while (cursor < selectedStaticIds.length) {
    const curId = selectedStaticIds[cursor++];
    if (curId === undefined) break;
    const cur = analysis.blocks[curId];
    if (!cur) continue;
    for (const succId of cur.succDirect) {
      if (included.has(succId) || excludedStaticIds.has(succId) || coldStaticIds?.has(succId)) {
        continue;
      }
      if (!shouldInlineSuccessor(analysis, succId, opts)) continue;
      const succ = analysis.blocks[succId];
      if (!succ) continue;
      // Only include if it cannot cycle back (except optionally to loop-closing entry target);
      // admit only nested single-entry single-exit forward diamond merges.
      if (
        succ.succDirect.some(
          (nextId) =>
            nextId === succId ||
            (included.has(nextId) && !isProperDiamondMerge(curId, cur, nextId)) ||
            (excludedStaticIds.has(nextId) && nextId !== allowBackEdgeToStaticId),
        )
      ) {
        continue;
      }
      if (selectedStaticIds.length >= maxBlocks) {
        wasCapped = true;
        break;
      }
      const len = succ.endPc - succ.startPc;
      if (totalInstrs + len > maxInstrs) {
        wasCapped = true;
        continue;
      }
      included.add(succId);
      selectedStaticIds.push(succId);
      totalInstrs += len;
    }
    if (selectedStaticIds.length >= maxBlocks && wasCapped) {
      break;
    }
  }

  const specs: RegionBlockSpec[] = [];
  const pcToLocalBlock = new Map<number, number>();
  for (const bId of selectedStaticIds) {
    const b = analysis.blocks[bId];
    if (!b) continue;
    const localId = specs.length;
    specs.push({ id: localId, startPc: b.startPc, endPc: b.endPc, staticBlockId: bId });
    pcToLocalBlock.set(b.startPc, localId);
  }

  return {
    entryPc,
    blocks: specs,
    pcToLocalBlock,
    isLoopRegion: false,
    loopHeaderLocalId: null,
    ...(wasCapped ? { wasCapped: true } : {}),
  };
}

/**
 * Selects a bounded acyclic continuation plan starting at `startPc` after an indirect
 * jump resolves to a direct target PC, enforcing size, fan-in, and acyclicity limits.
 */
export function planAcyclicContinuation(
  analysis: RomStaticAnalysis,
  startPc: number,
  excludedStaticIds: ReadonlySet<number>,
  remainingBlocks: number,
  remainingInstrs: number,
  opts: RegionPlanOptions = DEFAULT_REGION_PLAN_OPTIONS,
  allowBackEdgeToStaticId: number | null = null,
  coldStaticIds?: ReadonlySet<number>,
): RegionPlan | null {
  const pc = startPc & 0x7fff;
  const startId = analysis.pcToBlockId[pc] ?? -1;
  if (
    startId < 0 ||
    excludedStaticIds.has(startId) ||
    coldStaticIds?.has(startId) ||
    remainingBlocks <= 0
  ) {
    return null;
  }
  if (!shouldInlineSuccessor(analysis, startId, opts)) {
    return null;
  }
  const startBlock = analysis.blocks[startId];
  if (!startBlock || startBlock.endPc - startBlock.startPc > remainingInstrs) {
    return null;
  }
  if (
    startBlock.succDirect.some(
      (nextId) => excludedStaticIds.has(nextId) && nextId !== allowBackEdgeToStaticId,
    )
  ) {
    return null;
  }
  return expandAcyclicPlan(
    analysis,
    pc,
    startId,
    excludedStaticIds,
    remainingBlocks,
    remainingInstrs,
    opts,
    allowBackEdgeToStaticId,
    coldStaticIds,
  );
}

/**
 * Resolves the effective acyclic block cap, raising it for compact tiny-block threaded ROMs
 * (unless explicitly overridden or disabled) while capping giant CFGs to avoid compile blowup.
 */
export function resolveEffectiveMaxAcyclicBlocks(
  analysis: RomStaticAnalysis,
  opts: RegionPlanOptions,
  hasExplicitMaxBlocks: boolean,
): number {
  if (hasExplicitMaxBlocks || opts.enableAdaptiveAcyclicBlocks === false) {
    return opts.maxAcyclicBlocks;
  }
  const avgInstrsPerBlock = analysis.romLength / Math.max(1, analysis.blocks.length);
  if (
    avgInstrsPerBlock <= ADAPTIVE_DENSE_MAX_AVG_BLOCK_INSTRS &&
    analysis.blocks.length <= ADAPTIVE_DENSE_MAX_STATIC_BLOCKS
  ) {
    return Math.max(opts.maxAcyclicBlocks, ADAPTIVE_DENSE_MAX_ACYCLIC_BLOCKS);
  }
  return opts.maxAcyclicBlocks;
}

/**
 * Selects a bounded compilation region starting at `entryPc`.
 * Automatically handles static loop headers, acyclic superblocks, and dynamic mid-block entries
 * (such as computed shift ladders).
 */
export function planRegionAt(
  rom: Uint16Array,
  analysis: RomStaticAnalysis,
  entryPc: number,
  options?: Partial<RegionPlanOptions>,
  coldStaticIds?: ReadonlySet<number>,
): RegionPlan {
  const opts: RegionPlanOptions = { ...DEFAULT_REGION_PLAN_OPTIONS, ...options };
  const effectiveMaxBlocks = resolveEffectiveMaxAcyclicBlocks(
    analysis,
    opts,
    options?.maxAcyclicBlocks !== undefined,
  );
  const pc = entryPc & 0x7fff;
  const staticBlockId = analysis.pcToBlockId[pc] ?? -1;

  // Dynamic mid-block entry (e.g. jump into the middle of an unsplit block / shift ladder).
  if (staticBlockId < 0) {
    let endPc = pc;
    let count = 0;
    while (endPc < analysis.romLength && count < MAX_BLOCK_INSTRS) {
      if (count > 0 && (analysis.pcToBlockId[endPc] ?? -1) >= 0) {
        break;
      }
      const instr = rom[endPc] ?? 0;
      endPc++;
      count++;
      if ((instr & HACK_INSTR_C_BIT) !== 0 && (instr & HACK_JUMP_MASK) !== 0) {
        break;
      }
    }
    if (endPc <= pc) {
      endPc = Math.min(analysis.romLength, pc + 1);
    }
    const spec: RegionBlockSpec = { id: 0, startPc: pc, endPc, staticBlockId: null };
    return {
      entryPc: pc,
      blocks: [spec],
      pcToLocalBlock: new Map<number, number>([[pc, 0]]),
      isLoopRegion: false,
      loopHeaderLocalId: null,
    };
  }

  const loop = analysis.loopsByHeader.get(staticBlockId);
  if (loop && loop.blockIds.size <= MAX_LOOP_REGION_BLOCKS) {
    let totalInstrs = 0;
    for (const bId of loop.blockIds) {
      const b = analysis.blocks[bId];
      if (b) totalInstrs += b.endPc - b.startPc;
    }

    if (totalInstrs <= MAX_LOOP_REGION_INSTRS) {
      const sortedIds = [staticBlockId];
      const otherIds = Array.from(loop.blockIds)
        .filter((id) => id !== staticBlockId)
        .sort((a, b) => (analysis.blocks[a]?.startPc ?? 0) - (analysis.blocks[b]?.startPc ?? 0));
      sortedIds.push(...otherIds);

      const specs: RegionBlockSpec[] = [];
      const pcToLocalBlock = new Map<number, number>();
      for (const bId of sortedIds) {
        const b = analysis.blocks[bId];
        if (!b) continue;
        const localId = specs.length;
        specs.push({ id: localId, startPc: b.startPc, endPc: b.endPc, staticBlockId: bId });
        pcToLocalBlock.set(b.startPc, localId);
      }
      return {
        entryPc: pc,
        blocks: specs,
        pcToLocalBlock,
        isLoopRegion: true,
        loopHeaderLocalId: 0,
      };
    }
  }

  // Bounded forward acyclic superblock collection.
  return (
    expandAcyclicPlan(
      analysis,
      pc,
      staticBlockId,
      new Set<number>(),
      effectiveMaxBlocks,
      opts.maxAcyclicInstrs,
      opts,
      null,
      coldStaticIds,
    ) ?? {
      entryPc: pc,
      blocks: [],
      pcToLocalBlock: new Map<number, number>(),
      isLoopRegion: false,
      loopHeaderLocalId: null,
    }
  );
}
