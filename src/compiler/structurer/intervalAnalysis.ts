/**
 * Purpose: Target-agnostic forward intra-region e-SSA `[lo..hi]` interval and loop
 * induction-variable range analysis on `StructuredRegion` trees. Proves `noWrap16` on ALU ops,
 * folds singleton dynamic RAM addresses to `constAddr`, proves `pureRamGuardSafe`/`vramGuardSafe`
 * on bounded dynamic RAM accesses, elides provably safe `CheckJumpTarget` ops, and folds
 * constant `If`/`ExitCond`/`SelectIf` branches.
 * Public API: IntervalAnalysisStats, optimizeIntervals().
 * Usage: const ranged = optimizeIntervals(structured, profile);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import {
  HACK_KBD_ADDR,
  HACK_VRAM_END,
  HACK_VRAM_START,
  toSigned16,
} from '../../platforms/hack/isa.js';
import {
  classifyRamAddress,
  invertCond,
  LocalSlot,
  type BranchCond,
  type IrOp,
  type ValId,
} from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import type { GuardCheck, StructuredNode, StructuredRegion } from './structuredIr.js';

const MIN16 = -32_768;
const MAX16 = 32_767;
const MAX_LOOP_VERIFY_ITERS = 3;

/** Optional diagnostic counters populated by `optimizeIntervals()`. */
export interface IntervalAnalysisStats {
  noWrapProved: number;
  pureRamSafe: number;
  vramSafe: number;
  constAddrFolded: number;
  checkJumpElided: number;
  branchesFolded: number;
  loopsBounded: number;
}

type CondEval = 'alwaysTrue' | 'alwaysFalse' | 'unknown';

interface FlowEnv {
  localLo: [number, number];
  localHi: [number, number];
  localAlias: [number, number];
  promLo: number[] | null;
  promHi: number[] | null;
  promAlias: number[] | null;
  constRam: Map<number, [number, number]> | null;
}

interface LoopWrites {
  writesA: boolean;
  writesD: boolean;
  writtenPromSlots: Set<number> | null;
  writtenRamAll: boolean;
  writtenConstRam: Set<number> | null;
}

interface LoopFrame {
  readonly label: string;
  backEnv: FlowEnv | null;
  breakEnv: FlowEnv | null;
}

interface GuardContext {
  readonly baseLo: Map<number, number>;
  readonly baseHi: Map<number, number>;
  readonly rangeAddrs: Set<number>;
}

interface ScopeTables {
  readonly valLo: number[];
  readonly valHi: number[];
  readonly valDef: (IrOp | undefined)[];
  readonly valNoWrap: number[];
  readonly undoIds: ValId[];
  readonly undoLo: number[];
  readonly undoHi: number[];
  readonly undoNoWrap: number[];
}

function createScopeTables(): ScopeTables {
  return {
    valLo: [],
    valHi: [],
    valDef: [],
    valNoWrap: [],
    undoIds: [],
    undoLo: [],
    undoHi: [],
    undoNoWrap: [],
  };
}

function cloneEnv(env: FlowEnv): FlowEnv {
  let constRam: Map<number, [number, number]> | null = null;
  if (env.constRam !== null && env.constRam.size > 0) {
    constRam = new Map();
    for (const [k, v] of env.constRam) {
      constRam.set(k, [v[0], v[1]]);
    }
  }
  return {
    localLo: [env.localLo[0], env.localLo[1]],
    localHi: [env.localHi[0], env.localHi[1]],
    localAlias: [env.localAlias[0], env.localAlias[1]],
    promLo: env.promLo ? env.promLo.slice() : null,
    promHi: env.promHi ? env.promHi.slice() : null,
    promAlias: env.promAlias ? env.promAlias.slice() : null,
    constRam,
  };
}

function createFullEnv(): FlowEnv {
  return {
    localLo: [MIN16, MIN16],
    localHi: [MAX16, MAX16],
    localAlias: [-1, -1],
    promLo: null,
    promHi: null,
    promAlias: null,
    constRam: null,
  };
}

function joinEnv(a: FlowEnv | null, b: FlowEnv | null): FlowEnv | null {
  if (a === null) return b === null ? null : cloneEnv(b);
  if (b === null) return cloneEnv(a);
  const localLo: [number, number] = [
    Math.min(a.localLo[0], b.localLo[0]),
    Math.min(a.localLo[1], b.localLo[1]),
  ];
  const localHi: [number, number] = [
    Math.max(a.localHi[0], b.localHi[0]),
    Math.max(a.localHi[1], b.localHi[1]),
  ];
  let promLo: number[] | null = null;
  let promHi: number[] | null = null;
  let promAlias: number[] | null = null;
  const maxProm = Math.max(a.promLo?.length ?? 0, b.promLo?.length ?? 0);
  if (maxProm > 0) {
    promLo = [];
    promHi = [];
    promAlias = [];
    for (let i = 0; i < maxProm; i++) {
      const aLo = a.promLo?.[i];
      const bLo = b.promLo?.[i];
      const aHi = a.promHi?.[i];
      const bHi = b.promHi?.[i];
      if (aLo === undefined || aHi === undefined) {
        promLo[i] = bLo ?? MIN16;
        promHi[i] = bHi ?? MAX16;
      } else if (bLo === undefined || bHi === undefined) {
        promLo[i] = aLo;
        promHi[i] = aHi;
      } else {
        promLo[i] = Math.min(aLo, bLo);
        promHi[i] = Math.max(aHi, bHi);
      }
      promAlias[i] = -1;
    }
  }
  let constRam: Map<number, [number, number]> | null = null;
  if (a.constRam !== null && b.constRam !== null && a.constRam.size > 0 && b.constRam.size > 0) {
    for (const [k, av] of a.constRam) {
      const bv = b.constRam.get(k);
      if (bv) {
        const lo = Math.min(av[0], bv[0]);
        const hi = Math.max(av[1], bv[1]);
        if (lo > MIN16 || hi < MAX16) {
          constRam ??= new Map();
          constRam.set(k, [lo, hi]);
        }
      }
    }
  }
  return {
    localLo,
    localHi,
    localAlias: [-1, -1],
    promLo,
    promHi,
    promAlias,
    constRam,
  };
}

function clearAliases(env: FlowEnv): void {
  env.localAlias[0] = -1;
  env.localAlias[1] = -1;
  if (env.promAlias !== null) {
    env.promAlias.fill(-1);
  }
}

function isSubset(subLo: number, subHi: number, supLo: number, supHi: number): boolean {
  return subLo >= supLo && subHi <= supHi;
}

function varyMaskNonNeg(lo: number, hi: number): number {
  const diff = lo ^ hi;
  return diff === 0 ? 0 : (1 << (32 - Math.clz32(diff))) - 1;
}

function evalCondInterval(lo: number, hi: number, cond: BranchCond): CondEval {
  switch (cond) {
    case 'JEQ':
      if (lo === 0 && hi === 0) return 'alwaysTrue';
      if (lo > 0 || hi < 0) return 'alwaysFalse';
      return 'unknown';
    case 'JNE':
      if (lo > 0 || hi < 0) return 'alwaysTrue';
      if (lo === 0 && hi === 0) return 'alwaysFalse';
      return 'unknown';
    case 'JLT':
      if (hi < 0) return 'alwaysTrue';
      if (lo >= 0) return 'alwaysFalse';
      return 'unknown';
    case 'JLE':
      if (hi <= 0) return 'alwaysTrue';
      if (lo > 0) return 'alwaysFalse';
      return 'unknown';
    case 'JGT':
      if (lo > 0) return 'alwaysTrue';
      if (hi <= 0) return 'alwaysFalse';
      return 'unknown';
    case 'JGE':
      if (lo >= 0) return 'alwaysTrue';
      if (hi < 0) return 'alwaysFalse';
      return 'unknown';
  }
}

function condBounds(lo: number, hi: number, cond: BranchCond): readonly [number, number] | null {
  let rLo = lo;
  let rHi = hi;
  switch (cond) {
    case 'JEQ':
      rLo = Math.max(rLo, 0);
      rHi = Math.min(rHi, 0);
      break;
    case 'JNE':
      if (rLo === 0 && rHi === 0) return null;
      if (rLo === 0) rLo = 1;
      else if (rHi === 0) rHi = -1;
      break;
    case 'JLT':
      rHi = Math.min(rHi, -1);
      break;
    case 'JLE':
      rHi = Math.min(rHi, 0);
      break;
    case 'JGT':
      rLo = Math.max(rLo, 1);
      break;
    case 'JGE':
      rLo = Math.max(rLo, 0);
      break;
  }
  return rLo <= rHi ? [rLo, rHi] : null;
}

function scanLoopWrites(root: StructuredNode): LoopWrites {
  const out: LoopWrites = {
    writesA: false,
    writesD: false,
    writtenPromSlots: null,
    writtenRamAll: false,
    writtenConstRam: null,
  };
  const markConstRam = (addr: number): void => {
    if (!out.writtenRamAll) {
      out.writtenConstRam ??= new Set();
      out.writtenConstRam.add(addr);
    }
  };
  const walk = (n: StructuredNode): void => {
    switch (n.kind) {
      case 'Seq':
        for (const c of n.nodes) walk(c);
        break;
      case 'Loop':
        walk(n.body);
        break;
      case 'If':
        walk(n.thenBranch);
        if (n.elseBranch) walk(n.elseBranch);
        break;
      case 'SelectIf':
        for (const a of n.assigns) {
          if (a.target.kind === 'Local') {
            if (a.target.slot === LocalSlot.A) out.writesA = true;
            else out.writesD = true;
          } else {
            out.writtenPromSlots ??= new Set();
            out.writtenPromSlots.add(a.target.slot);
          }
        }
        break;
      case 'Guard':
        walk(n.fastBranch);
        walk(n.fallbackBranch);
        break;
      case 'SwitchPc':
        for (const c of n.cases) walk(c.branch);
        walk(n.fallbackBranch);
        break;
      case 'DispatchLoop':
        out.writesA = true;
        out.writesD = true;
        out.writtenRamAll = true;
        for (const c of n.cases) walk(c.body);
        break;
      case 'Ops':
        for (const op of n.ops) {
          if (op.kind === 'SetLocal') {
            if (op.slot === LocalSlot.A) out.writesA = true;
            else out.writesD = true;
          } else if (op.kind === 'SetPromoted') {
            out.writtenPromSlots ??= new Set();
            out.writtenPromSlots.add(op.slot);
          } else if (op.kind === 'StoreRam') {
            if (op.constAddr !== null) markConstRam(op.constAddr);
            else out.writtenRamAll = true;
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
  return out;
}

function getValLo(tables: ScopeTables, v: ValId): number {
  return tables.valLo[v] ?? MIN16;
}

function getValHi(tables: ScopeTables, v: ValId): number {
  return tables.valHi[v] ?? MAX16;
}

function setValRange(
  tables: ScopeTables,
  v: ValId,
  lo: number,
  hi: number,
  noWrap: number,
  def: IrOp | undefined,
): void {
  const prevLo = tables.valLo[v];
  const prevHi = tables.valHi[v];
  const prevNW = tables.valNoWrap[v] ?? 0;
  tables.undoIds.push(v);
  tables.undoLo.push(prevLo ?? MIN16);
  tables.undoHi.push(prevHi ?? MAX16);
  tables.undoNoWrap.push(prevNW);
  tables.valLo[v] = lo;
  tables.valHi[v] = hi;
  tables.valNoWrap[v] = noWrap;
  tables.valDef[v] = def;
}

function unwindTables(tables: ScopeTables, mark: number): void {
  while (tables.undoIds.length > mark) {
    const v = tables.undoIds.pop();
    const lo = tables.undoLo.pop();
    const hi = tables.undoHi.pop();
    const nw = tables.undoNoWrap.pop();
    if (v === undefined || lo === undefined || hi === undefined || nw === undefined) break;
    tables.valLo[v] = lo;
    tables.valHi[v] = hi;
    tables.valNoWrap[v] = nw;
  }
}

function computeAluRange(
  op: Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' }>,
  tables: ScopeTables,
): { readonly lo: number; readonly hi: number; readonly noWrap: boolean } {
  if (op.kind === 'AluUnary') {
    const aLo = getValLo(tables, op.src);
    const aHi = getValHi(tables, op.src);
    switch (op.op) {
      case 'Not':
        return { lo: -aHi - 1, hi: -aLo - 1, noWrap: false };
      case 'Neg':
        if (aLo > MIN16) return { lo: -aHi, hi: -aLo, noWrap: true };
        if (aLo === MIN16 && aHi === MIN16) return { lo: MIN16, hi: MIN16, noWrap: false };
        return { lo: MIN16, hi: MAX16, noWrap: false };
      case 'Inc':
        if (aHi < MAX16) return { lo: aLo + 1, hi: aHi + 1, noWrap: true };
        if (aLo === MAX16) return { lo: MIN16, hi: MIN16, noWrap: false };
        return { lo: MIN16, hi: MAX16, noWrap: false };
      case 'Dec':
        if (aLo > MIN16) return { lo: aLo - 1, hi: aHi - 1, noWrap: true };
        if (aHi === MIN16) return { lo: MAX16, hi: MAX16, noWrap: false };
        return { lo: MIN16, hi: MAX16, noWrap: false };
    }
  }

  const aLo = getValLo(tables, op.lhs);
  const aHi = getValHi(tables, op.lhs);
  const bLo = getValLo(tables, op.rhs);
  const bHi = getValHi(tables, op.rhs);

  switch (op.op) {
    case 'Add': {
      const rawLo = aLo + bLo;
      const rawHi = aHi + bHi;
      if (rawLo >= MIN16 && rawHi <= MAX16) {
        return { lo: rawLo, hi: rawHi, noWrap: true };
      }
      if (rawLo === rawHi) {
        const c = toSigned16(rawLo);
        return { lo: c, hi: c, noWrap: false };
      }
      if (rawLo > MAX16 && rawHi <= 65_535) {
        return { lo: rawLo - 65_536, hi: rawHi - 65_536, noWrap: false };
      }
      if (rawHi < MIN16 && rawLo >= -65_536) {
        return { lo: rawLo + 65_536, hi: rawHi + 65_536, noWrap: false };
      }
      return { lo: MIN16, hi: MAX16, noWrap: false };
    }
    case 'Sub': {
      const rawLo = aLo - bHi;
      const rawHi = aHi - bLo;
      if (rawLo >= MIN16 && rawHi <= MAX16) {
        return { lo: rawLo, hi: rawHi, noWrap: true };
      }
      if (rawLo === rawHi) {
        const c = toSigned16(rawLo);
        return { lo: c, hi: c, noWrap: false };
      }
      if (rawLo > MAX16 && rawHi <= 65_535) {
        return { lo: rawLo - 65_536, hi: rawHi - 65_536, noWrap: false };
      }
      if (rawHi < MIN16 && rawLo >= -65_536) {
        return { lo: rawLo + 65_536, hi: rawHi + 65_536, noWrap: false };
      }
      return { lo: MIN16, hi: MAX16, noWrap: false };
    }
    case 'And': {
      if (aLo === aHi && bLo === bHi) {
        const c = toSigned16(aLo & bLo);
        return { lo: c, hi: c, noWrap: false };
      }
      if (aLo >= 0 && bLo >= 0) {
        const varyA = varyMaskNonNeg(aLo, aHi);
        const varyB = varyMaskNonNeg(bLo, bHi);
        const knownA = aLo & ~varyA;
        const knownB = bLo & ~varyB;
        const possA = aHi | varyA;
        const possB = bHi | varyB;
        const lo = knownA & knownB;
        const hi = Math.min(aHi, bHi, possA & possB);
        return { lo, hi: Math.max(lo, hi), noWrap: false };
      }
      if (bLo >= 0) return { lo: 0, hi: bHi, noWrap: false };
      if (aLo >= 0) return { lo: 0, hi: aHi, noWrap: false };
      if (aHi < 0 && bHi < 0) return { lo: MIN16, hi: -1, noWrap: false };
      return { lo: MIN16, hi: MAX16, noWrap: false };
    }
    case 'Or': {
      if (aLo === aHi && bLo === bHi) {
        const c = toSigned16(aLo | bLo);
        return { lo: c, hi: c, noWrap: false };
      }
      if (aLo >= 0 && bLo >= 0) {
        const varyA = varyMaskNonNeg(aLo, aHi);
        const varyB = varyMaskNonNeg(bLo, bHi);
        const knownA = aLo & ~varyA;
        const knownB = bLo & ~varyB;
        const possA = aHi | varyA;
        const possB = bHi | varyB;
        const lo = Math.max(aLo | knownB, bLo | knownA);
        const hi = Math.min(MAX16, possA | possB);
        return { lo, hi: Math.max(lo, hi), noWrap: false };
      }
      if (aHi < 0 || bHi < 0) return { lo: MIN16, hi: -1, noWrap: false };
      return { lo: MIN16, hi: MAX16, noWrap: false };
    }
    case 'Shl': {
      if (bLo !== bHi) return { lo: MIN16, hi: MAX16, noWrap: false };
      const k = bLo & 31;
      if (k === 0) return { lo: aLo, hi: aHi, noWrap: true };
      if (k >= 16) return { lo: 0, hi: 0, noWrap: false };
      const rawLo = aLo << k;
      const rawHi = aHi << k;
      if (rawLo >= MIN16 && rawHi <= MAX16) {
        return { lo: rawLo, hi: rawHi, noWrap: true };
      }
      if (aLo === aHi) {
        const c = toSigned16(rawLo);
        return { lo: c, hi: c, noWrap: false };
      }
      return { lo: MIN16, hi: MAX16, noWrap: false };
    }
  }
}

function refineVal(tables: ScopeTables, env: FlowEnv, v: ValId, nLo: number, nHi: number): boolean {
  const curLo = getValLo(tables, v);
  const curHi = getValHi(tables, v);
  const lo = Math.max(curLo, nLo);
  const hi = Math.min(curHi, nHi);
  if (lo > hi) return false;
  if (lo !== curLo || hi !== curHi) {
    tables.undoIds.push(v);
    tables.undoLo.push(curLo);
    tables.undoHi.push(curHi);
    tables.undoNoWrap.push(tables.valNoWrap[v] ?? 0);
    tables.valLo[v] = lo;
    tables.valHi[v] = hi;
    // Propagate narrowing to aliased mutable registers (`SetLocal(D, v1); If (v1 JGT)`).
    if (env.localAlias[0] === v) {
      env.localLo[0] = Math.max(env.localLo[0], lo);
      env.localHi[0] = Math.min(env.localHi[0], hi);
    }
    if (env.localAlias[1] === v) {
      env.localLo[1] = Math.max(env.localLo[1], lo);
      env.localHi[1] = Math.min(env.localHi[1], hi);
    }
    if (env.promAlias !== null && env.promLo !== null && env.promHi !== null) {
      for (let s = 0; s < env.promAlias.length; s++) {
        if (env.promAlias[s] === v) {
          env.promLo[s] = Math.max(env.promLo[s] ?? MIN16, lo);
          env.promHi[s] = Math.min(env.promHi[s] ?? MAX16, hi);
        }
      }
    }
  }
  return true;
}

function refineCond(tables: ScopeTables, env: FlowEnv, condVal: ValId, cond: BranchCond): boolean {
  const bounds = condBounds(getValLo(tables, condVal), getValHi(tables, condVal), cond);
  if (!bounds) return false;
  if (!refineVal(tables, env, condVal, bounds[0], bounds[1])) return false;

  const def = tables.valDef[condVal];
  if (!def) return true;

  const vLo = getValLo(tables, condVal);
  const vHi = getValHi(tables, condVal);
  const isEqZero = cond === 'JEQ' && vLo === 0 && vHi === 0;
  const isNoWrap = tables.valNoWrap[condVal] === 1;

  if (isEqZero) {
    if (def.kind === 'AluUnary') {
      if (def.op === 'Inc') return refineVal(tables, env, def.src, -1, -1);
      if (def.op === 'Dec') return refineVal(tables, env, def.src, 1, 1);
      if (def.op === 'Neg') return refineVal(tables, env, def.src, 0, 0);
      return true;
    }
    if (def.kind === 'AluBinary') {
      if (def.op === 'Add') {
        const rLo = getValLo(tables, def.rhs);
        const rHi = getValHi(tables, def.rhs);
        if (rLo === rHi) {
          const t = toSigned16(-rLo);
          return refineVal(tables, env, def.lhs, t, t);
        }
        const lLo = getValLo(tables, def.lhs);
        const lHi = getValHi(tables, def.lhs);
        if (lLo === lHi) {
          const t = toSigned16(-lLo);
          return refineVal(tables, env, def.rhs, t, t);
        }
      } else if (def.op === 'Sub') {
        const lLo = getValLo(tables, def.lhs);
        const lHi = getValHi(tables, def.lhs);
        const rLo = getValLo(tables, def.rhs);
        const rHi = getValHi(tables, def.rhs);
        const iLo = Math.max(lLo, rLo);
        const iHi = Math.min(lHi, rHi);
        if (iLo > iHi) return false;
        return (
          refineVal(tables, env, def.lhs, iLo, iHi) && refineVal(tables, env, def.rhs, iLo, iHi)
        );
      }
    }
    return true;
  }

  if (!isNoWrap) return true;

  if (def.kind === 'AluUnary') {
    if (def.op === 'Inc') return refineVal(tables, env, def.src, vLo - 1, vHi - 1);
    if (def.op === 'Dec') return refineVal(tables, env, def.src, vLo + 1, vHi + 1);
    if (def.op === 'Neg') return refineVal(tables, env, def.src, -vHi, -vLo);
    return true;
  }
  if (def.kind === 'AluBinary') {
    const lLo = getValLo(tables, def.lhs);
    const lHi = getValHi(tables, def.lhs);
    const rLo = getValLo(tables, def.rhs);
    const rHi = getValHi(tables, def.rhs);
    if (def.op === 'Add') {
      if (rLo === rHi) return refineVal(tables, env, def.lhs, vLo - rLo, vHi - rLo);
      if (lLo === lHi) return refineVal(tables, env, def.rhs, vLo - lLo, vHi - lLo);
    } else if (def.op === 'Sub') {
      if (rLo === rHi) return refineVal(tables, env, def.lhs, vLo + rLo, vHi + rLo);
      if (lLo === lHi) return refineVal(tables, env, def.rhs, lLo - vHi, lLo - vLo);
      return (
        refineVal(tables, env, def.lhs, rLo + vLo, rHi + vHi) &&
        refineVal(tables, env, def.rhs, lLo - vHi, lHi - vLo)
      );
    }
  }
  return true;
}

function overlapsGuardRange(guardCtx: GuardContext | null, lo: number, hi: number): boolean {
  if (guardCtx === null || guardCtx.rangeAddrs.size === 0) return false;
  for (const addr of guardCtx.rangeAddrs) {
    if (lo <= addr && addr <= hi) return true;
  }
  return false;
}

function buildGuardChild(
  outerGuard: GuardContext | null,
  outerEnv: FlowEnv,
  checks: readonly GuardCheck[],
): { readonly guard: GuardContext; readonly env: FlowEnv } {
  const baseLo = outerGuard ? new Map(outerGuard.baseLo) : new Map<number, number>();
  const baseHi = outerGuard ? new Map(outerGuard.baseHi) : new Map<number, number>();
  const rangeAddrs = outerGuard ? new Set(outerGuard.rangeAddrs) : new Set<number>();
  const env = cloneEnv(outerEnv);
  clearAliases(env);

  for (const chk of checks) {
    if (chk.kind === 'Range') {
      const lo = Math.max(MIN16, chk.minInclusive);
      const hi = Math.min(MAX16, chk.maxExclusive - 1);
      rangeAddrs.add(chk.ramAddr);
      if (lo <= hi) {
        baseLo.set(chk.ramAddr, lo);
        baseHi.set(chk.ramAddr, hi);
        env.constRam ??= new Map();
        env.constRam.set(chk.ramAddr, [lo, hi]);
      }
    } else if (chk.kind === 'Eq') {
      const v = toSigned16(chk.expectedValue);
      env.constRam ??= new Map();
      env.constRam.set(chk.ramAddr, [v, v]);
    } else if (chk.kind === 'RegEq') {
      const v = toSigned16(chk.expectedValue);
      env.localLo[chk.slot] = v;
      env.localHi[chk.slot] = v;
    }
  }
  return { guard: { baseLo, baseHi, rangeAddrs }, env };
}

function selectAssignsAreIndependent(node: Extract<StructuredNode, { kind: 'SelectIf' }>): boolean {
  if (node.assigns.length <= 1) return true;
  let writtenA = false;
  let writtenD = false;
  let writtenPromMask = 0;
  for (const a of node.assigns) {
    if (a.target.kind === 'Local') {
      if (a.target.slot === LocalSlot.A) writtenA = true;
      else writtenD = true;
    } else {
      writtenPromMask |= 1 << a.target.slot;
    }
  }
  const opMap = new Map<ValId, IrOp>();
  for (const op of node.thenOps) {
    if ('dst' in op) opMap.set(op.dst, op);
  }
  for (const op of node.elseOps) {
    if ('dst' in op) opMap.set(op.dst, op);
  }
  const dependsOnWritten = (v: ValId | null, seen: Set<ValId>): boolean => {
    if (v === null || seen.has(v)) return false;
    seen.add(v);
    const def = opMap.get(v);
    if (!def) return false;
    if (def.kind === 'GetLocal') {
      return def.slot === LocalSlot.A ? writtenA : writtenD;
    }
    if (def.kind === 'GetPromoted') {
      return (writtenPromMask & (1 << def.slot)) !== 0;
    }
    if (def.kind === 'AluUnary') return dependsOnWritten(def.src, seen);
    if (def.kind === 'AluBinary') {
      return dependsOnWritten(def.lhs, seen) || dependsOnWritten(def.rhs, seen);
    }
    return false;
  };
  for (const a of node.assigns) {
    if (dependsOnWritten(a.thenVal, new Set()) || dependsOnWritten(a.elseVal, new Set())) {
      return false;
    }
  }
  return true;
}

function analyzeOpsList(
  ops: readonly IrOp[],
  tables: ScopeTables,
  env: FlowEnv,
  guardCtx: GuardContext | null,
  elideCheckJumps: boolean,
  rewrite: boolean,
  stats: IntervalAnalysisStats | undefined,
): readonly IrOp[] {
  let out: IrOp[] | null = null;
  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    if (!op) continue;
    let nextOp: IrOp | null = op;

    switch (op.kind) {
      case 'Const16': {
        const c = toSigned16(op.value);
        setValRange(tables, op.dst, c, c, 0, op);
        break;
      }
      case 'GetLocal': {
        const lo = env.localLo[op.slot];
        const hi = env.localHi[op.slot];
        setValRange(tables, op.dst, lo, hi, 0, op);
        break;
      }
      case 'SetLocal': {
        const lo = getValLo(tables, op.val);
        const hi = getValHi(tables, op.val);
        env.localLo[op.slot] = lo;
        env.localHi[op.slot] = hi;
        env.localAlias[op.slot] = op.val;
        break;
      }
      case 'GetPromoted': {
        const lo = env.promLo?.[op.slot] ?? MIN16;
        const hi = env.promHi?.[op.slot] ?? MAX16;
        setValRange(tables, op.dst, lo, hi, 0, op);
        break;
      }
      case 'SetPromoted': {
        const lo = getValLo(tables, op.val);
        const hi = getValHi(tables, op.val);
        env.promLo ??= [];
        env.promHi ??= [];
        env.promAlias ??= [];
        env.promLo[op.slot] = lo;
        env.promHi[op.slot] = hi;
        env.promAlias[op.slot] = op.val;
        break;
      }
      case 'GetGuardBase': {
        const lo = guardCtx?.baseLo.get(op.ramAddr) ?? MIN16;
        const hi = guardCtx?.baseHi.get(op.ramAddr) ?? MAX16;
        setValRange(tables, op.dst, lo, hi, 0, op);
        break;
      }
      case 'AluUnary':
      case 'AluBinary': {
        const res = computeAluRange(op, tables);
        const provedNoWrap = res.noWrap || op.noWrap16 === true;
        setValRange(tables, op.dst, res.lo, res.hi, provedNoWrap ? 1 : 0, op);
        if (rewrite && res.noWrap && !op.noWrap16) {
          nextOp = { ...op, noWrap16: true };
          if (stats) stats.noWrapProved++;
        }
        break;
      }
      case 'LoadRam': {
        let valLo = MIN16;
        let valHi = MAX16;
        if (op.constAddr !== null) {
          if (op.constAddr < HACK_KBD_ADDR) {
            const cached = env.constRam?.get(op.constAddr);
            if (cached) {
              valLo = cached[0];
              valHi = cached[1];
            }
          }
        } else {
          const aLo = getValLo(tables, op.addr);
          const aHi = getValHi(tables, op.addr);
          if (aLo === aHi && aLo >= 0 && aLo <= HACK_KBD_ADDR) {
            if (aLo < HACK_KBD_ADDR) {
              const cached = env.constRam?.get(aLo);
              if (cached) {
                valLo = cached[0];
                valHi = cached[1];
              }
            }
            if (rewrite && !op.pureRamGuardSafe && !op.vramGuardSafe) {
              const cls = classifyRamAddress(aLo);
              nextOp = {
                ...op,
                constAddr: aLo,
                regionTag: cls.regionTag,
                effect: cls.effect,
              };
              if (stats) stats.constAddrFolded++;
            }
          } else if (rewrite && !op.pureRamGuardSafe && !op.vramGuardSafe) {
            if (aLo >= 0 && aHi < HACK_VRAM_START) {
              nextOp = { ...op, pureRamGuardSafe: true };
              if (stats) stats.pureRamSafe++;
            } else if (aLo >= HACK_VRAM_START && aHi <= HACK_VRAM_END) {
              nextOp = { ...op, vramGuardSafe: true };
              if (stats) stats.vramSafe++;
            }
          }
        }
        setValRange(tables, op.dst, valLo, valHi, 0, op);
        break;
      }
      case 'StoreRam': {
        const vLo = getValLo(tables, op.val);
        const vHi = getValHi(tables, op.val);
        if (op.constAddr !== null) {
          if (env.constRam !== null && op.constAddr >= 0 && op.constAddr < HACK_KBD_ADDR) {
            if (vLo > MIN16 || vHi < MAX16) {
              env.constRam.set(op.constAddr, [vLo, vHi]);
            } else {
              env.constRam.delete(op.constAddr);
            }
          }
        } else {
          const aLo = getValLo(tables, op.addr);
          const aHi = getValHi(tables, op.addr);
          if (aLo === aHi && aLo >= 0 && aLo < HACK_KBD_ADDR) {
            if (env.constRam !== null) {
              if (vLo > MIN16 || vHi < MAX16) {
                env.constRam.set(aLo, [vLo, vHi]);
              } else {
                env.constRam.delete(aLo);
              }
            }
            if (rewrite && !op.pureRamGuardSafe && !op.vramGuardSafe) {
              const cls = classifyRamAddress(aLo);
              nextOp = {
                ...op,
                constAddr: aLo,
                regionTag: cls.regionTag,
                effect: cls.effect,
              };
              if (stats) stats.constAddrFolded++;
            }
          } else {
            if (env.constRam !== null && env.constRam.size > 0) {
              for (const k of Array.from(env.constRam.keys())) {
                if (aLo <= k && k <= aHi) env.constRam.delete(k);
              }
            }
            if (
              rewrite &&
              !op.pureRamGuardSafe &&
              !op.vramGuardSafe &&
              !overlapsGuardRange(guardCtx, aLo, aHi)
            ) {
              if (aLo >= 0 && aHi < HACK_VRAM_START) {
                nextOp = { ...op, pureRamGuardSafe: true };
                if (stats) stats.pureRamSafe++;
              } else if (aLo >= HACK_VRAM_START && aHi <= HACK_VRAM_END) {
                nextOp = { ...op, vramGuardSafe: true };
                if (stats) stats.vramSafe++;
              }
            }
          }
        }
        break;
      }
      case 'IllegalOpcode':
        setValRange(tables, op.dst, 0, 0, 0, op);
        break;
      case 'CheckJumpTarget': {
        if (rewrite && elideCheckJumps && op.constTarget === null) {
          const tLo = getValLo(tables, op.target);
          const condFalse =
            op.condVal !== undefined &&
            op.cond !== undefined &&
            evalCondInterval(
              getValLo(tables, op.condVal),
              getValHi(tables, op.condVal),
              op.cond,
            ) === 'alwaysFalse';
          if (tLo >= 0 || condFalse) {
            nextOp = null;
            if (stats) stats.checkJumpElided++;
          }
        }
        break;
      }
      case 'AddCycles':
        break;
    }

    if (rewrite && nextOp !== op) {
      out ??= ops.slice(0, i);
      if (nextOp !== null) out.push(nextOp);
    } else if (out !== null && nextOp !== null) {
      out.push(nextOp);
    }
  }
  return out ?? ops;
}

interface AnalyzeResult {
  readonly node: StructuredNode;
  readonly env: FlowEnv | null;
}

function emptySeq(): StructuredNode {
  return { kind: 'Seq', nodes: [] };
}

function isEmptySeq(node: StructuredNode): boolean {
  return node.kind === 'Seq' && node.nodes.length === 0;
}

function analyzeNode(
  node: StructuredNode,
  tables: ScopeTables,
  env: FlowEnv,
  guardCtx: GuardContext | null,
  loopStack: LoopFrame[],
  elideCheckJumps: boolean,
  rewrite: boolean,
  stats: IntervalAnalysisStats | undefined,
): AnalyzeResult {
  switch (node.kind) {
    case 'Seq': {
      let curEnv: FlowEnv | null = env;
      let out: StructuredNode[] | null = null;
      for (let i = 0; i < node.nodes.length; i++) {
        const child = node.nodes[i];
        if (!child) continue;
        if (curEnv === null) {
          if (rewrite) out ??= node.nodes.slice(0, i);
          break;
        }
        const res = analyzeNode(
          child,
          tables,
          curEnv,
          guardCtx,
          loopStack,
          elideCheckJumps,
          rewrite,
          stats,
        );
        curEnv = res.env;
        if (rewrite) {
          const drop = isEmptySeq(res.node);
          if (res.node !== child || drop) {
            out ??= node.nodes.slice(0, i);
            if (!drop) out.push(res.node);
          } else if (out !== null) {
            out.push(res.node);
          }
        }
      }
      return {
        node: out !== null ? { ...node, nodes: out } : node,
        env: curEnv,
      };
    }
    case 'Ops': {
      const nextOps = analyzeOpsList(
        node.ops,
        tables,
        env,
        guardCtx,
        elideCheckJumps,
        rewrite,
        stats,
      );
      return {
        node: nextOps !== node.ops ? { ...node, ops: nextOps } : node,
        env,
      };
    }
    case 'If': {
      const ev = evalCondInterval(
        getValLo(tables, node.condVal),
        getValHi(tables, node.condVal),
        node.cond,
      );
      if (ev === 'alwaysTrue') {
        if (rewrite && stats) stats.branchesFolded++;
        return analyzeNode(
          node.thenBranch,
          tables,
          env,
          guardCtx,
          loopStack,
          elideCheckJumps,
          rewrite,
          stats,
        );
      }
      if (ev === 'alwaysFalse') {
        if (rewrite && stats) stats.branchesFolded++;
        if (node.elseBranch) {
          return analyzeNode(
            node.elseBranch,
            tables,
            env,
            guardCtx,
            loopStack,
            elideCheckJumps,
            rewrite,
            stats,
          );
        }
        return { node: emptySeq(), env };
      }

      const thenEnv = cloneEnv(env);
      const thenMark = tables.undoIds.length;
      const thenFeasible = refineCond(tables, thenEnv, node.condVal, node.cond);
      const thenRes = thenFeasible
        ? analyzeNode(
            node.thenBranch,
            tables,
            thenEnv,
            guardCtx,
            loopStack,
            elideCheckJumps,
            rewrite,
            stats,
          )
        : { node: emptySeq(), env: null };
      unwindTables(tables, thenMark);

      const invCond = invertCond(node.cond);
      const elseEnv = cloneEnv(env);
      const elseMark = tables.undoIds.length;
      const elseFeasible = refineCond(tables, elseEnv, node.condVal, invCond);
      let elseNode: StructuredNode | null = node.elseBranch;
      let elseOutEnv: FlowEnv | null = elseFeasible ? elseEnv : null;
      if (node.elseBranch && elseFeasible) {
        const elseRes = analyzeNode(
          node.elseBranch,
          tables,
          elseEnv,
          guardCtx,
          loopStack,
          elideCheckJumps,
          rewrite,
          stats,
        );
        elseNode = elseRes.node;
        elseOutEnv = elseRes.env;
      } else if (node.elseBranch) {
        elseNode = null;
      }
      unwindTables(tables, elseMark);

      // When `then` never falls through and there is no `else`, the negated condition holds after `If`.
      if (thenRes.env === null && node.elseBranch === null && elseOutEnv !== null) {
        refineCond(tables, elseOutEnv, node.condVal, invCond);
      }

      const joined = joinEnv(thenRes.env, elseOutEnv);
      let nextNode: StructuredNode = node;
      if (rewrite && (thenRes.node !== node.thenBranch || elseNode !== node.elseBranch)) {
        nextNode = { ...node, thenBranch: thenRes.node, elseBranch: elseNode };
      }
      return { node: nextNode, env: joined };
    }
    case 'SelectIf': {
      const ev = evalCondInterval(
        getValLo(tables, node.condVal),
        getValHi(tables, node.condVal),
        node.cond,
      );
      if ((ev === 'alwaysTrue' || ev === 'alwaysFalse') && selectAssignsAreIndependent(node)) {
        const takeThen = ev === 'alwaysTrue';
        const chosenOps = takeThen ? node.thenOps : node.elseOps;
        const chosenCycles = takeThen ? node.thenCycles : node.elseCycles;
        const assignOps: IrOp[] = [];
        for (const a of node.assigns) {
          const val = takeThen ? a.thenVal : a.elseVal;
          if (val === null) continue;
          if (a.target.kind === 'Local') {
            assignOps.push({ kind: 'SetLocal', slot: a.target.slot, val });
          } else {
            assignOps.push({ kind: 'SetPromoted', slot: a.target.slot, val });
          }
        }
        if (chosenCycles > 0) assignOps.push({ kind: 'AddCycles', count: chosenCycles });
        const combined = chosenOps.length > 0 ? [...chosenOps, ...assignOps] : assignOps;
        if (rewrite && stats) stats.branchesFolded++;
        const nextOps = analyzeOpsList(
          combined,
          tables,
          env,
          guardCtx,
          elideCheckJumps,
          rewrite,
          stats,
        );
        return { node: { kind: 'Ops', ops: nextOps }, env };
      }

      const thenEnv = cloneEnv(env);
      const thenMark = tables.undoIds.length;
      refineCond(tables, thenEnv, node.condVal, node.cond);
      const nextThenOps = analyzeOpsList(
        node.thenOps,
        tables,
        thenEnv,
        guardCtx,
        elideCheckJumps,
        rewrite,
        stats,
      );
      const thenValLo: number[] = [];
      const thenValHi: number[] = [];
      for (const a of node.assigns) {
        if (a.thenVal !== null) {
          thenValLo.push(getValLo(tables, a.thenVal));
          thenValHi.push(getValHi(tables, a.thenVal));
        } else {
          thenValLo.push(
            a.target.kind === 'Local'
              ? thenEnv.localLo[a.target.slot]
              : (thenEnv.promLo?.[a.target.slot] ?? MIN16),
          );
          thenValHi.push(
            a.target.kind === 'Local'
              ? thenEnv.localHi[a.target.slot]
              : (thenEnv.promHi?.[a.target.slot] ?? MAX16),
          );
        }
      }
      unwindTables(tables, thenMark);

      const elseEnv = cloneEnv(env);
      const elseMark = tables.undoIds.length;
      refineCond(tables, elseEnv, node.condVal, invertCond(node.cond));
      const nextElseOps = analyzeOpsList(
        node.elseOps,
        tables,
        elseEnv,
        guardCtx,
        elideCheckJumps,
        rewrite,
        stats,
      );
      for (let i = 0; i < node.assigns.length; i++) {
        const a = node.assigns[i];
        if (!a) continue;
        const eLo =
          a.elseVal !== null
            ? getValLo(tables, a.elseVal)
            : a.target.kind === 'Local'
              ? elseEnv.localLo[a.target.slot]
              : (elseEnv.promLo?.[a.target.slot] ?? MIN16);
        const eHi =
          a.elseVal !== null
            ? getValHi(tables, a.elseVal)
            : a.target.kind === 'Local'
              ? elseEnv.localHi[a.target.slot]
              : (elseEnv.promHi?.[a.target.slot] ?? MAX16);
        const lo = Math.min(thenValLo[i] ?? MIN16, eLo);
        const hi = Math.max(thenValHi[i] ?? MAX16, eHi);
        if (a.target.kind === 'Local') {
          env.localLo[a.target.slot] = lo;
          env.localHi[a.target.slot] = hi;
          env.localAlias[a.target.slot] = -1;
        } else {
          env.promLo ??= [];
          env.promHi ??= [];
          env.promAlias ??= [];
          env.promLo[a.target.slot] = lo;
          env.promHi[a.target.slot] = hi;
          env.promAlias[a.target.slot] = -1;
        }
      }
      unwindTables(tables, elseMark);

      const nextNode =
        rewrite && (nextThenOps !== node.thenOps || nextElseOps !== node.elseOps)
          ? { ...node, thenOps: nextThenOps, elseOps: nextElseOps }
          : node;
      return { node: nextNode, env };
    }
    case 'Loop': {
      const writes = scanLoopWrites(node.body);
      const entryEnv = cloneEnv(env);
      clearAliases(entryEnv);

      // Seed promoted slots declared by this loop from pre-loop constRam before clearing written RAM.
      const promSlotIds: number[] = [];
      if (node.promotedSlots && node.promotedSlots.length > 0) {
        entryEnv.promLo ??= [];
        entryEnv.promHi ??= [];
        entryEnv.promAlias ??= [];
        for (const s of node.promotedSlots) {
          promSlotIds.push(s.slot);
          const cached = s.kind === 'ConstRam' ? env.constRam?.get(s.ramAddr) : undefined;
          entryEnv.promLo[s.slot] = cached ? cached[0] : MIN16;
          entryEnv.promHi[s.slot] = cached ? cached[1] : MAX16;
          entryEnv.promAlias[s.slot] = -1;
        }
      }

      if (writes.writtenRamAll) {
        entryEnv.constRam = null;
      } else if (writes.writtenConstRam !== null && entryEnv.constRam !== null) {
        for (const addr of writes.writtenConstRam) entryEnv.constRam.delete(addr);
      }

      const modProm: number[] = [];
      if (writes.writtenPromSlots !== null) {
        for (const s of writes.writtenPromSlots) modProm.push(s);
      }
      for (const s of promSlotIds) {
        if (entryEnv.promLo?.[s] === undefined) modProm.push(s);
      }

      const buildHeader = (
        srcLoA: number,
        srcHiA: number,
        srcLoD: number,
        srcHiD: number,
        srcPromLo: readonly number[] | null,
        srcPromHi: readonly number[] | null,
      ): FlowEnv => {
        const h = cloneEnv(entryEnv);
        clearAliases(h);
        if (writes.writesA) {
          h.localLo[0] = srcLoA;
          h.localHi[0] = srcHiA;
        }
        if (writes.writesD) {
          h.localLo[1] = srcLoD;
          h.localHi[1] = srcHiD;
        }
        if (h.promLo !== null && h.promHi !== null) {
          for (const s of modProm) {
            h.promLo[s] = srcPromLo?.[s] ?? MIN16;
            h.promHi[s] = srcPromHi?.[s] ?? MAX16;
          }
        }
        return h;
      };

      const dryRun = (header: FlowEnv): LoopFrame => {
        const frame: LoopFrame = { label: node.label, backEnv: null, breakEnv: null };
        const mark = tables.undoIds.length;
        loopStack.push(frame);
        analyzeNode(
          node.body,
          tables,
          cloneEnv(header),
          guardCtx,
          loopStack,
          elideCheckJumps,
          false,
          undefined,
        );
        loopStack.pop();
        unwindTables(tables, mark);
        return frame;
      };

      // Check whether any modified slot enters with a bounded range worth proving inductively.
      let anyBoundedEntry =
        (writes.writesA && (entryEnv.localLo[0] > MIN16 || entryEnv.localHi[0] < MAX16)) ||
        (writes.writesD && (entryEnv.localLo[1] > MIN16 || entryEnv.localHi[1] < MAX16));
      if (!anyBoundedEntry && entryEnv.promLo !== null && entryEnv.promHi !== null) {
        for (const s of modProm) {
          if ((entryEnv.promLo[s] ?? MIN16) > MIN16 || (entryEnv.promHi[s] ?? MAX16) < MAX16) {
            anyBoundedEntry = true;
            break;
          }
        }
      }

      let provenHeader: FlowEnv = buildHeader(MIN16, MAX16, MIN16, MAX16, null, null);
      if (anyBoundedEntry) {
        // Dry pass from entry ranges to infer inductive widening direction.
        const firstFrame = dryRun(entryEnv);
        const inferCand = (
          eLo: number,
          eHi: number,
          bLo: number | undefined,
          bHi: number | undefined,
        ): [number, number] => {
          if (bLo === undefined || bHi === undefined) return [eLo, eHi];
          if (eLo >= 0 && bLo >= eLo && bHi > eHi) return [eLo, MAX16];
          if (eLo >= 0 && bHi <= eHi && bLo < eLo) return [0, eHi];
          if (eHi < MAX16 && bHi <= eHi) return [MIN16, eHi];
          if (eLo > MIN16 && bLo >= eLo) return [eLo, MAX16];
          return [Math.min(eLo, bLo), Math.max(eHi, bHi)];
        };

        const candA = writes.writesA
          ? inferCand(
              entryEnv.localLo[0],
              entryEnv.localHi[0],
              firstFrame.backEnv?.localLo[0],
              firstFrame.backEnv?.localHi[0],
            )
          : [entryEnv.localLo[0], entryEnv.localHi[0]];
        const candD = writes.writesD
          ? inferCand(
              entryEnv.localLo[1],
              entryEnv.localHi[1],
              firstFrame.backEnv?.localLo[1],
              firstFrame.backEnv?.localHi[1],
            )
          : [entryEnv.localLo[1], entryEnv.localHi[1]];
        const candPromLo = entryEnv.promLo ? entryEnv.promLo.slice() : null;
        const candPromHi = entryEnv.promHi ? entryEnv.promHi.slice() : null;
        if (candPromLo !== null && candPromHi !== null) {
          for (const s of modProm) {
            const c = inferCand(
              entryEnv.promLo?.[s] ?? MIN16,
              entryEnv.promHi?.[s] ?? MAX16,
              firstFrame.backEnv?.promLo?.[s],
              firstFrame.backEnv?.promHi?.[s],
            );
            candPromLo[s] = c[0];
            candPromHi[s] = c[1];
          }
        }

        let candHeader = buildHeader(
          candA[0] ?? MIN16,
          candA[1] ?? MAX16,
          candD[0] ?? MIN16,
          candD[1] ?? MAX16,
          candPromLo,
          candPromHi,
        );
        let verified = false;
        for (let iter = 0; iter < MAX_LOOP_VERIFY_ITERS; iter++) {
          const checkFrame = dryRun(candHeader);
          const back = checkFrame.backEnv;
          if (back === null) {
            verified = true;
            break;
          }
          let ok = true;
          if (
            writes.writesA &&
            !isSubset(
              back.localLo[0],
              back.localHi[0],
              candHeader.localLo[0],
              candHeader.localHi[0],
            )
          ) {
            candHeader.localLo[0] = MIN16;
            candHeader.localHi[0] = MAX16;
            ok = false;
          }
          if (
            writes.writesD &&
            !isSubset(
              back.localLo[1],
              back.localHi[1],
              candHeader.localLo[1],
              candHeader.localHi[1],
            )
          ) {
            candHeader.localLo[1] = MIN16;
            candHeader.localHi[1] = MAX16;
            ok = false;
          }
          if (candHeader.promLo !== null && candHeader.promHi !== null) {
            for (const s of modProm) {
              const bLo = back.promLo?.[s] ?? MIN16;
              const bHi = back.promHi?.[s] ?? MAX16;
              if (
                !isSubset(bLo, bHi, candHeader.promLo[s] ?? MIN16, candHeader.promHi[s] ?? MAX16)
              ) {
                candHeader.promLo[s] = MIN16;
                candHeader.promHi[s] = MAX16;
                ok = false;
              }
            }
          }
          if (ok) {
            // Optionally try 1 tightening step (`join(entry, back)`) and accept only if inductive.
            if (iter === 0) {
              const tight = buildHeader(
                Math.min(entryEnv.localLo[0], back.localLo[0]),
                Math.max(entryEnv.localHi[0], back.localHi[0]),
                Math.min(entryEnv.localLo[1], back.localLo[1]),
                Math.max(entryEnv.localHi[1], back.localHi[1]),
                entryEnv.promLo
                  ? entryEnv.promLo.map((v, i) => Math.min(v, back.promLo?.[i] ?? MIN16))
                  : null,
                entryEnv.promHi
                  ? entryEnv.promHi.map((v, i) => Math.max(v, back.promHi?.[i] ?? MAX16))
                  : null,
              );
              const tCheck = dryRun(tight);
              const tBack = tCheck.backEnv;
              let tightOk = true;
              if (tBack !== null) {
                if (
                  writes.writesA &&
                  !isSubset(tBack.localLo[0], tBack.localHi[0], tight.localLo[0], tight.localHi[0])
                ) {
                  tightOk = false;
                }
                if (
                  writes.writesD &&
                  !isSubset(tBack.localLo[1], tBack.localHi[1], tight.localLo[1], tight.localHi[1])
                ) {
                  tightOk = false;
                }
                if (tightOk && tight.promLo !== null && tight.promHi !== null) {
                  for (const s of modProm) {
                    if (
                      !isSubset(
                        tBack.promLo?.[s] ?? MIN16,
                        tBack.promHi?.[s] ?? MAX16,
                        tight.promLo[s] ?? MIN16,
                        tight.promHi[s] ?? MAX16,
                      )
                    ) {
                      tightOk = false;
                      break;
                    }
                  }
                }
              }
              if (tightOk) candHeader = tight;
            }
            verified = true;
            break;
          }
        }
        if (verified) {
          provenHeader = candHeader;
          if (rewrite && stats) {
            const bounded =
              (writes.writesA &&
                (provenHeader.localLo[0] > MIN16 || provenHeader.localHi[0] < MAX16)) ||
              (writes.writesD &&
                (provenHeader.localLo[1] > MIN16 || provenHeader.localHi[1] < MAX16)) ||
              (provenHeader.promLo !== null &&
                provenHeader.promHi !== null &&
                modProm.some(
                  (s) =>
                    (provenHeader.promLo?.[s] ?? MIN16) > MIN16 ||
                    (provenHeader.promHi?.[s] ?? MAX16) < MAX16,
                ));
            if (bounded) stats.loopsBounded++;
          }
        }
      }

      // Final pass with proven inductive invariant.
      const finalFrame: LoopFrame = { label: node.label, backEnv: null, breakEnv: null };
      const mark = tables.undoIds.length;
      loopStack.push(finalFrame);
      const bodyRes = analyzeNode(
        node.body,
        tables,
        cloneEnv(provenHeader),
        guardCtx,
        loopStack,
        elideCheckJumps,
        rewrite,
        stats,
      );
      loopStack.pop();
      unwindTables(tables, mark);

      const postEnv = joinEnv(bodyRes.env, finalFrame.breakEnv);
      const nextNode =
        rewrite && bodyRes.node !== node.body ? { ...node, body: bodyRes.node } : node;
      return { node: nextNode, env: postEnv };
    }
    case 'Br': {
      for (let i = loopStack.length - 1; i >= 0; i--) {
        const frame = loopStack[i];
        if (frame?.label === node.label) {
          frame.backEnv = joinEnv(frame.backEnv, env);
          break;
        }
      }
      return { node, env: null };
    }
    case 'Break': {
      for (let i = loopStack.length - 1; i >= 0; i--) {
        const frame = loopStack[i];
        if (frame?.label === node.label) {
          frame.breakEnv = joinEnv(frame.breakEnv, env);
          break;
        }
      }
      return { node, env: null };
    }
    case 'Guard': {
      // Guard fast/fallback branches may reuse ValIds, so each gets isolated ScopeTables.
      const fastCtx = buildGuardChild(guardCtx, env, node.checks);
      const fastRes = analyzeNode(
        node.fastBranch,
        createScopeTables(),
        fastCtx.env,
        fastCtx.guard,
        loopStack,
        elideCheckJumps,
        rewrite,
        stats,
      );
      const fallbackEnv = cloneEnv(env);
      clearAliases(fallbackEnv);
      const fallbackRes = analyzeNode(
        node.fallbackBranch,
        createScopeTables(),
        fallbackEnv,
        guardCtx,
        loopStack,
        elideCheckJumps,
        rewrite,
        stats,
      );
      const nextNode =
        rewrite && (fastRes.node !== node.fastBranch || fallbackRes.node !== node.fallbackBranch)
          ? { ...node, fastBranch: fastRes.node, fallbackBranch: fallbackRes.node }
          : node;
      return { node: nextNode, env: joinEnv(fastRes.env, fallbackRes.env) };
    }
    case 'SwitchPc': {
      let outCases: (typeof node.cases)[number][] | null = null;
      let merged: FlowEnv | null = null;
      for (let i = 0; i < node.cases.length; i++) {
        const c = node.cases[i];
        if (!c) continue;
        const cEnv = cloneEnv(env);
        const mark = tables.undoIds.length;
        const pcVal = toSigned16(c.targetPc);
        refineVal(tables, cEnv, node.targetVal, pcVal, pcVal);
        const cRes = analyzeNode(
          c.branch,
          tables,
          cEnv,
          guardCtx,
          loopStack,
          elideCheckJumps,
          rewrite,
          stats,
        );
        unwindTables(tables, mark);
        merged = joinEnv(merged, cRes.env);
        if (rewrite && cRes.node !== c.branch) {
          outCases ??= node.cases.slice(0, i);
          outCases.push({ ...c, branch: cRes.node });
        } else if (outCases !== null) {
          outCases.push(c);
        }
      }
      const fbRes = analyzeNode(
        node.fallbackBranch,
        tables,
        cloneEnv(env),
        guardCtx,
        loopStack,
        elideCheckJumps,
        rewrite,
        stats,
      );
      merged = joinEnv(merged, fbRes.env);
      const nextNode =
        rewrite && (outCases !== null || fbRes.node !== node.fallbackBranch)
          ? {
              ...node,
              cases: outCases ?? node.cases,
              fallbackBranch: fbRes.node,
            }
          : node;
      return { node: nextNode, env: merged };
    }
    case 'DispatchLoop': {
      // Conservative pass-through: DispatchLoop bodies are unstructured case dispatches.
      return { node, env: createFullEnv() };
    }
    case 'ExitCond': {
      const ev = evalCondInterval(
        getValLo(tables, node.condVal),
        getValHi(tables, node.condVal),
        node.cond,
      );
      if (ev === 'alwaysTrue' || ev === 'alwaysFalse') {
        if (rewrite && stats) stats.branchesFolded++;
        return {
          node: {
            kind: 'Exit',
            target: ev === 'alwaysTrue' ? node.trueTarget : node.falseTarget,
            ...(node.coldExit ? { coldExit: node.coldExit } : {}),
          },
          env: null,
        };
      }
      return { node, env: null };
    }
    case 'Exit':
      return { node, env: null };
    case 'Safepoint':
    case 'SetDispatch':
      return { node, env };
  }
}

/**
 * Runs forward intra-region e-SSA `[lo..hi]` interval and loop induction-variable range
 * analysis on a `StructuredRegion` whose input ALU ops are still signed 16-bit exact.
 */
export function optimizeIntervals(
  structured: StructuredRegion,
  profile: CompileProfile,
  stats?: IntervalAnalysisStats,
): StructuredRegion {
  const elideCheckJumps =
    profile.illegalAccessMode !== IllegalAccessMode.IGNORE && !profile.allowHighBitJump;
  const res = analyzeNode(
    structured.body,
    createScopeTables(),
    createFullEnv(),
    null,
    [],
    elideCheckJumps,
    true,
    stats,
  );
  if (res.node === structured.body) {
    return structured;
  }
  return { ...structured, body: res.node };
}
