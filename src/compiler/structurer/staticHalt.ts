/**
 * Purpose: Target-agnostic compile-time static fast-halt detection pass operating on
 * `StructuredRegion` trees (shared between Step 1 JS-JIT and Step 2 WASM-JIT). Annotates
 * provable zero-exit constant-state `Loop` bodies and 1-instruction `0;JMP` self-jumps
 * so live execution stops on the exact first-pass halt cycle with zero normal-block overhead.
 * Public API: markStaticHalts().
 * Usage: const annotated = markStaticHalts(structured, rom, romLength, profile);
 */

import {
  HACK_DEST_MASK,
  HACK_INSTR_C_BIT,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_MASK,
  HACK_RAM_SIZE,
  isStandardAluControl,
} from '../../platforms/hack/isa.js';
import {
  GUARDED_PTR_MAX_OFFSET,
  GUARDED_PTR_MIN_OFFSET,
  LocalSlot,
  type IrOp,
  type ValId,
} from '../ir/ssaIr.js';
import type { CompileProfile } from '../profile.js';
import type { GuardCheck, StructuredNode, StructuredRegion } from './structuredIr.js';

interface PureRangeBound {
  readonly minInclusive: number;
  readonly maxExclusive: number;
}

interface GuardOrigin {
  readonly ramAddr: number;
  readonly offset: number;
}

interface GuardedRange {
  readonly min: number;
  readonly max: number;
}

function isPureUnconditionalNoDestJump(instr: number, hardwareAlu: boolean): boolean {
  if ((instr & HACK_INSTR_C_BIT) === 0) return false;
  if ((instr & HACK_INSTR_MEM_READ_BIT) !== 0) return false;
  if ((instr & HACK_DEST_MASK) !== 0) return false;
  if ((instr & HACK_JUMP_MASK) !== HACK_JUMP_MASK) return false;
  return hardwareAlu || isStandardAluControl((instr >>> 6) & 0x3f);
}

function extendPureRanges(
  outer: ReadonlyMap<number, PureRangeBound>,
  checks: readonly GuardCheck[],
): ReadonlyMap<number, PureRangeBound> {
  let next: Map<number, PureRangeBound> | null = null;
  for (const chk of checks) {
    if (chk.kind === 'Range' && chk.maxExclusive <= HACK_RAM_SIZE) {
      next ??= new Map(outer);
      const prev = next.get(chk.ramAddr);
      next.set(
        chk.ramAddr,
        prev
          ? {
              minInclusive: Math.max(prev.minInclusive, chk.minInclusive),
              maxExclusive: Math.min(prev.maxExclusive, chk.maxExclusive),
            }
          : { minInclusive: chk.minInclusive, maxExclusive: chk.maxExclusive },
      );
    }
  }
  return next ?? outer;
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

function isStaticHaltLoop(
  loop: Extract<StructuredNode, { kind: 'Loop' }>,
  enclosingRanges: ReadonlyMap<number, PureRangeBound>,
): boolean {
  const flat: StructuredNode[] = [];
  flattenSeq(loop.body, flat);

  let phase: 'ops' | 'after_safepoint' = 'ops';
  let opsCount = 0;
  let safepointCount = 0;
  let totalAddCycles = 0;
  const opsList: (readonly IrOp[])[] = [];

  for (const child of flat) {
    if (child.kind === 'Ops') {
      if (phase !== 'ops') return false;
      opsCount++;
      opsList.push(child.ops);
    } else if (child.kind === 'Safepoint') {
      if (phase !== 'ops' || safepointCount > 0) return false;
      safepointCount = 1;
      phase = 'after_safepoint';
    } else if (child.kind === 'Br') {
      if (phase !== 'after_safepoint' || child.label !== loop.label) return false;
    } else {
      return false;
    }
  }

  if (opsCount === 0 || safepointCount !== 1) return false;

  const constVals = new Map<ValId, number>();
  const guardOrigins = new Map<ValId, GuardOrigin>();
  const usedGuardBaseAddrs = new Set<number>();
  const constStoreAddrs = new Set<number>();
  const guardedStoreRanges: GuardedRange[] = [];

  for (const ops of opsList) {
    for (const op of ops) {
      switch (op.kind) {
        case 'Const16':
          constVals.set(op.dst, op.value);
          break;
        case 'AddCycles':
          totalAddCycles += op.count;
          break;
        case 'SetLocal':
          break;
        case 'GetGuardBase':
          if (!enclosingRanges.has(op.ramAddr)) return false;
          guardOrigins.set(op.dst, { ramAddr: op.ramAddr, offset: 0 });
          usedGuardBaseAddrs.add(op.ramAddr);
          break;
        case 'AluUnary': {
          const orig = guardOrigins.get(op.src);
          if (orig && (op.op === 'Inc' || op.op === 'Dec')) {
            const nextOff = orig.offset + (op.op === 'Inc' ? 1 : -1);
            if (nextOff >= GUARDED_PTR_MIN_OFFSET && nextOff <= GUARDED_PTR_MAX_OFFSET) {
              guardOrigins.set(op.dst, { ramAddr: orig.ramAddr, offset: nextOff });
            }
          }
          break;
        }
        case 'AluBinary': {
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
          break;
        }
        case 'StoreRam': {
          if (op.constAddr !== null && op.constAddr >= 0 && op.constAddr < HACK_RAM_SIZE) {
            constStoreAddrs.add(op.constAddr);
            break;
          }
          if (op.pureRamGuardSafe === true) {
            const orig = guardOrigins.get(op.addr);
            if (!orig) return false;
            const range = enclosingRanges.get(orig.ramAddr);
            if (!range) return false;
            const min = range.minInclusive + orig.offset;
            const max = range.maxExclusive + orig.offset;
            if (min < 0 || max > HACK_RAM_SIZE) return false;
            guardedStoreRanges.push({ min, max });
            break;
          }
          return false;
        }
        case 'LoadRam':
        case 'GetLocal':
        case 'GetPromoted':
        case 'SetPromoted':
        case 'IllegalOpcode':
        case 'CheckJumpTarget':
          return false;
      }
    }
  }

  if (totalAddCycles <= 0) return false;

  // Ensure no store inside the loop can mutate any hoisted guard base pointer.
  for (const r of usedGuardBaseAddrs) {
    if (constStoreAddrs.has(r)) return false;
    for (const gr of guardedStoreRanges) {
      if (r >= gr.min && r < gr.max) return false;
    }
  }

  return true;
}

function opsEndsAtPc(node: StructuredNode, pc: number): boolean {
  if (node.kind !== 'Ops') return false;
  const lastRange =
    node.pcRanges && node.pcRanges.length > 0
      ? (node.pcRanges[node.pcRanges.length - 1] ?? null)
      : node.startPc !== undefined && node.endPc !== undefined
        ? { startPc: node.startPc, endPc: node.endPc }
        : null;
  return lastRange !== null && lastRange.startPc <= pc && lastRange.endPc === pc + 1;
}

function tryMarkStandaloneSelfHalt(
  structured: StructuredRegion,
  rom: Uint16Array,
  romLength: number,
  profile: CompileProfile,
): StructuredRegion | null {
  if (structured.hasLoop || structured.entryPc >= romLength) return null;
  if (!isPureUnconditionalNoDestJump(rom[structured.entryPc] ?? 0, profile.hardwareAlu)) {
    return null;
  }

  const flat: StructuredNode[] = [];
  flattenSeq(structured.body, flat);
  if (flat.length !== 2) return null;

  const opsNode = flat[0];
  const exitNode = flat[1];
  if (
    !opsNode ||
    !exitNode ||
    opsNode.kind !== 'Ops' ||
    exitNode.kind !== 'Exit' ||
    exitNode.target.kind !== 'Indirect'
  ) {
    return null;
  }

  let vA: ValId | null = null;
  let totalCycles = 0;
  const unusedConsts = new Set<ValId>();

  for (const op of opsNode.ops) {
    switch (op.kind) {
      case 'GetLocal':
        if (op.slot !== LocalSlot.A || vA !== null) return null;
        vA = op.dst;
        break;
      case 'AddCycles':
        totalCycles += op.count;
        break;
      case 'Const16':
        unusedConsts.add(op.dst);
        break;
      default:
        return null;
    }
  }

  if (vA === null || totalCycles !== 1 || exitNode.target.targetVal !== vA) {
    return null;
  }

  const annotatedExit: StructuredNode = { ...exitNode, selfHaltPc: structured.entryPc };
  if (structured.body.kind === 'Seq' && structured.body.nodes.length === 2) {
    return {
      ...structured,
      body: { kind: 'Seq', nodes: [opsNode, annotatedExit] },
    };
  }
  return {
    ...structured,
    body: { kind: 'Seq', nodes: [opsNode, annotatedExit] },
  };
}

/**
 * Annotates provable compile-time static halts (`Loop.staticHalt`, `Exit.staticHalt`, and
 * `Exit.selfHaltPc`) on a `StructuredRegion`. Returns the original reference untouched when
 * no static halts are found.
 */
export function markStaticHalts(
  structured: StructuredRegion,
  rom: Uint16Array,
  romLength: number,
  profile: CompileProfile,
): StructuredRegion {
  const selfHalt = tryMarkStandaloneSelfHalt(structured, rom, romLength, profile);
  if (selfHalt) {
    return selfHalt;
  }

  const isFusedSelfHaltExit = (
    prev: StructuredNode | undefined,
    exitNode: Extract<StructuredNode, { kind: 'Exit' }>,
  ): boolean => {
    if (!prev || exitNode.target.kind !== 'Direct') return false;
    const nextPc = exitNode.target.nextPc;
    if (nextPc >= romLength) return false;
    if (!isPureUnconditionalNoDestJump(rom[nextPc] ?? 0, profile.hardwareAlu)) return false;
    const constA = exitNode.coldExit?.exitConstA;
    if (constA === undefined || constA === null || (constA & 0x7fff) !== nextPc) return false;
    return opsEndsAtPc(prev, nextPc);
  };

  const visit = (
    node: StructuredNode,
    enclosingRanges: ReadonlyMap<number, PureRangeBound>,
  ): StructuredNode => {
    switch (node.kind) {
      case 'Seq': {
        let seqChanged = false;
        const nextNodes = node.nodes.slice();
        for (let i = 0; i < nextNodes.length; i++) {
          const child = nextNodes[i];
          if (!child) continue;
          let updated: StructuredNode;
          if (child.kind === 'Exit' && i > 0 && isFusedSelfHaltExit(nextNodes[i - 1], child)) {
            updated = child.staticHalt ? child : { ...child, staticHalt: true };
          } else {
            updated = visit(child, enclosingRanges);
          }
          if (updated !== child) {
            nextNodes[i] = updated;
            seqChanged = true;
          }
        }
        return seqChanged ? { ...node, nodes: nextNodes } : node;
      }
      case 'Loop': {
        if (isStaticHaltLoop(node, enclosingRanges)) {
          return node.staticHalt ? node : { ...node, staticHalt: true };
        }
        const nextBody = visit(node.body, enclosingRanges);
        return nextBody !== node.body ? { ...node, body: nextBody } : node;
      }
      case 'If': {
        const nextThen = visit(node.thenBranch, enclosingRanges);
        const nextElse = node.elseBranch ? visit(node.elseBranch, enclosingRanges) : null;
        if (nextThen !== node.thenBranch || nextElse !== node.elseBranch) {
          return { ...node, thenBranch: nextThen, elseBranch: nextElse };
        }
        return node;
      }
      case 'Guard': {
        const fastRanges = extendPureRanges(enclosingRanges, node.checks);
        const nextFast = visit(node.fastBranch, fastRanges);
        const nextFallback = visit(node.fallbackBranch, enclosingRanges);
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
          const nextBranch = visit(c.branch, enclosingRanges);
          if (nextBranch !== c.branch) {
            nextCases[i] = { ...c, branch: nextBranch };
            casesChanged = true;
          }
        }
        const nextFallback = visit(node.fallbackBranch, enclosingRanges);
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
          const nextBody = visit(c.body, enclosingRanges);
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

  const nextBody = visit(structured.body, new Map<number, PureRangeBound>());
  return nextBody !== structured.body ? { ...structured, body: nextBody } : structured;
}
