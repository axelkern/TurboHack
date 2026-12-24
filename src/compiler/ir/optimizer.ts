/**
 * Purpose: Target-agnostic SSA IR optimization passes preserving 100% bit- and cycle-exact Hack
 * semantics: constant/algebraic folding, branch-implied & cross-block A/D constant propagation,
 * associative re-association, doubling-to-shift folding, intra-block pure RAM forwarding, DCE, and
 * fault-safe cycle folding.
 * Public API: optimizeRegion(), runConstantAndAlgebraicPass(), runCrossBlockConstPropPass(),
 * runConstRamForwardingPass(), runDeadCodeAndCycleFoldPass().
 * Usage: const opt = optimizeRegion(ir, profile);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import { HACK_KBD_ADDR, HACK_RAM_SIZE, toSigned16 } from '../../platforms/hack/isa.js';
import type { CompileProfile } from '../profile.js';
import {
  classifyRamAddress,
  evalBranchCond,
  isAddrInSafeIntervals,
  LocalSlot,
  type ExitTarget,
  type FaultMeta,
  type IrBlock,
  type IrOp,
  type IrRegion,
  type IrTerm,
  type PcRange,
  type SafeRamInterval,
  type ValId,
} from './ssaIr.js';

/** Optional configuration controlling `optimizeRegion()` passes. */
export interface OptimizeRegionOptions {
  readonly enableLinearFusion?: boolean;
  readonly eliminateExitLocals?: boolean;
  readonly forceLiveEntryA?: boolean;
  readonly forceLiveEntryD?: boolean;
  readonly maxRounds?: number;
}

function updateBlockExitAliases(
  block: {
    exitA: ValId | null;
    exitD: ValId | null;
    exitConstA: number | null;
    exitConstD: number | null;
  },
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): void {
  if (block.exitA !== null) {
    const resolvedA = resolveVal(aliasMap, block.exitA);
    const constA = constMap.get(resolvedA);
    if (constA !== undefined) {
      block.exitConstA = constA;
      block.exitA = null;
    } else {
      block.exitA = resolvedA;
    }
  }
  if (block.exitD !== null) {
    const resolvedD = resolveVal(aliasMap, block.exitD);
    const constD = constMap.get(resolvedD);
    if (constD !== undefined) {
      block.exitConstD = constD;
      block.exitD = null;
    } else {
      block.exitD = resolvedD;
    }
  }
}

function resolveVal(aliasMap: ReadonlyMap<ValId, ValId>, v: ValId): ValId {
  let cur = v;
  for (;;) {
    const next = aliasMap.get(cur);
    if (next === undefined || next === cur) {
      return cur;
    }
    cur = next;
  }
}

function rewriteFaultMeta(
  fault: FaultMeta | undefined,
  aliasMap: ReadonlyMap<ValId, ValId>,
): FaultMeta | undefined {
  if (!fault) return undefined;
  return {
    pc: fault.pc,
    preA: resolveVal(aliasMap, fault.preA),
    preD: resolveVal(aliasMap, fault.preD),
  };
}

function rewriteExitTarget(
  target: ExitTarget,
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): ExitTarget {
  if (target.kind === 'Direct') {
    return target;
  }
  const v = resolveVal(aliasMap, target.targetVal);
  const c = constMap.get(v);
  if (c !== undefined) {
    return { kind: 'Direct', nextPc: c & 0x7fff };
  }
  return { kind: 'Indirect', targetVal: v };
}

function rewriteTerm(
  term: IrTerm,
  aliasMap: ReadonlyMap<ValId, ValId>,
  constMap: ReadonlyMap<ValId, number>,
): IrTerm {
  switch (term.kind) {
    case 'Jump':
      return term;
    case 'Exit':
      return { kind: 'Exit', target: rewriteExitTarget(term.target, aliasMap, constMap) };
    case 'Branch': {
      const condVal = resolveVal(aliasMap, term.condVal);
      const c = constMap.get(condVal);
      if (c !== undefined) {
        return {
          kind: 'Jump',
          targetBlock: evalBranchCond(term.cond, c) ? term.trueBlock : term.falseBlock,
        };
      }
      return { ...term, condVal };
    }
    case 'BranchExit': {
      const condVal = resolveVal(aliasMap, term.condVal);
      const exitTarget = rewriteExitTarget(term.exitTarget, aliasMap, constMap);
      const c = constMap.get(condVal);
      if (c !== undefined) {
        const takeTrue = evalBranchCond(term.cond, c);
        if (takeTrue === term.internalOnTrue) {
          return { kind: 'Jump', targetBlock: term.internalBlock };
        }
        return { kind: 'Exit', target: exitTarget };
      }
      return { ...term, condVal, exitTarget };
    }
    case 'ExitCond': {
      const condVal = resolveVal(aliasMap, term.condVal);
      const trueTarget = rewriteExitTarget(term.trueTarget, aliasMap, constMap);
      const falseTarget = rewriteExitTarget(term.falseTarget, aliasMap, constMap);
      const c = constMap.get(condVal);
      if (c !== undefined) {
        return { kind: 'Exit', target: evalBranchCond(term.cond, c) ? trueTarget : falseTarget };
      }
      return { ...term, condVal, trueTarget, falseTarget };
    }
    case 'PicSwitch': {
      const targetVal = resolveVal(aliasMap, term.targetVal);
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

function rewriteRegionValAliases(region: IrRegion, aliasMap: ReadonlyMap<ValId, ValId>): void {
  if (aliasMap.size === 0) return;
  const emptyConsts = new Map<ValId, number>();
  for (const block of region.blocks) {
    let blockChanged = false;
    const newOps: IrOp[] = [];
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
          const val = resolveVal(aliasMap, op.val);
          if (val !== op.val) {
            blockChanged = true;
            nextOp = { ...op, val };
          }
          break;
        }
        case 'AluUnary': {
          const src = resolveVal(aliasMap, op.src);
          if (src !== op.src) {
            blockChanged = true;
            nextOp = { ...op, src };
          }
          break;
        }
        case 'AluBinary': {
          const lhs = resolveVal(aliasMap, op.lhs);
          const rhs = resolveVal(aliasMap, op.rhs);
          if (lhs !== op.lhs || rhs !== op.rhs) {
            blockChanged = true;
            nextOp = { ...op, lhs, rhs };
          }
          break;
        }
        case 'IllegalOpcode': {
          const fault = rewriteFaultMeta(op.fault, aliasMap) ?? op.fault;
          if (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD) {
            blockChanged = true;
            nextOp = { ...op, fault };
          }
          break;
        }
        case 'CheckJumpTarget': {
          const target = resolveVal(aliasMap, op.target);
          const condVal = op.condVal !== undefined ? resolveVal(aliasMap, op.condVal) : undefined;
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          if (
            target !== op.target ||
            condVal !== op.condVal ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            blockChanged = true;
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
          const addr = resolveVal(aliasMap, op.addr);
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          if (
            addr !== op.addr ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            blockChanged = true;
            nextOp = { ...op, addr, ...(fault ? { fault } : {}) };
          }
          break;
        }
        case 'StoreRam': {
          const addr = resolveVal(aliasMap, op.addr);
          const val = resolveVal(aliasMap, op.val);
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          if (
            addr !== op.addr ||
            val !== op.val ||
            (fault && op.fault && (fault.preA !== op.fault.preA || fault.preD !== op.fault.preD))
          ) {
            blockChanged = true;
            nextOp = { ...op, addr, val, ...(fault ? { fault } : {}) };
          }
          break;
        }
      }
      newOps.push(nextOp);
    }
    if (blockChanged) {
      block.ops = newOps;
    }
    block.term = rewriteTerm(block.term, aliasMap, emptyConsts);
    updateBlockExitAliases(block, aliasMap, emptyConsts);
  }
}

function addBlockUsedVals(
  block: IrBlock,
  usedVals: Set<ValId>,
  profile: CompileProfile | null,
): void {
  if (blockCanYield(block)) {
    if (block.exitA !== null) usedVals.add(block.exitA);
    if (block.exitD !== null) usedVals.add(block.exitD);
  }
  const t = block.term;
  switch (t.kind) {
    case 'Jump':
      break;
    case 'Branch':
      usedVals.add(t.condVal);
      break;
    case 'BranchExit':
      usedVals.add(t.condVal);
      if (t.exitTarget.kind === 'Indirect') usedVals.add(t.exitTarget.targetVal);
      break;
    case 'Exit':
      if (t.target.kind === 'Indirect') usedVals.add(t.target.targetVal);
      break;
    case 'ExitCond':
      usedVals.add(t.condVal);
      if (t.trueTarget.kind === 'Indirect') usedVals.add(t.trueTarget.targetVal);
      if (t.falseTarget.kind === 'Indirect') usedVals.add(t.falseTarget.targetVal);
      break;
    case 'PicSwitch':
      usedVals.add(t.targetVal);
      if (t.fallbackTarget.kind === 'Indirect') usedVals.add(t.fallbackTarget.targetVal);
      break;
  }
  for (const op of block.ops) {
    switch (op.kind) {
      case 'Const16':
      case 'GetLocal':
      case 'GetGuardBase':
      case 'GetPromoted':
      case 'AddCycles':
        break;
      case 'SetLocal':
      case 'SetPromoted':
        usedVals.add(op.val);
        break;
      case 'AluUnary':
        usedVals.add(op.src);
        break;
      case 'AluBinary':
        usedVals.add(op.lhs);
        usedVals.add(op.rhs);
        break;
      case 'LoadRam':
        if (op.constAddr === null) usedVals.add(op.addr);
        if (op.fault && (profile === null || canOpFaultInProfile(op, profile))) {
          usedVals.add(op.fault.preA);
          usedVals.add(op.fault.preD);
        }
        break;
      case 'StoreRam':
        if (op.constAddr === null) usedVals.add(op.addr);
        usedVals.add(op.val);
        if (op.fault && (profile === null || canOpFaultInProfile(op, profile))) {
          usedVals.add(op.fault.preA);
          usedVals.add(op.fault.preD);
        }
        break;
      case 'IllegalOpcode':
        usedVals.add(op.fault.preA);
        usedVals.add(op.fault.preD);
        break;
      case 'CheckJumpTarget':
        if (op.constTarget === null) usedVals.add(op.target);
        if (op.condVal !== undefined) usedVals.add(op.condVal);
        if (op.fault && (profile === null || canOpFaultInProfile(op, profile))) {
          usedVals.add(op.fault.preA);
          usedVals.add(op.fault.preD);
        }
        break;
    }
  }
}

function collectCrossBlockUsedVals(region: IrRegion): Set<ValId> {
  const cross = new Set<ValId>();
  if (region.blocks.length <= 1) return cross;
  const defBlock = new Map<ValId, number>();
  for (let bIdx = 0; bIdx < region.blocks.length; bIdx++) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    for (const op of block.ops) {
      if ('dst' in op) {
        defBlock.set(op.dst, bIdx);
      }
    }
  }
  const blockUses = new Set<ValId>();
  for (let bIdx = 0; bIdx < region.blocks.length; bIdx++) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    blockUses.clear();
    addBlockUsedVals(block, blockUses, null);
    for (const v of blockUses) {
      const def = defBlock.get(v);
      if (def !== undefined && def !== bIdx) {
        cross.add(v);
      }
    }
  }
  return cross;
}

/**
 * Performs copy propagation, constant folding, algebraic simplification,
 * associative re-association, and doubling-to-shift folding across each block.
 */
export function runConstantAndAlgebraicPass(region: IrRegion): boolean {
  let changed = false;
  const crossBlockUsedVals = collectCrossBlockUsedVals(region);
  const regionAliasMap = new Map<ValId, ValId>();

  for (const block of region.blocks) {
    const constMap = new Map<ValId, number>();
    const aliasMap = new Map<ValId, ValId>();
    const defMap = new Map<ValId, IrOp>();
    const defIndexMap = new Map<ValId, number>();
    const exprTable = new Map<string, ValId>();
    const slotVal: [ValId | null, ValId | null] = [null, null];
    const newOps: IrOp[] = [];

    const makeConst = (value: number): ValId => {
      const signed = toSigned16(value);
      const dst = region.nextValId++;
      const op: IrOp = { kind: 'Const16', dst, value: signed };
      newOps.push(op);
      constMap.set(dst, signed);
      defMap.set(dst, op);
      return dst;
    };

    const emitOp = (op: IrOp): void => {
      const idx = newOps.length;
      newOps.push(op);
      if ('dst' in op) {
        defMap.set(op.dst, op);
        defIndexMap.set(op.dst, idx);
      }
    };

    const exprOperandSym = (v: ValId): string => {
      const c = constMap.get(v);
      return c !== undefined ? `#${c}` : `v${v}`;
    };

    const pureExprKey = (
      op: Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' | 'GetGuardBase' }>,
    ): string => {
      if (op.kind === 'GetGuardBase') {
        return `G:${op.ramAddr}`;
      }
      if (op.kind === 'AluUnary') {
        return `U:${op.op}:${exprOperandSym(op.src)}`;
      }
      const sL = exprOperandSym(op.lhs);
      const sR = exprOperandSym(op.rhs);
      if (op.op === 'Add' || op.op === 'And' || op.op === 'Or') {
        return sL <= sR ? `B:${op.op}:${sL}:${sR}` : `B:${op.op}:${sR}:${sL}`;
      }
      return `B:${op.op}:${sL}:${sR}`;
    };

    const emitPureOp = (
      op: Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' | 'GetGuardBase' }>,
    ): void => {
      const key = pureExprKey(op);
      const existing = exprTable.get(key);
      if (existing !== undefined) {
        aliasMap.set(op.dst, existing);
        if ((op.kind === 'AluUnary' || op.kind === 'AluBinary') && op.noWrap16) {
          const prevOp = defMap.get(existing);
          const prevIdx = defIndexMap.get(existing);
          if (
            prevOp &&
            prevIdx !== undefined &&
            (prevOp.kind === 'AluUnary' || prevOp.kind === 'AluBinary') &&
            !prevOp.noWrap16
          ) {
            const upgraded: IrOp = { ...prevOp, noWrap16: true };
            newOps[prevIdx] = upgraded;
            defMap.set(existing, upgraded);
          }
        }
        changed = true;
        return;
      }
      exprTable.set(key, op.dst);
      emitOp(op);
    };

    const emitAddConst = (dst: ValId, base: ValId, offset: number, noWrap16?: boolean): void => {
      const signed = toSigned16(offset);
      if (signed === 0) {
        aliasMap.set(dst, base);
        return;
      }
      if (signed === 1) {
        emitPureOp({
          kind: 'AluUnary',
          dst,
          op: 'Inc',
          src: base,
          ...(noWrap16 ? { noWrap16: true } : {}),
        });
        return;
      }
      if (signed === -1) {
        emitPureOp({
          kind: 'AluUnary',
          dst,
          op: 'Dec',
          src: base,
          ...(noWrap16 ? { noWrap16: true } : {}),
        });
        return;
      }
      const cVal = makeConst(signed);
      emitPureOp({
        kind: 'AluBinary',
        dst,
        op: 'Add',
        lhs: base,
        rhs: cVal,
        ...(noWrap16 ? { noWrap16: true } : {}),
      });
    };

    for (const rawOp of block.ops) {
      switch (rawOp.kind) {
        case 'Const16': {
          constMap.set(rawOp.dst, rawOp.value);
          emitOp(rawOp);
          break;
        }
        case 'GetLocal': {
          const known = slotVal[rawOp.slot];
          if (known !== null) {
            const resolved = resolveVal(aliasMap, known);
            aliasMap.set(rawOp.dst, resolved);
            const c = constMap.get(resolved);
            if (c !== undefined) {
              constMap.set(rawOp.dst, c);
            }
            changed = true;
          } else {
            slotVal[rawOp.slot] = rawOp.dst;
            emitOp(rawOp);
          }
          break;
        }
        case 'GetGuardBase': {
          emitPureOp(rawOp);
          break;
        }
        case 'GetPromoted':
        case 'AddCycles': {
          emitOp(rawOp);
          break;
        }
        case 'SetLocal': {
          const val = resolveVal(aliasMap, rawOp.val);
          if (val !== rawOp.val) changed = true;
          slotVal[rawOp.slot] = val;
          emitOp({ kind: 'SetLocal', slot: rawOp.slot, val });
          break;
        }
        case 'SetPromoted': {
          const val = resolveVal(aliasMap, rawOp.val);
          if (val !== rawOp.val) changed = true;
          emitOp({ kind: 'SetPromoted', slot: rawOp.slot, val });
          break;
        }
        case 'IllegalOpcode': {
          const fault = rewriteFaultMeta(rawOp.fault, aliasMap) ?? rawOp.fault;
          emitOp({ ...rawOp, fault });
          break;
        }
        case 'CheckJumpTarget': {
          const target = resolveVal(aliasMap, rawOp.target);
          const constTarget = constMap.get(target) ?? rawOp.constTarget;
          if (constTarget !== null && constTarget >= 0) {
            changed = true;
            break;
          }
          let condVal =
            rawOp.condVal !== undefined ? resolveVal(aliasMap, rawOp.condVal) : undefined;
          let cond = rawOp.cond;
          if (condVal !== undefined && cond !== undefined) {
            const cCond = constMap.get(condVal);
            if (cCond !== undefined) {
              if (!evalBranchCond(cond, cCond)) {
                changed = true;
                break;
              }
              condVal = undefined;
              cond = undefined;
              changed = true;
            }
          }
          const fault = rewriteFaultMeta(rawOp.fault, aliasMap);
          if (
            constTarget !== rawOp.constTarget ||
            target !== rawOp.target ||
            condVal !== rawOp.condVal
          ) {
            changed = true;
          }
          emitOp({
            kind: 'CheckJumpTarget',
            target,
            ...(condVal !== undefined && cond !== undefined ? { condVal, cond } : {}),
            constTarget,
            ...(fault ? { fault } : {}),
            warnPc: rawOp.warnPc,
          });
          break;
        }
        case 'LoadRam': {
          const addr = resolveVal(aliasMap, rawOp.addr);
          const fault = rewriteFaultMeta(rawOp.fault, aliasMap);
          const cAddr = constMap.get(addr) ?? null;
          const info = cAddr !== null ? classifyRamAddress(cAddr) : null;
          const nextOp: IrOp = {
            kind: 'LoadRam',
            dst: rawOp.dst,
            addr,
            regionTag: info ? info.regionTag : rawOp.regionTag,
            effect: info ? info.effect : rawOp.effect,
            constAddr: cAddr ?? rawOp.constAddr,
            ...(fault ? { fault } : {}),
            ...(rawOp.warnPc !== undefined ? { warnPc: rawOp.warnPc } : {}),
            ...(rawOp.pureRamGuardSafe ? { pureRamGuardSafe: true } : {}),
            ...(rawOp.vramGuardSafe ? { vramGuardSafe: true } : {}),
          };
          emitOp(nextOp);
          break;
        }
        case 'StoreRam': {
          const addr = resolveVal(aliasMap, rawOp.addr);
          const val = resolveVal(aliasMap, rawOp.val);
          const fault = rewriteFaultMeta(rawOp.fault, aliasMap);
          const cAddr = constMap.get(addr) ?? null;
          const info = cAddr !== null ? classifyRamAddress(cAddr) : null;
          emitOp({
            kind: 'StoreRam',
            addr,
            val,
            regionTag: info ? info.regionTag : rawOp.regionTag,
            effect: info ? info.effect : rawOp.effect,
            constAddr: cAddr ?? rawOp.constAddr,
            ...(fault ? { fault } : {}),
            ...(rawOp.warnPc !== undefined ? { warnPc: rawOp.warnPc } : {}),
            ...(rawOp.pureRamGuardSafe ? { pureRamGuardSafe: true } : {}),
            ...(rawOp.vramGuardSafe ? { vramGuardSafe: true } : {}),
          });
          break;
        }
        case 'AluUnary': {
          const src = resolveVal(aliasMap, rawOp.src);
          const c = constMap.get(src);
          if (c !== undefined) {
            let folded = 0;
            if (rawOp.op === 'Not') folded = toSigned16(~c);
            else if (rawOp.op === 'Neg') folded = toSigned16(-c);
            else if (rawOp.op === 'Inc') folded = toSigned16(c + 1);
            else folded = toSigned16(c - 1);
            constMap.set(rawOp.dst, folded);
            emitOp({ kind: 'Const16', dst: rawOp.dst, value: folded });
            changed = true;
            break;
          }

          const producer = defMap.get(src);
          // Involution cancellation (`!(!x)`, `-(-x)`, `(x-1)+1`, `(x+1)-1`).
          if (producer?.kind === 'AluUnary') {
            if (
              (rawOp.op === 'Not' && producer.op === 'Not') ||
              (rawOp.op === 'Neg' && producer.op === 'Neg') ||
              (rawOp.op === 'Inc' && producer.op === 'Dec') ||
              (rawOp.op === 'Dec' && producer.op === 'Inc')
            ) {
              aliasMap.set(rawOp.dst, producer.src);
              changed = true;
              break;
            }
            if (rawOp.op === 'Inc' && producer.op === 'Inc') {
              emitAddConst(rawOp.dst, producer.src, 2);
              changed = true;
              break;
            }
            if (rawOp.op === 'Dec' && producer.op === 'Dec') {
              emitAddConst(rawOp.dst, producer.src, -2);
              changed = true;
              break;
            }
            if (rawOp.op === 'Dec' && producer.op === 'Neg') {
              emitPureOp({ kind: 'AluUnary', dst: rawOp.dst, op: 'Not', src: producer.src });
              changed = true;
              break;
            }
            if (rawOp.op === 'Inc' && producer.op === 'Not') {
              emitPureOp({ kind: 'AluUnary', dst: rawOp.dst, op: 'Neg', src: producer.src });
              changed = true;
              break;
            }
          }

          // Re-associate Inc(Add(x, c)) -> Add(x, c + 1) and Dec(Add(x, c)) -> Add(x, c - 1).
          if (
            (rawOp.op === 'Inc' || rawOp.op === 'Dec') &&
            producer?.kind === 'AluBinary' &&
            (producer.op === 'Add' || producer.op === 'Sub')
          ) {
            const cRhs = constMap.get(producer.rhs);
            if (cRhs !== undefined) {
              const baseOffset = producer.op === 'Add' ? cRhs : -cRhs;
              emitAddConst(rawOp.dst, producer.lhs, baseOffset + (rawOp.op === 'Inc' ? 1 : -1));
              changed = true;
              break;
            }
          }

          emitPureOp({ ...rawOp, src });
          break;
        }
        case 'AluBinary': {
          let lhs = resolveVal(aliasMap, rawOp.lhs);
          let rhs = resolveVal(aliasMap, rawOp.rhs);
          const cl = constMap.get(lhs);
          const cr = constMap.get(rhs);

          // 1. Constant-constant fold.
          if (cl !== undefined && cr !== undefined) {
            let folded = 0;
            switch (rawOp.op) {
              case 'Add':
                folded = toSigned16(cl + cr);
                break;
              case 'Sub':
                folded = toSigned16(cl - cr);
                break;
              case 'And':
                folded = toSigned16(cl & cr);
                break;
              case 'Or':
                folded = toSigned16(cl | cr);
                break;
              case 'Shl':
                folded = cr >= 16 || cr < 0 ? 0 : toSigned16(cl << cr);
                break;
            }
            constMap.set(rawOp.dst, folded);
            emitOp({ kind: 'Const16', dst: rawOp.dst, value: folded });
            changed = true;
            break;
          }

          // Canonicalize commutative constants to RHS (`Add`, `And`, `Or`).
          if (
            cl !== undefined &&
            cr === undefined &&
            (rawOp.op === 'Add' || rawOp.op === 'And' || rawOp.op === 'Or')
          ) {
            const tmp = lhs;
            lhs = rhs;
            rhs = tmp;
            changed = true;
          }

          const cRight = constMap.get(rhs);

          // 2. Identity & absorbing simplifications.
          if (rawOp.op === 'Add' && cRight === 0) {
            aliasMap.set(rawOp.dst, lhs);
            changed = true;
            break;
          }
          if (rawOp.op === 'Sub') {
            if (cRight === 0) {
              aliasMap.set(rawOp.dst, lhs);
              changed = true;
              break;
            }
            if (lhs === rhs) {
              constMap.set(rawOp.dst, 0);
              emitOp({ kind: 'Const16', dst: rawOp.dst, value: 0 });
              changed = true;
              break;
            }
          }
          if (rawOp.op === 'And') {
            if (cRight === 0) {
              constMap.set(rawOp.dst, 0);
              emitOp({ kind: 'Const16', dst: rawOp.dst, value: 0 });
              changed = true;
              break;
            }
            if (cRight === -1 || lhs === rhs) {
              aliasMap.set(rawOp.dst, lhs);
              changed = true;
              break;
            }
          }
          if (rawOp.op === 'Or') {
            if (cRight === -1) {
              constMap.set(rawOp.dst, -1);
              emitOp({ kind: 'Const16', dst: rawOp.dst, value: -1 });
              changed = true;
              break;
            }
            if (cRight === 0 || lhs === rhs) {
              aliasMap.set(rawOp.dst, lhs);
              changed = true;
              break;
            }
          }
          if (rawOp.op === 'Shl') {
            if (cRight === 0) {
              aliasMap.set(rawOp.dst, lhs);
              changed = true;
              break;
            }
            if (cl === 0 || (cRight !== undefined && (cRight >= 16 || cRight < 0))) {
              constMap.set(rawOp.dst, 0);
              emitOp({ kind: 'Const16', dst: rawOp.dst, value: 0 });
              changed = true;
              break;
            }
          }

          // 3. Doubling-to-shift folding (`x + x` -> `x << 1`).
          if (rawOp.op === 'Add' && lhs === rhs) {
            const lhsProd = defMap.get(lhs);
            if (lhsProd?.kind === 'AluBinary' && lhsProd.op === 'Shl') {
              const kPrev = constMap.get(lhsProd.rhs);
              if (kPrev !== undefined) {
                const kNew = kPrev + 1;
                if (kNew >= 16) {
                  constMap.set(rawOp.dst, 0);
                  emitOp({ kind: 'Const16', dst: rawOp.dst, value: 0 });
                } else {
                  const shiftVal = makeConst(kNew);
                  emitPureOp({
                    kind: 'AluBinary',
                    dst: rawOp.dst,
                    op: 'Shl',
                    lhs: lhsProd.lhs,
                    rhs: shiftVal,
                  });
                }
                changed = true;
                break;
              }
            }
            const one = makeConst(1);
            emitPureOp({ kind: 'AluBinary', dst: rawOp.dst, op: 'Shl', lhs, rhs: one });
            changed = true;
            break;
          }

          // 4. Associative re-association & canonicalization with RHS constant (`+`, `-`, `&`, `|`, `<<`).
          const lhsProd = defMap.get(lhs);
          if (cRight !== undefined && (rawOp.op === 'Add' || rawOp.op === 'Sub')) {
            const outerDelta = rawOp.op === 'Add' ? cRight : -cRight;
            if (lhsProd?.kind === 'AluUnary' && (lhsProd.op === 'Inc' || lhsProd.op === 'Dec')) {
              const innerDelta = lhsProd.op === 'Inc' ? 1 : -1;
              emitAddConst(rawOp.dst, lhsProd.src, innerDelta + outerDelta);
              changed = true;
              break;
            }
            if (lhsProd?.kind === 'AluBinary' && (lhsProd.op === 'Add' || lhsProd.op === 'Sub')) {
              const prodRhsConst = constMap.get(lhsProd.rhs);
              if (prodRhsConst !== undefined) {
                const innerDelta = lhsProd.op === 'Add' ? prodRhsConst : -prodRhsConst;
                emitAddConst(rawOp.dst, lhsProd.lhs, innerDelta + outerDelta);
                changed = true;
                break;
              }
            }
            if (rawOp.op === 'Sub' || cRight === 1 || cRight === -1) {
              emitAddConst(rawOp.dst, lhs, outerDelta, rawOp.noWrap16);
              changed = true;
              break;
            }
          }
          if (cRight !== undefined && lhsProd?.kind === 'AluBinary') {
            const prodRhsConst = constMap.get(lhsProd.rhs);
            if (rawOp.op === 'And' && prodRhsConst !== undefined && lhsProd.op === 'And') {
              const cAnd = makeConst(prodRhsConst & cRight);
              emitPureOp({
                kind: 'AluBinary',
                dst: rawOp.dst,
                op: 'And',
                lhs: lhsProd.lhs,
                rhs: cAnd,
              });
              changed = true;
              break;
            }
            if (rawOp.op === 'Or' && prodRhsConst !== undefined && lhsProd.op === 'Or') {
              const cOr = makeConst(prodRhsConst | cRight);
              emitPureOp({
                kind: 'AluBinary',
                dst: rawOp.dst,
                op: 'Or',
                lhs: lhsProd.lhs,
                rhs: cOr,
              });
              changed = true;
              break;
            }
            if (rawOp.op === 'Shl' && prodRhsConst !== undefined && lhsProd.op === 'Shl') {
              const kSum = prodRhsConst + cRight;
              if (kSum >= 16) {
                constMap.set(rawOp.dst, 0);
                emitOp({ kind: 'Const16', dst: rawOp.dst, value: 0 });
              } else {
                const cShift = makeConst(kSum);
                emitPureOp({
                  kind: 'AluBinary',
                  dst: rawOp.dst,
                  op: 'Shl',
                  lhs: lhsProd.lhs,
                  rhs: cShift,
                });
              }
              changed = true;
              break;
            }
          }

          emitPureOp({ ...rawOp, lhs, rhs });
          break;
        }
      }
    }

    block.ops = newOps;
    block.term = rewriteTerm(block.term, aliasMap, constMap);
    updateBlockExitAliases(block, aliasMap, constMap);
    if (crossBlockUsedVals.size > 0 && aliasMap.size > 0) {
      for (const [k, v] of aliasMap) {
        if (crossBlockUsedVals.has(k)) {
          regionAliasMap.set(k, resolveVal(aliasMap, v));
        }
      }
    }
  }

  if (regionAliasMap.size > 0) {
    rewriteRegionValAliases(region, regionAliasMap);
  }

  return changed;
}

interface ConstPropEdge {
  readonly from: number;
  readonly zeroCondVal: ValId | null;
}

interface BlockRegSummary {
  readonly wroteA: boolean;
  readonly wroteD: boolean;
  readonly lastConstA: number | null;
  readonly lastConstD: number | null;
  readonly zeroEdgeA: number | null;
  readonly zeroEdgeD: number | null;
}

// Lattice: undefined = TOP (unvisited), number = known 16-bit signed constant, null = NAC.
type ConstLatticeVal = number | null | undefined;

function meetConstLattice(cur: ConstLatticeVal, incoming: ConstLatticeVal): ConstLatticeVal {
  if (cur === undefined) return incoming;
  if (incoming === undefined) return cur;
  if (cur === null || incoming === null) return null;
  return cur === incoming ? cur : null;
}

function getInternalZeroCondVal(term: IrTerm): ValId | null {
  if (term.kind === 'Branch') {
    return term.cond === 'JEQ' || term.cond === 'JNE' ? term.condVal : null;
  }
  if (term.kind === 'BranchExit') {
    const isZeroEdge =
      (term.internalOnTrue && term.cond === 'JEQ') || (!term.internalOnTrue && term.cond === 'JNE');
    return isZeroEdge ? term.condVal : null;
  }
  return null;
}

/**
 * Given `condVal === 0`, derives exact 16-bit signed constants for SSA inputs by inverting
 * two's-complement bijections (`Not`, `Neg`, `Inc`, `Dec`, and `Add`/`Sub` with one constant operand).
 */
function deriveImpliedZeroFacts(
  condVal: ValId,
  defMap: ReadonlyMap<ValId, Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' }>>,
  constMap: ReadonlyMap<ValId, number>,
): Map<ValId, number> {
  const facts = new Map<ValId, number>();
  facts.set(condVal, 0);
  const queue: readonly [ValId, number][] = [[condVal, 0]];
  const work: [ValId, number][] = [...queue];

  for (let qIdx = 0; qIdx < work.length && qIdx < 8 && facts.size < 16; qIdx++) {
    const entry = work[qIdx];
    if (!entry) break;
    const [valId, target] = entry;
    const def = defMap.get(valId);
    if (!def) continue;

    if (def.kind === 'AluUnary') {
      let inferred: number;
      switch (def.op) {
        case 'Not':
          inferred = toSigned16(~target);
          break;
        case 'Neg':
          inferred = toSigned16(-target);
          break;
        case 'Inc':
          inferred = toSigned16(target - 1);
          break;
        case 'Dec':
          inferred = toSigned16(target + 1);
          break;
      }
      if (!facts.has(def.src)) {
        facts.set(def.src, inferred);
        work.push([def.src, inferred]);
      }
      continue;
    }

    if (def.op === 'Add') {
      const cr = constMap.get(def.rhs);
      const cl = constMap.get(def.lhs);
      if (cr !== undefined && !facts.has(def.lhs)) {
        const inferred = toSigned16(target - cr);
        facts.set(def.lhs, inferred);
        work.push([def.lhs, inferred]);
      } else if (cl !== undefined && !facts.has(def.rhs)) {
        const inferred = toSigned16(target - cl);
        facts.set(def.rhs, inferred);
        work.push([def.rhs, inferred]);
      }
    } else if (def.op === 'Sub') {
      const cr = constMap.get(def.rhs);
      const cl = constMap.get(def.lhs);
      if (cr !== undefined && !facts.has(def.lhs)) {
        const inferred = toSigned16(target + cr);
        facts.set(def.lhs, inferred);
        work.push([def.lhs, inferred]);
      } else if (cl !== undefined && !facts.has(def.rhs)) {
        const inferred = toSigned16(cl - target);
        facts.set(def.rhs, inferred);
        work.push([def.rhs, inferred]);
      }
    }
  }

  return facts;
}

/**
 * Propagates constant `A` and `D` register values across blocks and branch-implied `=== 0` edges
 * (`JEQ` true / `JNE` false), meeting constants cleanly across diamond merges and loops.
 */
export function runCrossBlockConstPropPass(region: IrRegion): boolean {
  const blocks = region.blocks;
  const n = blocks.length;
  if (n <= 1) return false;

  // 1. Discover blocks reachable from entry block 0.
  const reachable = new Uint8Array(n);
  const worklist: number[] = [0];
  reachable[0] = 1;
  while (worklist.length > 0) {
    const id = worklist.pop();
    if (id === undefined) break;
    const block = blocks[id];
    if (!block) continue;
    const t = block.term;
    const succs =
      t.kind === 'Jump'
        ? [t.targetBlock]
        : t.kind === 'Branch'
          ? [t.trueBlock, t.falseBlock]
          : t.kind === 'BranchExit'
            ? [t.internalBlock]
            : t.kind === 'PicSwitch'
              ? t.cases
                  .map((c) => c.internalBlock)
                  .filter((target): target is number => target !== null)
              : [];
    for (const s of succs) {
      if (s >= 0 && s < n && reachable[s] === 0) {
        reachable[s] = 1;
        worklist.push(s);
      }
    }
  }

  // 2. Build predecessor edge lists carrying optional branch-zero condVal.
  const preds: ConstPropEdge[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    if (reachable[i] === 0) continue;
    const block = blocks[i];
    if (!block) continue;
    const t = block.term;
    if (t.kind === 'Jump') {
      preds[t.targetBlock]?.push({ from: i, zeroCondVal: null });
    } else if (t.kind === 'Branch') {
      preds[t.trueBlock]?.push({ from: i, zeroCondVal: t.cond === 'JEQ' ? t.condVal : null });
      preds[t.falseBlock]?.push({ from: i, zeroCondVal: t.cond === 'JNE' ? t.condVal : null });
    } else if (t.kind === 'BranchExit') {
      const zeroCondVal =
        (t.internalOnTrue && t.cond === 'JEQ') || (!t.internalOnTrue && t.cond === 'JNE')
          ? t.condVal
          : null;
      preds[t.internalBlock]?.push({ from: i, zeroCondVal });
    } else if (t.kind === 'PicSwitch') {
      for (const c of t.cases) {
        if (c.internalBlock !== null) {
          preds[c.internalBlock]?.push({ from: i, zeroCondVal: null });
        }
      }
    }
  }

  // 3. Summarize each reachable block's effect on A/D and branch-zero register equalities.
  const summaries: (BlockRegSummary | null)[] = new Array<BlockRegSummary | null>(n).fill(null);
  for (let i = 0; i < n; i++) {
    if (reachable[i] === 0) continue;
    const block = blocks[i];
    if (!block) continue;

    const constMap = new Map<ValId, number>();
    const defMap = new Map<ValId, Extract<IrOp, { kind: 'AluUnary' | 'AluBinary' }>>();
    let wroteA = false;
    let wroteD = false;
    let lastValA: ValId | null = null;
    let lastValD: ValId | null = null;
    let lastConstA: number | null = null;
    let lastConstD: number | null = null;

    for (const op of block.ops) {
      if (op.kind === 'Const16') {
        constMap.set(op.dst, op.value);
      } else if (op.kind === 'AluUnary' || op.kind === 'AluBinary') {
        defMap.set(op.dst, op);
      } else if (op.kind === 'GetLocal') {
        if (op.slot === LocalSlot.A && !wroteA && lastValA === null) {
          lastValA = op.dst;
        } else if (op.slot === LocalSlot.D && !wroteD && lastValD === null) {
          lastValD = op.dst;
        }
      } else if (op.kind === 'SetLocal') {
        const c = constMap.get(op.val) ?? null;
        if (op.slot === LocalSlot.A) {
          wroteA = true;
          lastValA = op.val;
          lastConstA = c;
        } else {
          wroteD = true;
          lastValD = op.val;
          lastConstD = c;
        }
      }
    }

    // Ground-truth fallback from block exit snapshots so earlier-round LocalDce never hides writes.
    if (!wroteA) {
      if (block.exitConstA !== null) {
        wroteA = true;
        lastConstA = block.exitConstA;
        lastValA = null;
      } else if (block.exitA !== null) {
        wroteA = true;
        lastConstA = null;
        lastValA = block.exitA;
      }
    } else if (lastConstA === null && block.exitConstA !== null) {
      lastConstA = block.exitConstA;
    }

    if (!wroteD) {
      if (block.exitConstD !== null) {
        wroteD = true;
        lastConstD = block.exitConstD;
        lastValD = null;
      } else if (block.exitD !== null) {
        wroteD = true;
        lastConstD = null;
        lastValD = block.exitD;
      }
    } else if (lastConstD === null && block.exitConstD !== null) {
      lastConstD = block.exitConstD;
    }

    let zeroEdgeA: number | null = null;
    let zeroEdgeD: number | null = null;
    const zeroCondVal = getInternalZeroCondVal(block.term);
    if (zeroCondVal !== null) {
      const facts = deriveImpliedZeroFacts(zeroCondVal, defMap, constMap);
      if (lastValA !== null) {
        zeroEdgeA = facts.get(lastValA) ?? null;
      }
      if (lastValD !== null) {
        zeroEdgeD = facts.get(lastValD) ?? null;
      }
    }

    summaries[i] = { wroteA, wroteD, lastConstA, lastConstD, zeroEdgeA, zeroEdgeD };
  }

  // 4. Solve forward monotone fixed-point dataflow for incoming/outgoing A and D constants.
  const visited = new Uint8Array(n);
  const inA = new Array<ConstLatticeVal>(n).fill(undefined);
  const inD = new Array<ConstLatticeVal>(n).fill(undefined);
  const outA = new Array<ConstLatticeVal>(n).fill(undefined);
  const outD = new Array<ConstLatticeVal>(n).fill(undefined);

  visited[0] = 1;
  inA[0] = null;
  inD[0] = null;
  const s0 = summaries[0];
  outA[0] = s0?.wroteA ? s0.lastConstA : null;
  outD[0] = s0?.wroteD ? s0.lastConstD : null;

  let fixedChanged = true;
  while (fixedChanged) {
    fixedChanged = false;
    for (let i = 1; i < n; i++) {
      if (reachable[i] === 0) continue;
      const sum = summaries[i];
      if (!sum) continue;

      let nextInA: ConstLatticeVal = undefined;
      let nextInD: ConstLatticeVal = undefined;
      let anyPredVisited = false;

      for (const edge of preds[i] ?? []) {
        if (visited[edge.from] === 0) continue;
        anyPredVisited = true;
        const predSum = summaries[edge.from];
        let edgeA = outA[edge.from];
        let edgeD = outD[edge.from];
        if (edge.zeroCondVal !== null && predSum) {
          if (predSum.zeroEdgeA !== null && (edgeA === null || edgeA === predSum.zeroEdgeA)) {
            edgeA = predSum.zeroEdgeA;
          }
          if (predSum.zeroEdgeD !== null && (edgeD === null || edgeD === predSum.zeroEdgeD)) {
            edgeD = predSum.zeroEdgeD;
          }
        }
        nextInA = meetConstLattice(nextInA, edgeA);
        nextInD = meetConstLattice(nextInD, edgeD);
      }

      if (!anyPredVisited) continue;
      if (visited[i] === 0) {
        visited[i] = 1;
        fixedChanged = true;
      }

      const nextOutA = sum.wroteA ? sum.lastConstA : nextInA;
      const nextOutD = sum.wroteD ? sum.lastConstD : nextInD;
      if (
        nextInA !== inA[i] ||
        nextInD !== inD[i] ||
        nextOutA !== outA[i] ||
        nextOutD !== outD[i]
      ) {
        inA[i] = nextInA;
        inD[i] = nextInD;
        outA[i] = nextOutA;
        outD[i] = nextOutD;
        fixedChanged = true;
      }
    }
  }

  // 5. Materialize converged entry constants as Const16 replacements and cold-exit snapshots.
  let changed = false;
  for (let i = 1; i < n; i++) {
    if (reachable[i] === 0 || visited[i] === 0) continue;
    const block = blocks[i];
    const sum = summaries[i];
    if (!block || !sum) continue;

    const vA = inA[i];
    const vD = inD[i];
    const constA: number | null = typeof vA === 'number' ? vA : null;
    const constD: number | null = typeof vD === 'number' ? vD : null;
    if (constA === null && constD === null) continue;

    let sawSetA = false;
    let sawSetD = false;
    let replacedAny = false;
    const newOps: IrOp[] = [];
    for (const op of block.ops) {
      if (op.kind === 'GetLocal') {
        if (op.slot === LocalSlot.A && !sawSetA && constA !== null) {
          replacedAny = true;
          newOps.push({ kind: 'Const16', dst: op.dst, value: constA });
          continue;
        }
        if (op.slot === LocalSlot.D && !sawSetD && constD !== null) {
          replacedAny = true;
          newOps.push({ kind: 'Const16', dst: op.dst, value: constD });
          continue;
        }
      } else if (op.kind === 'SetLocal') {
        if (op.slot === LocalSlot.A) sawSetA = true;
        else sawSetD = true;
      }
      newOps.push(op);
    }
    if (replacedAny) {
      block.ops = newOps;
      changed = true;
    }

    if (!sum.wroteA && constA !== null && block.exitA === null && block.exitConstA === null) {
      block.exitConstA = constA;
      changed = true;
    }
    if (!sum.wroteD && constD !== null && block.exitD === null && block.exitConstD === null) {
      block.exitConstD = constD;
      changed = true;
    }
  }

  return changed;
}

/**
 * Forwards intra-block writes/reads to constant in-bounds `PURE_RAM` / `VRAM_CONST` addresses
 * and guarded dynamic `pureRamGuardSafe` / `vramGuardSafe` addresses while clearing knowledge on
 * aliasing stores and never caching or forwarding `VOLATILE_MMIO` (`24576`) or unguarded loads.
 */
export function runConstRamForwardingPass(region: IrRegion): boolean {
  let changed = false;
  const crossBlockUsedVals = collectCrossBlockUsedVals(region);
  const regionAliasMap = new Map<ValId, ValId>();
  const safeIntervals: readonly SafeRamInterval[] = region.guardSafeRanges ?? [
    { lo: region.guardSafeLo ?? 0, hi: region.guardSafeHi ?? HACK_RAM_SIZE },
  ];

  for (let bIdx = 0; bIdx < region.blocks.length; bIdx++) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    const known = new Map<number, ValId>();
    const dynKnown = new Map<ValId, { readonly val: ValId; readonly kind: 'STACK' | 'VRAM' }>();
    const clearDynKind = (targetKind: 'STACK' | 'VRAM'): void => {
      for (const [k, entry] of dynKnown) {
        if (entry.kind === targetKind) dynKnown.delete(k);
      }
    };
    const aliasMap = new Map<ValId, ValId>();
    const constVals = new Map<ValId, number>();
    const emptyConsts = new Map<ValId, number>();
    const writtenConstAddrs = new Set<number>();
    let hadUnknownWrite = false;
    const newOps: IrOp[] = [];

    for (const op of block.ops) {
      switch (op.kind) {
        case 'Const16':
          constVals.set(op.dst, op.value);
          newOps.push(op);
          break;
        case 'GetLocal':
        case 'GetPromoted':
        case 'AddCycles':
          newOps.push(op);
          break;
        case 'GetGuardBase':
          newOps.push(op);
          // Only entry block's un-clobbered GetGuardBase matches live `ram[op.ramAddr]` here.
          if (
            bIdx === 0 &&
            !hadUnknownWrite &&
            !writtenConstAddrs.has(op.ramAddr) &&
            op.ramAddr >= 0 &&
            op.ramAddr < HACK_RAM_SIZE &&
            !isAddrInSafeIntervals(op.ramAddr, safeIntervals)
          ) {
            known.set(op.ramAddr, op.dst);
          }
          break;
        case 'SetLocal': {
          const val = resolveVal(aliasMap, op.val);
          newOps.push({ ...op, val });
          break;
        }
        case 'SetPromoted': {
          const val = resolveVal(aliasMap, op.val);
          newOps.push({ ...op, val });
          break;
        }
        case 'AluUnary': {
          const src = resolveVal(aliasMap, op.src);
          newOps.push({ ...op, src });
          break;
        }
        case 'AluBinary': {
          const lhs = resolveVal(aliasMap, op.lhs);
          const rhs = resolveVal(aliasMap, op.rhs);
          newOps.push({ ...op, lhs, rhs });
          break;
        }
        case 'IllegalOpcode': {
          const fault = rewriteFaultMeta(op.fault, aliasMap) ?? op.fault;
          newOps.push({ ...op, fault });
          break;
        }
        case 'CheckJumpTarget': {
          const target = resolveVal(aliasMap, op.target);
          const condVal = op.condVal !== undefined ? resolveVal(aliasMap, op.condVal) : undefined;
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          newOps.push({
            ...op,
            target,
            ...(condVal !== undefined ? { condVal } : {}),
            ...(fault ? { fault } : {}),
          });
          break;
        }
        case 'StoreRam': {
          const addr = resolveVal(aliasMap, op.addr);
          const val = resolveVal(aliasMap, op.val);
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          if (
            op.regionTag === 'RAM_CONST' &&
            op.constAddr !== null &&
            op.constAddr >= 0 &&
            op.constAddr < HACK_RAM_SIZE
          ) {
            const prevKnown = known.get(op.constAddr);
            if (prevKnown !== undefined) {
              const prevResolved = resolveVal(aliasMap, prevKnown);
              const prevConst = constVals.get(prevResolved);
              const valConst = constVals.get(val);
              if (prevResolved === val || (prevConst !== undefined && prevConst === valConst)) {
                changed = true;
                break;
              }
            }
          } else if (op.constAddr === null && op.pureRamGuardSafe) {
            // Never elide vramGuardSafe stores so `countVramWrites` stays exact.
            const prevDyn = dynKnown.get(addr);
            if (prevDyn !== undefined) {
              const prevResolved = resolveVal(aliasMap, prevDyn.val);
              const prevConst = constVals.get(prevResolved);
              const valConst = constVals.get(val);
              if (prevResolved === val || (prevConst !== undefined && prevConst === valConst)) {
                changed = true;
                break;
              }
            }
          }
          const rewritten: IrOp = {
            ...op,
            addr,
            val,
            ...(fault ? { fault } : {}),
          };
          newOps.push(rewritten);
          if (op.constAddr !== null) {
            writtenConstAddrs.add(op.constAddr & 0xffff);
          } else if (!op.pureRamGuardSafe && !op.vramGuardSafe) {
            hadUnknownWrite = true;
          }
          if (
            (op.regionTag === 'RAM_CONST' || op.regionTag === 'VRAM_CONST') &&
            op.constAddr !== null &&
            op.constAddr >= 0 &&
            op.constAddr < HACK_KBD_ADDR
          ) {
            known.set(op.constAddr, val);
            if (op.regionTag === 'RAM_CONST') {
              if (isAddrInSafeIntervals(op.constAddr, safeIntervals)) {
                clearDynKind('STACK');
              }
            } else {
              clearDynKind('VRAM');
            }
          } else if (op.pureRamGuardSafe) {
            for (const k of known.keys()) {
              if (isAddrInSafeIntervals(k, safeIntervals)) {
                known.delete(k);
              }
            }
            clearDynKind('STACK');
            dynKnown.set(addr, { val, kind: 'STACK' });
          } else if (op.vramGuardSafe) {
            for (const k of known.keys()) {
              if (k >= HACK_RAM_SIZE && k < HACK_KBD_ADDR) {
                known.delete(k);
              }
            }
            clearDynKind('VRAM');
            dynKnown.set(addr, { val, kind: 'VRAM' });
          } else {
            known.clear();
            dynKnown.clear();
          }
          break;
        }
        case 'LoadRam': {
          const addr = resolveVal(aliasMap, op.addr);
          const fault = rewriteFaultMeta(op.fault, aliasMap);
          if (
            op.effect === 'PURE_RAM' &&
            op.constAddr !== null &&
            op.constAddr >= 0 &&
            op.constAddr < HACK_KBD_ADDR
          ) {
            const cached = known.get(op.constAddr);
            if (cached !== undefined) {
              aliasMap.set(op.dst, resolveVal(aliasMap, cached));
              changed = true;
              break;
            }
            newOps.push({ ...op, addr, ...(fault ? { fault } : {}) });
            known.set(op.constAddr, op.dst);
          } else if (op.constAddr === null && (op.pureRamGuardSafe || op.vramGuardSafe)) {
            const cached = dynKnown.get(addr);
            if (cached !== undefined) {
              aliasMap.set(op.dst, resolveVal(aliasMap, cached.val));
              changed = true;
              break;
            }
            newOps.push({ ...op, addr, ...(fault ? { fault } : {}) });
            dynKnown.set(addr, { val: op.dst, kind: op.pureRamGuardSafe ? 'STACK' : 'VRAM' });
          } else {
            newOps.push({ ...op, addr, ...(fault ? { fault } : {}) });
          }
          break;
        }
      }
    }

    block.ops = newOps;
    block.term = rewriteTerm(block.term, aliasMap, emptyConsts);
    updateBlockExitAliases(block, aliasMap, emptyConsts);
    if (crossBlockUsedVals.size > 0 && aliasMap.size > 0) {
      for (const [k, v] of aliasMap) {
        if (crossBlockUsedVals.has(k)) {
          regionAliasMap.set(k, resolveVal(aliasMap, v));
        }
      }
    }
  }

  if (regionAliasMap.size > 0) {
    rewriteRegionValAliases(region, regionAliasMap);
  }

  return changed;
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

function blockCanYield(block: { readonly id: number; readonly term: IrTerm }): boolean {
  const t = block.term;
  if (
    t.kind === 'Exit' ||
    t.kind === 'ExitCond' ||
    t.kind === 'BranchExit' ||
    t.kind === 'PicSwitch'
  ) {
    return true;
  }
  if (t.kind === 'Jump') {
    return t.targetBlock <= block.id;
  }
  return t.trueBlock <= block.id || t.falseBlock <= block.id;
}

/**
 * Eliminates intra-block dead stores to non-VRAM constant RAM (`0..16383`) that are
 * unconditionally overwritten later in the same non-faulting segment without an intervening load.
 */
export function runDeadConstStorePass(region: IrRegion, profile: CompileProfile): boolean {
  let changed = false;
  const safeIntervals: readonly SafeRamInterval[] = region.guardSafeRanges ?? [
    { lo: region.guardSafeLo ?? 0, hi: region.guardSafeHi ?? HACK_RAM_SIZE },
  ];

  for (const block of region.blocks) {
    const overwrittenConstRam = new Set<number>();
    const keptRev: IrOp[] = [];

    for (let i = block.ops.length - 1; i >= 0; i--) {
      const op = block.ops[i];
      if (!op) continue;

      if (op.kind === 'StoreRam') {
        if (canOpFaultInProfile(op, profile)) {
          overwrittenConstRam.clear();
          keptRev.push(op);
        } else if (
          op.regionTag === 'RAM_CONST' &&
          op.constAddr !== null &&
          op.constAddr >= 0 &&
          op.constAddr < 16384
        ) {
          if (overwrittenConstRam.has(op.constAddr)) {
            changed = true;
            continue;
          }
          overwrittenConstRam.add(op.constAddr);
          keptRev.push(op);
        } else {
          if (op.pureRamGuardSafe) {
            for (const k of overwrittenConstRam) {
              if (isAddrInSafeIntervals(k, safeIntervals)) overwrittenConstRam.delete(k);
            }
          }
          keptRev.push(op);
        }
        continue;
      }

      if (op.kind === 'LoadRam') {
        if (op.pureRamGuardSafe) {
          for (const k of overwrittenConstRam) {
            if (isAddrInSafeIntervals(k, safeIntervals)) overwrittenConstRam.delete(k);
          }
        } else if (op.vramGuardSafe) {
          // Guarded VRAM reads [16384..24576) cannot observe pure RAM [0..16384).
        } else if (canOpFaultInProfile(op, profile) || op.constAddr === null) {
          overwrittenConstRam.clear();
        } else {
          overwrittenConstRam.delete(op.constAddr);
        }
      } else if (
        (op.kind === 'IllegalOpcode' || op.kind === 'CheckJumpTarget') &&
        canOpFaultInProfile(op, profile)
      ) {
        overwrittenConstRam.clear();
      }

      keptRev.push(op);
    }

    if (keptRev.length !== block.ops.length) {
      keptRev.reverse();
      block.ops = keptRev;
    }
  }

  return changed;
}

/**
 * Eliminates `SetLocal` writes whose register slot (`A`/`D`) is never read internally before
 * overwrite/exit, preserving architectural exit values in `block.exitA`/`block.exitD` for cold exits.
 */
export function runIntraRegionLocalDcePass(
  region: IrRegion,
  forceLiveEntryA = false,
  forceLiveEntryD = false,
): boolean {
  const n = region.blocks.length;
  if (n === 0) return false;

  let changed = false;
  const internalSuccs: number[][] = region.blocks.map((b) => {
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

  for (const slot of [LocalSlot.A, LocalSlot.D] as const) {
    let anyWrites = false;
    const reads = new Uint8Array(n);
    const writes = new Uint8Array(n);
    const needsYield = new Uint8Array(n);
    if (slot === LocalSlot.A && forceLiveEntryA) reads[0] = 1;
    if (slot === LocalSlot.D && forceLiveEntryD) reads[0] = 1;

    for (let i = 0; i < n; i++) {
      const b = region.blocks[i];
      if (!b) continue;
      for (const op of b.ops) {
        if (op.kind === 'GetLocal' && op.slot === slot) reads[i] = 1;
        if (op.kind === 'SetLocal' && op.slot === slot) {
          writes[i] = 1;
          anyWrites = true;
        }
      }
    }

    if (!anyWrites) continue;

    for (let i = 0; i < n; i++) {
      const b = region.blocks[i];
      if (!b) continue;
      if (blockCanYield(b)) {
        const succs = internalSuccs[i] ?? [];
        const exitsLoopToHeader = i > 0 && succs.includes(i) && succs.includes(0);
        const hasOwnSnapshot = exitsLoopToHeader
          ? slot === LocalSlot.A
            ? b.exitConstA !== null
            : b.exitConstD !== null
          : slot === LocalSlot.A
            ? b.exitA !== null || b.exitConstA !== null
            : b.exitD !== null || b.exitConstD !== null;
        if (!hasOwnSnapshot) {
          needsYield[i] = 1;
        }
      }
    }

    const liveIn = new Uint8Array(n);
    const liveOut = new Uint8Array(n);
    let fixedChanged = true;
    while (fixedChanged) {
      fixedChanged = false;
      for (let i = n - 1; i >= 0; i--) {
        let out = 0;
        for (const s of internalSuccs[i] ?? []) {
          if (liveIn[s] === 1) {
            out = 1;
            break;
          }
        }
        const inVal =
          reads[i] === 1 || needsYield[i] === 1 || (out === 1 && writes[i] === 0) ? 1 : 0;
        if (out !== liveOut[i] || inVal !== liveIn[i]) {
          liveOut[i] = out;
          liveIn[i] = inVal;
          fixedChanged = true;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      if (liveOut[i] === 1 || writes[i] === 0) continue;
      const b = region.blocks[i];
      if (!b) continue;
      const filtered = b.ops.filter((op) => !(op.kind === 'SetLocal' && op.slot === slot));
      if (filtered.length !== b.ops.length) {
        b.ops = filtered;
        changed = true;
      }
    }
  }

  return changed;
}

/**
 * Eliminates overwritten local writes, dead pure SSA values (preserving MMIO/faults/cycles),
 * and folds `AddCycles` across non-faulting instructions within each basic block.
 */
export function runDeadCodeAndCycleFoldPass(region: IrRegion, profile: CompileProfile): boolean {
  let changed = false;

  for (let bIdx = region.blocks.length - 1; bIdx >= 0; bIdx--) {
    const block = region.blocks[bIdx];
    if (!block) continue;
    // 1. Eliminate overwritten `SetLocal` with no intervening `GetLocal` of the same slot.
    let overwrittenA = false;
    let overwrittenD = false;
    const afterSetLocalPrune: IrOp[] = [];
    for (let i = block.ops.length - 1; i >= 0; i--) {
      const op = block.ops[i];
      if (!op) continue;
      if (op.kind === 'GetLocal') {
        if (op.slot === LocalSlot.A) overwrittenA = false;
        else overwrittenD = false;
        afterSetLocalPrune.push(op);
      } else if (op.kind === 'SetLocal') {
        if (op.slot === LocalSlot.A) {
          if (overwrittenA) {
            changed = true;
            continue;
          }
          overwrittenA = true;
        } else {
          if (overwrittenD) {
            changed = true;
            continue;
          }
          overwrittenD = true;
        }
        afterSetLocalPrune.push(op);
      } else {
        afterSetLocalPrune.push(op);
      }
    }
    afterSetLocalPrune.reverse();

    // 2. Backward liveness DCE over SSA values (seeded with live uses from all other blocks).
    const usedVals = new Set<ValId>();
    for (let j = 0; j < region.blocks.length; j++) {
      if (j === bIdx) continue;
      const other = region.blocks[j];
      if (other) addBlockUsedVals(other, usedVals, profile);
    }
    if (blockCanYield(block)) {
      if (block.exitA !== null) usedVals.add(block.exitA);
      if (block.exitD !== null) usedVals.add(block.exitD);
    }
    const addTermUses = (term: IrTerm): void => {
      switch (term.kind) {
        case 'Jump':
          break;
        case 'Branch':
          usedVals.add(term.condVal);
          break;
        case 'BranchExit':
          usedVals.add(term.condVal);
          if (term.exitTarget.kind === 'Indirect') usedVals.add(term.exitTarget.targetVal);
          break;
        case 'Exit':
          if (term.target.kind === 'Indirect') usedVals.add(term.target.targetVal);
          break;
        case 'ExitCond':
          usedVals.add(term.condVal);
          if (term.trueTarget.kind === 'Indirect') usedVals.add(term.trueTarget.targetVal);
          if (term.falseTarget.kind === 'Indirect') usedVals.add(term.falseTarget.targetVal);
          break;
        case 'PicSwitch':
          usedVals.add(term.targetVal);
          if (term.fallbackTarget.kind === 'Indirect') usedVals.add(term.fallbackTarget.targetVal);
          break;
      }
    };
    addTermUses(block.term);

    const liveRev: IrOp[] = [];
    for (let i = afterSetLocalPrune.length - 1; i >= 0; i--) {
      const op = afterSetLocalPrune[i];
      if (!op) continue;

      const isPinned =
        op.kind === 'SetLocal' ||
        op.kind === 'SetPromoted' ||
        op.kind === 'StoreRam' ||
        op.kind === 'AddCycles' ||
        op.kind === 'IllegalOpcode' ||
        (op.kind === 'CheckJumpTarget' &&
          profile.illegalAccessMode !== IllegalAccessMode.IGNORE &&
          !profile.allowHighBitJump &&
          (op.constTarget === null || op.constTarget < 0)) ||
        (op.kind === 'LoadRam' &&
          (op.effect === 'VOLATILE_MMIO' ||
            (profile.illegalAccessMode !== IllegalAccessMode.IGNORE &&
              (op.constAddr === null || op.constAddr < 0 || op.constAddr > HACK_KBD_ADDR))));

      if (!isPinned && 'dst' in op && !usedVals.has(op.dst)) {
        changed = true;
        continue;
      }

      liveRev.push(op);
      switch (op.kind) {
        case 'Const16':
        case 'GetLocal':
        case 'GetGuardBase':
        case 'GetPromoted':
        case 'AddCycles':
          break;
        case 'SetLocal':
        case 'SetPromoted':
          usedVals.add(op.val);
          break;
        case 'AluUnary':
          usedVals.add(op.src);
          break;
        case 'AluBinary':
          usedVals.add(op.lhs);
          usedVals.add(op.rhs);
          break;
        case 'LoadRam':
          if (op.constAddr === null) {
            usedVals.add(op.addr);
          }
          if (op.fault && canOpFaultInProfile(op, profile)) {
            usedVals.add(op.fault.preA);
            usedVals.add(op.fault.preD);
          }
          break;
        case 'StoreRam':
          if (op.constAddr === null) {
            usedVals.add(op.addr);
          }
          usedVals.add(op.val);
          if (op.fault && canOpFaultInProfile(op, profile)) {
            usedVals.add(op.fault.preA);
            usedVals.add(op.fault.preD);
          }
          break;
        case 'IllegalOpcode':
          usedVals.add(op.fault.preA);
          usedVals.add(op.fault.preD);
          break;
        case 'CheckJumpTarget':
          if (op.constTarget === null) usedVals.add(op.target);
          if (op.condVal !== undefined) usedVals.add(op.condVal);
          if (op.fault && canOpFaultInProfile(op, profile)) {
            usedVals.add(op.fault.preA);
            usedVals.add(op.fault.preD);
          }
          break;
      }
    }
    liveRev.reverse();

    // 3. Fault-safe `AddCycles` accumulation across non-faulting instructions.
    const foldedOps: IrOp[] = [];
    let pendingCycles = 0;
    for (const op of liveRev) {
      if (op.kind === 'AddCycles') {
        pendingCycles += op.count;
        continue;
      }
      if (canOpFaultInProfile(op, profile) && pendingCycles > 0) {
        foldedOps.push({ kind: 'AddCycles', count: pendingCycles });
        pendingCycles = 0;
      }
      foldedOps.push(op);
    }
    if (pendingCycles > 0) {
      foldedOps.push({ kind: 'AddCycles', count: pendingCycles });
    }

    if (foldedOps.length !== block.ops.length) {
      changed = true;
    }
    block.ops = foldedOps;
  }

  return changed;
}

function rewriteTermBlockIds(term: IrTerm, remap: readonly number[]): IrTerm {
  switch (term.kind) {
    case 'Jump':
      return { kind: 'Jump', targetBlock: remap[term.targetBlock] ?? term.targetBlock };
    case 'Branch':
      return {
        ...term,
        trueBlock: remap[term.trueBlock] ?? term.trueBlock,
        falseBlock: remap[term.falseBlock] ?? term.falseBlock,
      };
    case 'BranchExit':
      return { ...term, internalBlock: remap[term.internalBlock] ?? term.internalBlock };
    case 'PicSwitch':
      return {
        ...term,
        cases: term.cases.map((c) => ({
          targetPc: c.targetPc,
          internalBlock:
            c.internalBlock !== null ? (remap[c.internalBlock] ?? c.internalBlock) : null,
        })),
      };
    case 'Exit':
    case 'ExitCond':
      return term;
  }
}

/**
 * Merges unconditional single-predecessor chains (`X -> Y` where `X` jumps unconditionally to `Y`,
 * `Y !== 0`, `Y !== X`, and `Y` has `inDegree === 1`) and prunes unreachable dead blocks.
 */
export function runLinearChainFusionPass(region: IrRegion): boolean {
  const blocks = region.blocks;
  const n = blocks.length;
  if (n <= 1) return false;

  let changed = false;

  for (const b of blocks) {
    if (b.term.kind === 'Branch' && b.term.trueBlock === b.term.falseBlock) {
      b.term = { kind: 'Jump', targetBlock: b.term.trueBlock };
      changed = true;
    }
  }

  // Find blocks reachable from block 0 so unreachable dead blocks never block fusion.
  const reachable = new Uint8Array(n);
  const queue: number[] = [0];
  reachable[0] = 1;
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    if (id === undefined) break;
    const b = blocks[id];
    if (!b) continue;
    const t = b.term;
    const succs =
      t.kind === 'Jump'
        ? [t.targetBlock]
        : t.kind === 'Branch'
          ? [t.trueBlock, t.falseBlock]
          : t.kind === 'BranchExit'
            ? [t.internalBlock]
            : t.kind === 'PicSwitch'
              ? t.cases.map((c) => c.internalBlock).filter((id): id is number => id !== null)
              : [];
    for (const s of succs) {
      if (s >= 0 && s < n && reachable[s] === 0) {
        reachable[s] = 1;
        queue.push(s);
      }
    }
  }

  const inDegree = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (reachable[i] === 0) continue;
    const b = blocks[i];
    if (!b) continue;
    const t = b.term;
    if (t.kind === 'Jump') {
      if (t.targetBlock >= 0 && t.targetBlock < n)
        inDegree[t.targetBlock] = (inDegree[t.targetBlock] ?? 0) + 1;
    } else if (t.kind === 'Branch') {
      if (t.trueBlock >= 0 && t.trueBlock < n)
        inDegree[t.trueBlock] = (inDegree[t.trueBlock] ?? 0) + 1;
      if (t.falseBlock >= 0 && t.falseBlock < n)
        inDegree[t.falseBlock] = (inDegree[t.falseBlock] ?? 0) + 1;
    } else if (t.kind === 'BranchExit') {
      if (t.internalBlock >= 0 && t.internalBlock < n) {
        inDegree[t.internalBlock] = (inDegree[t.internalBlock] ?? 0) + 1;
      }
    } else if (t.kind === 'PicSwitch') {
      for (const c of t.cases) {
        if (c.internalBlock !== null && c.internalBlock >= 0 && c.internalBlock < n) {
          inDegree[c.internalBlock] = (inDegree[c.internalBlock] ?? 0) + 1;
        }
      }
    }
  }

  const alive = new Uint8Array(reachable);
  let merged = true;
  while (merged) {
    merged = false;
    for (let i = 0; i < n; i++) {
      if (alive[i] === 0) continue;
      const x = blocks[i];
      if (x?.term.kind !== 'Jump') continue;
      const yId = x.term.targetBlock;
      if (yId === i || yId === 0 || yId < 0 || yId >= n) continue;
      if (alive[yId] === 0 || inDegree[yId] !== 1) continue;
      const y = blocks[yId];
      if (!y) continue;

      for (const op of y.ops) {
        x.ops.push(op);
      }
      x.term = y.term;
      const xRanges: PcRange[] = x.pcRanges ?? [{ startPc: x.startPc, endPc: x.endPc }];
      const yRanges: PcRange[] = y.pcRanges ?? [{ startPc: y.startPc, endPc: y.endPc }];
      x.pcRanges = [...xRanges, ...yRanges];

      if (y.exitA !== null || y.exitConstA !== null) {
        x.exitA = y.exitA;
        x.exitConstA = y.exitConstA;
      }
      if (y.exitD !== null || y.exitConstD !== null) {
        x.exitD = y.exitD;
        x.exitConstD = y.exitConstD;
      }

      alive[yId] = 0;
      merged = true;
      changed = true;
    }
  }

  let anyDead = false;
  for (let i = 0; i < n; i++) {
    if (alive[i] === 0) {
      anyDead = true;
      break;
    }
  }

  if (anyDead) {
    const remap = new Array<number>(n).fill(0);
    const compacted: IrBlock[] = [];
    for (let i = 0; i < n; i++) {
      if (alive[i] === 0) continue;
      const b = blocks[i];
      if (!b) continue;
      remap[i] = compacted.length;
      b.id = compacted.length;
      compacted.push(b);
    }
    for (const b of compacted) {
      b.term = rewriteTermBlockIds(b.term, remap);
    }
    blocks.splice(0, blocks.length, ...compacted);
    changed = true;
  }

  return changed;
}

/**
 * Runs the full M2 exact SSA optimization pipeline to fixed point (bounded to 4 passes).
 */
export function optimizeRegion(
  region: IrRegion,
  profile: CompileProfile,
  options?: OptimizeRegionOptions,
): IrRegion {
  const enableLinearFusion = options?.enableLinearFusion !== false;
  const eliminateExitLocals = options?.eliminateExitLocals !== false;
  const forceLiveEntryA = options?.forceLiveEntryA === true;
  const forceLiveEntryD = options?.forceLiveEntryD === true;
  const maxRounds = options?.maxRounds ?? 4;

  for (let round = 0; round < maxRounds; round++) {
    let anyChanged = false;
    if (enableLinearFusion && runLinearChainFusionPass(region)) anyChanged = true;
    if (runConstantAndAlgebraicPass(region)) anyChanged = true;
    if (runCrossBlockConstPropPass(region)) {
      anyChanged = true;
      runConstantAndAlgebraicPass(region);
    }
    if (runConstRamForwardingPass(region)) anyChanged = true;
    if (runDeadConstStorePass(region, profile)) anyChanged = true;
    if (
      eliminateExitLocals &&
      runIntraRegionLocalDcePass(region, forceLiveEntryA, forceLiveEntryD)
    ) {
      anyChanged = true;
    }
    if (runDeadCodeAndCycleFoldPass(region, profile)) anyChanged = true;
    if (!anyChanged) {
      break;
    }
  }
  return region;
}
