/**
 * Purpose: Lifts bounded Hack ROM regions into Target-Agnostic Shared SSA IR while preserving
 * hardware-exact simultaneous clock-edge semantics (`ALU -> M/PC -> A/D`), pre-fault states,
 * volatile Keyboard MMIO tags, and 64-pattern ALU support.
 * Public API: liftRegion().
 * Usage: const ir = liftRegion(rom, romLength, plan, profile);
 */

import { IllegalAccessMode } from '../../engine/memory/memoryLayout.js';
import {
  HACK_ALU_CTRL_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_A,
  HACK_DEST_D,
  HACK_DEST_M,
  HACK_INSTR_C_BIT,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_MASK,
  toSigned16,
} from '../../platforms/hack/isa.js';
import type { RegionPlan } from '../analyzer/staticAnalyzer.js';
import type { CompileProfile } from '../profile.js';
import {
  classifyRamAddress,
  jumpBitsToCond,
  LocalSlot,
  type AluBinaryOp,
  type AluUnaryOp,
  type ExitTarget,
  type FaultMeta,
  type IrBlock,
  type IrOp,
  type IrRegion,
  type IrTerm,
  type ValId,
} from './ssaIr.js';

/**
 * Lifts a `RegionPlan` into a block-scoped SSA `IrRegion`.
 */
export function liftRegion(
  rom: Uint16Array,
  _romLength: number,
  plan: RegionPlan,
  profile: CompileProfile,
  initialValId = 0,
): IrRegion {
  let nextValId = initialValId;
  const allocVal = (): ValId => nextValId++;
  const blocks: IrBlock[] = [];
  const needStopFault = profile.illegalAccessMode === IllegalAccessMode.STOP;
  const needWarnPc = profile.illegalAccessMode === IllegalAccessMode.WARN;
  const checkHighBitJump =
    profile.illegalAccessMode !== IllegalAccessMode.IGNORE && !profile.allowHighBitJump;

  for (const spec of plan.blocks) {
    const ops: IrOp[] = [];
    const constMap = new Map<ValId, number>();

    let curA: ValId | null = null;
    let curD: ValId | null = null;
    let aDirty = false;
    let dDirty = false;

    const getA = (): ValId => {
      if (curA === null) {
        curA = allocVal();
        ops.push({ kind: 'GetLocal', dst: curA, slot: LocalSlot.A });
      }
      return curA;
    };

    const getD = (): ValId => {
      if (curD === null) {
        curD = allocVal();
        ops.push({ kind: 'GetLocal', dst: curD, slot: LocalSlot.D });
      }
      return curD;
    };

    const emitConst = (val: number): ValId => {
      const signed = toSigned16(val);
      const dst = allocVal();
      ops.push({ kind: 'Const16', dst, value: signed });
      constMap.set(dst, signed);
      return dst;
    };

    const emitUnary = (op: AluUnaryOp, src: ValId): ValId => {
      const dst = allocVal();
      ops.push({ kind: 'AluUnary', dst, op, src });
      return dst;
    };

    const emitBinary = (op: AluBinaryOp, lhs: ValId, rhs: ValId): ValId => {
      const dst = allocVal();
      ops.push({ kind: 'AluBinary', dst, op, lhs, rhs });
      return dst;
    };

    const liftHardwareAluOp = (aluControl: number, dVal: ValId, yVal: ValId): ValId => {
      switch (aluControl & HACK_ALU_CTRL_MASK) {
        // 32 aliases of standard constants/operands.
        case 0x08:
        case 0x18:
        case 0x20:
        case 0x24:
        case 0x28:
        case 0x2c:
        case 0x2f:
        case 0x38:
        case 0x3b:
        case 0x3d:
          return emitConst(0);
        case 0x09:
        case 0x19:
        case 0x21:
        case 0x25:
        case 0x29:
        case 0x2b:
        case 0x2d:
        case 0x2e:
        case 0x39:
        case 0x3c:
          return emitConst(-1);
        case 0x0a:
        case 0x1b:
        case 0x1d:
          return dVal;
        case 0x0b:
        case 0x1a:
        case 0x1c:
          return emitUnary('Not', dVal);
        case 0x22:
        case 0x27:
        case 0x35:
          return yVal;
        case 0x23:
        case 0x26:
        case 0x34:
          return emitUnary('Not', yVal);

        // 14 genuinely new hardware ALU operations lowered to canonical SSA ops.
        case 0x01:
          return emitUnary('Not', emitBinary('And', dVal, yVal));
        case 0x03:
          return emitUnary('Not', emitBinary('Add', dVal, yVal));
        case 0x04:
          return emitBinary('And', dVal, emitUnary('Not', yVal));
        case 0x05:
          return emitBinary('Or', emitUnary('Not', dVal), yVal);
        case 0x06:
          return emitBinary('Add', dVal, emitUnary('Not', yVal));
        case 0x10:
          return emitBinary('And', emitUnary('Not', dVal), yVal);
        case 0x11:
          return emitBinary('Or', dVal, emitUnary('Not', yVal));
        case 0x12:
          return emitBinary('Add', yVal, emitUnary('Not', dVal));
        case 0x14:
          return emitUnary('Not', emitBinary('Or', dVal, yVal));
        case 0x16:
          return emitBinary('Add', emitUnary('Not', dVal), emitUnary('Not', yVal));
        case 0x17:
          return emitUnary('Inc', emitBinary('Add', dVal, yVal));
        case 0x1e:
          return emitUnary('Dec', emitUnary('Not', dVal));
        case 0x36:
          return emitUnary('Dec', emitUnary('Not', yVal));
        case 0x3e:
          return emitConst(-2);
        default:
          return emitConst(0);
      }
    };

    let term: IrTerm | null = null;

    for (let pc = spec.startPc; pc < spec.endPc; pc++) {
      const instr = rom[pc] ?? 0;
      const isLast = pc === spec.endPc - 1;

      if ((instr & HACK_INSTR_C_BIT) === 0) {
        curA = emitConst(instr);
        aDirty = true;
        ops.push({ kind: 'AddCycles', count: 1 });

        if (isLast) {
          ops.push({ kind: 'SetLocal', slot: LocalSlot.A, val: curA });
          if (dDirty && curD !== null) {
            ops.push({ kind: 'SetLocal', slot: LocalSlot.D, val: curD });
          }
          const fallPc = (pc + 1) & 0x7fff;
          const localTarget = plan.pcToLocalBlock.get(fallPc);
          term =
            localTarget !== undefined
              ? { kind: 'Jump', targetBlock: localTarget }
              : { kind: 'Exit', target: { kind: 'Direct', nextPc: fallPc } };
        }
        continue;
      }

      const aBit = (instr & HACK_INSTR_MEM_READ_BIT) !== 0;
      const aluControl = (instr >>> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
      const destA = (instr & HACK_DEST_A) !== 0;
      const destD = (instr & HACK_DEST_D) !== 0;
      const destM = (instr & HACK_DEST_M) !== 0;
      const jmp = instr & HACK_JUMP_MASK;

      const usesAOperand = aBit || (aluControl & 0b001000) === 0 || destM || jmp !== 0;
      const usesDOperand = (aluControl & 0b100000) === 0;

      const preA = usesAOperand || needStopFault ? getA() : 0;
      const preD = usesDOperand || needStopFault ? getD() : 0;
      const faultMeta: FaultMeta | undefined = needStopFault ? { pc, preA, preD } : undefined;

      // 1. Read M (if a-bit is set) or select A for Y input.
      let yVal = preA;
      if (aBit) {
        const cAddr = constMap.get(preA) ?? null;
        const ramInfo =
          cAddr !== null
            ? classifyRamAddress(cAddr)
            : { regionTag: 'DYNAMIC' as const, effect: 'VOLATILE_MMIO' as const };
        const dst = allocVal();
        ops.push({
          kind: 'LoadRam',
          dst,
          addr: preA,
          regionTag: ramInfo.regionTag,
          effect: ramInfo.effect,
          constAddr: cAddr,
          ...(faultMeta ? { fault: faultMeta } : {}),
          ...(needWarnPc ? { warnPc: pc } : {}),
        });
        yVal = dst;
      }

      // 2. Evaluate ALU computation.
      let aluVal: ValId;
      switch (aluControl) {
        case 0b101010:
          aluVal = emitConst(0);
          break;
        case 0b111111:
          aluVal = emitConst(1);
          break;
        case 0b111010:
          aluVal = emitConst(-1);
          break;
        case 0b001100:
          aluVal = preD;
          break;
        case 0b110000:
          aluVal = yVal;
          break;
        case 0b001101:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Not', src: preD });
          break;
        case 0b110001:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Not', src: yVal });
          break;
        case 0b001111:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Neg', src: preD });
          break;
        case 0b110011:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Neg', src: yVal });
          break;
        case 0b011111:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Inc', src: preD });
          break;
        case 0b110111:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Inc', src: yVal });
          break;
        case 0b001110:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Dec', src: preD });
          break;
        case 0b110010:
          aluVal = allocVal();
          ops.push({ kind: 'AluUnary', dst: aluVal, op: 'Dec', src: yVal });
          break;
        case 0b000010:
          aluVal = allocVal();
          ops.push({ kind: 'AluBinary', dst: aluVal, op: 'Add', lhs: preD, rhs: yVal });
          break;
        case 0b010011:
          aluVal = allocVal();
          ops.push({ kind: 'AluBinary', dst: aluVal, op: 'Sub', lhs: preD, rhs: yVal });
          break;
        case 0b000111:
          aluVal = allocVal();
          ops.push({ kind: 'AluBinary', dst: aluVal, op: 'Sub', lhs: yVal, rhs: preD });
          break;
        case 0b000000:
          aluVal = allocVal();
          ops.push({ kind: 'AluBinary', dst: aluVal, op: 'And', lhs: preD, rhs: yVal });
          break;
        case 0b010101:
          aluVal = allocVal();
          ops.push({ kind: 'AluBinary', dst: aluVal, op: 'Or', lhs: preD, rhs: yVal });
          break;
        default: {
          if (profile.hardwareAlu) {
            aluVal = liftHardwareAluOp(aluControl, preD, yVal);
          } else if (profile.illegalAccessMode === IllegalAccessMode.IGNORE) {
            aluVal = emitConst(0);
          } else {
            const illegalFault: FaultMeta = faultMeta ?? { pc, preA: getA(), preD: getD() };
            aluVal = allocVal();
            ops.push({ kind: 'IllegalOpcode', dst: aluVal, opcode: instr, fault: illegalFault });
          }
          break;
        }
      }

      // 3. Write M using pre-update A (`preA`).
      if (destM) {
        const cAddr = constMap.get(preA) ?? null;
        const ramInfo =
          cAddr !== null
            ? classifyRamAddress(cAddr)
            : { regionTag: 'DYNAMIC' as const, effect: 'VOLATILE_MMIO' as const };
        ops.push({
          kind: 'StoreRam',
          addr: preA,
          val: aluVal,
          regionTag: ramInfo.regionTag,
          effect: ramInfo.effect,
          constAddr: cAddr,
          ...(faultMeta ? { fault: faultMeta } : {}),
          ...(needWarnPc ? { warnPc: pc } : {}),
        });
      }

      // 3b. Validate taken jump target fits in 15-bit Hack ROM address space (A <= 32767)
      // before A/D rebinding and cycle commit so STOP mode preserves exact pre-jump state.
      if (checkHighBitJump && jmp !== 0) {
        const cTarget = constMap.get(preA) ?? null;
        if (cTarget === null || cTarget < 0) {
          const jumpFault = needStopFault ? (faultMeta ?? { pc, preA, preD }) : undefined;
          if (jmp === HACK_JUMP_MASK) {
            ops.push({
              kind: 'CheckJumpTarget',
              target: preA,
              constTarget: cTarget,
              ...(jumpFault ? { fault: jumpFault } : {}),
              warnPc: pc,
            });
          } else {
            ops.push({
              kind: 'CheckJumpTarget',
              target: preA,
              condVal: aluVal,
              cond: jumpBitsToCond(jmp) ?? 'JGT',
              constTarget: cTarget,
              ...(jumpFault ? { fault: jumpFault } : {}),
              warnPc: pc,
            });
          }
        }
      }

      // 4. Rebind A / D SSA locals AFTER M write and capture of jump target `preA`.
      if (destA) {
        curA = aluVal;
        aDirty = true;
      }
      if (destD) {
        curD = aluVal;
        dDirty = true;
      }

      ops.push({ kind: 'AddCycles', count: 1 });

      // 5. Terminate block on jump or block end.
      if (isLast || jmp !== 0) {
        if (aDirty && curA !== null) {
          ops.push({ kind: 'SetLocal', slot: LocalSlot.A, val: curA });
        }
        if (dDirty && curD !== null) {
          ops.push({ kind: 'SetLocal', slot: LocalSlot.D, val: curD });
        }

        const fallPc = (pc + 1) & 0x7fff;
        const fallLocal = plan.pcToLocalBlock.get(fallPc);
        const makeExitTarget = (val: ValId): ExitTarget => {
          const c = constMap.get(val);
          return c !== undefined
            ? { kind: 'Direct', nextPc: c & 0x7fff }
            : { kind: 'Indirect', targetVal: val };
        };

        if (jmp === 0) {
          term =
            fallLocal !== undefined
              ? { kind: 'Jump', targetBlock: fallLocal }
              : { kind: 'Exit', target: { kind: 'Direct', nextPc: fallPc } };
        } else if (jmp === HACK_JUMP_MASK) {
          const cTarget = constMap.get(preA);
          if (cTarget !== undefined) {
            const targetPc = cTarget & 0x7fff;
            const takenLocal = plan.pcToLocalBlock.get(targetPc);
            term =
              takenLocal !== undefined
                ? { kind: 'Jump', targetBlock: takenLocal }
                : { kind: 'Exit', target: { kind: 'Direct', nextPc: targetPc } };
          } else {
            term = { kind: 'Exit', target: { kind: 'Indirect', targetVal: preA } };
          }
        } else {
          const cond = jumpBitsToCond(jmp) ?? 'JGT';
          const cTarget = constMap.get(preA);
          const takenPc = cTarget !== undefined ? cTarget & 0x7fff : null;
          const takenLocal = takenPc !== null ? plan.pcToLocalBlock.get(takenPc) : undefined;

          if (takenLocal !== undefined && fallLocal !== undefined) {
            term = {
              kind: 'Branch',
              condVal: aluVal,
              cond,
              trueBlock: takenLocal,
              falseBlock: fallLocal,
            };
          } else if (takenLocal !== undefined) {
            term = {
              kind: 'BranchExit',
              condVal: aluVal,
              cond,
              internalBlock: takenLocal,
              internalOnTrue: true,
              exitTarget: { kind: 'Direct', nextPc: fallPc },
            };
          } else if (fallLocal !== undefined) {
            term = {
              kind: 'BranchExit',
              condVal: aluVal,
              cond,
              internalBlock: fallLocal,
              internalOnTrue: false,
              exitTarget: makeExitTarget(preA),
            };
          } else {
            term = {
              kind: 'ExitCond',
              condVal: aluVal,
              cond,
              trueTarget: makeExitTarget(preA),
              falseTarget: { kind: 'Direct', nextPc: fallPc },
            };
          }
        }
        break;
      }
    }

    blocks.push({
      id: spec.id,
      startPc: spec.startPc,
      endPc: spec.endPc,
      pcRanges: [{ startPc: spec.startPc, endPc: spec.endPc }],
      ops,
      term: term ?? { kind: 'Exit', target: { kind: 'Direct', nextPc: spec.endPc & 0x7fff } },
      exitA: aDirty ? curA : null,
      exitD: dDirty ? curD : null,
      exitConstA: null,
      exitConstD: null,
    });
  }

  return {
    entryPc: plan.entryPc,
    blocks,
    isLoopRegion: plan.isLoopRegion,
    loopHeaderId: plan.loopHeaderLocalId,
    nextValId,
  };
}
