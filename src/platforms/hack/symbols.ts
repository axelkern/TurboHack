/**
 * Purpose: Context-aware ROM, RAM, and MMIO symbol resolution for Hack `.asm` and `.hack` images.
 * Prevents ROM/RAM cross-namespace collisions (e.g. `@SP` resolving to `(Sys.reboot)` at PC 0),
 * synthesizes `L_<pc>` labels for proven `.hack` jump/return targets, gates `SP/LCL/ARG/THIS/THAT`
 * strictly on whole-ROM evidence, and supplies symbolic memory annotations for JS/WAT comments.
 * Public API: PluginSymbolMaps, RomSymbolTable, buildActivePluginSymbols(), buildRomSymbolTable(),
 * resolveFallbackJumpSymbolAtPc(), disassembleAtPc().
 * Usage: const syms = buildRomSymbolTable(rom, pluginsConfig); disassembleAtPc(rom.instructions, pc, syms);
 */

import { BUILTIN_PLUGINS } from '../../engine/plugins/registry.js';
import type { PluginDescriptor, PluginsConfig } from '../../engine/plugins/types.js';
import {
  disassemble,
  HACK_ALU_CTRL_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_A,
  HACK_DEST_D,
  HACK_DEST_M,
  HACK_INSTR_MEM_READ_BIT,
  HACK_JUMP_MASK,
  HACK_KBD_ADDR,
  HACK_PC_MASK,
  HACK_VRAM_END,
  HACK_VRAM_START,
  isAInstruction,
  isCInstruction,
} from './isa.js';
import type { HackRomImage } from './loader.js';

/** Address-keyed symbol maps for currently active MMIO peripheral plugins. */
export interface PluginSymbolMaps {
  readonly asmByAddr: ReadonlyMap<number, string>;
  readonly commentByAddr: ReadonlyMap<number, string>;
}

/** Separated ROM-label, per-PC A-operand, and RAM-comment symbol tables for one loaded ROM. */
export interface RomSymbolTable {
  readonly labelByPc: ReadonlyMap<number, string>;
  readonly aSymbolByPc: ReadonlyMap<number, string>;
  readonly ramCommentByAddr: ReadonlyMap<number, string>;
}

const VM_FRAME_NAMES: readonly string[] = ['SP', 'LCL', 'ARG', 'THIS', 'THAT'];

const MAX_JUMP_SCAN_INSTRS = 24;
const MAX_MEM_SCAN_INSTRS = 16;

const ALU_A = 0x30;
const ALU_INC_A = 0x37;
const ALU_DEC_A = 0x32;
const ALU_INC_M = 0x37;
const ALU_DEC_M = 0x32;
const ALU_ADD = 0x02;
const ALU_A_MINUS_D = 0x07;

type AState = 'exact' | 'offset' | 'lost';

interface AStepResult {
  readonly state: AState;
  readonly delta: number | null;
}

function advanceAState(cInstr: number, state: AState, delta: number | null): AStepResult {
  if ((cInstr & HACK_DEST_A) === 0) {
    return { state, delta };
  }
  const aBit = (cInstr & HACK_INSTR_MEM_READ_BIT) !== 0;
  const alu = (cInstr >> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
  if (!aBit && alu === ALU_INC_A) {
    return { state: 'offset', delta: delta !== null ? delta + 1 : null };
  }
  if (!aBit && alu === ALU_DEC_A) {
    return { state: 'offset', delta: delta !== null ? delta - 1 : null };
  }
  if (!aBit && (alu === ALU_ADD || alu === ALU_A_MINUS_D)) {
    return { state: 'offset', delta: null };
  }
  return { state: 'lost', delta: null };
}

function isPureDFromA(cInstr: number): boolean {
  if (!isCInstruction(cInstr)) return false;
  const aBit = (cInstr & HACK_INSTR_MEM_READ_BIT) !== 0;
  const alu = (cInstr >> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
  return (
    !aBit &&
    alu === ALU_A &&
    (cInstr & HACK_DEST_D) !== 0 &&
    (cInstr & HACK_DEST_A) === 0 &&
    (cInstr & HACK_DEST_M) === 0 &&
    (cInstr & HACK_JUMP_MASK) === 0
  );
}

function isUnconditionalJump(instr: number): boolean {
  return isCInstruction(instr) && (instr & HACK_JUMP_MASK) === HACK_JUMP_MASK;
}

function isLocalPostCallReturn(instructions: Uint16Array, pc: number, targetPc: number): boolean {
  const len = instructions.length;
  if (targetPc <= pc + 1 || targetPc > pc + MAX_JUMP_SCAN_INSTRS || targetPc >= len) {
    return false;
  }
  if (!isPureDFromA(instructions[pc + 1] ?? 0)) {
    return false;
  }
  if (!isUnconditionalJump(instructions[targetPc - 1] ?? 0)) {
    return false;
  }
  for (let i = pc + 2; i < targetPc - 1; i++) {
    if (isUnconditionalJump(instructions[i] ?? 0)) {
      return false;
    }
  }
  return true;
}

/**
 * Builds short ASM names (`RTC+0`) and descriptive comment labels (`RTC+0 Year`) for active
 * MMIO peripheral plugins. Returns empty maps when `config.masterEnabled` is false or unset.
 */
export function buildActivePluginSymbols(
  config?: PluginsConfig,
  descriptors: readonly PluginDescriptor[] = BUILTIN_PLUGINS,
): PluginSymbolMaps {
  const asmByAddr = new Map<number, string>();
  const commentByAddr = new Map<number, string>();
  if (!config?.masterEnabled) {
    return { asmByAddr, commentByAddr };
  }
  for (const desc of descriptors) {
    const entry = config.plugins[desc.id];
    if (!entry?.enabled) continue;
    const prefix = desc.id.toUpperCase();
    for (let off = 0; off < desc.wordCount; off++) {
      const addr = entry.baseAddr + off;
      const shortName = `${prefix}+${off}`;
      const regLabel = desc.registerLabels?.[off];
      asmByAddr.set(addr, shortName);
      commentByAddr.set(addr, regLabel ? `${shortName} ${regLabel}` : shortName);
    }
  }
  return { asmByAddr, commentByAddr };
}

function detectVmFrameEvidence(instructions: Uint16Array): {
  readonly spProven: boolean;
  readonly frameUsed: readonly boolean[];
} {
  let spProven = false;
  const frameUsed = [false, false, false, false, false];
  const len = instructions.length;

  for (let pc = 0; pc < len; pc++) {
    const instr = instructions[pc] ?? 0;
    if (!isAInstruction(instr)) continue;
    const k = instr & HACK_PC_MASK;

    // Boot stack init: @k (256..16383); D=A; @0; M=D
    if (
      k >= 256 &&
      k < HACK_VRAM_START &&
      pc + 3 < len &&
      isPureDFromA(instructions[pc + 1] ?? 0) &&
      (instructions[pc + 2] ?? -1) === 0
    ) {
      const c = instructions[pc + 3] ?? 0;
      if (
        isCInstruction(c) &&
        (c & HACK_INSTR_MEM_READ_BIT) === 0 &&
        ((c >> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK) === 0x0c && // D
        (c & HACK_DEST_M) !== 0 &&
        (c & HACK_JUMP_MASK) === 0
      ) {
        spProven = true;
      }
    }

    if (k > 4) continue;
    for (let j = pc + 1; j < len && j <= pc + 4; j++) {
      const c = instructions[j] ?? 0;
      if (!isCInstruction(c)) break;
      const aBit = (c & HACK_INSTR_MEM_READ_BIT) !== 0;
      const destA = (c & HACK_DEST_A) !== 0;
      const destM = (c & HACK_DEST_M) !== 0;
      const comp = (c >> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;
      if (
        k === 0 &&
        aBit &&
        destA &&
        (comp === ALU_A || comp === ALU_INC_M || comp === ALU_DEC_M)
      ) {
        spProven = true;
        break;
      }
      if (k >= 1 && k <= 4 && (aBit || destM)) {
        frameUsed[k] = true;
        break;
      }
      if (destA) break;
    }
  }

  return { spProven, frameUsed };
}

function resolveHardwareSymbol(
  addr: number,
  pluginAsm: ReadonlyMap<number, string>,
  allowKbd: boolean,
): string | undefined {
  if (addr === HACK_VRAM_START) return 'SCREEN';
  if (addr > HACK_VRAM_START && addr <= HACK_VRAM_END) {
    return `SCREEN+${addr - HACK_VRAM_START}`;
  }
  if (allowKbd && addr === HACK_KBD_ADDR) return 'KBD';
  return pluginAsm.get(addr);
}

/**
 * Resolves separated ROM labels, per-PC A-instruction operand symbols, and RAM/MMIO comment
 * annotations for an `.asm` (source-exact) or `.hack` (context-gated inference) ROM image.
 */
export function buildRomSymbolTable(
  rom: HackRomImage,
  pluginsConfig?: PluginsConfig,
  descriptors: readonly PluginDescriptor[] = BUILTIN_PLUGINS,
): RomSymbolTable {
  const pluginSymbols = buildActivePluginSymbols(pluginsConfig, descriptors);

  if (rom.format === 'asm') {
    const ramCommentByAddr = new Map<number, string>(rom.ramSymbolByAddr);
    ramCommentByAddr.set(HACK_VRAM_START, 'SCREEN');
    ramCommentByAddr.set(HACK_KBD_ADDR, 'KBD');
    for (const [addr, label] of pluginSymbols.commentByAddr) {
      if (addr > HACK_KBD_ADDR) {
        ramCommentByAddr.set(addr, label);
      }
    }
    return {
      labelByPc: rom.labelByPc,
      aSymbolByPc: rom.aSymbolByPc ?? new Map<number, string>(),
      ramCommentByAddr,
    };
  }

  // Binary `.hack`: context-gated static inference.
  const instructions = rom.instructions;
  const len = instructions.length;
  const { spProven, frameUsed } = detectVmFrameEvidence(instructions);
  const hackRegName = (r: number): string => {
    if (r === 0 && spProven) return 'SP';
    if (spProven && r >= 1 && r <= 4 && frameUsed[r]) {
      return VM_FRAME_NAMES[r] ?? `R${r}`;
    }
    return `R${r}`;
  };

  // Pass 1: discover direct jumps, offset/jump-table jumps, and local post-call returns.
  const jumpTargets = new Set<number>();
  const jumpUsePcs = new Set<number>();

  for (let pc = 0; pc < len; pc++) {
    const instr = instructions[pc] ?? 0;
    if (!isAInstruction(instr)) continue;
    const k = instr & HACK_PC_MASK;

    if (isLocalPostCallReturn(instructions, pc, k)) {
      jumpUsePcs.add(pc);
      jumpTargets.add(k);
      continue;
    }

    let aState: AState = 'exact';
    let delta: number | null = 0;
    for (let j = pc + 1; j < len && j <= pc + MAX_JUMP_SCAN_INSTRS; j++) {
      const c = instructions[j] ?? 0;
      if (!isCInstruction(c)) break;

      const step = advanceAState(c, aState, delta);
      const hasJump = (c & HACK_JUMP_MASK) !== 0;

      if (hasJump) {
        // Jump uses the value of A after this instruction's destination update if destA is set,
        // or the incoming A state otherwise.
        const useState = (c & HACK_DEST_A) !== 0 ? step.state : aState;
        const useDelta = (c & HACK_DEST_A) !== 0 ? step.delta : delta;
        if (useState === 'exact') {
          jumpUsePcs.add(pc);
          if (k < len) jumpTargets.add(k);
          break;
        }
        if (useState === 'offset') {
          jumpUsePcs.add(pc);
          if (k < len) jumpTargets.add(k);
          if (useDelta !== null) {
            const eff = (k + useDelta) & HACK_PC_MASK;
            if (eff < len) jumpTargets.add(eff);
          }
          break;
        }
        break;
      }

      if (step.state === 'lost') break;
      aState = step.state;
      delta = step.delta;
    }
  }

  const labelByPc = new Map<number, string>();
  const sortedTargets = [...jumpTargets].sort((a, b) => a - b);
  for (const target of sortedTargets) {
    labelByPc.set(target, `L_${target}`);
  }

  // Pass 2: context-gated per-PC A-operand symbol resolution.
  const aSymbolByPc = new Map<number, string>();
  for (let pc = 0; pc < len; pc++) {
    const instr = instructions[pc] ?? 0;
    if (!isAInstruction(instr)) continue;
    const k = instr & HACK_PC_MASK;

    if (jumpUsePcs.has(pc)) {
      const lbl = labelByPc.get(k);
      if (lbl) aSymbolByPc.set(pc, lbl);
      continue;
    }

    let aState: AState = 'exact';
    let delta: number | null = 0;
    for (let j = pc + 1; j < len && j <= pc + MAX_MEM_SCAN_INSTRS; j++) {
      const c = instructions[j] ?? 0;
      if (!isCInstruction(c)) break;
      const aBit = (c & HACK_INSTR_MEM_READ_BIT) !== 0;
      const destM = (c & HACK_DEST_M) !== 0;
      const alu = (c >> HACK_COMP_SHIFT) & HACK_ALU_CTRL_MASK;

      if (aBit || destM) {
        if (aState === 'exact') {
          const hw = resolveHardwareSymbol(k, pluginSymbols.asmByAddr, true);
          if (hw) {
            aSymbolByPc.set(pc, hw);
          } else if (k >= 0 && k <= 15) {
            aSymbolByPc.set(pc, hackRegName(k));
          }
        } else {
          // Offset M-use (e.g. A=D+A; M=-1): annotate hardware/plugin bases only, never 0..15.
          const hw = resolveHardwareSymbol(k, pluginSymbols.asmByAddr, false);
          if (hw) aSymbolByPc.set(pc, hw);
        }
        break;
      }

      if (
        aState === 'exact' &&
        k === HACK_VRAM_START &&
        (alu === ALU_A ||
          alu === ALU_ADD ||
          alu === ALU_A_MINUS_D ||
          alu === ALU_INC_A ||
          alu === ALU_DEC_A)
      ) {
        aSymbolByPc.set(pc, 'SCREEN');
        break;
      }

      const step = advanceAState(c, aState, delta);
      if (step.state === 'lost') break;
      aState = step.state;
      delta = step.delta;
    }
  }

  const ramCommentByAddr = new Map<number, string>();
  for (let r = 0; r <= 15; r++) {
    ramCommentByAddr.set(r, hackRegName(r));
  }
  ramCommentByAddr.set(HACK_VRAM_START, 'SCREEN');
  ramCommentByAddr.set(HACK_KBD_ADDR, 'KBD');
  for (const [addr, label] of pluginSymbols.commentByAddr) {
    ramCommentByAddr.set(addr, label);
  }

  return { labelByPc, aSymbolByPc, ramCommentByAddr };
}

/**
 * Fallback resolver for callers that provide raw instructions and `labelByPc` without
 * per-PC `aSymbolByPc`. Only resolves jump-used (or local post-call return) A-instructions.
 */
export function resolveFallbackJumpSymbolAtPc(
  instructions: Uint16Array,
  pc: number,
  labelByPc?: ReadonlyMap<number, string>,
): string | undefined {
  if (!labelByPc || labelByPc.size === 0 || pc < 0 || pc >= instructions.length) {
    return undefined;
  }
  const instr = instructions[pc] ?? 0;
  if (!isAInstruction(instr)) return undefined;
  const k = instr & HACK_PC_MASK;
  const lbl = labelByPc.get(k);
  if (!lbl) return undefined;

  if (isLocalPostCallReturn(instructions, pc, k)) {
    return lbl;
  }
  let aState: AState = 'exact';
  let delta: number | null = 0;
  for (let j = pc + 1; j < instructions.length && j <= pc + MAX_JUMP_SCAN_INSTRS; j++) {
    const c = instructions[j] ?? 0;
    if (!isCInstruction(c)) break;
    const step = advanceAState(c, aState, delta);
    if ((c & HACK_JUMP_MASK) !== 0) {
      const useState = (c & HACK_DEST_A) !== 0 ? step.state : aState;
      return useState === 'exact' || useState === 'offset' ? lbl : undefined;
    }
    if (step.state === 'lost') break;
    aState = step.state;
    delta = step.delta;
  }
  return undefined;
}

/**
 * Disassembles the instruction at `pc` using context-aware per-PC symbol resolution
 * when `symbols` is provided.
 */
export function disassembleAtPc(
  instructions: Uint16Array,
  pc: number,
  symbols?: RomSymbolTable | null,
): string {
  const instr = instructions[pc] ?? 0;
  if (!isAInstruction(instr)) {
    return disassemble(instr);
  }
  return disassemble(instr, symbols?.aSymbolByPc.get(pc));
}
