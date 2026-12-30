/**
 * Purpose: Two-pass Nand2Tetris Hack `.asm` assembler supporting standard & optimizing-compiler
 * symbol conventions (`[A-Za-z0-9_.$:]+`), 1st/2nd-ed destinations, and source/symbol maps.
 * Public API: assembleHackAsm().
 * Usage: const rom = assembleHackAsm(asmSource, 'Pong.asm');
 */

import { HACK_KBD_ADDR, HACK_MAX_ROM_WORDS, HACK_RAM_SIZE, HACK_VRAM_START } from './isa.js';
import { HackParseError, type HackRomImage } from './loader.js';

const PREDEFINED_SYMBOLS: Readonly<Record<string, number>> = {
  SP: 0,
  LCL: 1,
  ARG: 2,
  THIS: 3,
  THAT: 4,
  R0: 0,
  R1: 1,
  R2: 2,
  R3: 3,
  R4: 4,
  R5: 5,
  R6: 6,
  R7: 7,
  R8: 8,
  R9: 9,
  R10: 10,
  R11: 11,
  R12: 12,
  R13: 13,
  R14: 14,
  R15: 15,
  SCREEN: HACK_VRAM_START,
  KBD: HACK_KBD_ADDR,
};

const DEST_CODES: Readonly<Record<string, number>> = {
  '': 0b000,
  M: 0b001,
  D: 0b010,
  MD: 0b011,
  DM: 0b011,
  A: 0b100,
  AM: 0b101,
  MA: 0b101,
  AD: 0b110,
  DA: 0b110,
  AMD: 0b111,
  ADM: 0b111,
  MAD: 0b111,
  MDA: 0b111,
  DAM: 0b111,
  DMA: 0b111,
};

const JUMP_CODES: Readonly<Record<string, number>> = {
  '': 0b000,
  JGT: 0b001,
  JEQ: 0b010,
  JGE: 0b011,
  JLT: 0b100,
  JNE: 0b101,
  JLE: 0b110,
  JMP: 0b111,
};

const COMP_CODES: Readonly<Record<string, number>> = {
  '0': 0b0101010,
  '1': 0b0111111,
  '-1': 0b0111010,
  D: 0b0001100,
  A: 0b0110000,
  '!D': 0b0001101,
  '!A': 0b0110001,
  '-D': 0b0001111,
  '-A': 0b0110011,
  'D+1': 0b0011111,
  '1+D': 0b0011111,
  'A+1': 0b0110111,
  '1+A': 0b0110111,
  'D-1': 0b0001110,
  'A-1': 0b0110010,
  'D+A': 0b0000010,
  'A+D': 0b0000010,
  'D-A': 0b0010011,
  'A-D': 0b0000111,
  'D&A': 0b0000000,
  'A&D': 0b0000000,
  'D|A': 0b0010101,
  'A|D': 0b0010101,
  M: 0b1110000,
  '!M': 0b1110001,
  '-M': 0b1110011,
  'M+1': 0b1110111,
  '1+M': 0b1110111,
  'M-1': 0b1110010,
  'D+M': 0b1000010,
  'M+D': 0b1000010,
  'D-M': 0b1010011,
  'M-D': 0b1000111,
  'D&M': 0b1000000,
  'M&D': 0b1000000,
  'D|M': 0b1010101,
  'M|D': 0b1010101,
};

const VALID_SYMBOL_RE = /^[A-Za-z_.$:][A-Za-z0-9_.$:]*$/;
const FUNCTION_SYMBOL_RE = /^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$/;
const SEMANTIC_PREDEFINED_RAM = new Set(['SP', 'LCL', 'ARG', 'THIS', 'THAT']);

interface ParsedLine {
  readonly lineNumber: number;
  readonly text: string;
}

function stripWhitespace(s: string): string {
  return s.replace(/\s+/g, '');
}

/**
 * Two-pass assembler translating `.asm` source text into a `HackRomImage`.
 */
export function assembleHackAsm(source: string, name = 'program.asm'): HackRomImage {
  const rawLines = source.split(/\r?\n/);
  const symbols = new Map<string, number>(Object.entries(PREDEFINED_SYMBOLS));
  const labelByPc = new Map<number, string>();
  const romLabelNames = new Set<string>();
  const aSymbolByPc = new Map<number, string>();
  const ramSymbolByAddr = new Map<number, string>();
  const sourceLineByPc = new Map<number, number>();
  const codeLines: ParsedLine[] = [];

  // Pass 1: collect labels & strip comments/whitespace.
  let romPc = 0;
  for (let i = 0; i < rawLines.length; i++) {
    const lineNumber = i + 1;
    const raw = rawLines[i] ?? '';
    const cleaned = stripWhitespace(raw.split('//', 1)[0] ?? '');
    if (cleaned.length === 0) {
      continue;
    }

    if (cleaned.startsWith('(') && cleaned.endsWith(')')) {
      const label = cleaned.slice(1, -1);
      if (!VALID_SYMBOL_RE.test(label)) {
        throw new HackParseError(`Invalid label name '${label}'`, lineNumber);
      }
      if (symbols.has(label) && !Object.hasOwn(PREDEFINED_SYMBOLS, label)) {
        throw new HackParseError(`Duplicate label '${label}'`, lineNumber);
      }
      symbols.set(label, romPc);
      romLabelNames.add(label);

      const existing = labelByPc.get(romPc);
      if (!existing || (!FUNCTION_SYMBOL_RE.test(existing) && FUNCTION_SYMBOL_RE.test(label))) {
        labelByPc.set(romPc, label);
      }
      continue;
    }

    if (romPc >= HACK_MAX_ROM_WORDS) {
      throw new HackParseError(
        `ROM exceeds maximum Hack ROM size of ${HACK_MAX_ROM_WORDS} instructions`,
        lineNumber,
      );
    }

    sourceLineByPc.set(romPc, lineNumber);
    codeLines.push({ lineNumber, text: cleaned });
    romPc++;
  }

  // Pass 2: encode A- and C-instructions and allocate variables from RAM[16].
  const instructions = new Uint16Array(codeLines.length);
  let nextVarAddr = 16;

  for (let pc = 0; pc < codeLines.length; pc++) {
    const item = codeLines[pc];
    if (!item) continue;
    const { lineNumber, text } = item;

    if (text.startsWith('@')) {
      const operand = text.slice(1);
      if (operand.length === 0) {
        throw new HackParseError('Empty @ instruction operand', lineNumber);
      }
      let value: number;
      if (/^\d+$/.test(operand)) {
        value = Number.parseInt(operand, 10);
        if (value < 0 || value > 32767) {
          throw new HackParseError(
            `A-instruction constant ${operand} out of range (0..32767)`,
            lineNumber,
          );
        }
      } else {
        if (!VALID_SYMBOL_RE.test(operand)) {
          throw new HackParseError(`Invalid symbol '${operand}'`, lineNumber);
        }
        const existing = symbols.get(operand);
        if (existing !== undefined) {
          value = existing;
          if (
            !romLabelNames.has(operand) &&
            Object.hasOwn(PREDEFINED_SYMBOLS, operand) &&
            value >= 0 &&
            value <= 15
          ) {
            const cur = ramSymbolByAddr.get(value);
            if (
              !cur ||
              (SEMANTIC_PREDEFINED_RAM.has(operand) && !SEMANTIC_PREDEFINED_RAM.has(cur))
            ) {
              ramSymbolByAddr.set(value, operand);
            }
          }
        } else {
          if (nextVarAddr >= HACK_RAM_SIZE) {
            throw new HackParseError(`Variable memory exhausted (>= ${HACK_RAM_SIZE})`, lineNumber);
          }
          value = nextVarAddr++;
          symbols.set(operand, value);
          ramSymbolByAddr.set(value, operand);
        }
        aSymbolByPc.set(pc, operand);
      }
      instructions[pc] = value & 0x7fff;
      continue;
    }

    // C-instruction: [dest=]comp[;jump]
    let rest = text;
    let destStr = '';
    const eqIdx = rest.indexOf('=');
    if (eqIdx !== -1) {
      destStr = rest.slice(0, eqIdx);
      rest = rest.slice(eqIdx + 1);
      if (destStr.length === 0) {
        throw new HackParseError(`Missing destination before '=' in '${text}'`, lineNumber);
      }
    }

    let compStr = rest;
    let jumpStr = '';
    const semiIdx = rest.indexOf(';');
    if (semiIdx !== -1) {
      compStr = rest.slice(0, semiIdx);
      jumpStr = rest.slice(semiIdx + 1);
      if (jumpStr.length === 0) {
        throw new HackParseError(`Missing jump mnemonic after ';' in '${text}'`, lineNumber);
      }
    }

    const destCode = DEST_CODES[destStr];
    if (destCode === undefined) {
      throw new HackParseError(`Unknown destination '${destStr}' in '${text}'`, lineNumber);
    }

    const compCode = COMP_CODES[compStr];
    if (compCode === undefined) {
      throw new HackParseError(`Unknown computation '${compStr}' in '${text}'`, lineNumber);
    }

    const jumpCode = JUMP_CODES[jumpStr];
    if (jumpCode === undefined) {
      throw new HackParseError(`Unknown jump '${jumpStr}' in '${text}'`, lineNumber);
    }

    instructions[pc] = 0b111_0000000_000_000 | (compCode << 6) | (destCode << 3) | jumpCode;
  }

  return {
    name,
    format: 'asm',
    instructions,
    symbols,
    labelByPc,
    aSymbolByPc,
    ramSymbolByAddr,
    sourceLineByPc,
    sourceLines: rawLines,
  };
}
