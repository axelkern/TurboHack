/**
 * Purpose: Generates two self-contained diagnostic Hack `.hack` binary ROMs for manual testing
 * and automated differential verification of `IGNORE` / `WARN` / `STOP` modes and all 64 hardware
 * Hack ALU patterns (`ALU.hdl`):
 *   - `roms/TestDiagnostics.hack` (interactive keys `1`..`5` + visual screen output)
 *   - `roms/TestHwAluAuto.hack` (non-interactive full 64-pattern HW ALU self-test + PASS/FAIL)
 * Public API: buildDiagnosticsRom(), buildHardwareAluAutoRom(), formatHackBinary().
 * Usage: npx tsx tools/generateDiagnosticRoms.ts
 */

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { assembleHackAsm } from '../src/platforms/hack/assembler.js';
import {
  computeHardwareAlu,
  HACK_ALU_CTRL_MASK,
  HACK_COMP_SHIFT,
  HACK_DEST_D,
  HACK_INSTR_C_PREFIX_MASK,
  HACK_INSTR_MEM_READ_BIT,
  HACK_KBD_ADDR,
  HACK_VRAM_START,
} from '../src/platforms/hack/isa.js';

const BLANK_GLYPH: readonly number[] = [0, 0, 0, 0, 0, 0, 0];

// Compact 5x7 uppercase bitmap glyphs (bit 4 = leftmost pixel, bit 0 = rightmost pixel).
const FONT_5X7: Readonly<Record<string, readonly number[]>> = {
  ' ': BLANK_GLYPH,
  ':': [0, 0, 4, 0, 4, 0, 0],
  '-': [0, 0, 0, 31, 0, 0, 0],
  '0': [14, 17, 19, 21, 25, 17, 14],
  '1': [4, 12, 4, 4, 4, 4, 14],
  '2': [14, 17, 1, 6, 8, 16, 31],
  '3': [31, 2, 4, 2, 1, 17, 14],
  '4': [2, 6, 10, 18, 31, 2, 2],
  '5': [31, 16, 30, 1, 1, 17, 14],
  '6': [6, 8, 16, 30, 17, 17, 14],
  A: [14, 17, 17, 31, 17, 17, 17],
  B: [30, 17, 17, 30, 17, 17, 30],
  C: [14, 17, 16, 16, 16, 17, 14],
  D: [28, 18, 17, 17, 17, 18, 28],
  E: [31, 16, 16, 30, 16, 16, 31],
  F: [31, 16, 16, 30, 16, 16, 16],
  G: [14, 17, 16, 23, 17, 17, 15],
  H: [17, 17, 17, 31, 17, 17, 17],
  I: [14, 4, 4, 4, 4, 4, 14],
  J: [1, 1, 1, 1, 17, 17, 14],
  K: [17, 18, 20, 24, 20, 18, 17],
  L: [16, 16, 16, 16, 16, 16, 31],
  M: [17, 27, 21, 21, 17, 17, 17],
  N: [17, 25, 21, 19, 17, 17, 17],
  O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16],
  R: [30, 17, 17, 30, 20, 18, 17],
  S: [15, 16, 16, 14, 1, 1, 30],
  T: [31, 4, 4, 4, 4, 4, 4],
  U: [17, 17, 17, 17, 17, 17, 14],
  W: [17, 17, 17, 21, 21, 27, 17],
  Y: [17, 17, 10, 4, 4, 4, 4],
};

// The 14 genuinely new hardware ALU operations (in addition to 18 standard + 32 aliases).
const EXTENDED_HARDWARE_ALU_CONTROLS: readonly number[] = [
  0x01, 0x03, 0x04, 0x05, 0x06, 0x10, 0x11, 0x12, 0x14, 0x16, 0x17, 0x1e, 0x36, 0x3e,
];

function doubleWidthMask(row5: number): number {
  // Hack VRAM is LSB-first (bit 0 = leftmost pixel); double 5px -> 10px in bits 1..10 (< 2048).
  let out = 0;
  for (let i = 0; i < 5; i++) {
    if ((row5 & (1 << (4 - i))) !== 0) {
      out |= 0b11 << (1 + i * 2);
    }
  }
  return out;
}

class HackRomBuilder {
  private readonly items: (
    | { readonly kind: 'asm'; readonly line: string }
    | { readonly kind: 'raw'; readonly word: number }
    | { readonly kind: 'label'; readonly name: string }
  )[] = [];
  private uid = 0;

  nextLabel(prefix: string): string {
    return `${prefix}_${this.uid++}`;
  }

  label(name: string): void {
    this.items.push({ kind: 'label', name });
  }

  emit(...lines: string[]): void {
    for (const line of lines) {
      this.items.push({ kind: 'asm', line });
    }
  }

  raw(word: number): void {
    this.items.push({ kind: 'raw', word: word & 0xffff });
  }

  /** Loads an arbitrary signed 16-bit integer into `D`. */
  loadD(val: number): void {
    const s = (val << 16) >> 16;
    if (s === 0) {
      this.emit('D=0');
    } else if (s === 1) {
      this.emit('D=1');
    } else if (s === -1) {
      this.emit('D=-1');
    } else if (s === -32768) {
      this.emit('@32767', 'D=!A');
    } else if (s > 0) {
      this.emit(`@${s}`, 'D=A');
    } else {
      this.emit(`@${-s}`, 'D=-A');
    }
  }

  /** Loads an arbitrary signed 16-bit integer into `A`. */
  loadA(val: number): void {
    const s = (val << 16) >> 16;
    if (s === -32768) {
      this.emit('@32767', 'A=!A');
    } else if (s >= 0) {
      this.emit(`@${s}`);
    } else {
      this.emit(`@${-s}`, 'A=-A');
    }
  }

  /** Stores an arbitrary signed 16-bit constant into `RAM[addr]`. */
  storeConst(addr: number, val: number): void {
    const s = (val << 16) >> 16;
    if (s === 0 || s === 1 || s === -1) {
      this.emit(`@${addr}`, `M=${s}`);
    } else {
      this.loadD(s);
      this.emit(`@${addr}`, 'M=D');
    }
  }

  /** Emits a `CLEAR_SCREEN` loop clearing all 8,192 VRAM words (`16384..24575`). */
  emitClearScreen(): void {
    const loop = this.nextLabel('CLR');
    this.emit(
      `@${HACK_VRAM_START}`,
      'D=A',
      '@14',
      'M=D',
      `(${loop})`,
      '@14',
      'A=M',
      'M=0',
      '@14',
      'MD=M+1',
      `@${HACK_KBD_ADDR}`,
      'D=D-A',
      `@${loop}`,
      'D;JLT',
    );
  }

  /** Draws one uppercase text line at VRAM text row `textRow` (each row = 12 scanlines) and word column `colWord`. */
  emitTextLine(text: string, textRow: number, colWord: number, clearRestWords = 0): void {
    const baseY = textRow * 12 + 8;
    let prevMask = -1;
    const upper = text.toUpperCase();
    for (let chIdx = 0; chIdx < upper.length; chIdx++) {
      const ch = upper[chIdx] ?? ' ';
      const glyph = FONT_5X7[ch] ?? BLANK_GLYPH;
      const col = colWord + chIdx;
      for (let r = 0; r < 7; r++) {
        const mask = doubleWidthMask(glyph[r] ?? 0);
        const wordAddr = HACK_VRAM_START + (baseY + r) * 32 + col;
        if (mask === 0) {
          this.emit(`@${wordAddr}`, 'M=0');
        } else {
          if (mask !== prevMask) {
            this.emit(`@${mask}`, 'D=A');
            prevMask = mask;
          }
          this.emit(`@${wordAddr}`, 'M=D');
        }
      }
    }
    for (let pad = 0; pad < clearRestWords; pad++) {
      const col = colWord + upper.length + pad;
      for (let r = 0; r < 7; r++) {
        const wordAddr = HACK_VRAM_START + (baseY + r) * 32 + col;
        this.emit(`@${wordAddr}`, 'M=0');
      }
    }
  }

  /** Emits a single ALU verification case for `(aluControl, dIn, yIn, useMem)` updating counters. */
  emitAluCheck(
    aluControl: number,
    dIn: number,
    yIn: number,
    useMem: boolean,
    passAddr: number,
    failAddr: number,
    firstFailAddr: number,
    scratchYAddr = 15,
    scratchExpAddr = 14,
  ): void {
    const expected = computeHardwareAlu(dIn, yIn, aluControl);
    const passLbl = this.nextLabel('ALU_OK');
    const doneLbl = this.nextLabel('ALU_DN');

    if (useMem) {
      this.storeConst(scratchYAddr, yIn);
      this.loadD(dIn);
      this.emit(`@${scratchYAddr}`);
      // Raw C-instruction: D = ALU(D, M) with arbitrary aluControl.
      this.raw(
        HACK_INSTR_C_PREFIX_MASK |
          HACK_INSTR_MEM_READ_BIT |
          ((aluControl & HACK_ALU_CTRL_MASK) << HACK_COMP_SHIFT) |
          HACK_DEST_D,
      );
    } else {
      this.loadD(dIn);
      this.loadA(yIn);
      // Raw C-instruction: D = ALU(D, A) with arbitrary aluControl.
      this.raw(
        HACK_INSTR_C_PREFIX_MASK |
          ((aluControl & HACK_ALU_CTRL_MASK) << HACK_COMP_SHIFT) |
          HACK_DEST_D,
      );
    }

    if (expected === 0) {
      this.emit(`@${passLbl}`, 'D;JEQ');
    } else {
      this.storeConst(scratchExpAddr, expected);
      this.emit(`@${scratchExpAddr}`, 'D=D-M', `@${passLbl}`, 'D;JEQ');
    }

    // Failure path: increment fail counter and record first failing aluControl if still -1.
    const skipFirst = this.nextLabel('ALU_SF');
    this.emit(
      `@${failAddr}`,
      'M=M+1',
      `@${firstFailAddr}`,
      'D=M+1',
      `@${skipFirst}`,
      'D;JNE',
      `@${aluControl}`,
      'D=A',
      `@${firstFailAddr}`,
      'M=D',
      `(${skipFirst})`,
      `@${doneLbl}`,
      '0;JMP',
      `(${passLbl})`,
      `@${passAddr}`,
      'M=M+1',
      `(${doneLbl})`,
    );
  }

  /** Assembles all emitted symbolic lines and raw opcodes into a flat `Uint16Array`. */
  build(name: string): Uint16Array {
    // Emit placeholder `@0` for raw words so symbol addresses stay exact, then patch raw opcodes.
    const lines: string[] = [];
    const rawPatches: { readonly pc: number; readonly word: number }[] = [];
    let pc = 0;
    for (const item of this.items) {
      if (item.kind === 'label') {
        lines.push(`(${item.name})`);
      } else if (item.kind === 'asm') {
        const trimmed = item.line.replace(/\s+/g, '');
        lines.push(item.line);
        if (trimmed.length > 0 && !(trimmed.startsWith('(') && trimmed.endsWith(')'))) {
          pc++;
        }
      } else {
        lines.push('@0');
        rawPatches.push({ pc, word: item.word });
        pc++;
      }
    }

    const rom = assembleHackAsm(lines.join('\n'), name);
    const words = new Uint16Array(rom.instructions);
    for (const patch of rawPatches) {
      words[patch.pc] = patch.word;
    }
    return words;
  }
}

/**
 * Formats a compiled Hack ROM into standard 16-bit binary text (`.hack`).
 */
export function formatHackBinary(words: Uint16Array): string {
  const lines: string[] = [];
  for (const w of words) {
    lines.push((w & 0xffff).toString(2).padStart(16, '0'));
  }
  return `${lines.join('\n')}\n`;
}

/**
 * Builds the interactive `TestDiagnostics.hack` ROM supporting keys `1`–`6`:
 *   - `1`: Illegal RAM reads (`24577`, `-1`)
 *   - `2`: Illegal RAM writes (`24576`, `24577`)
 *   - `3`: Illegal ROM PC jump (`32765` -> `32766` -> `32767` -> wraps to `0`)
 *   - `4`: Single undocumented HW ALU opcode (`D=!(D&A)`, `aluControl = 0b000001`)
 *   - `5`: Full 64-pattern HW ALU self-test (`RAM[11]=pass, RAM[12]=fail, RAM[13]=firstFail`)
 *   - `6`: High-bit jump target (untaken `A=-1; D;JGT` + taken `A = 0x8000 | KEY6_LANDED; 0;JMP`)
 */
export function buildDiagnosticsRom(): Uint16Array {
  const b = new HackRomBuilder();

  // Entry: if returning from Key 3 OOB PC wrap (`RAM[10] === 3`), display confirmation.
  b.emit('@10', 'D=M', '@3', 'D=D-A', '@NORMAL_BOOT', 'D;JNE');
  b.emit('@10', 'M=0');
  b.emitTextLine('3: PC OK', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  b.label('NORMAL_BOOT');
  b.emitClearScreen();
  b.emitTextLine('TURBOHACK DIAGNOSTICS', 1, 2);
  b.emitTextLine('1: ILLEGAL RAM READ', 3, 2);
  b.emitTextLine('2: ILLEGAL RAM WRITE', 4, 2);
  b.emitTextLine('3: ILLEGAL ROM PC', 5, 2);
  b.emitTextLine('4: ILLEGAL OPCODE', 6, 2);
  b.emitTextLine('5: HW ALU 64 TEST', 7, 2);
  b.emitTextLine('6: HIGH-BIT JUMP', 8, 2);

  b.label('WAIT_RELEASE');
  b.emit(`@${HACK_KBD_ADDR}`, 'D=M', '@WAIT_RELEASE', 'D;JNE');

  b.label('WAIT_KEY');
  b.emit(
    `@${HACK_KBD_ADDR}`,
    'D=M',
    '@WAIT_KEY',
    'D;JEQ',
    '@49',
    'D=D-A',
    '@DO_KEY1',
    'D;JEQ',
    'D=D-1',
    '@DO_KEY2',
    'D;JEQ',
    'D=D-1',
    '@DO_KEY3',
    'D;JEQ',
    'D=D-1',
    '@DO_KEY4',
    'D;JEQ',
    'D=D-1',
    '@DO_KEY5',
    'D;JEQ',
    'D=D-1',
    '@DO_KEY6',
    'D;JEQ',
    '@WAIT_RELEASE',
    '0;JMP',
  );

  // Key 1: Illegal RAM Reads (24577 and -1).
  b.label('DO_KEY1');
  b.emit('@24577', 'D=M', '@0', 'A=A-1', 'D=M');
  b.emitTextLine('1: READ OK', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  // Key 2: Illegal RAM Writes (24576 KBD and 24577 OOB).
  b.label('DO_KEY2');
  b.emit(`@${HACK_KBD_ADDR}`, 'M=1', '@24577', 'M=1');
  b.emitTextLine('2: WRITE OK', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  // Key 3: Illegal ROM PC (hits 32765, 32766, 32767 then wraps cleanly to PC 0).
  b.label('DO_KEY3');
  b.storeConst(10, 3);
  b.emit('@32765', '0;JMP');

  // Key 4: Single undocumented Hardware ALU instruction (D = !(D & A), aluControl = 0b000001).
  b.label('DO_KEY4');
  b.emit('@255', 'D=A', '@3855');
  b.raw(HACK_INSTR_C_PREFIX_MASK | (0x01 << HACK_COMP_SHIFT) | HACK_DEST_D); // D = !(D & A): ~(0x00FF & 0x0F0F) = ~15 = -16
  b.emit('@16', 'D=D+A', '@KEY4_ON', 'D;JEQ');
  b.emitTextLine('4: HW ALU OFF', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');
  b.label('KEY4_ON');
  b.emitTextLine('4: HW ALU ON', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  // Key 5: Full 64-pattern HW ALU self-test (A operand x2 pairs + M operand on 3 core ops).
  b.label('DO_KEY5');
  b.storeConst(11, 0); // passed
  b.storeConst(12, 0); // failed
  b.storeConst(13, -1); // firstFail
  const diagPairs: readonly [number, number][] = [
    [0x0f0f, 0x3333],
    [32767, -1],
  ];
  for (let aluControl = 0; aluControl < 64; aluControl++) {
    for (const [dIn, yIn] of diagPairs) {
      b.emitAluCheck(aluControl, dIn, yIn, false, 11, 12, 13, 15, 14);
    }
  }
  b.emitAluCheck(0x01, 0x00ff, 0x0f0f, true, 11, 12, 13, 15, 14);
  b.emitAluCheck(0x17, 1000, 234, true, 11, 12, 13, 15, 14);
  b.emitAluCheck(0x04, 0x0fff, 0x0f00, true, 11, 12, 13, 15, 14);

  b.emit('@12', 'D=M', '@KEY5_PASS', 'D;JEQ');
  b.emitTextLine('5: ALU FAIL', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');
  b.label('KEY5_PASS');
  b.emitTextLine('5: ALU PASS', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  // Key 6: High-bit jump target (A > 32767).
  // Untaken negative-A conditional jump must never warn/stop; taken jump targets 0x8000 | KEY6_LANDED.
  b.label('DO_KEY6');
  b.emit('D=0', 'A=-1', 'D;JGT');
  b.emit('@KEY6_LANDED', 'D=A', '@32767', 'D=D+A', 'AD=D+1', '0;JMP');
  b.label('KEY6_LANDED');
  b.emitTextLine('6: JUMP OK', 10, 2, 10);
  b.emit('@WAIT_RELEASE', '0;JMP');

  return b.build('TestDiagnostics.hack');
}

/**
 * Builds the non-interactive `TestHwAluAuto.hack` ROM testing all 64 `aluControl` patterns across
 * 4 edge-case `(D, Y)` input pairs plus `a=1` (`M`) checks for all 14 new hardware ALU ops.
 * Results: `RAM[0] = passed`, `RAM[1] = failed`, `RAM[2] = firstFail (-1 if none)`.
 */
export function buildHardwareAluAutoRom(): Uint16Array {
  const b = new HackRomBuilder();
  b.emitClearScreen();
  b.emitTextLine('HW ALU 64 TEST', 2, 8);

  b.storeConst(0, 0); // passed
  b.storeConst(1, 0); // failed
  b.storeConst(2, -1); // firstFail

  const pairs: readonly [number, number][] = [
    [0x0f0f, 0x3333],
    [0x5555, 0x00ff],
    [32767, 1],
    [-32768, -1],
  ];

  for (let aluControl = 0; aluControl < 64; aluControl++) {
    for (const [dIn, yIn] of pairs) {
      b.emitAluCheck(aluControl, dIn, yIn, false, 0, 1, 2, 15, 14);
    }
  }
  for (const aluControl of EXTENDED_HARDWARE_ALU_CONTROLS) {
    b.emitAluCheck(aluControl, 0x1234, -0x0567, true, 0, 1, 2, 15, 14);
  }

  b.emit('@1', 'D=M', '@SHOW_PASS', 'D;JEQ');
  b.emitTextLine('FAIL', 5, 12);
  b.emit('@HALT', '0;JMP');

  b.label('SHOW_PASS');
  b.emitTextLine('PASS', 5, 12);

  b.label('HALT');
  b.emit('@HALT', '0;JMP');

  return b.build('TestHwAluAuto.hack');
}

function main(): void {
  const romsDir = path.resolve(process.cwd(), 'roms');
  fs.mkdirSync(romsDir, { recursive: true });

  const diagWords = buildDiagnosticsRom();
  const diagPath = path.join(romsDir, 'TestDiagnostics.hack');
  fs.writeFileSync(diagPath, formatHackBinary(diagWords), 'utf8');

  const aluWords = buildHardwareAluAutoRom();
  const aluPath = path.join(romsDir, 'TestHwAluAuto.hack');
  fs.writeFileSync(aluPath, formatHackBinary(aluWords), 'utf8');

  console.info(`Generated ${diagPath} (${diagWords.length} words)`);
  console.info(`Generated ${aluPath} (${aluWords.length} words)`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
