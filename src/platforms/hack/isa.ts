/**
 * Purpose: Hack 16-bit ISA constants, direct 64-pattern ALU evaluation, bit-level liveness helpers,
 * and 1st-edition mnemonic disassembler (including readable non-standard Hardware ALU mnemonics).
 * Public API: Hack hardware bounds, computeHardwareAlu(), computeHardwareAluSigned16(), isStandardAluControl(),
 * disassemble(), bit helpers.
 * Usage: const out = computeHardwareAlu(d, mOrA, (opcode >> 6) & 0x3f);
 */

export const HACK_RAM_SIZE = 16384;
export const HACK_VRAM_START = 16384;
export const HACK_VRAM_WORDS = 8192;
export const HACK_VRAM_END = 24575;
export const HACK_KBD_ADDR = 24576;
export const HACK_MAX_ROM_WORDS = 32768;
export const HACK_SCREEN_WIDTH = 512;
export const HACK_SCREEN_HEIGHT = 256;

export const HACK_PC_MASK = 0x7fff;
export const HACK_WORD_MASK = 0xffff;
export const HACK_SIGN_BIT = 0x8000;

export const HACK_DEST_SHIFT = 3;
export const HACK_DEST_M = 0b001_000;
export const HACK_DEST_D = 0b010_000;
export const HACK_DEST_A = 0b100_000;
export const HACK_DEST_MASK = 0b111_000;

export const HACK_COMP_SHIFT = 6;
export const HACK_ALU_CTRL_MASK = 0x3f;
export const HACK_COMP_FIELD_MASK = 0x7f;

export const HACK_ALU_ZX_BIT = 0b000_0_100000_000_000;
export const HACK_ALU_ZY_BIT = 0b000_0_001000_000_000;

export const HACK_JUMP_GT = 0b001;
export const HACK_JUMP_EQ = 0b010;
export const HACK_JUMP_LT = 0b100;
export const HACK_JUMP_MASK = 0b111;

export const HACK_INSTR_C_PREFIX_MASK = 0b1110_0000_0000_0000;
export const HACK_INSTR_C_BIT = 0x8000;
export const HACK_INSTR_MEM_READ_BIT = 0x1000;

const DEST_MNEMONICS: readonly string[] = ['', 'M', 'D', 'MD', 'A', 'AM', 'AD', 'AMD'];
const JUMP_MNEMONICS: readonly string[] = ['', 'JGT', 'JEQ', 'JGE', 'JLT', 'JNE', 'JLE', 'JMP'];

const COMP_MNEMONICS = new Map<number, string>([
  [0b0101010, '0'],
  [0b0111111, '1'],
  [0b0111010, '-1'],
  [0b0001100, 'D'],
  [0b0110000, 'A'],
  [0b0001101, '!D'],
  [0b0110001, '!A'],
  [0b0001111, '-D'],
  [0b0110011, '-A'],
  [0b0011111, 'D+1'],
  [0b0110111, 'A+1'],
  [0b0001110, 'D-1'],
  [0b0110010, 'A-1'],
  [0b0000010, 'D+A'],
  [0b0010011, 'D-A'],
  [0b0000111, 'A-D'],
  [0b0000000, 'D&A'],
  [0b0010101, 'D|A'],
  [0b1110000, 'M'],
  [0b1110001, '!M'],
  [0b1110011, '-M'],
  [0b1110111, 'M+1'],
  [0b1110010, 'M-1'],
  [0b1000010, 'D+M'],
  [0b1010011, 'D-M'],
  [0b1000111, 'M-D'],
  [0b1000000, 'D&M'],
  [0b1010101, 'D|M'],
]);

const STANDARD_ALU_CONTROLS = new Set<number>([
  0b101010, // 0
  0b111111, // 1
  0b111010, // -1
  0b001100, // D
  0b110000, // A/M
  0b001101, // !D
  0b110001, // !A/!M
  0b001111, // -D
  0b110011, // -A/-M
  0b011111, // D+1
  0b110111, // A+1/M+1
  0b001110, // D-1
  0b110010, // A-1/M-1
  0b000010, // D+A/D+M
  0b010011, // D-A/D-M
  0b000111, // A-D/M-D
  0b000000, // D&A/D&M
  0b010101, // D|A/D|M
]);

/** Sign-extends a 16-bit integer to signed JS 32-bit int (`-32768..32767`). */
export function toSigned16(val: number): number {
  return (val << 16) >> 16;
}

/** Returns true if `aluControl` (bits 11..6 of a C-instruction) is one of the 18 standard ALU patterns. */
export function isStandardAluControl(aluControl: number): boolean {
  return STANDARD_ALU_CONTROLS.has(aluControl & HACK_ALU_CTRL_MASK);
}

/**
 * Evaluates all 64 hardware Hack ALU (`ALU.hdl`) `(zx, nx, zy, ny, f, no)` patterns directly via
 * switch, assuming `d` and `y` are already normalized signed 16-bit integers (`-32768..32767`).
 */
export function computeHardwareAluSigned16(d: number, y: number, aluControl: number): number {
  switch (aluControl & HACK_ALU_CTRL_MASK) {
    // 18 standard Hack ALU patterns.
    case 0x2a:
      return 0;
    case 0x3f:
      return 1;
    case 0x3a:
      return -1;
    case 0x0c:
      return d;
    case 0x30:
      return y;
    case 0x0d:
      return ~d;
    case 0x31:
      return ~y;
    case 0x0f:
      return (-d << 16) >> 16;
    case 0x33:
      return (-y << 16) >> 16;
    case 0x1f:
      return ((d + 1) << 16) >> 16;
    case 0x37:
      return ((y + 1) << 16) >> 16;
    case 0x0e:
      return ((d - 1) << 16) >> 16;
    case 0x32:
      return ((y - 1) << 16) >> 16;
    case 0x02:
      return ((d + y) << 16) >> 16;
    case 0x13:
      return ((d - y) << 16) >> 16;
    case 0x07:
      return ((y - d) << 16) >> 16;
    case 0x00:
      return d & y;
    case 0x15:
      return d | y;

    // 32 undocumented aliases of standard constants/operands.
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
      return 0;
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
      return -1;
    case 0x0a:
    case 0x1b:
    case 0x1d:
      return d;
    case 0x0b:
    case 0x1a:
    case 0x1c:
      return ~d;
    case 0x22:
    case 0x27:
    case 0x35:
      return y;
    case 0x23:
    case 0x26:
    case 0x34:
      return ~y;

    // 14 genuinely new hardware ALU operations.
    case 0x01:
      return ~(d & y); // D NAND Y
    case 0x03:
      return (~(d + y) << 16) >> 16; // -D-Y-1
    case 0x04:
      return d & ~y; // D&!Y
    case 0x05:
      return ~d | y; // !D|Y
    case 0x06:
      return ((d + ~y) << 16) >> 16; // D-Y-1
    case 0x10:
      return ~d & y; // !D&Y
    case 0x11:
      return d | ~y; // D|!Y
    case 0x12:
      return ((~d + y) << 16) >> 16; // Y-D-1
    case 0x14:
      return ~(d | y); // D NOR Y
    case 0x16:
      return ((~d + ~y) << 16) >> 16; // -D-Y-2
    case 0x17:
      return ((d + y + 1) << 16) >> 16; // D+Y+1
    case 0x1e:
      return ((~d - 1) << 16) >> 16; // -D-2
    case 0x36:
      return ((~y - 1) << 16) >> 16; // -Y-2
    case 0x3e:
      return -2;
    default:
      return 0;
  }
}

/**
 * Evaluates the exact hardware Hack ALU (`ALU.hdl`) for all 64 `(zx, nx, zy, ny, f, no)` patterns.
 * Returns a 16-bit signed integer (`-32768..32767`).
 */
export function computeHardwareAlu(d: number, y: number, aluControl: number): number {
  return computeHardwareAluSigned16((d << 16) >> 16, (y << 16) >> 16, aluControl);
}

function formatHardwareAluComp(aluControl: number, aBit: boolean): string {
  const y = aBit ? 'M' : 'A';
  switch (aluControl & HACK_ALU_CTRL_MASK) {
    case 0x01:
      return `!(D&${y})`;
    case 0x03:
      return `-D-${y}-1`;
    case 0x04:
      return `D&!${y}`;
    case 0x05:
      return `!D|${y}`;
    case 0x06:
      return `D-${y}-1`;
    case 0x10:
      return `!D&${y}`;
    case 0x11:
      return `D|!${y}`;
    case 0x12:
      return `${y}-D-1`;
    case 0x14:
      return `!(D|${y})`;
    case 0x16:
      return `-D-${y}-2`;
    case 0x17:
      return `D+${y}+1`;
    case 0x1e:
      return `-D-2`;
    case 0x36:
      return `-${y}-2`;
    case 0x3e:
      return '-2';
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
      return '0 [hw]';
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
      return '-1 [hw]';
    case 0x0a:
    case 0x1b:
    case 0x1d:
      return 'D [hw]';
    case 0x0b:
    case 0x1a:
    case 0x1c:
      return '!D [hw]';
    case 0x22:
    case 0x27:
    case 0x35:
      return `${y} [hw]`;
    case 0x23:
    case 0x26:
    case 0x34:
      return `!${y} [hw]`;
    default:
      return `ALU(0b${(aluControl & HACK_ALU_CTRL_MASK).toString(2).padStart(6, '0')})`;
  }
}

/** Returns true if the instruction is an A-instruction (`bit 15 === 0`). */
export function isAInstruction(opcode: number): boolean {
  return (opcode & HACK_INSTR_C_BIT) === 0;
}

/** Returns true if the instruction is a C-instruction (`bit 15 === 1`). */
export function isCInstruction(opcode: number): boolean {
  return (opcode & HACK_INSTR_C_BIT) !== 0;
}

/** Returns true if C-instruction ALU control bit `zx` is 0 (D input is read). */
export function isDRead(opcode: number): boolean {
  return isCInstruction(opcode) && (opcode & HACK_ALU_ZX_BIT) === 0;
}

/** Returns true if C-instruction uses `A` directly, reads `M`, writes `M`, or jumps via `A`. */
export function isARead(opcode: number): boolean {
  return (
    isCInstruction(opcode) &&
    ((opcode & HACK_ALU_ZY_BIT) === 0 ||
      (opcode & HACK_DEST_M) !== 0 ||
      (opcode & HACK_JUMP_MASK) !== 0)
  );
}

/** Disassembles a 16-bit Hack opcode into canonical Hack assembly text. */
export function disassemble(
  opcode: number,
  symbolOrMap?: string | ReadonlyMap<number, string>,
): string {
  const u16 = opcode & HACK_WORD_MASK;
  if ((u16 & HACK_INSTR_C_BIT) === 0) {
    const label = typeof symbolOrMap === 'string' ? symbolOrMap : symbolOrMap?.get(u16);
    return label ? `@${label} [${u16}]` : `@${u16}`;
  }

  const dest = DEST_MNEMONICS[(u16 & HACK_DEST_MASK) >> HACK_DEST_SHIFT] ?? '';
  const compField = (u16 >> HACK_COMP_SHIFT) & HACK_COMP_FIELD_MASK;
  const comp =
    COMP_MNEMONICS.get(compField) ??
    formatHardwareAluComp(compField & HACK_ALU_CTRL_MASK, (compField & 0x40) !== 0);
  const jump = JUMP_MNEMONICS[u16 & HACK_JUMP_MASK] ?? '';

  let out = dest ? `${dest}=${comp}` : comp;
  if (jump) {
    out += `;${jump}`;
  }
  return out;
}
