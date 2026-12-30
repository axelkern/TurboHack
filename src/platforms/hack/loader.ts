/**
 * Purpose: Defines the HackRomImage structure and parses `.hack` 16-bit ASCII binary files.
 * Public API: InitialRamSegment, HackRomImage, HackParseError, parseHackBinary().
 * Usage: const rom = parseHackBinary(text, 'Program.hack');
 */

import { HACK_MAX_ROM_WORDS } from './isa.js';

/** Contiguous RAM initialization block defined by ROM formats with preloaded memory (e.g. `.hx`/`.hackem`). */
export interface InitialRamSegment {
  readonly startAddr: number;
  readonly words: Uint16Array;
}

/** Compiled or loaded Hack ROM artifact with optional symbolic debug metadata and preloaded RAM. */
export interface HackRomImage {
  readonly name: string;
  readonly format: 'hack' | 'asm';
  readonly instructions: Uint16Array;
  readonly initialRam?: readonly InitialRamSegment[];
  readonly symbols: ReadonlyMap<string, number>;
  readonly labelByPc: ReadonlyMap<number, string>;
  readonly aSymbolByPc?: ReadonlyMap<number, string>;
  readonly ramSymbolByAddr?: ReadonlyMap<number, string>;
  readonly sourceLineByPc: ReadonlyMap<number, number>;
  readonly sourceLines: readonly string[];
}

/** Structured parse/assembly diagnostic error. */
export class HackParseError extends Error {
  readonly line: number;

  constructor(message: string, line: number) {
    super(`Line ${line}: ${message}`);
    this.name = 'HackParseError';
    this.line = line;
  }
}

/**
 * Parses a `.hack` ASCII binary file into a validated `HackRomImage`.
 * Ignores blank lines and `//` comments; validates 16-bit binary words and <= 32,768 instructions.
 */
export function parseHackBinary(source: string, name = 'program.hack'): HackRomImage {
  const rawLines = source.split(/\r?\n/);
  const words: number[] = [];
  const sourceLineByPc = new Map<number, number>();

  for (let i = 0; i < rawLines.length; i++) {
    const raw = rawLines[i] ?? '';
    const withoutComment = raw.split('//', 1)[0]?.trim() ?? '';
    if (withoutComment.length === 0) {
      continue;
    }

    if (!/^[01]{16}$/.test(withoutComment)) {
      throw new HackParseError(
        `Invalid .hack instruction '${withoutComment}' (expected 16 binary bits)`,
        i + 1,
      );
    }

    if (words.length >= HACK_MAX_ROM_WORDS) {
      throw new HackParseError(
        `ROM exceeds maximum Hack ROM size of ${HACK_MAX_ROM_WORDS} instructions`,
        i + 1,
      );
    }

    sourceLineByPc.set(words.length, i + 1);
    words.push(Number.parseInt(withoutComment, 2));
  }

  return {
    name,
    format: 'hack',
    instructions: Uint16Array.from(words),
    symbols: new Map(),
    labelByPc: new Map(),
    sourceLineByPc,
    sourceLines: rawLines,
  };
}
