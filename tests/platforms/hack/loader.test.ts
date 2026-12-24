/**
 * Purpose: Unit tests for `.hack` binary ROM parsing and error handling.
 */

import { describe, expect, it } from 'vitest';
import { HackParseError, parseHackBinary } from '../../../src/platforms/hack/loader.js';

describe('loader', () => {
  it('parses valid 16-bit .hack lines while ignoring comments and blanks', () => {
    const rom = parseHackBinary(`
      // Header comment
      0000000000001010 // @10

      1110110000010000
    `);
    expect(rom.instructions.length).toBe(2);
    expect(rom.instructions[0]).toBe(10);
    expect(rom.instructions[1]).toBe(0b1110110000010000);
  });

  it('rejects malformed binary lines with line number diagnostics', () => {
    expect(() => parseHackBinary('0000\n10101010')).toThrow(HackParseError);
  });
});
