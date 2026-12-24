/**
 * Purpose: Unit tests for Hack ISA helpers, generic 64-pattern ALU truth table, and disassembler.
 */

import { describe, expect, it } from 'vitest';
import {
  computeHardwareAlu,
  computeHardwareAluSigned16,
  disassemble,
  isARead,
  isDRead,
  isStandardAluControl,
} from '../../../src/platforms/hack/isa.js';

function textbookAlu(d: number, y: number, aluControl: number): number {
  let x1 = (aluControl & 0b100000) !== 0 ? 0 : d;
  if ((aluControl & 0b010000) !== 0) x1 = ~x1;
  let y1 = (aluControl & 0b001000) !== 0 ? 0 : y;
  if ((aluControl & 0b000100) !== 0) y1 = ~y1;
  let out = (aluControl & 0b000010) !== 0 ? x1 + y1 : x1 & y1;
  if ((aluControl & 0b000001) !== 0) out = ~out;
  return (out << 16) >> 16;
}

describe('isa', () => {
  it('evaluates all standard 18 ALU patterns identically to spec', () => {
    const d = 1234;
    const y = -567;
    expect(computeHardwareAlu(d, y, 0b101010)).toBe(0);
    expect(computeHardwareAlu(d, y, 0b111111)).toBe(1);
    expect(computeHardwareAlu(d, y, 0b111010)).toBe(-1);
    expect(computeHardwareAlu(d, y, 0b001100)).toBe(d);
    expect(computeHardwareAlu(d, y, 0b110000)).toBe(y);
    expect(computeHardwareAlu(d, y, 0b001101)).toBe(~d);
    expect(computeHardwareAlu(d, y, 0b110001)).toBe(~y);
    expect(computeHardwareAlu(d, y, 0b001111)).toBe(-d);
    expect(computeHardwareAlu(d, y, 0b110011)).toBe(-y);
    expect(computeHardwareAlu(d, y, 0b011111)).toBe(d + 1);
    expect(computeHardwareAlu(d, y, 0b110111)).toBe(y + 1);
    expect(computeHardwareAlu(d, y, 0b001110)).toBe(d - 1);
    expect(computeHardwareAlu(d, y, 0b110010)).toBe(y - 1);
    expect(computeHardwareAlu(d, y, 0b000010)).toBe(d + y);
    expect(computeHardwareAlu(d, y, 0b010011)).toBe(d - y);
    expect(computeHardwareAlu(d, y, 0b000111)).toBe(y - d);
    expect(computeHardwareAlu(d, y, 0b000000)).toBe(d & y);
    expect(computeHardwareAlu(d, y, 0b010101)).toBe(d | y);
  });

  it('evaluates undocumented ALU control patterns accurately per ALU.hdl', () => {
    // 0b000001: zx=0,nx=0,zy=0,ny=0,f=0,no=1 -> ~(D & Y)
    expect(isStandardAluControl(0b000001)).toBe(false);
    expect(computeHardwareAlu(0b1100, 0b1010, 0b000001)).toBe(~(0b1100 & 0b1010));

    // 0b000011: ~(D + Y)
    expect(computeHardwareAlu(10, 20, 0b000011)).toBe(~30);

    // 0b100010: zx=1,nx=0,zy=0,ny=0,f=1,no=0 -> 0 + Y = Y
    expect(computeHardwareAlu(999, 42, 0b100010)).toBe(42);
  });

  it('matches textbook ALU.hdl for all 64 aluControl patterns across 10 edge-case inputs', () => {
    const vals = [-32768, -32767, -1234, -2, -1, 0, 1, 2, 0x0f0f, 32767] as const;
    for (let aluControl = 0; aluControl < 64; aluControl++) {
      for (const d of vals) {
        for (const y of vals) {
          const expected = textbookAlu(d, y, aluControl);
          expect(
            computeHardwareAlu(d, y, aluControl),
            `aluControl=0x${aluControl.toString(16)} d=${d} y=${y}`,
          ).toBe(expected);
          expect(
            computeHardwareAluSigned16(d, y, aluControl),
            `fast aluControl=0x${aluControl.toString(16)} d=${d} y=${y}`,
          ).toBe(expected);
        }
      }
    }
  });

  it('disassembles all 14 new hardware ALU ops and aliases cleanly', () => {
    const expectComp = (aluControl: number, aBit: number, expected: string): void => {
      const opc = 0b111_0_000000_010_000 | (aBit << 12) | (aluControl << 6);
      expect(disassemble(opc)).toBe(`D=${expected}`);
    };
    expectComp(0x01, 0, '!(D&A)');
    expectComp(0x01, 1, '!(D&M)');
    expectComp(0x03, 0, '-D-A-1');
    expectComp(0x04, 1, 'D&!M');
    expectComp(0x05, 0, '!D|A');
    expectComp(0x06, 0, 'D-A-1');
    expectComp(0x10, 0, '!D&A');
    expectComp(0x11, 1, 'D|!M');
    expectComp(0x12, 0, 'A-D-1');
    expectComp(0x14, 0, '!(D|A)');
    expectComp(0x16, 0, '-D-A-2');
    expectComp(0x17, 1, 'D+M+1');
    expectComp(0x1e, 0, '-D-2');
    expectComp(0x36, 1, '-M-2');
    expectComp(0x3e, 0, '-2');

    // Aliases display canonical name with [hw] marker.
    expectComp(0x08, 0, '0 [hw]');
    expectComp(0x2d, 0, '-1 [hw]');
    expectComp(0x1b, 0, 'D [hw]');
    expectComp(0x1a, 0, '!D [hw]');
    expectComp(0x27, 1, 'M [hw]');
    expectComp(0x26, 0, '!A [hw]');
  });

  it('computes bit-level D/A liveness and disassembles with optional symbols', () => {
    // @123
    expect(isDRead(123)).toBe(false);
    expect(isARead(123)).toBe(false);
    expect(disassemble(123, new Map([[123, 'LOOP']]))).toBe('@LOOP [123]');

    // MD=D+1 (aluControl=0b011111, dest=0b011, jump=0)
    const mdInc = 0b111_0_011111_011_000;
    expect(isDRead(mdInc)).toBe(true);
    expect(isARead(mdInc)).toBe(true); // writes M
    expect(disassemble(mdInc)).toBe('MD=D+1');

    // D=D+1
    const dInc = 0b111_0_011111_010_000;
    expect(isDRead(dInc)).toBe(true);
    expect(isARead(dInc)).toBe(false);
  });
});
