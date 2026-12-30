/**
 * Purpose: Unit tests for the two-pass Hack `.asm` assembler, including `$`/`$$` labels,
 * 1st/2nd-edition destinations, commutative ALU forms, built-in demos, and local roms/ fixtures.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { assembleHackAsm } from '../../../src/platforms/hack/assembler.js';
import { BUILTIN_DEMOS } from '../../../src/platforms/hack/samples/index.js';

describe('assembler', () => {
  it('assembles labels, variables, tabs, inline comments, and both dest orderings', () => {
    const rom = assembleHackAsm(`
      (Sys.reboot)
      @SP
      D=A
      @my$var.1
      DM=D+1\t// 2nd edition DM + tab comment
      ADM=A+D;JGT
      (RETURN$ADDR$0)
      @RETURN$ADDR$0
      A=0;JMP
    `);

    expect(rom.instructions.length).toBe(7);
    expect(rom.symbols.get('Sys.reboot')).toBe(0);
    expect(rom.symbols.get('my$var.1')).toBe(16);
    expect(rom.symbols.get('RETURN$ADDR$0')).toBe(5);
    expect(rom.labelByPc.get(0)).toBe('Sys.reboot');
    expect(rom.aSymbolByPc?.get(0)).toBe('SP');
    expect(rom.aSymbolByPc?.get(2)).toBe('my$var.1');
    expect(rom.aSymbolByPc?.get(5)).toBe('RETURN$ADDR$0');
    expect(rom.ramSymbolByAddr?.get(0)).toBe('SP');
    expect(rom.ramSymbolByAddr?.get(16)).toBe('my$var.1');
  });

  it('rejects duplicate labels and out-of-range constants', () => {
    expect(() => assembleHackAsm('(DUP)\n@0\n(DUP)\n@0')).toThrow(/Duplicate label/);
    expect(() => assembleHackAsm('@32768')).toThrow(/out of range/);
  });

  it('assembles all built-in original demos cleanly', () => {
    for (const demo of BUILTIN_DEMOS) {
      const rom = assembleHackAsm(demo.source, `${demo.id}.asm`);
      expect(rom.instructions.length).toBeGreaterThan(10);
    }
  });

  it('assembles all local roms/*.asm files cleanly when present', () => {
    const romsDir = path.resolve(process.cwd(), 'roms');
    if (!fs.existsSync(romsDir)) {
      return;
    }
    const asmFiles = fs.readdirSync(romsDir).filter((f) => f.endsWith('.asm'));
    for (const file of asmFiles) {
      const source = fs.readFileSync(path.join(romsDir, file), 'utf8');
      const rom = assembleHackAsm(source, file);
      expect(rom.instructions.length).toBeGreaterThan(0);
    }
  });
});
