/**
 * Purpose: Unit tests for context-aware Hack ROM/RAM/MMIO symbol resolution (`buildRomSymbolTable`,
 * `buildActivePluginSymbols`, `resolveFallbackJumpSymbolAtPc`, `disassembleAtPc`) covering `.asm`
 * source-exact preservation, `.hack` synthetic `L_<pc>` labels, evidence-gated VM registers,
 * hardware/plugin MMIO annotation, and local real-ROM sanity checks.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { getDefaultPluginsConfig } from '../../../src/engine/plugins/registry.js';
import type { PluginsConfig } from '../../../src/engine/plugins/types.js';
import { assembleHackAsm } from '../../../src/platforms/hack/assembler.js';
import { parseHackBinary } from '../../../src/platforms/hack/loader.js';
import {
  buildActivePluginSymbols,
  buildRomSymbolTable,
  disassembleAtPc,
  resolveFallbackJumpSymbolAtPc,
} from '../../../src/platforms/hack/symbols.js';

function toBinaryHack(asmSource: string): ReturnType<typeof parseHackBinary> {
  const assembled = assembleHackAsm(asmSource, 'tmp.asm');
  const lines = Array.from(assembled.instructions, (w) => w.toString(2).padStart(16, '0'));
  return parseHackBinary(lines.join('\n'), 'tmp.hack');
}

describe('hack symbol resolution', () => {
  it('preserves exact .asm @tokens without colliding ROM labels and RAM symbols', () => {
    const rom = assembleHackAsm(
      `
      (Sys.reboot)
      @SP
      M=D
      @0
      D=A
      @Sys.reboot
      0;JMP
      (RET$0)
      @RET$0
      D=A
      @myVar
      M=D
      @R0
      D=M
      `,
      'exact.asm',
    );

    const syms = buildRomSymbolTable(rom);
    expect(disassembleAtPc(rom.instructions, 0, syms)).toBe('@SP [0]');
    expect(disassembleAtPc(rom.instructions, 2, syms)).toBe('@0');
    expect(disassembleAtPc(rom.instructions, 4, syms)).toBe('@Sys.reboot [0]');
    expect(disassembleAtPc(rom.instructions, 6, syms)).toBe('@RET$0 [6]');
    expect(disassembleAtPc(rom.instructions, 8, syms)).toBe('@myVar [16]');
    expect(disassembleAtPc(rom.instructions, 10, syms)).toBe('@R0 [0]');

    // Semantic predefined name (SP) wins over R0 for RAM comment map when actually used.
    expect(syms.ramCommentByAddr.get(0)).toBe('SP');
    expect(syms.ramCommentByAddr.get(16)).toBe('myVar');
    expect(syms.ramCommentByAddr.get(16384)).toBe('SCREEN');
    expect(syms.ramCommentByAddr.get(24576)).toBe('KBD');
  });

  it('synthesizes L_<pc> labels on .hack direct, offset, jump-table, and post-call return targets', () => {
    const hack = toBinaryHack(`
      @7
      D=A
      @0
      A=M
      M=D
      @11
      0;JMP
      (LOCAL_RET_7)
      @256
      D=A
      @14
      0;JMP
      (LOCAL_11)
      @14
      A=A+1
      0;JMP
      (LOCAL_14)
      @14
      A=D+A
      0;JMP
      @14
      0;JMP
    `);

    const syms = buildRomSymbolTable(hack);
    // PC 0 loads @7; D=A, saves return addr, and calls via PC 6 0;JMP -> local return label L_7.
    expect(syms.labelByPc.get(7)).toBe('L_7');
    expect(disassembleAtPc(hack.instructions, 0, syms)).toBe('@L_7 [7]');
    expect(syms.labelByPc.get(11)).toBe('L_11');
    expect(disassembleAtPc(hack.instructions, 5, syms)).toBe('@L_11 [11]');
    // Pure constant @256; D=A stays numeric.
    expect(disassembleAtPc(hack.instructions, 7, syms)).toBe('@256');
    // Offset jump (@14; A=A+1; 0;JMP) and jump-table jump (@14; A=D+A; 0;JMP) resolve base label.
    expect(syms.labelByPc.get(14)).toBe('L_14');
    expect(disassembleAtPc(hack.instructions, 11, syms)).toBe('@L_14 [14]');
    expect(disassembleAtPc(hack.instructions, 14, syms)).toBe('@L_14 [14]');
  });

  it('gates SP/LCL/ARG/THIS/THAT on whole-ROM VM pointer evidence in .hack binaries', () => {
    const bareMetal = toBinaryHack(`
      @0
      M=M+1
      @1
      M=D
      @0
      0;JMP
    `);
    const bareSyms = buildRomSymbolTable(bareMetal);
    expect(disassembleAtPc(bareMetal.instructions, 0, bareSyms)).toBe('@R0 [0]');
    expect(disassembleAtPc(bareMetal.instructions, 2, bareSyms)).toBe('@R1 [1]');
    expect(bareSyms.ramCommentByAddr.get(0)).toBe('R0');

    const vmLike = toBinaryHack(`
      @256
      D=A
      @0
      M=D
      @0
      AM=M-1
      @1
      D=M
      @3
      D=A
    `);
    const vmSyms = buildRomSymbolTable(vmLike);
    expect(disassembleAtPc(vmLike.instructions, 0, vmSyms)).toBe('@256');
    expect(disassembleAtPc(vmLike.instructions, 2, vmSyms)).toBe('@SP [0]');
    expect(disassembleAtPc(vmLike.instructions, 4, vmSyms)).toBe('@SP [0]');
    expect(disassembleAtPc(vmLike.instructions, 6, vmSyms)).toBe('@LCL [1]');
    // Unused RAM[3] stays R3, and pure ALU constant @3; D=A stays numeric.
    expect(vmSyms.ramCommentByAddr.get(3)).toBe('R3');
    expect(disassembleAtPc(vmLike.instructions, 8, vmSyms)).toBe('@3');
  });

  it('annotates SCREEN, VRAM offsets, KBD, and ignores struct offsets or bitwise masks', () => {
    const hack = toBinaryHack(`
      @16384
      M=-1
      @16416
      M=-1
      @16384
      A=D+A
      M=-1
      @2
      A=D+A
      M=0
      @16384
      D=A
      @16384
      D=D&A
      @24576
      D=M
    `);
    const syms = buildRomSymbolTable(hack);
    expect(disassembleAtPc(hack.instructions, 0, syms)).toBe('@SCREEN [16384]');
    expect(disassembleAtPc(hack.instructions, 2, syms)).toBe('@SCREEN+32 [16416]');
    expect(disassembleAtPc(hack.instructions, 4, syms)).toBe('@SCREEN [16384]');
    // Struct offset @2; A=D+A; M=0 must NOT be labeled ARG or R2.
    expect(disassembleAtPc(hack.instructions, 7, syms)).toBe('@2');
    // Pointer load @16384; D=A resolves to SCREEN; bitwise mask @16384; D=D&A stays numeric.
    expect(disassembleAtPc(hack.instructions, 10, syms)).toBe('@SCREEN [16384]');
    expect(disassembleAtPc(hack.instructions, 12, syms)).toBe('@16384');
    expect(disassembleAtPc(hack.instructions, 14, syms)).toBe('@KBD [24576]');
  });

  it('annotates active MMIO plugins generically using PluginDescriptor metadata and custom baseAddr', () => {
    const defaults = getDefaultPluginsConfig();
    const hack = toBinaryHack(`
      @24600
      D=M
      @24700
      D=M
    `);

    const offSyms = buildRomSymbolTable(hack, defaults);
    expect(disassembleAtPc(hack.instructions, 0, offSyms)).toBe('@24600');
    expect(offSyms.ramCommentByAddr.has(24600)).toBe(false);

    const activeConfig: PluginsConfig = {
      masterEnabled: true,
      plugins: {
        ...defaults.plugins,
        rtc: {
          enabled: true,
          baseAddr: 24700,
          options: defaults.plugins.rtc?.options ?? {},
        },
        rng: {
          enabled: true,
          baseAddr: 24608,
          options: defaults.plugins.rng?.options ?? {},
        },
      },
    };
    const pluginMaps = buildActivePluginSymbols(activeConfig);
    expect(pluginMaps.asmByAddr.get(24700)).toBe('RTC+0');
    expect(pluginMaps.commentByAddr.get(24700)).toBe('RTC+0 Year');
    expect(pluginMaps.commentByAddr.get(24612)).toBe('RNG+4 PRNG W0 (seed/read)');

    const onSyms = buildRomSymbolTable(hack, activeConfig);
    expect(disassembleAtPc(hack.instructions, 0, onSyms)).toBe('@24600');
    expect(disassembleAtPc(hack.instructions, 2, onSyms)).toBe('@RTC+0 [24700]');
    expect(onSyms.ramCommentByAddr.get(24700)).toBe('RTC+0 Year');
  });

  it('restricts resolveFallbackJumpSymbolAtPc strictly to jump-used A-instructions', () => {
    const rom = assembleHackAsm(`
      (Sys.reboot)
      @SP
      M=D
      @Sys.reboot
      0;JMP
    `);
    expect(resolveFallbackJumpSymbolAtPc(rom.instructions, 0, rom.labelByPc)).toBeUndefined();
    expect(resolveFallbackJumpSymbolAtPc(rom.instructions, 2, rom.labelByPc)).toBe('Sys.reboot');
  });

  it('resolves local Pong.asm and Calculator.hack cleanly when fixtures exist', () => {
    const pongPath = path.resolve(process.cwd(), 'roms/Pong.asm');
    if (fs.existsSync(pongPath)) {
      const pong = assembleHackAsm(fs.readFileSync(pongPath, 'utf8'), 'Pong.asm');
      const syms = buildRomSymbolTable(pong);
      for (let pc = 0; pc < pong.instructions.length; pc++) {
        const text = disassembleAtPc(pong.instructions, pc, syms);
        if (pong.aSymbolByPc?.get(pc) === 'SP') {
          expect(text).toBe('@SP [0]');
        }
      }
    }

    const calcPath = path.resolve(process.cwd(), 'roms/Calculator.hack');
    if (fs.existsSync(calcPath)) {
      const calc = parseHackBinary(fs.readFileSync(calcPath, 'utf8'), 'Calculator.hack');
      const syms = buildRomSymbolTable(calc);
      expect(syms.ramCommentByAddr.get(0)).toBe('SP');
      expect(syms.labelByPc.size).toBeGreaterThan(0);
    }
  });
});
