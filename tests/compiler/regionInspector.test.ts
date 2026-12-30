/**
 * Purpose: Unit tests for shared compiler inspection (`inspectRegion`, `exportRegionsBundleJs`),
 * guaranteeing byte-for-byte parity with `emitJsRegion` and testing comments, IR stages, and dynamic PCs.
 */

import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import {
  exportRegionsBundleJs,
  exportRegionsBundleWat,
  inspectRegion,
} from '../../src/compiler/regionInspector.js';
import { detectWasmCapabilities } from '../../src/compiler/wasm/wasmEncoder.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { IllegalAccessMode } from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';
import { buildRomSymbolTable } from '../../src/platforms/hack/symbols.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

const IGNORE_PROFILE = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);

describe('compiler inspect', () => {
  it('matches emitJsRegion byte-for-byte when comments are disabled and adds PC annotations when enabled', () => {
    const rom = assembleHackAsm(getBuiltinDemo('alu-bench').source, 'alu-bench.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopEntryPc = analysis.priorityEntryPcs[1] ?? 0;

    const { structured } = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopEntryPc,
      IGNORE_PROFILE,
    );
    const directEmit = emitJsRegion(structured, analysis, IGNORE_PROFILE);

    const inspectedPlain = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopEntryPc,
      IGNORE_PROFILE,
      { includeComments: false, labelByPc: rom.labelByPc },
    );
    expect(inspectedPlain.jsSource).toBe(directEmit.source);
    expect(inspectedPlain.structuredIr).toContain('Break L1');

    const inspectedAnnotated = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopEntryPc,
      IGNORE_PROFILE,
      { includeComments: true, labelByPc: rom.labelByPc },
    );
    expect(inspectedAnnotated.jsSource).toContain(`// Region entry PC ${loopEntryPc}`);
    expect(inspectedAnnotated.jsSource).toContain('// B0 [PC ');
    expect(inspectedAnnotated.hackAsm).toContain('00');
  });

  it('reports IR reduction, structured trees, direct exit targets, dynamic mid-block plans, and valid JS bundles', () => {
    const rom = assembleHackAsm(`
      @R0
      D=M
      A=D
      AD=D+A
      AD=D+A
      AD=D+A
      @DONE
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    // Static entry region reduces IR ops via constant/doubling folding and captures DONE exit target.
    const entryInfo = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { includeComments: true, labelByPc: rom.labelByPc },
    );
    expect(entryInfo.optimizedOpCount).toBeLessThan(entryInfo.rawOpCount);
    expect(entryInfo.rawIr).toContain('B0');
    expect(entryInfo.optimizedIr).toContain('Shl(');
    expect(entryInfo.structuredIr).toContain('Exit(Direct(');
    expect(entryInfo.exitTargets.some((t) => t.label === 'DONE')).toBe(true);

    // Dynamic mid-block inspection inside the AD=D+A run marks isDynamicMidBlock = true.
    const midInfo = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      4,
      IGNORE_PROFILE,
      { includeComments: false, labelByPc: rom.labelByPc },
    );
    expect(midInfo.isDynamicMidBlock).toBe(true);
    expect(midInfo.coveredPcs[0]).toBe(4);

    const bundle = exportRegionsBundleJs('test.asm', IGNORE_PROFILE, [entryInfo, midInfo]);
    expect(bundle).toContain('export function region_pc_0(ram, state)');
    expect(bundle).toContain('export function region_pc_4(ram, state)');
  });

  it('prevents ROM/RAM label collisions in ASM and adds symbolic JS comments only when enabled', () => {
    const rom = assembleHackAsm(
      `
      (Sys.reboot)
      @SP
      M=D
      @counter
      M=D
      @Sys.reboot
      0;JMP
      `,
      'collision.asm',
    );
    const syms = buildRomSymbolTable(rom);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const { structured } = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const directPlain = emitJsRegion(structured, analysis, IGNORE_PROFILE);

    const plainInfo = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      {
        includeComments: false,
        labelByPc: syms.labelByPc,
        aSymbolByPc: syms.aSymbolByPc,
        ramCommentByAddr: syms.ramCommentByAddr,
      },
    );
    expect(plainInfo.jsSource).toBe(directPlain.source);
    expect(plainInfo.hackAsm).toContain('@SP [0]');
    expect(plainInfo.hackAsm).toContain('@counter [16]');
    expect(plainInfo.hackAsm).toContain('@Sys.reboot [0]');
    expect(plainInfo.hackAsm).not.toContain('00000: @Sys.reboot');

    const commentInfo = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      {
        includeComments: true,
        labelByPc: syms.labelByPc,
        aSymbolByPc: syms.aSymbolByPc,
        ramCommentByAddr: syms.ramCommentByAddr,
      },
    );
    expect(commentInfo.jsSource).toContain('// SP');
    expect(commentInfo.jsSource).toContain('// counter');

    // Binary .hack synthetic labels appear in ASM block header and operand.
    const binLines = Array.from(rom.instructions, (w) => w.toString(2).padStart(16, '0'));
    const hackRom = parseHackBinary(binLines.join('\n'), 'collision.hack');
    const hackSyms = buildRomSymbolTable(hackRom);
    const hackAnalysis = analyzeRom(hackRom.instructions, hackRom.instructions.length);
    const hackInfo = inspectRegion(
      hackRom.instructions,
      hackRom.instructions.length,
      hackAnalysis,
      0,
      IGNORE_PROFILE,
      {
        includeComments: true,
        labelByPc: hackSyms.labelByPc,
        aSymbolByPc: hackSyms.aSymbolByPc,
        ramCommentByAddr: hackSyms.ramCommentByAddr,
      },
    );
    expect(hackInfo.hackAsm).toContain('(L_0)');
    expect(hackInfo.hackAsm).toContain('@L_0 [0]');
  });

  it('fuses threaded trampolines, folds state[3] into one write, and continues into resolved targets', () => {
    // Matches the PC 0 -> setup -> trampoline (@15; AM=D; 0;JMP) -> next PC pattern:
    const rom = assembleHackAsm(`
      @SETUP
      0;JMP
      (GAP)
      @1
      (SETUP)
      @256
      D=A
      @R0
      M=D
      @NEXT_STEP
      D=A
      @TRAMP
      0;JMP
      (TRAMP)
      @15
      AM=D
      0;JMP
      (GAP2)
      @999
      0;JMP
      (NEXT_STEP)
      @R2
      M=D
      @500
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const info = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      {
        includeComments: true,
        labelByPc: rom.labelByPc,
      },
    );

    // Fuses entry + SETUP + TRAMP + continuation into NEXT_STEP (4 blocks -> 1 fused IR block, no `let d`).
    expect(info.blockCount).toBe(4);
    expect(info.optimizedIr).toContain('blocks=1');
    expect(info.jsSource).not.toContain('let d =');
    expect(info.jsSource).not.toContain('let a =');
    // Budget updated once directly on exit with no `const b` temporary when cold flushes are not needed:
    expect(info.jsSource).toContain('state[3] = (state[3] -');
  });

  it('populates WAT disassembly, byte size, and linked multi-region exportRegionsBundleWat()', () => {
    const rom = assembleHackAsm(`
      @R0
      D=M
      @TARGET
      0;JMP
      (TARGET)
      @R1
      M=D
      (DONE)
      @DONE
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const info0 = inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
      { includeComments: true, labelByPc: rom.labelByPc },
    );
    expect(info0.wasmByteLength).toBeGreaterThan(0);
    expect(info0.watSource).toContain('(module');
    expect(info0.watSource).toContain('(func $region_pc_0');

    const emptyWat = exportRegionsBundleWat('empty.asm', IGNORE_PROFILE, []);
    expect(emptyWat).toContain(';; Regions: 0');
    expect(emptyWat).not.toContain('(module');

    const linkedRom = assembleHackAsm(`
      @R0
      D=M
      @HELPER
      0;JMP
      (HELPER)
      @R1
      M=D
      (LOOP)
      @LOOP
      0;JMP
    `);
    const linkedAnalysis = analyzeRom(linkedRom.instructions, linkedRom.instructions.length);
    const entryA = inspectRegion(
      linkedRom.instructions,
      linkedRom.instructions.length,
      linkedAnalysis,
      0,
      IGNORE_PROFILE,
    );
    const entryB = inspectRegion(
      linkedRom.instructions,
      linkedRom.instructions.length,
      linkedAnalysis,
      4,
      IGNORE_PROFILE,
    );
    const bundleWat = exportRegionsBundleWat(
      'linked.asm',
      IGNORE_PROFILE,
      [entryA, entryB, entryA],
      { includeComments: true, labelByPc: linkedRom.labelByPc },
    );
    expect(bundleWat).toContain(';; Regions: 2');
    expect(bundleWat).toContain('(module');
    expect(bundleWat).toContain('(func $region_pc_0');
    expect(bundleWat).toContain('(func $region_pc_4');
    if (detectWasmCapabilities().tailCall) {
      expect(bundleWat).toContain('return_call');
    }
  });
});
