/**
 * Purpose: Unit tests for shared compiler inspection (`inspectRegion`, `exportRegionsBundleJs`),
 * guaranteeing byte-for-byte parity with `emitJsRegion` and testing comments, IR stages, and dynamic PCs.
 */

import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { exportRegionsBundleJs, inspectRegion } from '../../src/compiler/regionInspector.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { IllegalAccessMode } from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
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
});
