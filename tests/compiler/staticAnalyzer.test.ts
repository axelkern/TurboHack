/**
 * Purpose: Unit tests for whole-ROM static analysis: basic-block leaders, >128-instruction chunking,
 * bit-level A/D backward liveness, natural loops, and dynamic mid-block region planning.
 */

import { describe, expect, it } from 'vitest';
import {
  analyzeConstantTripSelfLoop,
  analyzeRom,
  DEFAULT_REGION_PLAN_OPTIONS,
  isSmallIndirectHelperBlock,
  MAX_BLOCK_INSTRS,
  NO_CONST_A,
  planAcyclicContinuation,
  planRegionAt,
  resolveEffectiveMaxAcyclicBlocks,
  shouldInlineSuccessor,
} from '../../src/compiler/analyzer/staticAnalyzer.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

describe('staticAnalyzer', () => {
  it('computes exact bit-level A/D liveness across blocks and indirect exits', () => {
    const rom = assembleHackAsm(`
      @123
      D=A
      @245
      (DEAD_ENTRY)
      @42
      A=M
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    expect(analysis.blocks.length).toBeGreaterThanOrEqual(1);
    const b0 = analysis.blocks[0];
    expect(b0?.startPc).toBe(0);
    // PC 0..2 sets A=123, D=A, A=245, then PC 3 sets A=42 before A=M, 0;JMP: neither A nor D is live-in at 0.
    expect(analysis.liveInA[0]).toBe(0);
    expect(analysis.liveInD[0]).toBe(0);
    // Out-of-table / unanalyzed PCs remain conservatively live-in (1).
    expect(analysis.liveInA[1]).toBe(1);
    expect(analysis.liveInD[1]).toBe(1);
  });

  it('detects natural loops in alu-bench and screen-wave demos', () => {
    const alu = assembleHackAsm(getBuiltinDemo('alu-bench').source);
    const aluAnalysis = analyzeRom(alu.instructions, alu.instructions.length);
    expect(aluAnalysis.loopsByHeader.size).toBeGreaterThanOrEqual(2);

    const wave = assembleHackAsm(getBuiltinDemo('screen-wave').source);
    const waveAnalysis = analyzeRom(wave.instructions, wave.instructions.length);
    expect(waveAnalysis.loopsByHeader.size).toBeGreaterThanOrEqual(2);

    // Inner loop header plan creates a loop region starting at that header.
    const loopHeaderId = Array.from(aluAnalysis.loopsByHeader.keys())[0] ?? 0;
    const headerPc = aluAnalysis.blocks[loopHeaderId]?.startPc ?? 0;
    const plan = planRegionAt(alu.instructions, aluAnalysis, headerPc);
    expect(plan.isLoopRegion).toBe(true);
    expect(plan.loopHeaderLocalId).toBe(0);
  });

  it('chunks blocks exceeding MAX_BLOCK_INSTRS and supports dynamic mid-block entry planning', () => {
    const lines: string[] = [];
    for (let i = 0; i < 16; i++) {
      lines.push('AD=D+A');
    }
    lines.push('@RETURN');
    lines.push('0;JMP');
    lines.push('(RETURN)');
    lines.push('@RETURN');
    lines.push('0;JMP');
    const ladder = assembleHackAsm(lines.join('\n'));
    const analysis = analyzeRom(ladder.instructions, ladder.instructions.length);

    // Interior PCs inside the shift ladder are not static leaders until jumped to dynamically.
    expect(analysis.pcToBlockId[5]).toBe(-1);
    const midPlan = planRegionAt(ladder.instructions, analysis, 5);
    expect(midPlan.blocks).toHaveLength(1);
    expect(midPlan.blocks[0]?.startPc).toBe(5);
    expect(midPlan.blocks[0]?.endPc).toBe(18); // Runs through `@RETURN; 0;JMP`

    // Long straight-line ROM splits at <= MAX_BLOCK_INSTRS.
    const longLines = new Array<string>(MAX_BLOCK_INSTRS + 20).fill('@1');
    const longRom = assembleHackAsm(longLines.join('\n'));
    const longAnalysis = analyzeRom(longRom.instructions, longRom.instructions.length);
    expect(longAnalysis.blocks.length).toBeGreaterThanOrEqual(2);
    expect((longAnalysis.blocks[0]?.endPc ?? 0) - (longAnalysis.blocks[0]?.startPc ?? 0)).toBe(
      MAX_BLOCK_INSTRS,
    );
  });

  it('does not shatter straight-line @const; D=A data pushes into 1-instruction blocks', () => {
    const rom = assembleHackAsm(`
      @256
      D=A
      @0
      M=D
      @133
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    expect(analysis.blocks).toHaveLength(1);
    expect(analysis.blocks[0]?.startPc).toBe(0);
    expect(analysis.blocks[0]?.endPc).toBe(6);
    expect(analysis.blocks[0]?.hasIndirectExit).toBe(false);
    expect(analysis.blocks[0]?.hasOutOfRomExit).toBe(true);
  });

  it('enforces size/fan-in heuristics and acyclic continuation exclusions', () => {
    // Create a large block (>4 instructions) called from 4 different sites, plus a tiny 2-instr helper.
    const rom = assembleHackAsm(`
      @TINY
      0;JMP
      @SHARED
      0;JMP
      @SHARED
      0;JMP
      @SHARED
      0;JMP
      @SHARED
      0;JMP
      (TINY)
      D=1
      0;JMP
      (SHARED)
      D=D+1
      D=D+1
      D=D+1
      D=D+1
      D=D+1
      @999
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const tinyId = analysis.pcToBlockId[10] ?? -1;
    const sharedId = analysis.pcToBlockId[12] ?? -1;
    expect(tinyId).toBeGreaterThanOrEqual(0);
    expect(sharedId).toBeGreaterThanOrEqual(0);

    const strictOpts = {
      ...DEFAULT_REGION_PLAN_OPTIONS,
      smallHelperMaxInstrs: 4,
      highFanInThreshold: 4,
    };
    expect(shouldInlineSuccessor(analysis, tinyId, strictOpts)).toBe(true);
    expect(shouldInlineSuccessor(analysis, sharedId, strictOpts)).toBe(false);

    // Continuation excludes already-included static block IDs cleanly.
    const excluded = new Set<number>([tinyId]);
    expect(planAcyclicContinuation(analysis, 10, excluded, 8, 64, strictOpts)).toBeNull();
    const contShared = planAcyclicContinuation(analysis, 12, excluded, 8, 64, {
      ...strictOpts,
      smallHelperMaxInstrs: 16,
    });
    expect(contShared?.blocks).toHaveLength(1);
    expect(contShared?.blocks[0]?.startPc).toBe(12);
  });

  it('discovers natural loops inside indirectly called functions unreachable from PC 0', () => {
    const rom = assembleHackAsm(`
      @10
      D=A
      @R13
      AM=D
      0;JMP
      (PAD)
      @0
      0;JMP
      (GAP)
      @1
      (INDIRECT_FN)
      @R0
      D=M-1
      @INDIRECT_LOOP
      0;JMP
      (INDIRECT_LOOP)
      D=D-1
      @HELPER
      D;JGT
      @END_FN
      0;JMP
      (HELPER)
      @R1
      M=D
      @INDIRECT_LOOP
      0;JMP
      (END_FN)
      @END_FN
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const loopStartPc =
      [...rom.labelByPc.entries()].find(([, v]) => v === 'INDIRECT_LOOP')?.[0] ?? -1;
    const headerId = analysis.pcToBlockId[loopStartPc] ?? -1;
    expect(headerId).toBeGreaterThanOrEqual(0);
    expect(analysis.loopsByHeader.has(headerId)).toBe(true);
    expect(analysis.priorityEntryPcs).toContain(loopStartPc);
  });

  it('computes unanimous entryConstA across predecessors and dominantIndirectExitA', () => {
    const unanimousRom = assembleHackAsm(`
      @0
      D=A
      @TARGET
      A=0;JGT
      @TARGET
      A=0;JMP
      (TARGET)
      AM=M-1
      @ALT
      0;JMP
      (ALT)
      @ALT
      0;JMP
    `);
    const uAnalysis = analyzeRom(unanimousRom.instructions, unanimousRom.instructions.length);
    const targetPc =
      [...unanimousRom.labelByPc.entries()].find(([, v]) => v === 'TARGET')?.[0] ?? -1;
    expect(targetPc).toBeGreaterThanOrEqual(0);
    expect(uAnalysis.entryConstA[targetPc]).toBe(0);
    expect(uAnalysis.dominantIndirectExitA).toBeNull();

    const conflictRom = assembleHackAsm(`
      @0
      D=A
      @TARGET
      A=0;JGT
      @TARGET
      A=1;JMP
      (TARGET)
      AM=M-1
      @TARGET
      0;JMP
    `);
    const cAnalysis = analyzeRom(conflictRom.instructions, conflictRom.instructions.length);
    const cTargetPc =
      [...conflictRom.labelByPc.entries()].find(([, v]) => v === 'TARGET')?.[0] ?? -1;
    expect(cAnalysis.entryConstA[cTargetPc]).toBe(NO_CONST_A);

    const dominantRom = assembleHackAsm(`
      @R13
      A=M
      A=0;JMP
      @R14
      A=M
      AD=0;JMP
      @R15
      A=M
      0;JMP
    `);
    const dAnalysis = analyzeRom(dominantRom.instructions, dominantRom.instructions.length);
    expect(dAnalysis.dominantIndirectExitA).toBe(0);

    const minorityRom = assembleHackAsm(`
      @R13
      A=M
      A=0;JMP
      @R14
      A=M
      0;JMP
      @R15
      A=M
      0;JMP
    `);
    const mAnalysis = analyzeRom(minorityRom.instructions, minorityRom.instructions.length);
    expect(mAnalysis.dominantIndirectExitA).toBeNull();
  });

  it('admits asymmetric forward diamond merges in expandAcyclicPlan without creating cycles', () => {
    const rom = assembleHackAsm(`
      (ENTRY)
      @R0
      D=M
      @LEFT
      D;JGT
      @MERGE
      0;JMP
      (LEFT)
      @R1
      M=1
      @MERGE
      0;JMP
      (MERGE)
      @R15
      A=M
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const plan = planRegionAt(rom.instructions, analysis, 0, DEFAULT_REGION_PLAN_OPTIONS);
    const startPcs = plan.blocks.map((b) => b.startPc);
    const leftPc = [...rom.labelByPc.entries()].find(([, v]) => v === 'LEFT')?.[0] ?? -1;
    const mergePc = [...rom.labelByPc.entries()].find(([, v]) => v === 'MERGE')?.[0] ?? -1;
    expect(plan.isLoopRegion).toBe(false);
    expect(startPcs).toContain(leftPc);
    expect(startPcs).toContain(mergePc);
  });

  it('classifies small acyclic indirect-exit helpers via isSmallIndirectHelperBlock', () => {
    const rom = assembleHackAsm(`
      (CALL_A)
      @INDIRECT_STUB
      0;JMP
      (CALL_B)
      @INDIRECT_STUB
      0;JMP
      (DIRECT_ONLY)
      @R0
      M=1
      @END
      0;JMP
      (SINGLE_PRED_STUB)
      @R1
      M=D
      @R15
      A=M
      0;JMP
      (INDIRECT_STUB)
      @R1
      M=D
      @R15
      A=M
      0;JMP
      (CHAIN_STUB)
      @R2
      M=1
      @INDIRECT_STUB
      0;JMP
      (HALT_STUB)
      0;JMP
      (LOOP_HDR)
      @R0
      MD=M-1
      @LOOP_HDR
      D;JGT
      (END)
      @END
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const pcOf = (name: string): number =>
      [...rom.labelByPc.entries()].find(([, v]) => v === name)?.[0] ?? -1;
    expect(
      isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('DIRECT_ONLY')] ?? -1),
    ).toBe(false);
    expect(
      isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('SINGLE_PRED_STUB')] ?? -1),
    ).toBe(false);
    expect(
      isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('INDIRECT_STUB')] ?? -1),
    ).toBe(true);
    expect(
      isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('CHAIN_STUB')] ?? -1),
    ).toBe(false);
    expect(
      isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('HALT_STUB')] ?? -1),
    ).toBe(false);
    expect(isSmallIndirectHelperBlock(analysis, analysis.pcToBlockId[pcOf('LOOP_HDR')] ?? -1)).toBe(
      false,
    );
  });

  it('detects tiny constant-trip 1-block self-loops and rejects unbounded or RAM-driven ones', () => {
    const rom = assembleHackAsm(`
      (LOCALS_LOOP)
      @SP
      AM=M+1
      A=A-1
      M=0
      @LOCALS_LOOP
      D=D-1;JGT
      (AFTER_LOCALS)
      @R15
      A=M
      0;JMP
      (BITMASK_LOOP)
      D=D+A
      @R13
      AM=M+1
      M=D
      @BITMASK_LOOP
      A=D;JNE
      (RAM_LOOP)
      @R0
      MD=M-1
      @RAM_LOOP
      D;JGT
      (DONE)
      @DONE
      0;JMP
    `);
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const pcOf = (name: string): number =>
      [...rom.labelByPc.entries()].find(([, v]) => v === name)?.[0] ?? -1;
    const localsPc = pcOf('LOCALS_LOOP');
    const afterPc = pcOf('AFTER_LOCALS');
    const info3 = analyzeConstantTripSelfLoop(rom.instructions, analysis, localsPc, 3, 8);
    expect(info3?.trips).toBe(3);
    expect(info3?.fallthroughPc).toBe(afterPc);
    expect(analyzeConstantTripSelfLoop(rom.instructions, analysis, localsPc, 9, 8)).toBeNull();
    expect(
      analyzeConstantTripSelfLoop(rom.instructions, analysis, pcOf('BITMASK_LOOP'), 1, 8),
    ).toBeNull();
    expect(
      analyzeConstantTripSelfLoop(rom.instructions, analysis, pcOf('RAM_LOOP'), 3, 8),
    ).toBeNull();
  });

  it('resolves adaptive maxAcyclicBlocks strictly for compact dense tiny-block CFGs', () => {
    const rom = assembleHackAsm(`
      @R0
      M=1
      (DONE)
      @DONE
      0;JMP
    `);
    const base = analyzeRom(rom.instructions, rom.instructions.length);
    const baseBlock = base.blocks[0];
    if (!baseBlock) {
      throw new Error('Expected at least one basic block');
    }
    const fakeAnalysis = (romLength: number, blockCount: number): typeof base => ({
      ...base,
      romLength,
      blocks: Array.from({ length: blockCount }, () => baseBlock),
    });

    // Dense tiny-block ROMs (avg <= 6 instrs/block, <= 6000 blocks) -> boost to 64.
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(3668, 1514),
        DEFAULT_REGION_PLAN_OPTIONS,
        false,
      ),
    ).toBe(64);
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(10909, 4555),
        DEFAULT_REGION_PLAN_OPTIONS,
        false,
      ),
    ).toBe(64);
    // Large dense CFGs (> 6000 blocks, e.g. Hackenstein3d and Chess) -> stay at 32.
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(23571, 10065),
        DEFAULT_REGION_PLAN_OPTIONS,
        false,
      ),
    ).toBe(32);
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(31562, 14278),
        DEFAULT_REGION_PLAN_OPTIONS,
        false,
      ),
    ).toBe(32);
    // Normal-density ROM (avg 15 instrs/block) -> stays at 32.
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(13423, 892),
        DEFAULT_REGION_PLAN_OPTIONS,
        false,
      ),
    ).toBe(32);
    // Explicit override and feature flag off are always respected.
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(3668, 1514),
        { ...DEFAULT_REGION_PLAN_OPTIONS, maxAcyclicBlocks: 16 },
        true,
      ),
    ).toBe(16);
    expect(
      resolveEffectiveMaxAcyclicBlocks(
        fakeAnalysis(3668, 1514),
        { ...DEFAULT_REGION_PLAN_OPTIONS, enableAdaptiveAcyclicBlocks: false },
        false,
      ),
    ).toBe(32);

    // End-to-end planRegionAt check on a compact 40-block tiny-block chain (2 instrs/block).
    const chainLines: string[] = [];
    for (let i = 0; i < 40; i += 1) {
      chainLines.push(`(B${i})`, `@B${i + 1}`, '0;JMP');
    }
    chainLines.push('(B40)', '@B40', '0;JMP');
    const chainRom = assembleHackAsm(chainLines.join('\n'));
    const chainAnalysis = analyzeRom(chainRom.instructions, chainRom.instructions.length);
    const adaptivePlan = planRegionAt(chainRom.instructions, chainAnalysis, 0);
    const cappedPlan = planRegionAt(chainRom.instructions, chainAnalysis, 0, {
      enableAdaptiveAcyclicBlocks: false,
    });
    expect(adaptivePlan.blocks.length).toBeGreaterThan(32);
    expect(cappedPlan.blocks.length).toBe(32);
  });
});
