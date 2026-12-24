/**
 * Purpose: Unit, differential, and real-ROM structural tests for `src/compiler/structurer/structurer.ts`
 * and `emitJsRegion`'s `loopTailLabel` handling, covering recursive multi-block nested loops,
 * multi-level breaks/continues, non-loop prefixes into loops, irreducible CFG fallback, and
 * zero-bypass post-dominator DAG merges.
 * Public API: Vitest suite covering structurer.ts.
 * Usage: `npm test -- tests/compiler/structurer.test.ts`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { LocalSlot, type IrRegion } from '../../src/compiler/ir/ssaIr.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import type { StructuredNode } from '../../src/compiler/structurer/structuredIr.js';
import { structureRegion } from '../../src/compiler/structurer/structurer.js';
import {
  attachMemoryViews,
  createSharedMemory,
  IllegalAccessMode,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';

const IGNORE_PROFILE = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);

function collectStructuredKinds(root: StructuredNode): {
  readonly dispatchCount: number;
  readonly loopLabels: string[];
  readonly breakLabels: string[];
  readonly brLabels: string[];
} {
  let dispatchCount = 0;
  const loopLabels: string[] = [];
  const breakLabels: string[] = [];
  const brLabels: string[] = [];

  const walk = (node: StructuredNode): void => {
    switch (node.kind) {
      case 'DispatchLoop':
        dispatchCount++;
        for (const c of node.cases) walk(c.body);
        break;
      case 'Loop':
        loopLabels.push(node.label);
        walk(node.body);
        break;
      case 'Break':
        breakLabels.push(node.label);
        break;
      case 'Br':
        brLabels.push(node.label);
        break;
      case 'Seq':
        for (const child of node.nodes) walk(child);
        break;
      case 'If':
        walk(node.thenBranch);
        if (node.elseBranch) walk(node.elseBranch);
        break;
      case 'Guard':
        walk(node.fastBranch);
        walk(node.fallbackBranch);
        break;
      case 'SwitchPc':
        for (const c of node.cases) walk(c.branch);
        walk(node.fallbackBranch);
        break;
      default:
        break;
    }
  };
  walk(root);
  return { dispatchCount, loopLabels, breakLabels, brLabels };
}

function verifyJitMatchesInterpExact(
  source: string,
  maxCycles: number,
  cases: readonly {
    readonly d?: number;
    readonly ram?: Record<number, number>;
    readonly checkAddrs?: readonly number[];
  }[],
): void {
  const rom = assembleHackAsm(source, 'structurer_test.asm');
  for (const init of cases) {
    const a1 = createSharedMemory(false);
    const v1 = attachMemoryViews(a1.buffer, a1.isShared);
    const interp = new HackInterpreter(v1);
    interp.loadRom(rom.instructions);

    const a2 = createSharedMemory(false);
    const v2 = attachMemoryViews(a2.buffer, a2.isShared);
    const cpuJit = new HackInterpreter(v2);
    cpuJit.loadRom(rom.instructions);
    const jit = new JsJitRuntime(v2, cpuJit);
    jit.onRomLoaded(rom.instructions.length);

    if (init.d !== undefined) {
      interp.regD = (init.d << 16) >> 16;
      cpuJit.regD = interp.regD;
    }
    if (init.ram) {
      for (const [k, val] of Object.entries(init.ram)) {
        const addr = Number(k);
        const signed = (val << 16) >> 16;
        v1.ram[addr] = signed;
        v2.ram[addr] = signed;
      }
    }

    const r2 = jit.runCycles(maxCycles, false);
    const r1 = interp.runCycles(r2.cyclesExecuted);
    expect(r2.cyclesExecuted).toBe(r1.cyclesExecuted);
    expect(cpuJit.regPc).toBe(interp.regPc);
    expect(cpuJit.regD).toBe(interp.regD);
    expect(cpuJit.regA).toBe(interp.regA);
    for (const addr of init.checkAddrs ?? [16, 17, 18, 19, 20]) {
      expect(v2.ram[addr]).toBe(v1.ram[addr]);
    }
  }
}

describe('structurer', () => {
  it('structures 2-level multi-block nested loops cleanly without DispatchLoop', () => {
    const src = `
      @20
      M=0
      (OUTER)
      @16
      D=M
      @DONE
      D;JLE
      @17
      M=D
      (INNER)
      @17
      D=M
      @OUTER_LATCH
      D;JLE
      @INNER_EVEN
      D;JGT
      @20
      M=M+1
      @INNER_NEXT
      0;JMP
      (INNER_EVEN)
      @20
      M=M+1
      M=M+1
      (INNER_NEXT)
      @17
      M=M-1
      @18
      D=M
      @INNER
      0;JMP
      (OUTER_LATCH)
      @16
      M=M-1
      @OUTER
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'nested2.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const outerPc = rom.symbols.get('OUTER') ?? 0;
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      outerPc,
      IGNORE_PROFILE,
    );

    const meta = collectStructuredKinds(comp.structured.body);
    expect(meta.dispatchCount).toBe(0);
    expect(meta.loopLabels).toContain('L0');
    expect(meta.loopLabels).toContain('L1');
    expect(meta.breakLabels).toContain('L1');

    verifyJitMatchesInterpExact(src, 4000, [
      { ram: { 16: 0 } },
      { ram: { 16: 5 } },
      { ram: { 16: 9 } },
    ]);
  });

  it('preserves explicit continue L1 at the tail of an inner 3-level loop (loopTailLabel fix)', () => {
    // 3-level nested loop: L0 (OUTER) -> L1 (MID) -> L2 (INNER), where INNER's tail branches
    // directly back to MID's header (`continue L1;`).
    const src = `
      @22
      M=0
      (OUTER)
      @16
      D=M
      @DONE
      D;JLE
      @17
      M=D
      (MID)
      @17
      D=M
      @OUTER_LATCH
      D;JLE
      @18
      M=D
      (INNER)
      @18
      D=M
      @18
      M=M-1
      @22
      M=M+1
      @MID_COND
      D;JLE
      @INNER_STEP
      0;JMP
      (MID_COND)
      @17
      M=M-1
      @MID
      0;JMP
      (INNER_STEP)
      @22
      M=M+1
      @INNER
      0;JMP
      (OUTER_LATCH)
      @16
      M=M-1
      @OUTER
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'nested3.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const outerPc = rom.symbols.get('OUTER') ?? 0;
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      outerPc,
      IGNORE_PROFILE,
    );
    const emitted = emitJsRegion(comp.structured, analysis, IGNORE_PROFILE);

    const meta = collectStructuredKinds(comp.structured.body);
    expect(meta.dispatchCount).toBe(0);
    expect(meta.loopLabels.length).toBeGreaterThanOrEqual(3);
    expect(emitted.source).toContain('continue L1;');

    verifyJitMatchesInterpExact(src, 8000, [
      { ram: { 16: 1 }, checkAddrs: [16, 17, 18, 22] },
      { ram: { 16: 4 }, checkAddrs: [16, 17, 18, 22] },
      { ram: { 16: 6 }, checkAddrs: [16, 17, 18, 22] },
    ]);
  });

  it('structures a non-loop entry prefix branching into a multi-block inner loop cleanly', () => {
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: false,
      loopHeaderId: null,
      nextValId: 6,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 3,
          ops: [
            { kind: 'Const16', dst: 0, value: 16 },
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
            },
            { kind: 'AddCycles', count: 3 },
          ],
          term: { kind: 'Branch', condVal: 1, cond: 'JGT', trueBlock: 2, falseBlock: 1 },
          exitA: null,
          exitConstA: 16,
          exitD: 1,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 3,
          endPc: 5,
          ops: [
            { kind: 'Const16', dst: 2, value: 1 },
            {
              kind: 'StoreRam',
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
              val: 2,
            },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Jump', targetBlock: 2 },
          exitA: null,
          exitConstA: 16,
          exitD: null,
          exitConstD: 1,
        },
        {
          id: 2,
          startPc: 5,
          endPc: 8,
          ops: [
            {
              kind: 'LoadRam',
              dst: 3,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
            },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 3 },
            { kind: 'AddCycles', count: 3 },
          ],
          term: {
            kind: 'BranchExit',
            condVal: 3,
            cond: 'JLE',
            internalBlock: 3,
            internalOnTrue: false,
            exitTarget: { kind: 'Direct', nextPc: 12 },
          },
          exitA: null,
          exitConstA: 16,
          exitD: 3,
          exitConstD: null,
        },
        {
          id: 3,
          startPc: 8,
          endPc: 12,
          ops: [
            {
              kind: 'LoadRam',
              dst: 4,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
            },
            { kind: 'AluUnary', dst: 5, op: 'Dec', src: 4 },
            {
              kind: 'StoreRam',
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
              val: 5,
            },
            { kind: 'AddCycles', count: 4 },
          ],
          term: { kind: 'Jump', targetBlock: 2 },
          exitA: null,
          exitConstA: 16,
          exitD: null,
          exitConstD: null,
        },
      ],
    };

    const structured = structureRegion(ir);
    const analysis = analyzeRom(new Uint16Array(16), 16);
    const emitted = emitJsRegion(structured, analysis, IGNORE_PROFILE);
    const meta = collectStructuredKinds(structured.body);
    expect(structured.hasLoop).toBe(true);
    expect(meta.dispatchCount).toBe(0);
    expect(meta.loopLabels).toContain('L0');
    expect(emitted.source).toContain('if (b <= 0)');

    const ram = new Int16Array(256);
    const state = new Int32Array(9);
    ram[16] = 5;
    state[2] = 0;
    state[3] = 500;
    emitted.fn(ram, state);
    expect(ram[16]).toBe(0);
    expect(state[2]).toBe(12);

    // Compiled loops exit cleanly on b <= 0 with zero Atomics.load inside loop bodies.
    expect(emitted.source).not.toContain('nextPoll');
    expect(emitted.source).not.toContain('Atomics.load');
    ram[16] = 5000;
    state[2] = 0;
    state[3] = 4096;
    expect(emitted.fn(ram, state)).toBe(0);
    expect(state[3]).toBeLessThanOrEqual(0);
    expect(ram[16]).toBeLessThan(5000);
    expect(ram[16]).toBeGreaterThan(0);
  });

  it('emits multi-level Break when an innermost loop exits directly out of an enclosing loop', () => {
    // Region-level multi-level break: outer L0 (B0 -> B1 <-> B2 -> B3 -> B0), where both B0
    // and inner loop B1 can jump directly to shared epilogue B4 inside the same region.
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: true,
      loopHeaderId: 0,
      nextValId: 6,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 3,
          ops: [
            { kind: 'Const16', dst: 0, value: 16 },
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
            },
            { kind: 'AddCycles', count: 3 },
          ],
          term: { kind: 'Branch', condVal: 1, cond: 'JLE', trueBlock: 4, falseBlock: 1 },
          exitA: null,
          exitConstA: 16,
          exitD: 1,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 3,
          endPc: 6,
          ops: [
            { kind: 'Const16', dst: 2, value: 18 },
            {
              kind: 'LoadRam',
              dst: 3,
              addr: 2,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 18,
            },
            { kind: 'AddCycles', count: 3 },
          ],
          term: { kind: 'Branch', condVal: 3, cond: 'JLT', trueBlock: 4, falseBlock: 2 },
          exitA: null,
          exitConstA: 18,
          exitD: 3,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 6,
          endPc: 10,
          ops: [
            { kind: 'AluUnary', dst: 4, op: 'Dec', src: 3 },
            {
              kind: 'StoreRam',
              addr: 2,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 18,
              val: 4,
            },
            { kind: 'AddCycles', count: 4 },
          ],
          term: { kind: 'Branch', condVal: 4, cond: 'JGT', trueBlock: 1, falseBlock: 3 },
          exitA: null,
          exitConstA: 18,
          exitD: 4,
          exitConstD: null,
        },
        {
          id: 3,
          startPc: 10,
          endPc: 14,
          ops: [
            { kind: 'AluUnary', dst: 5, op: 'Dec', src: 1 },
            {
              kind: 'StoreRam',
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 16,
              val: 5,
            },
            { kind: 'AddCycles', count: 4 },
          ],
          term: { kind: 'Jump', targetBlock: 0 },
          exitA: null,
          exitConstA: 16,
          exitD: null,
          exitConstD: null,
        },
        {
          id: 4,
          startPc: 14,
          endPc: 16,
          ops: [
            { kind: 'Const16', dst: 0, value: 1 },
            {
              kind: 'StoreRam',
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 19,
              val: 0,
            },
            { kind: 'AddCycles', count: 2 },
          ],
          term: { kind: 'Exit', target: { kind: 'Direct', nextPc: 16 } },
          exitA: null,
          exitConstA: 19,
          exitD: null,
          exitConstD: 1,
        },
      ],
    };

    const structured = structureRegion(ir);
    const analysis = analyzeRom(new Uint16Array(20), 20);
    const emitted = emitJsRegion(structured, analysis, IGNORE_PROFILE);
    const meta = collectStructuredKinds(structured.body);
    expect(meta.dispatchCount).toBe(0);
    expect(meta.loopLabels).toContain('L0');
    expect(meta.loopLabels).toContain('L1');
    expect(emitted.source).toContain('break L0;');

    const ram = new Int16Array(256);
    const state = new Int32Array(9);
    ram[16] = 4;
    ram[18] = -2;
    ram[19] = 0;
    state[3] = 500;
    emitted.fn(ram, state);
    expect(ram[19]).toBe(1);
    expect(state[2]).toBe(16);
  });

  it('falls back cleanly to DispatchLoop on irreducible 2-entry loop CFGs', () => {
    // Irreducible CFG: B0 branches to B1 or B2; B1 and B2 mutually jump to each other.
    const ir: IrRegion = {
      entryPc: 0,
      isLoopRegion: true,
      loopHeaderId: 0,
      nextValId: 3,
      blocks: [
        {
          id: 0,
          startPc: 0,
          endPc: 2,
          ops: [{ kind: 'GetLocal', dst: 0, slot: LocalSlot.D }],
          term: { kind: 'Branch', condVal: 0, cond: 'JEQ', trueBlock: 1, falseBlock: 2 },
          exitA: null,
          exitConstA: null,
          exitD: null,
          exitConstD: null,
        },
        {
          id: 1,
          startPc: 2,
          endPc: 4,
          ops: [
            { kind: 'Const16', dst: 1, value: 1 },
            { kind: 'AluBinary', dst: 2, op: 'Sub', lhs: 0, rhs: 1 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
          ],
          term: {
            kind: 'BranchExit',
            condVal: 2,
            cond: 'JLE',
            internalBlock: 2,
            internalOnTrue: false,
            exitTarget: { kind: 'Direct', nextPc: 10 },
          },
          exitA: null,
          exitConstA: 10,
          exitD: 2,
          exitConstD: null,
        },
        {
          id: 2,
          startPc: 4,
          endPc: 6,
          ops: [{ kind: 'AddCycles', count: 2 }],
          term: { kind: 'Jump', targetBlock: 1 },
          exitA: null,
          exitConstA: null,
          exitConstD: null,
          exitD: null,
        },
      ],
    };

    const structured = structureRegion(ir);
    expect(structured.body.kind).toBe('DispatchLoop');
    expect(structured.hasLoop).toBe(true);
  });

  it('structures multi-diamond early-exit DAGs cleanly with zero DispatchLoop', () => {
    // Mirrors Jack Float/String signed comparison chains with early exits sharing a common tail.
    const src = `
      (ENTRY)
      @16
      D=M
      @BRANCH_POS
      D;JGT
      @17
      D=M
      @EARLY_RET_NEG
      D;JLT
      @20
      M=-1
      @SHARED_TAIL
      0;JMP
      (BRANCH_POS)
      @17
      D=M
      @POS_SUB
      D;JEQ
      @20
      M=1
      @SHARED_TAIL
      0;JMP
      (POS_SUB)
      @20
      M=0
      @SHARED_TAIL
      0;JMP
      (EARLY_RET_NEG)
      @99
      D=A
      @21
      M=D
      @EXIT_STOP
      0;JMP
      (SHARED_TAIL)
      @21
      M=M+1
      @20
      D=M
      @TAIL_INC
      D;JNE
      @21
      M=M+1
      (TAIL_INC)
      @22
      M=M+1
      (EXIT_STOP)
      @EXIT_STOP
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'early_exit_dag.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const comp = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      IGNORE_PROFILE,
    );
    const meta = collectStructuredKinds(comp.structured.body);
    expect(comp.structured.hasLoop).toBe(false);
    expect(meta.dispatchCount).toBe(0);

    verifyJitMatchesInterpExact(src, 400, [
      { ram: { 16: -5, 17: -1, 20: 0, 21: 0, 22: 0 }, checkAddrs: [20, 21, 22] },
      { ram: { 16: -5, 17: 3, 20: 0, 21: 0, 22: 0 }, checkAddrs: [20, 21, 22] },
      { ram: { 16: 5, 17: 0, 20: 0, 21: 0, 22: 0 }, checkAddrs: [20, 21, 22] },
      { ram: { 16: 5, 17: 7, 20: 0, 21: 0, 22: 0 }, checkAddrs: [20, 21, 22] },
    ]);
  });

  it('eliminates DispatchLoop fallbacks on previously unstructurable local ROM regions', () => {
    const targets: readonly { readonly file: string; readonly pcs: readonly number[] }[] = [
      { file: 'HacMan_shift3.asm', pcs: [10164, 11750, 12858, 19439, 19442] },
      { file: 'HackBasic.asm', pcs: [12729, 12967] },
      { file: 'HackBasic10.hack', pcs: [18989, 18992] },
      { file: 'PiEuler.asm', pcs: [3314, 6083, 6798] },
      { file: 'PongTiny1.asm', pcs: [2977, 2980] },
      { file: 'Raytracer_max.asm', pcs: [4513, 4676, 5517, 5669, 10459, 13286, 13289] },
      { file: 'Raytracer_mina.asm', pcs: [5257, 5260] },
    ];

    for (const target of targets) {
      const romPath = path.resolve(process.cwd(), 'roms', target.file);
      if (!fs.existsSync(romPath)) continue;
      const txt = fs.readFileSync(romPath, 'utf8');
      const rom = target.file.endsWith('.hack')
        ? parseHackBinary(txt, target.file)
        : assembleHackAsm(txt, target.file);
      const analysis = analyzeRom(rom.instructions, rom.instructions.length);

      for (const pc of target.pcs) {
        const comp = compileRegion(
          rom.instructions,
          rom.instructions.length,
          analysis,
          pc,
          IGNORE_PROFILE,
        );
        const meta = collectStructuredKinds(comp.structured.body);
        expect(meta.dispatchCount, `${target.file} PC ${pc}`).toBe(0);
      }
    }
  });
});
