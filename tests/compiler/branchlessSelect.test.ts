/**
 * Purpose: Unit and differential tests for target-agnostic branchless `If`-conversion
 * (`lowerBranchlessSelects` + WASM `select` / JS ternary emitters), covering 1-sided conditional
 * updates, 2-sided `Const16`-only rejection vs 2-sided ALU lowering, pure tail `Safepoint; Br`
 * merges, multi-assign snapshotting, safety rejections, scope gating, `regionInspector` rendering,
 * and `Warn`/`Stop`/active plugin differential parity.
 * Public API: Vitest suite covering src/compiler/structurer/branchlessSelect.ts.
 * Usage: `npm test -- tests/compiler/branchlessSelect.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { LocalSlot, type IrOp } from '../../src/compiler/ir/ssaIr.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { formatStructuredRegion, inspectRegion } from '../../src/compiler/regionInspector.js';
import {
  lowerBranchlessSelects,
  type BranchlessSelectScope,
} from '../../src/compiler/structurer/branchlessSelect.js';
import type {
  StructuredNode,
  StructuredRegion,
} from '../../src/compiler/structurer/structuredIr.js';
import { disassembleWasmToWat } from '../../src/compiler/wasm/wasmDisassembler.js';
import { emitWasmRegionBatch } from '../../src/compiler/wasm/wasmEmitter.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  type IllegalAccessModeValue,
} from '../../src/engine/memory/memoryLayout.js';
import { MmioBus } from '../../src/engine/plugins/mmioBus.js';
import {
  RTC_DEFAULT_BASE_ADDR,
  RTC_WORD_COUNT,
  RtcPlugin,
} from '../../src/engine/plugins/rtcPlugin.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

function makeRegion(
  body: StructuredNode,
  overrides: Partial<StructuredRegion> = {},
): StructuredRegion {
  return {
    entryPc: 0,
    coveredPcs: [0],
    writesA: true,
    writesD: true,
    needsEntryA: true,
    needsEntryD: true,
    hasLoop: body.kind === 'Loop',
    body,
    ...overrides,
  };
}

function findNodes(
  node: StructuredNode,
  predicate: (n: StructuredNode) => boolean,
  out: StructuredNode[] = [],
): StructuredNode[] {
  if (predicate(node)) out.push(node);
  switch (node.kind) {
    case 'Seq':
      for (const c of node.nodes) findNodes(c, predicate, out);
      break;
    case 'Loop':
      findNodes(node.body, predicate, out);
      break;
    case 'If':
      findNodes(node.thenBranch, predicate, out);
      if (node.elseBranch) findNodes(node.elseBranch, predicate, out);
      break;
    case 'Guard':
      findNodes(node.fastBranch, predicate, out);
      findNodes(node.fallbackBranch, predicate, out);
      break;
    case 'SwitchPc':
      for (const c of node.cases) findNodes(c.branch, predicate, out);
      findNodes(node.fallbackBranch, predicate, out);
      break;
    case 'DispatchLoop':
      for (const c of node.cases) findNodes(c.body, predicate, out);
      break;
    default:
      break;
  }
  return out;
}

function makeHarness(
  source: string,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly plugins?: MmioBus;
    readonly jsScope?: BranchlessSelectScope;
    readonly wasmScope?: BranchlessSelectScope;
    readonly initialA?: number;
    readonly initialD?: number;
    readonly initialPc?: number;
    readonly ram?: Record<number, number>;
  } = {},
): {
  readonly rom: ReturnType<typeof assembleHackAsm>;
  readonly refCpu: HackInterpreter;
  readonly jsCpu: HackInterpreter;
  readonly wasmCpu: HackInterpreter;
  readonly jsJit: JsJitRuntime;
  readonly wasmJit: WasmJitRuntime;
} {
  const rom = assembleHackAsm(source, 'select_test.asm');
  const illegalMode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const setup = (
    preferShared: boolean,
  ): {
    alloc: ReturnType<typeof createSharedMemory>;
    views: ReturnType<typeof attachMemoryViews>;
    cpu: HackInterpreter;
  } => {
    const alloc = createSharedMemory(preferShared);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;
    const cpu = new HackInterpreter(views);
    if (opts.plugins) {
      cpu.setMmioBus(opts.plugins);
    }
    cpu.loadRom(rom.instructions);
    cpu.regA = opts.initialA ?? 0;
    cpu.regD = opts.initialD ?? 0;
    cpu.regPc = opts.initialPc ?? 0;
    if (opts.ram) {
      for (const [k, v] of Object.entries(opts.ram)) {
        views.ram[Number(k)] = v;
      }
    }
    return { alloc, views, cpu };
  };

  const ref = setup(false);
  const js = setup(false);
  const wasm = setup(false);
  if (!wasm.alloc.wasmMemory) {
    throw new Error('Expected WebAssembly.Memory in test environment');
  }
  const jsJit = new JsJitRuntime(
    js.views,
    js.cpu,
    { branchlessSelectScope: opts.jsScope ?? 'all' },
    opts.plugins ?? null,
  );
  const wasmJit = new WasmJitRuntime(
    wasm.views,
    wasm.cpu,
    wasm.alloc.wasmMemory,
    { branchlessSelectScope: opts.wasmScope ?? 'all' },
    opts.plugins ? { mmioBus: opts.plugins } : undefined,
  );
  jsJit.onRomLoaded(rom.instructions.length);
  wasmJit.onRomLoaded(rom.instructions.length);
  if (opts.plugins) {
    jsJit.onPluginsConfigChanged();
    wasmJit.onPluginsConfigChanged();
  }
  return { rom, refCpu: ref.cpu, jsCpu: js.cpu, wasmCpu: wasm.cpu, jsJit, wasmJit };
}

function assertThreeWayParity(
  refCpu: HackInterpreter,
  jsCpu: HackInterpreter,
  wasmCpu: HackInterpreter,
  label: string,
): void {
  expect(jsCpu.cycles, `${label}: js cycles`).toBe(refCpu.cycles);
  expect(jsCpu.regA, `${label}: js regA`).toBe(refCpu.regA);
  expect(jsCpu.regD, `${label}: js regD`).toBe(refCpu.regD);
  expect(jsCpu.regPc, `${label}: js regPc`).toBe(refCpu.regPc);
  expect(jsCpu.warningCount, `${label}: js warnings`).toBe(refCpu.warningCount);
  expect(jsCpu.views.ram, `${label}: js ram`).toEqual(refCpu.views.ram);

  expect(wasmCpu.cycles, `${label}: wasm cycles`).toBe(refCpu.cycles);
  expect(wasmCpu.regA, `${label}: wasm regA`).toBe(refCpu.regA);
  expect(wasmCpu.regD, `${label}: wasm regD`).toBe(refCpu.regD);
  expect(wasmCpu.regPc, `${label}: wasm regPc`).toBe(refCpu.regPc);
  expect(wasmCpu.warningCount, `${label}: wasm warnings`).toBe(refCpu.warningCount);
  expect(wasmCpu.views.ram, `${label}: wasm ram`).toEqual(refCpu.views.ram);
}

describe('lowerBranchlessSelects', () => {
  it('lowers 1-sided conditional register update inside a loop and emits WASM select', () => {
    const src = `
      @0
      D=M
      (LOOP)
      @SKIP
      D;JGE
      D=D+1
      (SKIP)
      @1
      M=M-1
      @LOOP
      M;JGT
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'onesided_loop.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const loopPc = rom.symbols.get('LOOP') ?? 2;
    const compiled = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      loopPc,
      profile,
      {
        planOptions: { branchlessSelectScope: 'all' },
      },
    );
    const selects = findNodes(compiled.structured.body, (n) => n.kind === 'SelectIf');
    expect(selects.length).toBeGreaterThanOrEqual(1);

    const wasmBytes = emitWasmRegionBatch(
      [{ entryPc: loopPc, structured: compiled.structured, profile }],
      { useTailCalls: true, isSharedMemory: false },
    );
    const wat = disassembleWasmToWat(wasmBytes);
    expect(wat).toContain('select');

    const h = makeHarness(src, { ram: { 0: -5, 1: 8 } });
    h.refCpu.runCycles(200, false);
    h.jsJit.runCycles(200, true);
    h.wasmJit.runCycles(200, true);
    assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, 'onesided_loop');
  });

  it('lowers acyclic 1-sided conditional update only when scope is all', () => {
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
        {
          kind: 'If',
          condVal: 1,
          cond: 'JLT',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'AluUnary', dst: 2, op: 'Inc', src: 1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
              { kind: 'AddCycles', count: 1 },
            ],
          },
          elseBranch: null,
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
      ],
    });

    const scopeNone = lowerBranchlessSelects(region, { scope: 'none' });
    expect(findNodes(scopeNone.body, (n) => n.kind === 'SelectIf')).toHaveLength(0);

    const scopeLoop = lowerBranchlessSelects(region, { scope: 'loop' });
    expect(findNodes(scopeLoop.body, (n) => n.kind === 'SelectIf')).toHaveLength(0);

    const scopeAll = lowerBranchlessSelects(region, { scope: 'all' });
    expect(findNodes(scopeAll.body, (n) => n.kind === 'SelectIf')).toHaveLength(1);
  });

  it('rejects 1-sided and 2-sided Const16-only VM comparisons but lowers ALU selects', () => {
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const oneSidedConstRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
        {
          kind: 'If',
          condVal: 1,
          cond: 'JNE',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 2, value: 0 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
              { kind: 'AddCycles', count: 1 },
            ],
          },
          elseBranch: null,
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 12 } },
      ],
    });
    expect(
      findNodes(
        lowerBranchlessSelects(oneSidedConstRegion, { scope: 'all' }).body,
        (n) => n.kind === 'SelectIf',
      ),
    ).toHaveLength(0);

    const twoConstRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
        {
          kind: 'If',
          condVal: 1,
          cond: 'JLT',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 2, value: -1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
              { kind: 'AddCycles', count: 1 },
            ],
          },
          elseBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 3, value: 0 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 3 },
              { kind: 'AddCycles', count: 2 },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 12 } },
      ],
    });

    const constRes = lowerBranchlessSelects(twoConstRegion, { scope: 'all' });
    expect(findNodes(constRes.body, (n) => n.kind === 'SelectIf')).toHaveLength(0);

    const twoAluRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
        {
          kind: 'If',
          condVal: 1,
          cond: 'JLT',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'AluUnary', dst: 2, op: 'Inc', src: 1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
              { kind: 'AddCycles', count: 2 },
            ],
          },
          elseBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'AluUnary', dst: 3, op: 'Dec', src: 1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 3 },
              { kind: 'AddCycles', count: 3 },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 12 } },
      ],
    });

    const aluRes = lowerBranchlessSelects(twoAluRegion, { scope: 'all' });
    expect(findNodes(aluRes.body, (n) => n.kind === 'SelectIf')).toHaveLength(1);

    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const js = emitJsRegion(aluRes, dummyAnalysis, profile);
    expect(js.source).toContain('?');
    const wasmBytes = emitWasmRegionBatch([{ entryPc: 0, structured: aluRes, profile }], {
      useTailCalls: true,
      isSharedMemory: false,
    });
    expect(disassembleWasmToWat(wasmBytes)).toContain('select');
  });

  it('merges pure tail Safepoint; Br with differing coldExit and promotes writesD/needsEntryD', () => {
    const region = makeRegion(
      {
        kind: 'Loop',
        label: 'L0',
        body: {
          kind: 'Seq',
          nodes: [
            {
              kind: 'Ops',
              ops: [
                { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
                { kind: 'AddCycles', count: 2 },
              ],
            },
            {
              kind: 'If',
              condVal: 1,
              cond: 'JGE',
              thenBranch: {
                kind: 'Seq',
                nodes: [
                  {
                    kind: 'Safepoint',
                    resumePc: 4,
                    coldExit: { exitConstD: 7 },
                  },
                  { kind: 'Br', label: 'L0' },
                ],
              },
              elseBranch: null,
            },
            {
              kind: 'Ops',
              ops: [
                { kind: 'AluUnary', dst: 2, op: 'Inc', src: 1 },
                { kind: 'SetLocal', slot: LocalSlot.A, val: 2 },
                { kind: 'AddCycles', count: 2 },
              ],
            },
            {
              kind: 'Safepoint',
              resumePc: 4,
              coldExit: { exitConstD: 9 },
            },
            { kind: 'Br', label: 'L0' },
          ],
        },
      },
      { writesA: true, writesD: false, needsEntryA: true, needsEntryD: false },
    );

    const lowered = lowerBranchlessSelects(region, { scope: 'loop' });
    expect(lowered.writesD).toBe(true);
    expect(lowered.needsEntryD).toBe(true);
    const selects = findNodes(lowered.body, (n) => n.kind === 'SelectIf');
    expect(selects).toHaveLength(1);
    expect(findNodes(lowered.body, (n) => n.kind === 'Safepoint')).toHaveLength(1);

    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const jsRes = emitJsRegion(lowered, dummyAnalysis, profile);
    const wasmBytes = emitWasmRegionBatch([{ entryPc: 0, structured: lowered, profile }], {
      useTailCalls: true,
      isSharedMemory: false,
    });
    expect(disassembleWasmToWat(wasmBytes)).toContain('select');

    for (let budget = 1; budget <= 50; budget++) {
      const alloc = createSharedMemory(false);
      const views = attachMemoryViews(alloc.buffer, false);
      const state = new Int32Array([-3, 0, 0, budget, 0, 0, 0, 0, 0]);
      jsRes.fn(views.ram, state);
      if (budget <= 12) {
        expect(state[1], `budget=${budget} coldExit D`).toBe(9);
      } else {
        expect(state[1], `budget=${budget} coldExit D`).toBe(7);
        expect(state[0], `budget=${budget} A`).toBe(0);
      }
    }
  });

  it('snapshots cross-dependent compound bindings in multi-assign JS SelectIf', () => {
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'AluUnary', dst: 3, op: 'Inc', src: 2 },
            { kind: 'AluUnary', dst: 4, op: 'Inc', src: 1 },
          ],
        },
        {
          kind: 'SelectIf',
          condVal: 2,
          cond: 'JGT',
          thenOps: [],
          elseOps: [],
          assigns: [
            { target: { kind: 'Local', slot: LocalSlot.A }, thenVal: 3, elseVal: 1 },
            { target: { kind: 'Local', slot: LocalSlot.D }, thenVal: 4, elseVal: 2 },
          ],
          thenCycles: 2,
          elseCycles: 1,
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
      ],
    });

    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const jsRes = emitJsRegion(region, dummyAnalysis, profile);
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, false);
    // State layout: [regA, regD, regPc, budget, ...].
    const state = new Int32Array([10, 5, 0, 20, 0, 0, 0, 0, 0]);
    jsRes.fn(views.ram, state);
    // If D=5 > 0: new A = D+1 = 6, new D = old A + 1 = 11, budget = 20 - 2 = 18.
    expect(state[0]).toBe(6);
    expect(state[1]).toBe(11);
    expect(state[3]).toBe(18);
  });

  it('rejects impure ops, escaping values, read-after-write, and op/target limit overflows', () => {
    const baseIf = (ops: IrOp[], extraAfter?: StructuredNode): StructuredRegion =>
      makeRegion({
        kind: 'Seq',
        nodes: [
          { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
          {
            kind: 'If',
            condVal: 1,
            cond: 'JLT',
            thenBranch: { kind: 'Ops', ops },
            elseBranch: null,
          },
          ...(extraAfter ? [extraAfter] : []),
          { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
        ],
      });

    // LoadRam rejection
    const withLoad = baseIf([
      {
        kind: 'LoadRam',
        dst: 2,
        addr: 1,
        constAddr: 0,
        regionTag: 'RAM_CONST',
        effect: 'PURE_RAM',
      },
      { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
    ]);
    expect(
      findNodes(lowerBranchlessSelects(withLoad).body, (n) => n.kind === 'SelectIf'),
    ).toHaveLength(0);

    // Escaping ValId rejection
    const withEscape = baseIf(
      [
        { kind: 'AluUnary', dst: 2, op: 'Inc', src: 1 },
        { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
      ],
      { kind: 'Ops', ops: [{ kind: 'SetLocal', slot: LocalSlot.A, val: 2 }] },
    );
    expect(
      findNodes(lowerBranchlessSelects(withEscape).body, (n) => n.kind === 'SelectIf'),
    ).toHaveLength(0);

    // Read-after-write rejection
    const withRaw = baseIf([
      { kind: 'Const16', dst: 2, value: 42 },
      { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
      { kind: 'GetLocal', dst: 3, slot: LocalSlot.D },
      { kind: 'SetLocal', slot: LocalSlot.A, val: 3 },
    ]);
    expect(
      findNodes(lowerBranchlessSelects(withRaw).body, (n) => n.kind === 'SelectIf'),
    ).toHaveLength(0);

    // Exceeds MAX_SELECT_PURE_OPS (10)
    const manyOps: IrOp[] = [];
    let prev = 1;
    for (let i = 0; i < 11; i++) {
      const dst = 10 + i;
      manyOps.push({ kind: 'AluUnary', dst, op: 'Inc', src: prev });
      prev = dst;
    }
    manyOps.push({ kind: 'SetLocal', slot: LocalSlot.D, val: prev });
    expect(
      findNodes(lowerBranchlessSelects(baseIf(manyOps)).body, (n) => n.kind === 'SelectIf'),
    ).toHaveLength(0);

    // Exceeds MAX_SELECT_BRANCH_CYCLES (32)
    expect(
      findNodes(
        lowerBranchlessSelects(
          baseIf([
            { kind: 'AluUnary', dst: 2, op: 'Inc', src: 1 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
            { kind: 'AddCycles', count: 47 },
          ]),
        ).body,
        (n) => n.kind === 'SelectIf',
      ),
    ).toHaveLength(0);

    // Exceeds MAX_SELECT_TARGETS (4)
    const tooManyTargets = baseIf([
      { kind: 'Const16', dst: 2, value: 1 },
      { kind: 'SetLocal', slot: LocalSlot.A, val: 2 },
      { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
      { kind: 'SetPromoted', slot: 0, val: 2 },
      { kind: 'SetPromoted', slot: 1, val: 2 },
      { kind: 'SetPromoted', slot: 2, val: 2 },
    ]);
    expect(
      findNodes(lowerBranchlessSelects(tooManyTargets).body, (n) => n.kind === 'SelectIf'),
    ).toHaveLength(0);
  });

  it('defaults JsJitRuntime to scope none and renders SelectIf in regionInspector', () => {
    const src = `
      @0
      D=M
      @SKIP
      D;JGE
      D=D+1
      (SKIP)
      @1
      M=D
      (END)
      @END
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'inspector_select.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const info = inspectRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    expect(formatStructuredRegion(info.structured)).toContain('SelectIf');
    expect(info.structuredIr).toContain('SelectIf');
    expect(info.watSource).toContain('select');
    expect(info.jsSource).toContain('?');

    // Default JsJitRuntime runs with branchlessSelectScope='none' and preserves exact parity.
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, false);
    const cpu = new HackInterpreter(views);
    cpu.loadRom(rom.instructions);
    views.ram[0] = -7;
    const defaultJs = new JsJitRuntime(views, cpu);
    defaultJs.onRomLoaded(rom.instructions.length);
    defaultJs.runCycles(50, false);
    expect(views.ram[1]).toBe(-6);
  });

  it('matches Warn, Stop, and active Plugins modes with SelectIf enabled', () => {
    const src = `
      @24600
      D=M
      @SKIP
      D;JGE
      D=D+1
      (SKIP)
      @1
      M=D
      @24577
      D=M
      @2
      M=D
      (END)
      @END
      0;JMP
    `;
    for (const mode of [IllegalAccessMode.WARN, IllegalAccessMode.STOP] as const) {
      const h = makeHarness(src, { illegalMode: mode });
      h.refCpu.runCycles(100, false);
      h.jsJit.runCycles(100, true);
      h.wasmJit.runCycles(100, true);
      assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, `mode_${mode}`);
    }

    const bus = new MmioBus();
    bus.setMounted([
      {
        startAddr: RTC_DEFAULT_BASE_ADDR,
        endAddr: RTC_DEFAULT_BASE_ADDR + RTC_WORD_COUNT - 1,
        instance: new RtcPlugin(() => Date.UTC(2026, 11, 25, 12, 30, 0)),
      },
    ]);

    const pluginSrc = `
      @24600
      D=M
      @SKIP
      D;JGE
      D=D+1
      (SKIP)
      @1
      M=D
      (END)
      @END
      0;JMP
    `;
    const h = makeHarness(pluginSrc, { illegalMode: IllegalAccessMode.WARN, plugins: bus });
    h.refCpu.runCycles(50, false);
    h.jsJit.runCycles(50, true);
    h.wasmJit.runCycles(50, true);
    assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, 'plugins_active');
    expect(h.wasmCpu.views.ram[1]).toBeGreaterThanOrEqual(2000);
  });
});
