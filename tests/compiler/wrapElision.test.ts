/**
 * Purpose: Unit and 3-way differential tests for target-agnostic backward demand-driven 16-bit
 * wrap elision (`elideDemandWraps`), `Neg`/`Shl` `noWrap16` emission, single-use
 * `Sub(a, b) -> JEQ/JNE` fusion (`i32.eq`/`i32.ne` and `===`/`!==`), and JIT Inspector
 * `[noWrap16]` annotations.
 * Public API: Vitest suite covering src/compiler/structurer/wrapElision.ts.
 * Usage: `npm test -- tests/compiler/wrapElision.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { LocalSlot } from '../../src/compiler/ir/ssaIr.js';
import { emitJsRegion } from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import { formatStructuredRegion, inspectRegion } from '../../src/compiler/regionInspector.js';
import type {
  StructuredNode,
  StructuredRegion,
} from '../../src/compiler/structurer/structuredIr.js';
import {
  collectFusedEqSubs,
  elideDemandWraps,
  EMPTY_FUSED_EQ,
} from '../../src/compiler/structurer/wrapElision.js';
import { disassembleWasmToWat } from '../../src/compiler/wasm/wasmDisassembler.js';
import { emitWasmRegionBatch } from '../../src/compiler/wasm/wasmEmitter.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  TelemetryFlag,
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

function makeHarness(
  source: string,
  opts: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly countVramWrites?: boolean;
    readonly plugins?: MmioBus;
    readonly ram?: Record<number, number>;
    readonly a?: number;
    readonly d?: number;
  } = {},
): {
  readonly rom: ReturnType<typeof assembleHackAsm>;
  readonly refCpu: HackInterpreter;
  readonly jsCpu: HackInterpreter;
  readonly wasmCpu: HackInterpreter;
  readonly jsJit: JsJitRuntime;
  readonly wasmJit: WasmJitRuntime;
} {
  const rom = assembleHackAsm(source, 'wrap_test.asm');
  const illegalMode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;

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
    views.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
    const cpu = new HackInterpreter(views, opts.plugins ?? null);
    cpu.loadRom(rom.instructions);
    cpu.regA = opts.a ?? 0;
    cpu.regD = opts.d ?? 0;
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
    throw new Error('Expected WebAssembly.Memory');
  }
  const jsJit = new JsJitRuntime(js.views, js.cpu, undefined, opts.plugins ?? null);
  const wasmJit = new WasmJitRuntime(
    wasm.views,
    wasm.cpu,
    wasm.alloc.wasmMemory,
    undefined,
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
  expect(jsCpu.vramWrites, `${label}: js vramWrites`).toBe(refCpu.vramWrites);
  expect(jsCpu.views.ram, `${label}: js ram`).toEqual(refCpu.views.ram);

  expect(wasmCpu.cycles, `${label}: wasm cycles`).toBe(refCpu.cycles);
  expect(wasmCpu.regA, `${label}: wasm regA`).toBe(refCpu.regA);
  expect(wasmCpu.regD, `${label}: wasm regD`).toBe(refCpu.regD);
  expect(wasmCpu.regPc, `${label}: wasm regPc`).toBe(refCpu.regPc);
  expect(wasmCpu.warningCount, `${label}: wasm warnings`).toBe(refCpu.warningCount);
  expect(wasmCpu.vramWrites, `${label}: wasm vramWrites`).toBe(refCpu.vramWrites);
  expect(wasmCpu.views.ram, `${label}: wasm ram`).toEqual(refCpu.views.ram);
}

describe('elideDemandWraps', () => {
  it('elides wraps on StoreRam.val and low-16 ALU chains (including Neg and Shl) with overflow parity', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'Const16', dst: 3, value: 1 },
            { kind: 'AluBinary', dst: 4, op: 'Add', lhs: 1, rhs: 2 },
            { kind: 'AluUnary', dst: 5, op: 'Neg', src: 4 },
            { kind: 'AluBinary', dst: 6, op: 'Shl', lhs: 5, rhs: 3 },
            { kind: 'AluUnary', dst: 7, op: 'Inc', src: 6 },
            { kind: 'Const16', dst: 8, value: 10 },
            {
              kind: 'StoreRam',
              addr: 8,
              val: 7,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 10,
            },
          ],
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 15 } },
      ],
    });

    const elided = elideDemandWraps(region, profile);
    const opsNode = elided.body.kind === 'Seq' ? elided.body.nodes[0] : null;
    expect(opsNode?.kind).toBe('Ops');
    if (opsNode?.kind === 'Ops') {
      const addOp = opsNode.ops[3];
      const negOp = opsNode.ops[4];
      const shlOp = opsNode.ops[5];
      const incOp = opsNode.ops[6];
      expect(addOp?.kind === 'AluBinary' && addOp.noWrap16).toBe(true);
      expect(negOp?.kind === 'AluUnary' && negOp.noWrap16).toBe(true);
      expect(shlOp?.kind === 'AluBinary' && shlOp.noWrap16).toBe(true);
      expect(incOp?.kind === 'AluUnary' && incOp.noWrap16).toBe(true);
    }

    const wasmBytes = emitWasmRegionBatch([{ entryPc: 0, structured: elided, profile }], {
      useTailCalls: true,
      isSharedMemory: false,
    });
    const wat = disassembleWasmToWat(wasmBytes);
    expect(wat).not.toContain('i32.extend16_s');

    const js = emitJsRegion(elided, dummyAnalysis, profile);
    expect(js.source).not.toContain('>> 16');

    // Execute overflow edge cases: 32767 + 1, -32768 - 1, -(-32768), 16384 << 1.
    const src = `
      @0
      D=M
      @1
      D=D+M
      @2
      M=D
      @0
      D=-M
      @3
      M=D
      @4
      D=M
      A=D
      D=D+A
      @5
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    const cases = [
      { 0: 32767, 1: 1, 4: 16384 },
      { 0: -32768, 1: -1, 4: -32768 },
      { 0: -32768, 1: 32767, 4: 24576 },
    ];
    for (const ram of cases) {
      const h = makeHarness(src, { ram });
      h.refCpu.runCycles(80, false);
      h.jsJit.runCycles(80, true);
      h.wasmJit.runCycles(80, true);
      assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, `overflow_${JSON.stringify(ram)}`);
    }
  });

  it('elides dynamic LoadRam/StoreRam addr wraps only in unmasked-safe IGNORE configs', () => {
    const src = `
      @0
      D=M
      @1
      D=D+M
      A=D
      D=M
      @2
      M=D
      @0
      D=M
      @1
      D=D+M
      A=D
      M=1
      @3
      D=0
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'dyn_addr.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    const ignoreProf = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const ignoreRes = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      ignoreProf,
    );
    expect(formatStructuredRegion(ignoreRes.structured)).toContain('noWrap16');

    const vramProf = makeCompileProfile(IllegalAccessMode.IGNORE, true, false, false, false);
    const vramRes = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, vramProf);
    // In this ROM, CSE shares the single Add between LoadRam.addr and StoreRam.addr, so
    // countVramWrites keeps it wrapped.
    expect(formatStructuredRegion(vramRes.structured)).not.toContain('noWrap16');

    const explicitRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2 },
            {
              kind: 'LoadRam',
              dst: 4,
              addr: 3,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
            },
            { kind: 'AluBinary', dst: 5, op: 'Add', lhs: 1, rhs: 2 },
            {
              kind: 'StoreRam',
              addr: 5,
              val: 4,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
            },
          ],
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 15 } },
      ],
    });
    const elidedVram = elideDemandWraps(explicitRegion, vramProf);
    const vramOps = elidedVram.body.kind === 'Seq' ? elidedVram.body.nodes[0] : null;
    expect(vramOps?.kind).toBe('Ops');
    if (vramOps?.kind === 'Ops') {
      expect(vramOps.ops[2]?.kind === 'AluBinary' && vramOps.ops[2].noWrap16 === true).toBe(true);
      expect(vramOps.ops[4]?.kind === 'AluBinary' && vramOps.ops[4].noWrap16 === undefined).toBe(
        true,
      );
    }

    // Verify 3-way parity in IGNORE, countVramWrites, WARN, STOP, and active Plugins modes.
    const testRam = { 0: 32767, 1: 2 };
    for (const cfg of [
      { illegalMode: IllegalAccessMode.IGNORE, countVramWrites: false },
      { illegalMode: IllegalAccessMode.IGNORE, countVramWrites: true },
      { illegalMode: IllegalAccessMode.WARN, countVramWrites: true },
      { illegalMode: IllegalAccessMode.STOP, countVramWrites: true },
    ]) {
      const h = makeHarness(src, { ...cfg, ram: testRam });
      h.refCpu.runCycles(80, false);
      h.jsJit.runCycles(80, true);
      h.wasmJit.runCycles(80, true);
      assertThreeWayParity(
        h.refCpu,
        h.jsCpu,
        h.wasmCpu,
        `mode=${cfg.illegalMode}_vram=${String(cfg.countVramWrites)}`,
      );
    }

    const bus = new MmioBus();
    bus.setMounted([
      {
        startAddr: RTC_DEFAULT_BASE_ADDR,
        endAddr: RTC_DEFAULT_BASE_ADDR + RTC_WORD_COUNT - 1,
        instance: new RtcPlugin(() => Date.UTC(2026, 11, 25, 12, 0, 0)),
      },
    ]);
    const ph = makeHarness(src, {
      illegalMode: IllegalAccessMode.WARN,
      plugins: bus,
      ram: { 0: 24599, 1: 1 },
    });
    ph.refCpu.runCycles(80, false);
    ph.jsJit.runCycles(80, true);
    ph.wasmJit.runCycles(80, true);
    assertThreeWayParity(ph.refCpu, ph.jsCpu, ph.wasmCpu, 'plugins_active');
  });

  it('propagates low-16 demand through promoted loop accumulators while keeping compared slots wrapped', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const makeLoopRegion = (comparePromoted: boolean): StructuredRegion =>
      makeRegion({
        kind: 'Loop',
        label: 'L0',
        promotedSlots: [{ slot: 0, kind: 'ConstRam', ramAddr: 10, offset: 0, written: true }],
        body: {
          kind: 'Seq',
          nodes: [
            {
              kind: 'Ops',
              ops: [
                { kind: 'GetPromoted', dst: 1, slot: 0 },
                { kind: 'Const16', dst: 2, value: 1 },
                { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2 },
                { kind: 'SetPromoted', slot: 0, val: 3 },
                { kind: 'AddCycles', count: 2 },
              ],
            },
            ...(comparePromoted
              ? [
                  {
                    kind: 'If' as const,
                    condVal: 3,
                    cond: 'JLT' as const,
                    thenBranch: { kind: 'Break' as const, label: 'L0' },
                    elseBranch: null,
                  },
                ]
              : [
                  {
                    kind: 'ExitCond' as const,
                    condVal: 2,
                    cond: 'JEQ' as const,
                    trueTarget: { kind: 'Direct' as const, nextPc: 9 },
                    falseTarget: { kind: 'Direct' as const, nextPc: 10 },
                  },
                ]),
          ],
        },
      });

    const lowOnly = elideDemandWraps(makeLoopRegion(false), profile);
    const lowOps =
      lowOnly.body.kind === 'Loop' && lowOnly.body.body.kind === 'Seq'
        ? lowOnly.body.body.nodes[0]
        : null;
    expect(
      lowOps?.kind === 'Ops' &&
        lowOps.ops[2]?.kind === 'AluBinary' &&
        lowOps.ops[2].noWrap16 === true,
    ).toBe(true);

    const compared = elideDemandWraps(makeLoopRegion(true), profile);
    const cmpOps =
      compared.body.kind === 'Loop' && compared.body.body.kind === 'Seq'
        ? compared.body.body.nodes[0]
        : null;
    expect(
      cmpOps?.kind === 'Ops' &&
        cmpOps.ops[2]?.kind === 'AluBinary' &&
        cmpOps.ops[2].noWrap16 === undefined,
    ).toBe(true);
  });

  it('fuses single-use Sub(a, b) -> JEQ/JNE to i32.eq/i32.ne and ===/!== while guarding Add(-32768) and Shl', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const dummyAnalysis = analyzeRom(new Uint16Array(16), 16);

    const subRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
            { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
            { kind: 'AluBinary', dst: 3, op: 'Sub', lhs: 1, rhs: 2 },
          ],
        },
        {
          kind: 'If',
          condVal: 3,
          cond: 'JEQ',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 4, value: 1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 4 },
            ],
          },
          elseBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 5, value: 0 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 5 },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 20 } },
      ],
    });

    const elided = elideDemandWraps(subRegion, profile);
    const fused = collectFusedEqSubs(elided.body);
    expect(fused.fusedSubOps.size).toBe(1);
    expect(fused.fusedCondNodes.size).toBe(1);

    const wat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: elided, profile }], {
        useTailCalls: true,
        isSharedMemory: false,
      }),
    );
    expect(wat).toContain('i32.eq');
    expect(wat).not.toContain('i32.sub');

    const js = emitJsRegion(elided, dummyAnalysis, profile);
    expect(js.source).toContain('===');

    // Reject Add(x, -32768) -> JEQ (-32768 + -32768 = -65536 !== 0) and Shl(x, 1) -> JEQ.
    for (const badOp of [
      [
        { kind: 'GetLocal' as const, dst: 1, slot: LocalSlot.D },
        { kind: 'Const16' as const, dst: 2, value: -32768 },
        { kind: 'AluBinary' as const, dst: 3, op: 'Add' as const, lhs: 1, rhs: 2 },
      ],
      [
        { kind: 'GetLocal' as const, dst: 1, slot: LocalSlot.D },
        { kind: 'Const16' as const, dst: 2, value: 1 },
        { kind: 'AluBinary' as const, dst: 3, op: 'Shl' as const, lhs: 1, rhs: 2 },
      ],
    ]) {
      const badRegion = makeRegion({
        kind: 'Seq',
        nodes: [
          { kind: 'Ops', ops: badOp },
          {
            kind: 'ExitCond',
            condVal: 3,
            cond: 'JEQ',
            trueTarget: { kind: 'Direct', nextPc: 1 },
            falseTarget: { kind: 'Direct', nextPc: 2 },
          },
        ],
      });
      const res = elideDemandWraps(badRegion, profile);
      const opsN = res.body.kind === 'Seq' ? res.body.nodes[0] : null;
      expect(
        opsN?.kind === 'Ops' &&
          opsN.ops[2]?.kind === 'AluBinary' &&
          opsN.ops[2].noWrap16 === undefined,
      ).toBe(true);
    }

    // 3-way parity on Sub -> JEQ/JNE overflow inputs (including -32768 vs 32767 and 32767+1 vs -32768).
    const src = `
      @0
      D=M
      @1
      D=D-M
      @EQ
      D;JEQ
      @2
      M=0
      @DONE
      0;JMP
      (EQ)
      @2
      M=1
      (DONE)
      @DONE
      0;JMP
    `;
    for (const ram of [
      { 0: -32768, 1: 32767 },
      { 0: -32768, 1: -32768 },
      { 0: 32767, 1: -32768 },
      { 0: 0, 1: 0 },
    ]) {
      const h = makeHarness(src, { ram });
      h.refCpu.runCycles(60, false);
      h.jsJit.runCycles(60, true);
      h.wasmJit.runCycles(60, true);
      assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, `sub_eq_${JSON.stringify(ram)}`);
    }
  });

  it('annotates [noWrap16] in regionInspector Structured IR output', () => {
    const src = `
      @0
      D=M
      @1
      D=D+M
      @2
      M=D
      D=0
      (DONE)
      @DONE
      0;JMP
    `;
    const rom = assembleHackAsm(src, 'inspector_nowrap.asm');
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const info = inspectRegion(rom.instructions, rom.instructions.length, analysis, 0, profile);
    expect(info.structuredIr).toContain('noWrap16');
  });

  it('isolates Guard scopes for outer reads and outer promoted loop slots', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const region = makeRegion({
      kind: 'Loop',
      label: 'L0',
      promotedSlots: [{ slot: 0, kind: 'ConstRam', ramAddr: 20, offset: 0, written: true }],
      body: {
        kind: 'Seq',
        nodes: [
          {
            kind: 'Ops',
            ops: [
              { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
              { kind: 'Const16', dst: 2, value: 1 },
              // v3 is defined outside Guard and read inside Guard.fastBranch -> must stay wrapped.
              { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2 },
            ],
          },
          {
            kind: 'Guard',
            checks: [{ kind: 'Eq', ramAddr: 10, expectedValue: 0 }],
            fastBranch: {
              kind: 'Seq',
              nodes: [
                {
                  kind: 'Ops',
                  ops: [
                    // Reuses ValId 10 inside Guard: feeds StoreRam.val -> may elide wrap.
                    { kind: 'Const16', dst: 11, value: 5 },
                    { kind: 'AluBinary', dst: 10, op: 'Add', lhs: 3, rhs: 11 },
                    {
                      kind: 'StoreRam',
                      addr: 11,
                      val: 10,
                      regionTag: 'RAM_CONST',
                      effect: 'PURE_RAM',
                      constAddr: 5,
                    },
                    // Writes outer Loop's promoted slot 0 -> must stay wrapped!
                    { kind: 'AluBinary', dst: 12, op: 'Add', lhs: 11, rhs: 11 },
                    { kind: 'SetPromoted', slot: 0, val: 12 },
                  ],
                },
                { kind: 'Exit', target: { kind: 'Direct', nextPc: 12 } },
              ],
            },
            fallbackBranch: {
              kind: 'Exit',
              target: { kind: 'Direct', nextPc: 10 },
            },
          },
        ],
      },
    });

    const elided = elideDemandWraps(region, profile);
    expect(elided.body.kind).toBe('Loop');
    if (elided.body.kind === 'Loop' && elided.body.body.kind === 'Seq') {
      const outerOps = elided.body.body.nodes[0];
      expect(
        outerOps?.kind === 'Ops' &&
          outerOps.ops[2]?.kind === 'AluBinary' &&
          outerOps.ops[2].noWrap16 === undefined,
      ).toBe(true);

      const guardNode = elided.body.body.nodes[1];
      expect(guardNode?.kind).toBe('Guard');
      if (guardNode?.kind === 'Guard' && guardNode.fastBranch.kind === 'Seq') {
        const fastOps = guardNode.fastBranch.nodes[0];
        expect(fastOps?.kind).toBe('Ops');
        if (fastOps?.kind === 'Ops') {
          expect(fastOps.ops[1]?.kind === 'AluBinary' && fastOps.ops[1].noWrap16 === true).toBe(
            true,
          );
          expect(
            fastOps.ops[3]?.kind === 'AluBinary' && fastOps.ops[3].noWrap16 === undefined,
          ).toBe(true);
        }
      }
    }
  });

  it('returns EMPTY_FUSED_EQ when no candidate exists and fuses inside Guard without ValId collisions', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const noCandRegion = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
            { kind: 'Const16', dst: 2, value: 1 },
            { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 1, rhs: 2 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 3 },
          ],
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 5 } },
      ],
    });
    expect(collectFusedEqSubs(noCandRegion.body)).toBe(EMPTY_FUSED_EQ);

    // Same ValId 3 used both as fused Sub in fastBranch and as an extra read in fallbackBranch.
    const guardRegion = makeRegion({
      kind: 'Guard',
      checks: [{ kind: 'Eq', ramAddr: 0, expectedValue: 0 }],
      fastBranch: {
        kind: 'Seq',
        nodes: [
          {
            kind: 'Ops',
            ops: [
              { kind: 'GetLocal', dst: 1, slot: LocalSlot.A },
              { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
              { kind: 'AluBinary', dst: 3, op: 'Sub', lhs: 1, rhs: 2 },
            ],
          },
          {
            kind: 'ExitCond',
            condVal: 3,
            cond: 'JEQ',
            trueTarget: { kind: 'Direct', nextPc: 1 },
            falseTarget: { kind: 'Direct', nextPc: 2 },
          },
        ],
      },
      fallbackBranch: {
        kind: 'Seq',
        nodes: [
          {
            kind: 'Ops',
            ops: [
              { kind: 'GetLocal', dst: 3, slot: LocalSlot.D },
              { kind: 'SetLocal', slot: LocalSlot.A, val: 3 },
            ],
          },
          { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
        ],
      },
    });

    const elided = elideDemandWraps(guardRegion, profile);
    const fused = collectFusedEqSubs(elided.body);
    expect(fused.fusedSubOps.size).toBe(1);
    expect(fused.fusedCondNodes.size).toBe(1);
    if (elided.body.kind === 'Guard' && elided.body.fastBranch.kind === 'Seq') {
      const fastOps = elided.body.fastBranch.nodes[0];
      const fastExit = elided.body.fastBranch.nodes[1];
      const subOp = fastOps?.kind === 'Ops' ? fastOps.ops[2] : undefined;
      expect(subOp !== undefined && fused.fusedSubOps.has(subOp)).toBe(true);
      expect(fastExit !== undefined && fused.fusedCondNodes.has(fastExit)).toBe(true);
    }
  });
});
