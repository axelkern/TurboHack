/**
 * Purpose: Unit and 3-way differential tests for forward intra-region e-SSA `[lo..hi]` interval
 * and loop induction-variable range analysis (`optimizeIntervals`), covering branch-refined
 * `noWrap16`, bitmask range propagation, `pureRamGuardSafe`/`vramGuardSafe`, `Guard` Range
 * non-aliasing, inductive loop fixpoints and wrap-around widening, constant branch folding,
 * singleton `constAddr` folding, `CheckJumpTarget` elision, and `SwitchPc` propagation.
 * Public API: Vitest suite covering src/compiler/structurer/intervalAnalysis.ts.
 * Usage: `npm test -- tests/compiler/intervalAnalysis.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import { LocalSlot } from '../../src/compiler/ir/ssaIr.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import {
  optimizeIntervals,
  type IntervalAnalysisStats,
} from '../../src/compiler/structurer/intervalAnalysis.js';
import type {
  StructuredNode,
  StructuredRegion,
} from '../../src/compiler/structurer/structuredIr.js';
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

function makeStats(): IntervalAnalysisStats {
  return {
    noWrapProved: 0,
    pureRamSafe: 0,
    vramSafe: 0,
    constAddrFolded: 0,
    checkJumpElided: 0,
    branchesFolded: 0,
    loopsBounded: 0,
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
  readonly refCpu: HackInterpreter;
  readonly jsCpu: HackInterpreter;
  readonly wasmCpu: HackInterpreter;
  readonly jsJit: JsJitRuntime;
  readonly wasmJit: WasmJitRuntime;
} {
  const rom = assembleHackAsm(source, 'interval_test.asm');
  const illegalMode = opts.illegalMode ?? IllegalAccessMode.IGNORE;
  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;

  const setup = (): {
    alloc: ReturnType<typeof createSharedMemory>;
    views: ReturnType<typeof attachMemoryViews>;
    cpu: HackInterpreter;
  } => {
    const alloc = createSharedMemory(false);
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

  const ref = setup();
  const js = setup();
  const wasm = setup();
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
  return { refCpu: ref.cpu, jsCpu: js.cpu, wasmCpu: wasm.cpu, jsJit, wasmJit };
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

describe('optimizeIntervals', () => {
  it('proves noWrap16 via e-SSA branch refinement (Raytracer/PiEuler patterns) and rejects wrapping Sub', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'Const16', dst: 0, value: 5 },
            {
              kind: 'LoadRam',
              dst: 1,
              addr: 0,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 5,
            },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 1 },
          ],
        },
        {
          kind: 'If',
          condVal: 1,
          cond: 'JGT',
          thenBranch: {
            kind: 'Ops',
            ops: [
              // v1 is [1..32767], aliased to D -> Add(D, -8191) is [-8190..24576] -> noWrap16!
              { kind: 'GetLocal', dst: 2, slot: LocalSlot.D },
              { kind: 'Const16', dst: 3, value: -8191 },
              { kind: 'AluBinary', dst: 4, op: 'Add', lhs: 2, rhs: 3 },
              { kind: 'SetLocal', slot: LocalSlot.A, val: 4 },
            ],
          },
          elseBranch: {
            kind: 'Ops',
            ops: [
              // v1 is [-32768..0] -> Sub(v1, v1b) can reach +32768 -> must NOT get noWrap16!
              {
                kind: 'LoadRam',
                dst: 5,
                addr: 0,
                regionTag: 'RAM_CONST',
                effect: 'PURE_RAM',
                constAddr: 5,
              },
              { kind: 'SetLocal', slot: LocalSlot.A, val: 5 },
            ],
          },
        },
        {
          kind: 'Ops',
          ops: [
            { kind: 'Const16', dst: 10, value: 6 },
            {
              kind: 'LoadRam',
              dst: 11,
              addr: 10,
              regionTag: 'RAM_CONST',
              effect: 'PURE_RAM',
              constAddr: 6,
            },
          ],
        },
        {
          kind: 'If',
          condVal: 11,
          cond: 'JLE',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 12, value: 7 },
              {
                kind: 'LoadRam',
                dst: 13,
                addr: 12,
                regionTag: 'RAM_CONST',
                effect: 'PURE_RAM',
                constAddr: 7,
              },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 13 },
            ],
          },
          elseBranch: null,
        },
        {
          kind: 'If',
          condVal: 11,
          cond: 'JLE',
          thenBranch: {
            kind: 'Seq',
            nodes: [
              {
                kind: 'Ops',
                ops: [
                  // Both v11 and v14 are [-32768..0] -> Sub spans [-32768..32768] -> NO noWrap16.
                  { kind: 'GetLocal', dst: 14, slot: LocalSlot.D },
                  { kind: 'AluBinary', dst: 15, op: 'Sub', lhs: 11, rhs: 14 },
                  { kind: 'SetLocal', slot: LocalSlot.D, val: 15 },
                ],
              },
            ],
          },
          elseBranch: null,
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 99 } },
      ],
    });

    const stats = makeStats();
    const out = optimizeIntervals(region, profile, stats);
    expect(out.body.kind).toBe('Seq');
    if (out.body.kind === 'Seq') {
      const if1 = out.body.nodes[1];
      expect(if1?.kind).toBe('If');
      if (if1?.kind === 'If' && if1.thenBranch.kind === 'Ops') {
        const addOp = if1.thenBranch.ops[2];
        expect(addOp?.kind === 'AluBinary' && addOp.noWrap16 === true).toBe(true);
      }
      const ifSub = out.body.nodes[4];
      expect(ifSub?.kind).toBe('If');
      if (
        ifSub?.kind === 'If' &&
        ifSub.thenBranch.kind === 'Seq' &&
        ifSub.thenBranch.nodes[0]?.kind === 'Ops'
      ) {
        const subOp = ifSub.thenBranch.nodes[0].ops[1];
        expect(subOp?.kind === 'AluBinary' && subOp.noWrap16 === undefined).toBe(true);
      }
    }
    expect(stats.noWrapProved).toBeGreaterThanOrEqual(1);
  });

  it('proves pureRamGuardSafe, vramGuardSafe, and noWrap16 from bitmask And/Or + Add with 3-way parity', () => {
    const profile = makeCompileProfile(IllegalAccessMode.WARN, true, false, false, false);
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.D },
            { kind: 'Const16', dst: 2, value: 0x00ff },
            { kind: 'AluBinary', dst: 3, op: 'And', lhs: 1, rhs: 2 },
            { kind: 'Const16', dst: 4, value: 100 },
            // [0..255] + 100 = [100..355] -> noWrap16 & pureRamGuardSafe!
            { kind: 'AluBinary', dst: 5, op: 'Add', lhs: 3, rhs: 4 },
            {
              kind: 'LoadRam',
              dst: 6,
              addr: 5,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
            },
            { kind: 'Const16', dst: 7, value: 16384 },
            { kind: 'Const16', dst: 8, value: 0x10 },
            { kind: 'AluBinary', dst: 9, op: 'Or', lhs: 3, rhs: 8 },
            // [16..255] + 16384 = [16400..16639] -> noWrap16 & vramGuardSafe!
            { kind: 'AluBinary', dst: 10, op: 'Add', lhs: 9, rhs: 7 },
            {
              kind: 'StoreRam',
              addr: 10,
              val: 6,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
            },
          ],
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
      ],
    });

    const stats = makeStats();
    const out = optimizeIntervals(region, profile, stats);
    const opsNode = out.body.kind === 'Seq' ? out.body.nodes[0] : null;
    expect(opsNode?.kind).toBe('Ops');
    if (opsNode?.kind === 'Ops') {
      expect(opsNode.ops[4]?.kind === 'AluBinary' && opsNode.ops[4].noWrap16 === true).toBe(true);
      expect(opsNode.ops[5]?.kind === 'LoadRam' && opsNode.ops[5].pureRamGuardSafe === true).toBe(
        true,
      );
      expect(opsNode.ops[9]?.kind === 'AluBinary' && opsNode.ops[9].noWrap16 === true).toBe(true);
      expect(opsNode.ops[10]?.kind === 'StoreRam' && opsNode.ops[10].vramGuardSafe === true).toBe(
        true,
      );
    }
    expect(stats.pureRamSafe).toBe(1);
    expect(stats.vramSafe).toBe(1);

    const src = `
      @0
      D=M
      @255
      D=D&A
      @100
      A=D+A
      D=M
      @2
      M=D
      @0
      D=M
      @255
      D=D&A
      @16384
      A=D+A
      M=-1
      (DONE)
      @DONE
      0;JMP
    `;
    const bus = new MmioBus();
    bus.setMounted([
      {
        startAddr: RTC_DEFAULT_BASE_ADDR,
        endAddr: RTC_DEFAULT_BASE_ADDR + RTC_WORD_COUNT - 1,
        instance: new RtcPlugin(() => Date.UTC(2026, 11, 26, 12, 0, 0)),
      },
    ]);
    for (const cfg of [
      { illegalMode: IllegalAccessMode.IGNORE, countVramWrites: false },
      { illegalMode: IllegalAccessMode.IGNORE, countVramWrites: true },
      { illegalMode: IllegalAccessMode.WARN, countVramWrites: true },
      { illegalMode: IllegalAccessMode.STOP, countVramWrites: true },
      { illegalMode: IllegalAccessMode.WARN, countVramWrites: true, plugins: bus },
    ]) {
      const h = makeHarness(src, { ...cfg, ram: { 0: -1, 355: 42 } });
      h.refCpu.runCycles(80, false);
      h.jsJit.runCycles(80, true);
      h.wasmJit.runCycles(80, true);
      assertThreeWayParity(
        h.refCpu,
        h.jsCpu,
        h.wasmCpu,
        `bitmask_mode=${cfg.illegalMode}_vram=${String(cfg.countVramWrites)}`,
      );
    }
  });

  it('respects Guard Range non-aliasing for dynamic StoreRam while proving disjoint stores safe', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);
    const region = makeRegion({
      kind: 'Guard',
      checks: [{ kind: 'Range', ramAddr: 0, minInclusive: 16, maxExclusive: 100 }],
      fastBranch: {
        kind: 'Seq',
        nodes: [
          {
            kind: 'Ops',
            ops: [
              { kind: 'GetLocal', dst: 1, slot: LocalSlot.D },
              { kind: 'Const16', dst: 2, value: 15 },
              // [0..15] overlaps Guard Range addr ram[0] -> must stay unguarded!
              { kind: 'AluBinary', dst: 3, op: 'And', lhs: 1, rhs: 2 },
              { kind: 'Const16', dst: 4, value: 7 },
              {
                kind: 'StoreRam',
                addr: 3,
                val: 4,
                regionTag: 'DYNAMIC',
                effect: 'PURE_RAM',
                constAddr: null,
              },
              // [16..31] does not overlap ram[0] -> pureRamGuardSafe!
              { kind: 'Const16', dst: 5, value: 16 },
              { kind: 'AluBinary', dst: 6, op: 'Add', lhs: 3, rhs: 5 },
              {
                kind: 'StoreRam',
                addr: 6,
                val: 4,
                regionTag: 'DYNAMIC',
                effect: 'PURE_RAM',
                constAddr: null,
              },
              // Guarded base ram[0] is [16..99] -> Inc is [17..100] -> noWrap16!
              { kind: 'GetGuardBase', dst: 7, ramAddr: 0 },
              { kind: 'AluUnary', dst: 8, op: 'Inc', src: 7 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 8 },
            ],
          },
          { kind: 'Exit', target: { kind: 'Direct', nextPc: 10 } },
        ],
      },
      fallbackBranch: { kind: 'Exit', target: { kind: 'Direct', nextPc: 20 } },
    });

    const out = optimizeIntervals(region, profile);
    expect(out.body.kind).toBe('Guard');
    if (out.body.kind === 'Guard' && out.body.fastBranch.kind === 'Seq') {
      const opsNode = out.body.fastBranch.nodes[0];
      expect(opsNode?.kind).toBe('Ops');
      if (opsNode?.kind === 'Ops') {
        expect(
          opsNode.ops[4]?.kind === 'StoreRam' && opsNode.ops[4].pureRamGuardSafe === undefined,
        ).toBe(true);
        expect(
          opsNode.ops[7]?.kind === 'StoreRam' && opsNode.ops[7].pureRamGuardSafe === true,
        ).toBe(true);
        expect(opsNode.ops[9]?.kind === 'AluUnary' && opsNode.ops[9].noWrap16 === true).toBe(true);
      }
    }
  });

  it('bounds inductive count-up and count-down loops and safely widens wrap-around loops', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false, false);

    // 1. Count-up loop: i = 0; while (i - 100 < 0) { i++; }
    const countUp = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'Const16', dst: 0, value: 0 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 0 },
          ],
        },
        {
          kind: 'Loop',
          label: 'L0',
          body: {
            kind: 'Seq',
            nodes: [
              {
                kind: 'Ops',
                ops: [
                  { kind: 'GetLocal', dst: 1, slot: LocalSlot.D },
                  { kind: 'Const16', dst: 2, value: 100 },
                  { kind: 'AluBinary', dst: 3, op: 'Sub', lhs: 1, rhs: 2 },
                ],
              },
              {
                kind: 'If',
                condVal: 3,
                cond: 'JGE',
                thenBranch: { kind: 'Break', label: 'L0' },
                elseBranch: null,
              },
              {
                kind: 'Ops',
                ops: [
                  { kind: 'AluUnary', dst: 4, op: 'Inc', src: 1 },
                  { kind: 'SetLocal', slot: LocalSlot.D, val: 4 },
                ],
              },
              { kind: 'Br', label: 'L0' },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 20 } },
      ],
    });
    const statsUp = makeStats();
    const outUp = optimizeIntervals(countUp, profile, statsUp);
    expect(statsUp.loopsBounded).toBe(1);
    if (outUp.body.kind === 'Seq' && outUp.body.nodes[1]?.kind === 'Loop') {
      const lBody = outUp.body.nodes[1].body;
      if (lBody.kind === 'Seq') {
        const cmpOps = lBody.nodes[0];
        const incOps = lBody.nodes[2];
        expect(
          cmpOps?.kind === 'Ops' &&
            cmpOps.ops[2]?.kind === 'AluBinary' &&
            cmpOps.ops[2].noWrap16 === true,
        ).toBe(true);
        expect(
          incOps?.kind === 'Ops' &&
            incOps.ops[0]?.kind === 'AluUnary' &&
            incOps.ops[0].noWrap16 === true,
        ).toBe(true);
      }
    }

    // 2. Count-down loop: i = 10; while (i != 0) { i--; }
    const countDown = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'Const16', dst: 0, value: 10 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 0 },
          ],
        },
        {
          kind: 'Loop',
          label: 'L0',
          body: {
            kind: 'Seq',
            nodes: [
              { kind: 'Ops', ops: [{ kind: 'GetLocal', dst: 1, slot: LocalSlot.D }] },
              {
                kind: 'If',
                condVal: 1,
                cond: 'JEQ',
                thenBranch: { kind: 'Break', label: 'L0' },
                elseBranch: null,
              },
              {
                kind: 'Ops',
                ops: [
                  { kind: 'AluUnary', dst: 2, op: 'Dec', src: 1 },
                  { kind: 'SetLocal', slot: LocalSlot.D, val: 2 },
                ],
              },
              { kind: 'Br', label: 'L0' },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 20 } },
      ],
    });
    const statsDown = makeStats();
    const outDown = optimizeIntervals(countDown, profile, statsDown);
    expect(statsDown.loopsBounded).toBe(1);
    if (outDown.body.kind === 'Seq' && outDown.body.nodes[1]?.kind === 'Loop') {
      const lBody = outDown.body.nodes[1].body;
      if (lBody.kind === 'Seq' && lBody.nodes[2]?.kind === 'Ops') {
        expect(lBody.nodes[2].ops[0]?.kind === 'AluUnary' && lBody.nodes[2].ops[0].noWrap16).toBe(
          true,
        );
      }
    }

    // 3. Wrap-around loop: i = 0; while (i != 100) { i += 3; } (must NOT falsely prove noWrap16!).
    const wrapLoop = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'Const16', dst: 0, value: 0 },
            { kind: 'SetLocal', slot: LocalSlot.D, val: 0 },
          ],
        },
        {
          kind: 'Loop',
          label: 'L0',
          body: {
            kind: 'Seq',
            nodes: [
              {
                kind: 'Ops',
                ops: [
                  { kind: 'GetLocal', dst: 1, slot: LocalSlot.D },
                  { kind: 'Const16', dst: 2, value: 100 },
                  { kind: 'AluBinary', dst: 3, op: 'Sub', lhs: 1, rhs: 2 },
                ],
              },
              {
                kind: 'If',
                condVal: 3,
                cond: 'JEQ',
                thenBranch: { kind: 'Break', label: 'L0' },
                elseBranch: null,
              },
              {
                kind: 'Ops',
                ops: [
                  { kind: 'Const16', dst: 4, value: 3 },
                  { kind: 'AluBinary', dst: 5, op: 'Add', lhs: 1, rhs: 4 },
                  { kind: 'SetLocal', slot: LocalSlot.D, val: 5 },
                ],
              },
              { kind: 'Br', label: 'L0' },
            ],
          },
        },
        { kind: 'Exit', target: { kind: 'Direct', nextPc: 20 } },
      ],
    });
    const outWrap = optimizeIntervals(wrapLoop, profile);
    if (outWrap.body.kind === 'Seq' && outWrap.body.nodes[1]?.kind === 'Loop') {
      const lBody = outWrap.body.nodes[1].body;
      if (lBody.kind === 'Seq' && lBody.nodes[2]?.kind === 'Ops') {
        expect(
          lBody.nodes[2].ops[1]?.kind === 'AluBinary' &&
            lBody.nodes[2].ops[1].noWrap16 === undefined,
        ).toBe(true);
      }
    }

    // 3-way differential parity on bottom-tested and count-up/down loops.
    const loopSrc = `
      @0
      D=0
      (LOOP_UP)
      @10
      D=D-A
      @END_UP
      D;JGE
      @10
      D=D+A
      D=D+1
      @LOOP_UP
      0;JMP
      (END_UP)
      @1
      M=D
      @10
      D=A
      (LOOP_DN)
      D=D-1
      @LOOP_DN
      D;JGT
      @2
      M=D
      (DONE)
      @DONE
      0;JMP
    `;
    const h = makeHarness(loopSrc);
    h.refCpu.runCycles(200, false);
    h.jsJit.runCycles(200, true);
    h.wasmJit.runCycles(200, true);
    assertThreeWayParity(h.refCpu, h.jsCpu, h.wasmCpu, 'loops');
  });

  it('folds constant If/ExitCond/SelectIf, singleton constAddr, CheckJumpTarget, and SwitchPc ranges', () => {
    const profile = makeCompileProfile(IllegalAccessMode.WARN, true, false, false, false);
    const region = makeRegion({
      kind: 'Seq',
      nodes: [
        {
          kind: 'Ops',
          ops: [
            { kind: 'GetLocal', dst: 1, slot: LocalSlot.D },
            { kind: 'Const16', dst: 2, value: 0 },
            // Always [0..0] -> singleton constAddr fold to 10!
            { kind: 'AluBinary', dst: 3, op: 'And', lhs: 1, rhs: 2 },
            { kind: 'Const16', dst: 4, value: 10 },
            { kind: 'AluBinary', dst: 5, op: 'Add', lhs: 3, rhs: 4 },
            {
              kind: 'LoadRam',
              dst: 6,
              addr: 5,
              regionTag: 'DYNAMIC',
              effect: 'PURE_RAM',
              constAddr: null,
            },
            // Target 5 >= 0 -> CheckJumpTarget elided!
            { kind: 'CheckJumpTarget', target: 5, constTarget: null, warnPc: 1 },
            // Target v1 has lo = -32768 -> preserved!
            { kind: 'CheckJumpTarget', target: 1, constTarget: null, warnPc: 2 },
          ],
        },
        {
          kind: 'If',
          condVal: 5,
          cond: 'JGT',
          thenBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 7, value: 1 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 7 },
            ],
          },
          elseBranch: {
            kind: 'Ops',
            ops: [
              { kind: 'Const16', dst: 8, value: 2 },
              { kind: 'SetLocal', slot: LocalSlot.D, val: 8 },
            ],
          },
        },
        {
          kind: 'SelectIf',
          condVal: 5,
          cond: 'JLT',
          thenOps: [{ kind: 'Const16', dst: 9, value: 11 }],
          elseOps: [{ kind: 'Const16', dst: 10, value: 22 }],
          assigns: [{ target: { kind: 'Local', slot: LocalSlot.A }, thenVal: 9, elseVal: 10 }],
          thenCycles: 2,
          elseCycles: 3,
        },
        {
          kind: 'SwitchPc',
          targetVal: 1,
          cases: [
            {
              targetPc: 42,
              branch: {
                kind: 'Ops',
                ops: [
                  { kind: 'Const16', dst: 20, value: 1 },
                  // v1 is [42..42] inside case 42 -> Add is [43..43] -> noWrap16!
                  { kind: 'AluBinary', dst: 21, op: 'Add', lhs: 1, rhs: 20 },
                ],
              },
            },
          ],
          fallbackBranch: { kind: 'Exit', target: { kind: 'Direct', nextPc: 99 } },
        },
        {
          kind: 'ExitCond',
          condVal: 5,
          cond: 'JGE',
          trueTarget: { kind: 'Direct', nextPc: 50 },
          falseTarget: { kind: 'Direct', nextPc: 60 },
        },
      ],
    });

    const stats = makeStats();
    const out = optimizeIntervals(region, profile, stats);
    expect(stats.constAddrFolded).toBe(1);
    expect(stats.checkJumpElided).toBe(1);
    expect(stats.branchesFolded).toBe(3);

    expect(out.body.kind).toBe('Seq');
    if (out.body.kind === 'Seq') {
      const opsN = out.body.nodes[0];
      expect(opsN?.kind).toBe('Ops');
      if (opsN?.kind === 'Ops') {
        expect(opsN.ops[5]?.kind === 'LoadRam' && opsN.ops[5].constAddr === 10).toBe(true);
        expect(opsN.ops.filter((op) => op.kind === 'CheckJumpTarget')).toHaveLength(1);
      }
      // Folded SelectIf became Ops with AddCycles(3).
      expect(out.body.nodes[2]?.kind).toBe('Ops');
      if (out.body.nodes[2]?.kind === 'Ops') {
        expect(out.body.nodes[2].ops.some((op) => op.kind === 'AddCycles' && op.count === 3)).toBe(
          true,
        );
      }
      // SwitchPc case 42 proved Add noWrap16.
      const sw = out.body.nodes[3];
      expect(sw?.kind).toBe('SwitchPc');
      if (sw?.kind === 'SwitchPc' && sw.cases[0]?.branch.kind === 'Ops') {
        expect(
          sw.cases[0].branch.ops[1]?.kind === 'AluBinary' &&
            sw.cases[0].branch.ops[1].noWrap16 === true,
        ).toBe(true);
      }
      // Folded ExitCond became Exit(Direct(50)).
      expect(out.body.nodes[4]).toEqual({
        kind: 'Exit',
        target: { kind: 'Direct', nextPc: 50 },
      });
    }
  });
});
