/**
 * Purpose: Unit tests for `WasmJitRuntime` covering tail-call and loop-trampoline dispatchers,
 * shared and unshared `WebAssembly.Memory`, batched compilation, out-of-ROM stepping, guards,
 * promoted loop scalars, `DispatchLoop`, PIC specialization, static/self halts, VRAM counters,
 * safepoint polling, and paste fallback.
 */

import { describe, expect, it } from 'vitest';
import {
  emitWasmMissStubModule,
  emitWasmRegionBatch,
} from '../../src/compiler/wasm/wasmEmitter.js';
import {
  detectWasmCapabilities,
  WasmOp,
  WasmSectionId,
} from '../../src/compiler/wasm/wasmEncoder.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import type { StructuredRegion } from '../../src/compiler/structurer/structuredIr.js';
import { enqueuePasteSlice } from '../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  CpuFeatureFlag,
  createSharedMemory,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  TelemetryFlag,
  type SharedMemoryViews,
} from '../../src/engine/memory/memoryLayout.js';
import { readWarningLog } from '../../src/engine/memory/warningLog.js';
import { MmioBus } from '../../src/engine/plugins/mmioBus.js';
import { RtcPlugin } from '../../src/engine/plugins/rtcPlugin.js';
import { RngPlugin } from '../../src/engine/plugins/rngPlugin.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

function makeHarness(
  source: string,
  opts: {
    readonly preferShared?: boolean;
    readonly forceDisableTailCalls?: boolean;
    readonly countVramWrites?: boolean;
  } = {},
): {
  readonly rom: ReturnType<typeof assembleHackAsm>;
  readonly refCpu: HackInterpreter;
  readonly wasmCpu: HackInterpreter;
  readonly wasmJit: WasmJitRuntime;
  readonly wasmViews: SharedMemoryViews;
  readonly refViews: SharedMemoryViews;
} {
  const rom = assembleHackAsm(source);
  const refAlloc = createSharedMemory(false);
  const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
  const wasmAlloc = createSharedMemory(opts.preferShared ?? true);
  const wasmViews = attachMemoryViews(wasmAlloc.buffer, wasmAlloc.isShared);

  const telemetry = opts.countVramWrites ? TelemetryFlag.COUNT_VRAM_WRITES : 0;
  refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
  wasmViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
  refViews.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;
  wasmViews.ctrl[CtrlIndex.TELEMETRY_FLAGS] = telemetry;

  const refCpu = new HackInterpreter(refViews);
  const wasmCpu = new HackInterpreter(wasmViews);
  if (!wasmAlloc.wasmMemory) {
    throw new Error('Expected WebAssembly.Memory in test environment');
  }
  const wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory, undefined, {
    forceDisableTailCalls: opts.forceDisableTailCalls,
  });

  refCpu.loadRom(rom.instructions);
  wasmCpu.loadRom(rom.instructions);
  wasmJit.onRomLoaded(rom.instructions.length);
  return { rom, refCpu, wasmCpu, wasmJit, wasmViews, refViews };
}

function assertMatches(refCpu: HackInterpreter, wasmCpu: HackInterpreter, label: string): void {
  expect(wasmCpu.regA, `${label}: regA`).toBe(refCpu.regA);
  expect(wasmCpu.regD, `${label}: regD`).toBe(refCpu.regD);
  expect(wasmCpu.regPc, `${label}: regPc`).toBe(refCpu.regPc);
  expect(wasmCpu.cycles, `${label}: cycles`).toBe(refCpu.cycles);
  expect(wasmCpu.vramWrites, `${label}: vramWrites`).toBe(refCpu.vramWrites);
  for (let i = 0; i <= 24576; i++) {
    if (wasmCpu.views.ram[i] !== refCpu.views.ram[i]) {
      throw new Error(
        `${label}: RAM[${i}] mismatch ref=${refCpu.views.ram[i]} wasm=${wasmCpu.views.ram[i]}`,
      );
    }
  }
}

describe('WasmJitRuntime', () => {
  for (const mode of [
    { label: 'shared+tailCall', preferShared: true, forceDisableTailCalls: false },
    { label: 'shared+trampoline', preferShared: true, forceDisableTailCalls: true },
    { label: 'unshared+tailCall', preferShared: false, forceDisableTailCalls: false },
    { label: 'unshared+trampoline', preferShared: false, forceDisableTailCalls: true },
  ]) {
    it(`executes loops, guards, and batched modules identically (${mode.label})`, () => {
      const h = makeHarness(
        `
        @10
        D=A
        @R0
        M=D
        @200
        D=A
        @R1
        M=D
        (LOOP)
        @R1
        A=M
        D=M
        @R2
        M=M+D
        @R1
        M=M+1
        @R0
        MD=M-1
        @LOOP
        D;JGT
        (HALT)
        @HALT
        0;JMP
      `,
        {
          preferShared: mode.preferShared,
          forceDisableTailCalls: mode.forceDisableTailCalls,
        },
      );

      for (let i = 0; i < 10; i++) {
        h.refCpu.views.ram[200 + i] = i + 1;
        h.wasmCpu.views.ram[200 + i] = i + 1;
      }

      const compiled = h.wasmJit.compileBackgroundBatch(64);
      expect(compiled).toBeGreaterThan(0);
      expect(h.wasmJit.getCompiledWordCount()).toBeGreaterThan(0);
      expect(h.wasmJit.getCompiledEntries().length).toBeGreaterThan(0);
      expect(h.wasmJit.isTailCallActive()).toBe(!mode.forceDisableTailCalls);

      h.refCpu.runCycles(1200, false);
      const res = h.wasmJit.runCycles(1200, true);
      expect(res.fault).toBeNull();
      expect(res.cyclesExecuted).toBe(1200);
      expect(h.wasmCpu.views.ram[2]).toBe(55);
      assertMatches(h.refCpu, h.wasmCpu, mode.label);
    });
  }

  it('tracks const, guarded, and unguarded dynamic VRAM writes and ignores OOB writes cleanly', () => {
    const h = makeHarness(
      `
      @42
      D=A
      @16384
      M=D
      @25000
      M=D
      @R0
      A=M
      M=D
      @R1
      A=M
      M=D
      @R2
      A=M
      M=D
      (DONE)
      @DONE
      0;JMP
    `,
      { countVramWrites: true },
    );

    h.refCpu.views.ram[0] = 16385; // dynamic VRAM write
    h.wasmCpu.views.ram[0] = 16385;
    h.refCpu.views.ram[1] = 24575; // upper VRAM boundary
    h.wasmCpu.views.ram[1] = 24575;
    h.refCpu.views.ram[2] = -1; // wraps to 65535 (not VRAM)
    h.wasmCpu.views.ram[2] = -1;

    h.refCpu.runCycles(600, false);
    h.wasmJit.runCycles(600, true);
    assertMatches(h.refCpu, h.wasmCpu, 'vram-counts');
    expect(h.wasmCpu.vramWrites).toBe(3n);
    expect(h.wasmCpu.views.ram[25000]).toBe(42);
    expect(h.wasmCpu.views.ram[65535]).toBe(42);
  });

  it('detects static fast-halt loops and reports suspectHalt on exact first pass', () => {
    const h = makeHarness(`
      @7
      D=A
      @R0
      M=D
      (HALT)
      @HALT
      0;JMP
    `);

    const fastRes = h.wasmJit.runCycles(10_000, false, true);
    expect(fastRes.fault).toBeNull();
    expect(fastRes.suspectHalt).toBe(true);
    expect(h.wasmCpu.regPc).toBe(4);
    expect(h.wasmCpu.views.ram[0]).toBe(7);

    // Reference matches at exact stopped cycle count.
    h.refCpu.runCycles(fastRes.cyclesExecuted, false);
    assertMatches(h.refCpu, h.wasmCpu, 'static-fast-halt');
  });

  it('steps cleanly across out-of-ROM PCs and yields on EXTERNAL_EVENT_EPOCH', () => {
    const h = makeHarness(`
      @R0
      M=M+1
      @50
      0;JMP
    `);
    h.refCpu.runCycles(500, false);
    const oobRes = h.wasmJit.runCycles(500, true);
    expect(oobRes.fault).toBeNull();
    expect(h.wasmJit.interpreterFallbackCycles).toBeGreaterThan(0n);
    assertMatches(h.refCpu, h.wasmCpu, 'out-of-rom');

    const loopH = makeHarness(`
      (LOOP)
      @R0
      M=M+1
      @LOOP
      0;JMP
    `);
    loopH.wasmJit.setSafepointPollCycles(1);
    expect(loopH.wasmJit.getSafepointPollCycles()).toBe(4096);
    loopH.wasmJit.setSafepointPollCycles(4096);
    loopH.wasmViews.ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] = 0;

    // Bump epoch after compiling once; next outer quantum boundary yields immediately.
    loopH.wasmJit.compileBackgroundBatch(8);
    loopH.wasmJit.runCycles(5000, false);
    loopH.refCpu.runCycles(Number(loopH.wasmCpu.cycles), false);
    assertMatches(loopH.refCpu, loopH.wasmCpu, 'safepoint-poll');
  });

  it('supports indirect-exit PIC specialization and SPSC paste fallback', () => {
    const h = makeHarness(`
      @R0
      D=M
      @TARGET_A
      D;JEQ
      @TARGET_B
      D=A
      @JUMP
      0;JMP
      (TARGET_A)
      @TARGET_A_BODY
      D=A
      (JUMP)
      @R1
      M=D
      A=M
      0;JMP
      (TARGET_A_BODY)
      @R2
      M=M+1
      @0
      0;JMP
      (TARGET_B)
      @R3
      M=M+1
      @0
      0;JMP
    `);

    h.refCpu.runCycles(50_000, false);
    h.wasmJit.runCycles(50_000, true);
    assertMatches(h.refCpu, h.wasmCpu, 'pic-indirect');

    const pasteH = makeHarness(`
      @24576
      D=M
      @10
      M=D
      (DONE)
      @DONE
      0;JMP
    `);
    enqueuePasteSlice(pasteH.refViews, [65, 66], 0);
    enqueuePasteSlice(pasteH.wasmViews, [65, 66], 0);
    pasteH.refCpu.runCycles(500, false);
    pasteH.wasmJit.runCycles(500, true);
    expect(pasteH.wasmJit.interpreterFallbackCycles).toBeGreaterThan(0n);
    assertMatches(pasteH.refCpu, pasteH.wasmCpu, 'paste-fallback');
  });

  it('validates and executes a synthetic DispatchLoop structured region directly', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    const profile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      false,
    );
    const structured: StructuredRegion = {
      entryPc: 0,
      needsEntryA: true,
      needsEntryD: true,
      writesA: false,
      writesD: true,
      hasLoop: true,
      coveredPcs: [0, 1],
      body: {
        kind: 'DispatchLoop',
        label: 'D0',
        cases: [
          {
            blockId: 0,
            body: {
              kind: 'Seq',
              nodes: [
                {
                  kind: 'Ops',
                  ops: [
                    { kind: 'Const16', dst: 1, value: 1 },
                    { kind: 'GetLocal', dst: 2, slot: 1 },
                    { kind: 'AluBinary', dst: 3, op: 'Add', lhs: 2, rhs: 1 },
                    { kind: 'SetLocal', slot: 1, val: 3 },
                    { kind: 'AddCycles', count: 1 },
                  ],
                },
                { kind: 'SetDispatch', targetBlock: 2 },
                { kind: 'Br', label: 'D0' },
              ],
            },
          },
          {
            blockId: 2,
            body: {
              kind: 'Seq',
              nodes: [
                { kind: 'Safepoint', resumePc: 0 },
                { kind: 'Exit', target: { kind: 'Direct', nextPc: 1 } },
              ],
            },
          },
        ],
      },
    };
    const bytes = emitWasmRegionBatch([{ entryPc: 0, structured, profile }], {
      isSharedMemory: false,
      useTailCalls: false,
    });
    expect(WebAssembly.validate(bytes as BufferSource)).toBe(true);
    const table = new WebAssembly.Table({ initial: 32768, element: 'anyfunc' });
    if (!alloc.wasmMemory) {
      throw new Error('Expected WebAssembly.Memory in test environment');
    }
    const mod = new WebAssembly.Module(bytes as BufferSource);
    new WebAssembly.Instance(mod, { env: { mem: alloc.wasmMemory, tbl: table } });
    const fn = table.get(0) as (pc: number, a: number, d: number, b: number) => number[];
    // budget 1 -> decremented to 0 -> safepoint returns (CONTINUE|0, 0, 11, 0)
    expect(fn(0, 0, 10, 1)).toEqual([0, 0, 11, 0]);
    // budget 5 -> decremented to 4 -> exits with CHAIN|1 -> ((5 << 16) | 1, 0, 11, 4)
    expect(fn(0, 0, 10, 5)).toEqual([(5 << 16) | 1, 0, 11, 4]);
    expect(views.ram[0]).toBe(0);
  });

  it('isolates reused ValIds across Guard fast/fallback branches and resolves cross-case DispatchLoop values', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    const profile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      false,
    );

    // Guard where fastBranch binds ValId 99 to GetGuardBase(0) and fallbackBranch binds ValId 99 to Const16(-2).
    const guardRegion: StructuredRegion = {
      entryPc: 0,
      needsEntryA: false,
      needsEntryD: false,
      writesA: true,
      writesD: false,
      hasLoop: false,
      coveredPcs: [0],
      body: {
        kind: 'Guard',
        checks: [{ kind: 'Range', ramAddr: 0, minInclusive: 10, maxExclusive: 100 }],
        fastBranch: {
          kind: 'Seq',
          nodes: [
            {
              kind: 'Ops',
              ops: [
                { kind: 'GetGuardBase', dst: 99, ramAddr: 0 },
                { kind: 'SetLocal', slot: 0, val: 99 },
                { kind: 'AddCycles', count: 1 },
              ],
            },
            { kind: 'Exit', target: { kind: 'Direct', nextPc: 1 } },
          ],
        },
        fallbackBranch: {
          kind: 'Seq',
          nodes: [
            {
              kind: 'Ops',
              ops: [
                { kind: 'Const16', dst: 99, value: -2 },
                { kind: 'SetLocal', slot: 0, val: 99 },
                { kind: 'AddCycles', count: 1 },
              ],
            },
            { kind: 'Exit', target: { kind: 'Direct', nextPc: 1 } },
          ],
        },
      },
    };

    // DispatchLoop where case 0 consumes ValId 50 defined in case 1 (reverse emission order).
    const dispatchRegion: StructuredRegion = {
      entryPc: 1,
      needsEntryA: false,
      needsEntryD: true,
      writesA: false,
      writesD: true,
      hasLoop: true,
      coveredPcs: [1],
      body: {
        kind: 'DispatchLoop',
        label: 'DL',
        cases: [
          {
            blockId: 0,
            body: {
              kind: 'Seq',
              nodes: [
                {
                  kind: 'Ops',
                  ops: [
                    { kind: 'GetLocal', dst: 10, slot: 1 },
                    { kind: 'AddCycles', count: 1 },
                  ],
                },
                {
                  kind: 'If',
                  condVal: 10,
                  cond: 'JEQ',
                  thenBranch: {
                    kind: 'Seq',
                    nodes: [
                      { kind: 'SetDispatch', targetBlock: 1 },
                      { kind: 'Br', label: 'DL' },
                    ],
                  },
                  elseBranch: {
                    kind: 'Seq',
                    nodes: [
                      { kind: 'Ops', ops: [{ kind: 'SetLocal', slot: 1, val: 50 }] },
                      { kind: 'Exit', target: { kind: 'Direct', nextPc: 2 } },
                    ],
                  },
                },
              ],
            },
          },
          {
            blockId: 1,
            body: {
              kind: 'Seq',
              nodes: [
                {
                  kind: 'Ops',
                  ops: [
                    { kind: 'Const16', dst: 50, value: 77 },
                    { kind: 'SetLocal', slot: 1, val: 50 },
                  ],
                },
                { kind: 'SetDispatch', targetBlock: 0 },
                { kind: 'Br', label: 'DL' },
              ],
            },
          },
        ],
      },
    };

    const bytes = emitWasmRegionBatch(
      [
        { entryPc: 0, structured: guardRegion, profile },
        { entryPc: 1, structured: dispatchRegion, profile },
      ],
      { isSharedMemory: false, useTailCalls: false },
    );
    expect(WebAssembly.validate(bytes as BufferSource)).toBe(true);
    const table = new WebAssembly.Table({ initial: 32768, element: 'anyfunc' });
    if (!alloc.wasmMemory) {
      throw new Error('Expected WebAssembly.Memory in test environment');
    }
    const mod = new WebAssembly.Module(bytes as BufferSource);
    new WebAssembly.Instance(mod, { env: { mem: alloc.wasmMemory, tbl: table } });

    const gFn = table.get(0) as (pc: number, a: number, d: number, b: number) => number[];
    views.ram[0] = 42;
    expect(gFn(0, 0, 0, 1)).toEqual([1, 42, 0, 0]);
    views.ram[0] = 5;
    expect(gFn(0, 0, 0, 1)).toEqual([(2 << 16) | 1, -2, 0, 0]);

    const dFn = table.get(1) as (pc: number, a: number, d: number, b: number) => number[];
    // Case 0 sees d=0 -> case 1 sets v50=77 and d=77 -> case 0 sees d=77 -> exits with d=v50=77.
    expect(dFn(1, 0, 0, 10)).toEqual([(5 << 16) | 2, 0, 77, 8]);
  });

  it('automatically consolidates demand-compiled hot regions and re-consolidates on phase shifts', () => {
    // Build a threaded-style ROM with two phases of 10 indirect dispatch handlers each.
    // Phase 0 executes while RAM[0] === 0; Phase 1 activates when RAM[0] !== 0, mirroring
    // a new BASIC program invoking previously uncompiled handlers.
    const romLines: string[] = [
      '(MAIN)',
      '@R0',
      'D=M',
      '@PHASE1',
      'D;JNE',
      '@R1',
      'D=M',
      '@100',
      'A=D+A',
      'A=M',
      '0;JMP',
      '(PHASE1)',
      '@R1',
      'D=M',
      '@110',
      'A=D+A',
      'A=M',
      '0;JMP',
    ];
    for (let i = 0; i < 10; i++) {
      romLines.push(
        `(P0_${i})`,
        `@${20 + i}`,
        'M=M+1',
        '@R1',
        'MD=M+1',
        '@10',
        'D=D-A',
        `@P0_OK_${i}`,
        'D;JLT',
        '@R1',
        'M=0',
        `(P0_OK_${i})`,
        '@MAIN',
        '0;JMP',
      );
    }
    for (let i = 0; i < 10; i++) {
      romLines.push(
        `(P1_${i})`,
        `@${40 + i}`,
        'M=M+1',
        '@R1',
        'MD=M+1',
        '@10',
        'D=D-A',
        `@P1_OK_${i}`,
        'D;JLT',
        '@R1',
        'M=0',
        `(P1_OK_${i})`,
        '@MAIN',
        '0;JMP',
      );
    }

    const h = makeHarness(romLines.join('\n'));
    for (let i = 0; i < 10; i++) {
      const p0Pc = h.rom.symbols.get(`P0_${i}`) ?? 0;
      const p1Pc = h.rom.symbols.get(`P1_${i}`) ?? 0;
      h.refViews.ram[100 + i] = p0Pc;
      h.wasmViews.ram[100 + i] = p0Pc;
      h.refViews.ram[110 + i] = p1Pc;
      h.wasmViews.ram[110 + i] = p1Pc;
    }

    // Phase 0: runs on demand (no compileBackgroundBatch call!), consolidates after quiet window.
    expect(h.wasmJit.hotRelinkCount).toBe(0);
    expect(h.wasmJit.deltaBatchLinkCount).toBe(0);
    h.refCpu.runCycles(2_500_000, false);
    const p0Res = h.wasmJit.runCycles(2_500_000, true);
    expect(p0Res.fault).toBeNull();
    expect(h.wasmJit.hotRelinkCount).toBeGreaterThanOrEqual(1);
    expect(h.wasmJit.deltaBatchLinkCount).toBe(0);
    assertMatches(h.refCpu, h.wasmCpu, 'relink-phase0');

    // Phase 1: switches to 10 previously uncompiled handlers (~91% growth) and triggers full re-consolidation.
    const relinksAfterP0 = h.wasmJit.hotRelinkCount;
    h.refViews.ram[0] = 1;
    h.wasmViews.ram[0] = 1;
    h.refCpu.runCycles(2_500_000, false);
    const p1Res = h.wasmJit.runCycles(2_500_000, true);
    expect(p1Res.fault).toBeNull();
    expect(h.wasmJit.hotRelinkCount).toBeGreaterThan(relinksAfterP0);
    expect(h.wasmJit.deltaBatchLinkCount).toBe(0);
    assertMatches(h.refCpu, h.wasmCpu, 'relink-phase1');

    // Manual relinkHotRegions() is a clean no-op when nothing is pending.
    expect(h.wasmJit.relinkHotRegions()).toBe(0);
  });

  it('packs smaller late working-set additions into a delta batch without wiping the primary module', () => {
    const p0Count = 44;
    const p1Count = 18;
    const romLines: string[] = [
      '(MAIN)',
      '@R0',
      'D=M',
      '@PHASE1',
      'D;JNE',
      '@R1',
      'D=M',
      '@500',
      'A=D+A',
      'A=M',
      '0;JMP',
      '(PHASE1)',
      '@R1',
      'D=M',
      '@600',
      'A=D+A',
      'A=M',
      '0;JMP',
    ];
    for (let i = 0; i < p0Count; i++) {
      romLines.push(
        `(P0_${i})`,
        `@${20 + i}`,
        'M=M+1',
        '@R1',
        'MD=M+1',
        `@${p0Count}`,
        'D=D-A',
        `@P0_OK_${i}`,
        'D;JLT',
        '@R1',
        'M=0',
        `(P0_OK_${i})`,
        '@MAIN',
        '0;JMP',
      );
    }
    for (let i = 0; i < p1Count; i++) {
      romLines.push(
        `(P1_${i})`,
        `@${120 + i}`,
        'M=M+1',
        '@R1',
        'MD=M+1',
        `@${p1Count}`,
        'D=D-A',
        `@P1_OK_${i}`,
        'D;JLT',
        '@R1',
        'M=0',
        `(P1_OK_${i})`,
        '@MAIN',
        '0;JMP',
      );
    }

    const h = makeHarness(romLines.join('\n'));
    for (let i = 0; i < p0Count; i++) {
      const pc = h.rom.symbols.get(`P0_${i}`) ?? 0;
      h.refViews.ram[500 + i] = pc;
      h.wasmViews.ram[500 + i] = pc;
    }
    for (let i = 0; i < p1Count; i++) {
      const pc = h.rom.symbols.get(`P1_${i}`) ?? 0;
      h.refViews.ram[600 + i] = pc;
      h.wasmViews.ram[600 + i] = pc;
    }

    h.refCpu.runCycles(2_500_000, false);
    const p0Res = h.wasmJit.runCycles(2_500_000, true);
    expect(p0Res.fault).toBeNull();
    expect(h.wasmJit.hotRelinkCount).toBe(1);
    expect(h.wasmJit.deltaBatchLinkCount).toBe(0);
    assertMatches(h.refCpu, h.wasmCpu, 'delta-phase0');

    // Phase 1 adds 18 handlers (< 50% of ~45 primary regions, >= 16 delta quiet threshold).
    h.refViews.ram[0] = 1;
    h.wasmViews.ram[0] = 1;
    h.refViews.ram[1] = 0;
    h.wasmViews.ram[1] = 0;
    h.refCpu.runCycles(2_500_000, false);
    const p1Res = h.wasmJit.runCycles(2_500_000, true);
    expect(p1Res.fault).toBeNull();
    expect(h.wasmJit.hotRelinkCount).toBe(1);
    expect(h.wasmJit.deltaBatchLinkCount).toBe(1);
    expect(h.wasmJit.relinkHotRegions()).toBe(0);
    assertMatches(h.refCpu, h.wasmCpu, 'delta-phase1');
  });

  it('caps full primary relinks at 3 and routes subsequent large waves into delta batches', () => {
    const phaseCounts = [10, 12, 16, 24];
    const tableBases = [500, 600, 700, 800];
    const counterBases = [20, 120, 220, 320];
    const romLines: string[] = ['(MAIN)'];
    for (let p = 0; p < phaseCounts.length; p++) {
      if (p < phaseCounts.length - 1) {
        romLines.push('@R0', 'D=M', `@${p}`, 'D=D-A', `@PHASE_${p}`, 'D;JEQ');
      } else {
        romLines.push(`@PHASE_${p}`, '0;JMP');
      }
    }
    for (let p = 0; p < phaseCounts.length; p++) {
      const count = phaseCounts[p] ?? 0;
      const tableBase = tableBases[p] ?? 0;
      const counterBase = counterBases[p] ?? 0;
      romLines.push(`(PHASE_${p})`, '@R1', 'D=M', `@${tableBase}`, 'A=D+A', 'A=M', '0;JMP');
      for (let i = 0; i < count; i++) {
        romLines.push(
          `(P${p}_${i})`,
          `@${counterBase + i}`,
          'M=M+1',
          '@R1',
          'MD=M+1',
          `@${count}`,
          'D=D-A',
          `@P${p}_OK_${i}`,
          'D;JLT',
          '@R1',
          'M=0',
          `(P${p}_OK_${i})`,
          '@MAIN',
          '0;JMP',
        );
      }
    }

    const h = makeHarness(romLines.join('\n'));
    for (let p = 0; p < phaseCounts.length; p++) {
      const count = phaseCounts[p] ?? 0;
      const tableBase = tableBases[p] ?? 0;
      for (let i = 0; i < count; i++) {
        const pc = h.rom.symbols.get(`P${p}_${i}`) ?? 0;
        h.refViews.ram[tableBase + i] = pc;
        h.wasmViews.ram[tableBase + i] = pc;
      }
    }

    for (let p = 0; p < phaseCounts.length; p++) {
      h.refViews.ram[0] = p;
      h.wasmViews.ram[0] = p;
      h.refViews.ram[1] = 0;
      h.wasmViews.ram[1] = 0;
      h.refCpu.runCycles(2_500_000, false);
      const res = h.wasmJit.runCycles(2_500_000, true);
      expect(res.fault).toBeNull();
      assertMatches(h.refCpu, h.wasmCpu, `relink-cap-phase${p}`);
    }

    expect(h.wasmJit.hotRelinkCount).toBe(3);
    expect(h.wasmJit.deltaBatchLinkCount).toBeGreaterThanOrEqual(1);
    expect(h.wasmJit.relinkHotRegions()).toBe(0);
  });

  it('preserves exact guard recompilation after manual hot-module consolidation', () => {
    const h = makeHarness(`
      @R0
      D=M
      @10
      A=M
      0;JMP
      (TARGET_A)
      @R3
      M=M+1
      @0
      0;JMP
      (TARGET_B)
      @R1
      A=M
      D=M
      @R2
      M=D
      @0
      0;JMP
    `);
    const targetAPc = h.rom.symbols.get('TARGET_A') ?? 0;
    const targetBPc = h.rom.symbols.get('TARGET_B') ?? 0;
    h.refViews.ram[10] = targetAPc;
    h.wasmViews.ram[10] = targetAPc;
    h.refViews.ram[1] = 200;
    h.wasmViews.ram[1] = 200;
    h.refViews.ram[200] = 13;
    h.wasmViews.ram[200] = 13;

    h.refCpu.runCycles(500, false);
    h.wasmJit.runCycles(500, true);
    assertMatches(h.refCpu, h.wasmCpu, 'pre-relink-guard');

    const linked = h.wasmJit.relinkHotRegions();
    expect(linked).toBeGreaterThanOrEqual(2);

    // Trigger indirect target switch + guarded pointer move after consolidation.
    h.refViews.ram[10] = targetBPc;
    h.wasmViews.ram[10] = targetBPc;
    h.refViews.ram[1] = 16000;
    h.wasmViews.ram[1] = 16000;
    h.refViews.ram[16000] = 99;
    h.wasmViews.ram[16000] = 99;

    h.refCpu.runCycles(10_000, false);
    h.wasmJit.runCycles(10_000, true);
    assertMatches(h.refCpu, h.wasmCpu, 'post-relink-guard');
  });

  it('throws cleanly on invalid batch inputs or mismatched buffer', () => {
    const profile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      false,
    );
    expect(() => emitWasmRegionBatch([], { isSharedMemory: false, useTailCalls: false })).toThrow(
      RangeError,
    );
    const dummy: StructuredRegion = {
      entryPc: 0,
      needsEntryA: false,
      needsEntryD: false,
      writesA: false,
      writesD: false,
      hasLoop: false,
      coveredPcs: [0],
      body: { kind: 'Exit', target: { kind: 'Direct', nextPc: 0 } },
    };
    expect(() =>
      emitWasmRegionBatch(
        [
          { entryPc: 3, structured: dummy, profile },
          { entryPc: 3, structured: dummy, profile },
        ],
        { isSharedMemory: false, useTailCalls: false },
      ),
    ).toThrow(RangeError);
  });

  it('keeps Ignore + plugins-off WASM modules free of imported functions', () => {
    const profile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      false,
    );
    const dummy: StructuredRegion = {
      entryPc: 0,
      needsEntryA: false,
      needsEntryD: false,
      writesA: false,
      writesD: false,
      hasLoop: false,
      coveredPcs: [0],
      body: { kind: 'Exit', target: { kind: 'Direct', nextPc: 0 } },
    };
    const bytes = emitWasmRegionBatch([{ entryPc: 0, structured: dummy, profile }], {
      isSharedMemory: false,
      useTailCalls: true,
    });
    const mod = new WebAssembly.Module(bytes as BufferSource);
    const importedFuncs = WebAssembly.Module.imports(mod).filter((imp) => imp.kind === 'function');
    expect(importedFuncs).toEqual([]);
  });

  it('executes Warn mode directly in WASM with exact counts and deduplicated Warning Log', () => {
    const rom = assembleHackAsm(
      `
      @25000
      D=M
      @24576
      M=D
      @R0
      A=M
      D=M
      @R1
      A=M
      M=D
      @32767
      A=!A
      @NEXT
      0;JMP
      (NEXT)
      @0
      0;JMP
      `,
      'wasm-warn-suite',
    );
    // Inject an illegal opcode (0xE000 with c1..c6 = 0b000000 -> wait, use 0xE000 which is illegal).
    const instructions = rom.instructions.slice();
    instructions[instructions.length - 1] = 0xe000;

    for (const allowHighBitJump of [false, true] as const) {
      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, false);
      const wasmAlloc = createSharedMemory(false);
      const wasmViews = attachMemoryViews(wasmAlloc.buffer, false);
      if (!wasmAlloc.wasmMemory) throw new Error('expected wasmMemory');

      const features = allowHighBitJump ? CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP : 0;
      for (const v of [refViews, wasmViews]) {
        v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.WARN;
        v.ctrl[CtrlIndex.CPU_FEATURE_FLAGS] = features;
        v.ram[0] = 26000; // dynamic OOB read
        v.ram[1] = 27000; // dynamic OOB write
      }
      const refCpu = new HackInterpreter(refViews);
      const wasmCpu = new HackInterpreter(wasmViews);
      const wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory);
      refCpu.loadRom(instructions);
      wasmCpu.loadRom(instructions);
      wasmJit.onRomLoaded(instructions.length);

      const refRes = refCpu.runCycles(500, false);
      const wasmRes = wasmJit.runCycles(500, false);
      expect(wasmRes.fault).toBeNull();
      expect(wasmRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
      expect(wasmJit.jitCyclesExecuted).toBeGreaterThan(0n);
      expect(wasmCpu.warningCount).toBe(refCpu.warningCount);
      expect(wasmCpu.warningCount).toBeGreaterThan(0);
      expect(readWarningLog(wasmViews).entries).toEqual(readWarningLog(refViews).entries);
      assertMatches(refCpu, wasmCpu, `wasm-warn allow=${allowHighBitJump}`);
    }
  });

  it('executes Stop mode faults directly in WASM and flushes promoted loop locals before trapping', () => {
    const rom = assembleHackAsm(
      `
      @R2
      M=0
      (LOOP)
      @R2
      MD=M+1
      @5
      D=D-A
      @TRAP
      D;JEQ
      @LOOP
      0;JMP
      (TRAP)
      @25000
      D=M
      `,
      'wasm-stop-promoted-flush',
    );
    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const wasmAlloc = createSharedMemory(false);
    const wasmViews = attachMemoryViews(wasmAlloc.buffer, false);
    if (!wasmAlloc.wasmMemory) throw new Error('expected wasmMemory');

    for (const v of [refViews, wasmViews]) {
      v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.STOP;
    }
    const refCpu = new HackInterpreter(refViews);
    const wasmCpu = new HackInterpreter(wasmViews);
    const wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory);
    refCpu.loadRom(rom.instructions);
    wasmCpu.loadRom(rom.instructions);
    wasmJit.onRomLoaded(rom.instructions.length);

    // Run non-exact (exactBudget = false) so the WASM module itself triggers FAULT.
    const refRes = refCpu.runCycles(500, false);
    const wasmRes = wasmJit.runCycles(500, false);
    expect(refRes.fault?.code).toBe(ErrorCode.ILLEGAL_RAM_READ);
    expect(wasmRes.fault).toEqual(refRes.fault);
    expect(wasmRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
    expect(wasmJit.jitCyclesExecuted).toBeGreaterThan(0n);
    expect(wasmViews.ram[2]).toBe(5);
    assertMatches(refCpu, wasmCpu, 'wasm-stop-promoted-flush');
  });

  it('dispatches active RTC and RNG MMIO plugins directly from WASM and evicts cache on change', () => {
    const fixedTime = Date.UTC(2026, 11, 25, 11, 30, 45, 678) + 0.123;
    const makeBus = (): MmioBus => {
      const bus = new MmioBus();
      const rtc = new RtcPlugin(() => fixedTime);
      rtc.configure({ timezone: 'utc', includeMicroseconds: true });
      const rng = new RngPlugin((buf) => {
        buf.fill(0x5a5a);
      });
      rng.configure({ seedMode: 'fixed', fixedSeed: 42 });
      bus.setMounted([
        { startAddr: 24600, endAddr: 24607, instance: rtc },
        { startAddr: 24608, endAddr: 24615, instance: rng },
      ]);
      return bus;
    };

    const rom = assembleHackAsm(
      `
      @24600
      D=M
      @R0
      M=D
      @24605
      D=M
      @R1
      M=D
      @24608
      D=M
      @R2
      M=D
      @1234
      D=A
      @24612
      M=D
      @24612
      D=M
      @R3
      M=D
      (DONE)
      @DONE
      0;JMP
      `,
      'wasm-mmio-plugins',
    );

    for (const mode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ] as const) {
      const refBus = makeBus();
      const wasmBus = makeBus();
      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, false);
      const wasmAlloc = createSharedMemory(false);
      const wasmViews = attachMemoryViews(wasmAlloc.buffer, false);
      if (!wasmAlloc.wasmMemory) throw new Error('expected wasmMemory');

      for (const v of [refViews, wasmViews]) {
        v.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
      }
      const refCpu = new HackInterpreter(refViews, refBus);
      const wasmCpu = new HackInterpreter(wasmViews, wasmBus);
      const wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory, undefined, {
        mmioBus: wasmBus,
      });
      refCpu.loadRom(rom.instructions);
      wasmCpu.loadRom(rom.instructions);
      wasmJit.onRomLoaded(rom.instructions.length);

      const refRes = refCpu.runCycles(500, false);
      const wasmRes = wasmJit.runCycles(500, false);
      expect(wasmRes.fault).toBeNull();
      expect(wasmRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
      expect(wasmJit.jitCyclesExecuted).toBeGreaterThan(0n);
      expect(wasmViews.ram[0]).toBe(2026);
      expect(wasmViews.ram[1]).toBe(45);
      expect(wasmViews.ram[2]).toBe(0x5a5a);
      assertMatches(refCpu, wasmCpu, `wasm-mmio mode=${mode}`);

      // Verify cache eviction on live plugin reconfiguration.
      expect(wasmJit.getCompiledWordCount()).toBeGreaterThan(0);
      wasmJit.onPluginsConfigChanged();
      expect(wasmJit.getCompiledWordCount()).toBe(0);
    }
  });

  it('emits direct return_call with proper import offsets, excludes PROFILING targets, and respects enableDirectCalls', () => {
    if (!detectWasmCapabilities().tailCall) {
      return;
    }

    const extractCodeSection = (bytes: Uint8Array): Uint8Array => {
      let off = 8; // magic + version
      const readUleb = (): number => {
        let result = 0;
        let shift = 0;
        while (off < bytes.length) {
          const b = bytes[off++] ?? 0;
          result |= (b & 0x7f) << shift;
          if ((b & 0x80) === 0) break;
          shift += 7;
        }
        return result >>> 0;
      };
      while (off < bytes.length) {
        const secId = bytes[off++] ?? 0;
        const size = readUleb();
        if (secId === WasmSectionId.CODE) {
          return bytes.subarray(off, off + size);
        }
        off += size;
      }
      return new Uint8Array();
    };

    const hasReturnCallTo = (codeBytes: Uint8Array, expectedFuncIdx: number): boolean => {
      for (let i = 0; i + 1 < codeBytes.length; i++) {
        if (codeBytes[i] === WasmOp.RETURN_CALL && codeBytes[i + 1] === expectedFuncIdx) {
          return true;
        }
      }
      return false;
    };

    // Region A (PC 0) exits directly to Region B (PC 4), keeping two distinct regions.
    const rom = assembleHackAsm(
      `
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
      `,
      'direct-return-call',
    );
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    for (const cfg of [
      {
        label: 'ignore',
        mode: IllegalAccessMode.IGNORE,
        plugins: false,
        expectedCalleeIdx: 1,
      },
      {
        label: 'warn',
        mode: IllegalAccessMode.WARN,
        plugins: false,
        expectedCalleeIdx: 2,
      },
      {
        label: 'plugins',
        mode: IllegalAccessMode.IGNORE,
        plugins: true,
        expectedCalleeIdx: 3,
      },
      {
        label: 'warn+plugins',
        mode: IllegalAccessMode.WARN,
        plugins: true,
        expectedCalleeIdx: 4,
      },
    ] as const) {
      const profile = makeCompileProfile(cfg.mode, false, false, false, true, false, cfg.plugins);
      const regA = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, profile, {
        planOptions: { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
      });
      const regB = compileRegion(rom.instructions, rom.instructions.length, analysis, 4, profile, {
        planOptions: { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
      });
      const items = [
        { entryPc: 0, structured: regA.structured, profile },
        { entryPc: 4, structured: regB.structured, profile },
      ];

      const directBytes = emitWasmRegionBatch(items, {
        isSharedMemory: false,
        useTailCalls: true,
      });
      expect(WebAssembly.validate(directBytes as BufferSource), cfg.label).toBe(true);
      expect(
        hasReturnCallTo(extractCodeSection(directBytes), cfg.expectedCalleeIdx),
        `${cfg.label}: expected return_call ${cfg.expectedCalleeIdx}`,
      ).toBe(true);

      // Disabling direct calls emits zero return_call opcodes.
      const indirectBytes = emitWasmRegionBatch(items, {
        isSharedMemory: false,
        useTailCalls: true,
        enableDirectCalls: false,
      });
      expect(WebAssembly.validate(indirectBytes as BufferSource), `${cfg.label} indirect`).toBe(
        true,
      );
      expect(
        extractCodeSection(indirectBytes).includes(WasmOp.RETURN_CALL),
        `${cfg.label}: indirect should not emit return_call`,
      ).toBe(false);

      // Disabling tail calls emits zero return_call opcodes.
      const loopBytes = emitWasmRegionBatch(items, {
        isSharedMemory: false,
        useTailCalls: false,
      });
      expect(WebAssembly.validate(loopBytes as BufferSource), `${cfg.label} loop`).toBe(true);
      expect(
        extractCodeSection(loopBytes).includes(WasmOp.RETURN_CALL),
        `${cfg.label}: loop mode should not emit return_call`,
      ).toBe(false);

      // Marking target B as PROFILING excludes B from direct return_call targets.
      const profilingItems = [
        { entryPc: 0, structured: regA.structured, profile },
        {
          entryPc: 4,
          structured: regB.structured,
          profile,
          emitOptions: { profileIndirectExits: true },
        },
      ];
      const profBytes = emitWasmRegionBatch(profilingItems, {
        isSharedMemory: false,
        useTailCalls: true,
      });
      expect(WebAssembly.validate(profBytes as BufferSource), `${cfg.label} profiling`).toBe(true);
      expect(
        hasReturnCallTo(extractCodeSection(profBytes), cfg.expectedCalleeIdx),
        `${cfg.label}: profiling target must remain indirect`,
      ).toBe(false);
    }

    // End-to-end execution parity comparing direct return_call vs forceDisableDirectCalls vs Interpreter.
    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const directAlloc = createSharedMemory(false);
    const directViews = attachMemoryViews(directAlloc.buffer, false);
    const indAlloc = createSharedMemory(false);
    const indViews = attachMemoryViews(indAlloc.buffer, false);
    if (!directAlloc.wasmMemory || !indAlloc.wasmMemory) {
      throw new Error('Expected wasmMemory');
    }

    const refCpu = new HackInterpreter(refViews);
    const directCpu = new HackInterpreter(directViews);
    const indCpu = new HackInterpreter(indViews);
    const directWasm = new WasmJitRuntime(directViews, directCpu, directAlloc.wasmMemory, {
      maxAcyclicBlocks: 1,
      maxContinuationHops: 0,
      enableLinearFusion: false,
    });
    const indWasm = new WasmJitRuntime(
      indViews,
      indCpu,
      indAlloc.wasmMemory,
      { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
      { forceDisableDirectCalls: true },
    );
    expect(directWasm.isDirectCallActive()).toBe(true);
    expect(indWasm.isDirectCallActive()).toBe(false);

    refCpu.loadRom(rom.instructions);
    directCpu.loadRom(rom.instructions);
    indCpu.loadRom(rom.instructions);
    refViews.ram[0] = 77;
    directViews.ram[0] = 77;
    indViews.ram[0] = 77;
    directWasm.onRomLoaded(rom.instructions.length);
    indWasm.onRomLoaded(rom.instructions.length);

    directWasm.runCycles(20, false);
    expect(directWasm.relinkHotRegions()).toBeGreaterThanOrEqual(2);
    directWasm.runCycles(500, false);
    indWasm.runCycles(520, false);
    refCpu.runCycles(520, false);

    assertMatches(refCpu, directCpu, 'direct return_call vs interp');
    assertMatches(refCpu, indCpu, 'forceDisableDirectCalls vs interp');
  });

  it('refreshes direct-linked callers after a guarded callee hits GUARD_FALLBACK and recompiles', () => {
    if (!detectWasmCapabilities().tailCall) {
      return;
    }

    // Main loop (PC 0) calls a guarded pointer callee (PC 6). After relinking, mutate R1
    // to force GUARD_FALLBACK recompilation of the callee and verify bit-/cycle-exact parity.
    const rom = assembleHackAsm(
      `
      @100
      D=A
      @R1
      M=D
      @200
      D=A
      @R2
      M=D
      (CALLER)
      @R0
      M=M+1
      @CALLEE
      0;JMP
      (CALLEE)
      @R1
      A=M
      D=M
      @R2
      A=M
      M=M+D
      @R1
      M=M+1
      @R0
      D=M
      @CALLER
      D;JGT
      (DONE)
      @DONE
      0;JMP
      `,
      'direct-stale-refresh',
    );

    const run = (disableDirect: boolean): HackInterpreter => {
      const alloc = createSharedMemory(false);
      const views = attachMemoryViews(alloc.buffer, false);
      if (!alloc.wasmMemory) throw new Error('Expected wasmMemory');
      const cpu = new HackInterpreter(views);
      const wasm = new WasmJitRuntime(
        views,
        cpu,
        alloc.wasmMemory,
        { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
        { forceDisableDirectCalls: disableDirect },
      );
      cpu.loadRom(rom.instructions);
      wasm.onRomLoaded(rom.instructions.length);
      views.ram[100] = 3;
      views.ram[101] = 4;
      views.ram[200] = 10;

      // Phase 1: compile & hot-link caller + callee while R1 is in pure RAM [100..101].
      wasm.runCycles(40, true);
      wasm.relinkHotRegions();
      // Phase 2: push R1 past the initial guarded range to trigger GUARD_FALLBACK recompilation.
      views.ram[1] = 1500;
      views.ram[1500] = 5;
      wasm.runCycles(500, true);
      // Phase 3: run past the quiet window so stale direct callers refresh cleanly.
      views.ram[1] = 2500;
      views.ram[2500] = 9;
      wasm.runCycles(3_000_000, true);
      return cpu;
    };

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const refCpu = new HackInterpreter(refViews);
    refCpu.loadRom(rom.instructions);
    refViews.ram[100] = 3;
    refViews.ram[101] = 4;
    refViews.ram[200] = 10;
    refCpu.runCycles(40, false);
    refViews.ram[1] = 1500;
    refViews.ram[1500] = 5;
    refCpu.runCycles(500, false);
    refViews.ram[1] = 2500;
    refViews.ram[2500] = 9;
    refCpu.runCycles(3_000_000, false);

    const directCpu = run(false);
    const indirectCpu = run(true);
    assertMatches(refCpu, directCpu, 'stale-refresh direct vs interp');
    assertMatches(refCpu, indirectCpu, 'stale-refresh indirect vs interp');
  });

  it('preserves exact state across killsA/D cold exits, negative-offset guarded stack loops, and stack forwarding', () => {
    // Exercises killsA/killsD on both hot tail-call and cold budget=1 exits, plus a
    // promoted GuardedOffset loop over RAM[SP-1] / RAM[SP-2] and single-use ALU chains.
    const rom = assembleHackAsm(
      `
      @258
      D=A
      @SP
      M=D
      @3
      D=A
      @256
      M=D
      @5
      D=A
      @257
      M=D
      @10
      D=A
      @R1
      M=D
      @R1
      D=M
      @999
      A=A+1
      @BODY
      0;JMP
      (BODY)
      @77
      D=A
      @R2
      M=D
      (LOOP)
      @SP
      A=M-1
      D=M
      A=A-1
      M=D+M
      @R1
      MD=M-1
      @LOOP
      D;JGT
      (END)
      @END
      0;JMP
      `,
      'wasm-emitter-opts',
    );

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const refCpu = new HackInterpreter(refViews);
    refCpu.loadRom(rom.instructions);
    refCpu.runCycles(500, false);

    // Full WASM runtime (uses killsA/D, hoisted g<<1 offset folding, and stack forwarding).
    const wasmAlloc = createSharedMemory(false);
    if (!wasmAlloc.wasmMemory) {
      throw new Error('Expected WebAssembly.Memory allocation');
    }
    const wasmViews = attachMemoryViews(wasmAlloc.buffer, false);
    const wasmCpu = new HackInterpreter(wasmViews);
    wasmCpu.loadRom(rom.instructions);
    const wasm = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory);
    wasm.onRomLoaded(rom.instructions.length);
    wasm.runCycles(500, true);
    assertMatches(refCpu, wasmCpu, 'wasm opts full exact');

    // Step through exact small budgets (1..60) to hit cold killsA/D return paths directly.
    for (const stepBudget of [1, 5, 13, 25, 37]) {
      const sRefAlloc = createSharedMemory(false);
      const sRefViews = attachMemoryViews(sRefAlloc.buffer, false);
      const sRefCpu = new HackInterpreter(sRefViews);
      sRefCpu.loadRom(rom.instructions);

      const sWasmAlloc = createSharedMemory(false);
      if (!sWasmAlloc.wasmMemory) {
        throw new Error('Expected WebAssembly.Memory allocation');
      }
      const sWasmViews = attachMemoryViews(sWasmAlloc.buffer, false);
      const sWasmCpu = new HackInterpreter(sWasmViews);
      sWasmCpu.loadRom(rom.instructions);
      const sWasm = new WasmJitRuntime(sWasmViews, sWasmCpu, sWasmAlloc.wasmMemory);
      sWasm.onRomLoaded(rom.instructions.length);

      let ran = 0;
      while (ran < 200) {
        const chunk = Math.min(stepBudget, 200 - ran);
        sRefCpu.runCycles(chunk, false);
        sWasm.runCycles(chunk, true);
        ran += chunk;
        assertMatches(sRefCpu, sWasmCpu, `cold stepBudget=${stepBudget} ran=${ran}`);
      }
    }

    // Explicit enableStackForwarding=false vs true direct batch parity.
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const prof = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const reg = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, prof);
    const runBatch = (
      fwd: boolean,
    ): { tagPc: number; a: number; d: number; rem: number; r2: number } => {
      const alloc = createSharedMemory(false);
      const mem = alloc.wasmMemory;
      if (!mem) {
        throw new Error('Expected WebAssembly.Memory allocation');
      }
      const views = attachMemoryViews(alloc.buffer, false);
      const table = new WebAssembly.Table({ initial: 32768, element: 'anyfunc' });
      const missInst = new WebAssembly.Instance(
        new WebAssembly.Module(emitWasmMissStubModule() as BufferSource),
      );
      const missFn = missInst.exports.m;
      if (typeof missFn !== 'function') {
        throw new Error('Expected miss stub export function');
      }
      for (let i = 0; i < 32768; i++) table.set(i, missFn);
      const bytes = emitWasmRegionBatch(
        [{ entryPc: 0, structured: reg.structured, profile: prof }],
        {
          isSharedMemory: false,
          useTailCalls: detectWasmCapabilities().tailCall,
          enableStackForwarding: fwd,
          killsA: analysis.killsA,
          killsD: analysis.killsD,
        },
      );
      new WebAssembly.Instance(new WebAssembly.Module(bytes as BufferSource), {
        env: { mem, tbl: table },
      });
      const fn = table.get(0) as (pc: number, a: number, d: number, b: number) => number[];
      const [tagPc = 0, a = 0, d = 0, rem = 0] = fn(0, 0, 0, 400);
      return { tagPc, a, d, rem, r2: views.ram[2] ?? 0 };
    };
    expect(runBatch(true)).toEqual(runBatch(false));
  });

  it('matches Interpreter bit- and cycle-exactly with out-of-line Guard fallbacks across modes and dispatch paths', () => {
    const rom = assembleHackAsm(
      `
      @100
      D=A
      @R1
      M=D
      @200
      D=A
      @R2
      M=D
      (CALLER)
      @R0
      M=M+1
      @CALLEE
      0;JMP
      (CALLEE)
      @R1
      A=M
      D=M
      @R2
      A=M
      M=M+D
      @R1
      M=M+1
      @R0
      D=M
      @CALLER
      D;JGT
      (DONE)
      @DONE
      0;JMP
      `,
      'ool-guard-fallback',
    );

    const configs = [
      { mode: IllegalAccessMode.IGNORE, tail: true, direct: true, bg: false },
      { mode: IllegalAccessMode.IGNORE, tail: true, direct: false, bg: false },
      { mode: IllegalAccessMode.IGNORE, tail: false, direct: false, bg: false },
      { mode: IllegalAccessMode.IGNORE, tail: true, direct: true, bg: true },
      { mode: IllegalAccessMode.WARN, tail: true, direct: true, bg: false },
      { mode: IllegalAccessMode.STOP, tail: true, direct: true, bg: false },
    ];

    for (const cfg of configs) {
      if (cfg.tail && !detectWasmCapabilities().tailCall) continue;
      const label = `mode=${cfg.mode} tail=${cfg.tail} direct=${cfg.direct} bg=${cfg.bg}`;

      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, false);
      refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = cfg.mode;
      const refCpu = new HackInterpreter(refViews);
      refCpu.loadRom(rom.instructions);
      refViews.ram[100] = 3;
      refViews.ram[101] = 4;
      refViews.ram[200] = 10;
      refCpu.runCycles(40, false);
      refViews.ram[1] = 1500;
      refViews.ram[1500] = 5;
      refCpu.runCycles(500, false);
      refViews.ram[1] = 2500;
      refViews.ram[2500] = 9;
      refCpu.runCycles(2_000, false);

      const alloc = createSharedMemory(false);
      const views = attachMemoryViews(alloc.buffer, false);
      views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = cfg.mode;
      if (!alloc.wasmMemory) throw new Error('Expected wasmMemory');
      const cpu = new HackInterpreter(views);
      const wasm = new WasmJitRuntime(
        views,
        cpu,
        alloc.wasmMemory,
        { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
        {
          forceDisableTailCalls: !cfg.tail,
          forceDisableDirectCalls: !cfg.direct,
          outOfLineGuardFallback: true,
        },
      );
      cpu.loadRom(rom.instructions);
      wasm.onRomLoaded(rom.instructions.length);
      views.ram[100] = 3;
      views.ram[101] = 4;
      views.ram[200] = 10;

      if (cfg.bg) {
        wasm.compileBackgroundBatch(64);
      }
      wasm.runCycles(40, true);
      wasm.relinkHotRegions();
      views.ram[1] = 1500;
      views.ram[1500] = 5;
      wasm.runCycles(500, true);
      views.ram[1] = 2500;
      views.ram[2500] = 9;
      wasm.runCycles(2_000, true);

      assertMatches(refCpu, cpu, label);
    }
  });
});
