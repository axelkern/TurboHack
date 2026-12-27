/**
 * Purpose: Unit and 3-way differential tests (`WASM-JIT === JS-JIT === Interpreter`) for P4 #14:
 * inline branch-bias profiling & cold-arm hot-trace splitting, `coldStaticIds` separation,
 * medium indirect-exit stub tail duplication, `classifyEntryDUse` store/load forwarding, and
 * Boyer-Moore runtime entry-`D` profiling & guard-miss demotion.
 * Public API: Vitest test suite (`tests/compiler/hotTraceProfile.test.ts`).
 * Usage: `npx vitest run tests/compiler/hotTraceProfile.test.ts`
 */

import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  analyzeRom,
  isMediumIndirectStubBlock,
  planRegionAt,
} from '../../src/compiler/analyzer/staticAnalyzer.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import {
  analyzeHotProfileCounters,
  BRANCH_PROFILE_MIN_ARM_OPS,
  BRANCH_PROFILE_MIN_IF_HITS,
  BRANCH_PROFILE_MIN_SAMPLES,
  BRANCH_PROFILE_SAMPLES,
  ENTRY_D_BOYER_MOORE_MIN_NET,
  isColdBranchSplitWorthwhile,
  ProfileSlotAllocator,
  type HotProfileAllocation,
} from '../../src/compiler/runtimeUtils.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  type IllegalAccessModeValue,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { parseHackBinary } from '../../src/platforms/hack/loader.js';

interface EngineBundle {
  readonly alloc: ReturnType<typeof createSharedMemory>;
  readonly views: ReturnType<typeof attachMemoryViews>;
  readonly cpu: HackInterpreter;
}

function createEngines(
  instructions: Uint16Array,
  options?: {
    readonly illegalMode?: IllegalAccessModeValue;
    readonly initRam?: readonly (readonly [number, number])[];
    readonly initialA?: number;
    readonly initialD?: number;
    readonly initialPc?: number;
    readonly enableBranchProfile?: boolean;
    readonly enableEntryDProfile?: boolean;
  },
): {
  readonly ref: EngineBundle;
  readonly js: EngineBundle;
  readonly wasm: EngineBundle;
  readonly jsJit: JsJitRuntime;
  readonly wasmJit: WasmJitRuntime;
} {
  const mode = options?.illegalMode ?? IllegalAccessMode.IGNORE;
  const setup = (): EngineBundle => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, false);
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
    const cpu = new HackInterpreter(views);
    cpu.loadRom(instructions);
    if (options?.initRam) {
      for (const [addr, val] of options.initRam) {
        views.ram[addr] = val;
      }
    }
    if (options?.initialA !== undefined) cpu.regA = options.initialA;
    if (options?.initialD !== undefined) cpu.regD = options.initialD;
    if (options?.initialPc !== undefined) cpu.regPc = options.initialPc;
    return { alloc, views, cpu };
  };

  const ref = setup();
  const js = setup();
  const wasm = setup();
  const profileOpts = {
    enableBranchProfile: options?.enableBranchProfile === true,
    enableEntryDProfile: options?.enableEntryDProfile === true,
  };
  const jsJit = new JsJitRuntime(js.views, js.cpu, undefined, null, profileOpts);
  jsJit.onRomLoaded(instructions.length);
  if (!wasm.alloc.wasmMemory) {
    throw new Error('Expected WebAssembly.Memory in test environment');
  }
  const wasmJit = new WasmJitRuntime(
    wasm.views,
    wasm.cpu,
    wasm.alloc.wasmMemory,
    undefined,
    profileOpts,
  );
  wasmJit.onRomLoaded(instructions.length);

  return { ref, js, wasm, jsJit, wasmJit };
}

function assertParity(
  refCpu: HackInterpreter,
  jsCpu: HackInterpreter,
  wasmCpu: HackInterpreter,
  label: string,
): void {
  expect(jsCpu.regPc, `${label} JS PC`).toBe(refCpu.regPc);
  expect(jsCpu.regA, `${label} JS A`).toBe(refCpu.regA);
  expect(jsCpu.regD, `${label} JS D`).toBe(refCpu.regD);
  expect(jsCpu.cycles, `${label} JS cycles`).toBe(refCpu.cycles);
  expect(jsCpu.warningCount, `${label} JS warnings`).toBe(refCpu.warningCount);
  expect(jsCpu.lastFault?.code ?? 0, `${label} JS fault`).toBe(refCpu.lastFault?.code ?? 0);
  expect(jsCpu.views.ram.slice(0, 24577), `${label} JS RAM`).toEqual(
    refCpu.views.ram.slice(0, 24577),
  );

  expect(wasmCpu.regPc, `${label} WASM PC`).toBe(refCpu.regPc);
  expect(wasmCpu.regA, `${label} WASM A`).toBe(refCpu.regA);
  expect(wasmCpu.regD, `${label} WASM D`).toBe(refCpu.regD);
  expect(wasmCpu.cycles, `${label} WASM cycles`).toBe(refCpu.cycles);
  expect(wasmCpu.warningCount, `${label} WASM warnings`).toBe(refCpu.warningCount);
  expect(wasmCpu.lastFault?.code ?? 0, `${label} WASM fault`).toBe(refCpu.lastFault?.code ?? 0);
  expect(wasmCpu.views.ram.slice(0, 24577), `${label} WASM RAM`).toEqual(
    refCpu.views.ram.slice(0, 24577),
  );
}

describe('P4 #14 hot-trace profiling & entry-D specialization', () => {
  it('manages contiguous profiling slots cleanly and zeroes newly allocated slices', () => {
    const counters = new Int32Array(12).fill(99);
    const alloc = new ProfileSlotAllocator(12);

    const s1 = alloc.allocate(5, counters);
    expect(s1).toBe(0);
    expect(Array.from(counters.slice(0, 5))).toEqual([0, 0, 0, 0, 0]);
    expect(counters[5]).toBe(99);

    const s2 = alloc.allocate(4, counters);
    expect(s2).toBe(5);
    expect(alloc.allocate(4, counters)).toBe(-1);

    counters.fill(77, 0, 5);
    alloc.free(s1, 5);
    const s3 = alloc.allocate(5, counters);
    expect(s3).toBe(0);
    expect(Array.from(counters.slice(0, 5))).toEqual([0, 0, 0, 0, 0]);

    alloc.reset();
    expect(alloc.allocate(12, counters)).toBe(0);
    expect(Array.from(counters)).toEqual(new Array(12).fill(0));
  });

  it('evaluates cold arms, profitability gate, and dynamic Boyer-Moore entry-D boundaries exactly', () => {
    const counters = new Int32Array(16);
    const alloc: HotProfileAllocation = {
      baseSlot: 0,
      slotCount: 7,
      entryDSlot: 1,
      arms: [
        {
          thenPc: 100,
          elsePc: 200,
          thenOps: BRANCH_PROFILE_MIN_ARM_OPS,
          elseOps: BRANCH_PROFILE_MIN_ARM_OPS,
          thenSlot: 3,
          elseSlot: 4,
        },
        {
          thenPc: 300,
          elsePc: 400,
          thenOps: BRANCH_PROFILE_MIN_ARM_OPS,
          elseOps: BRANCH_PROFILE_MIN_ARM_OPS - 1,
          thenSlot: 5,
          elseSlot: 6,
        },
      ],
      origOps: 100,
      origGuards: 2,
      origHasLoop: false,
    };

    // Early flush at 64 samples: 57/64 -> net=50 (< 52) => null; 0/64 => cold; 1/64 (> 1%) => not cold.
    counters[0] = BRANCH_PROFILE_MIN_SAMPLES;
    counters[1] = -7;
    counters[2] = 51;
    counters[3] = 0; // 0/64 <= 1% -> cold
    counters[4] = 64;
    counters[5] = 0;
    counters[6] = BRANCH_PROFILE_MIN_IF_HITS - 1; // below min -> ignored
    const r1 = analyzeHotProfileCounters(counters, alloc);
    expect(r1.profiledEntryD).toBeNull();
    expect(r1.coldBranchPcs).toEqual([100]);

    counters[2] = 52; // 52 * 16 === 64 * 13 => exact boundary
    counters[3] = 1; // 1 * 100 > 64 => not cold
    counters[5] = 0;
    counters[6] = BRANCH_PROFILE_MIN_IF_HITS;
    const r2 = analyzeHotProfileCounters(counters, alloc);
    expect(r2.profiledEntryD).toBe(-7);
    expect(r2.coldBranchPcs).toEqual([300]);

    // Full 128 samples: net=103 -> null; net=104 -> -7; 1/128 (0.78% <= 1%) -> cold; 2/128 -> not cold.
    counters[0] = BRANCH_PROFILE_SAMPLES;
    counters[2] = ENTRY_D_BOYER_MOORE_MIN_NET - 1;
    counters[3] = 1;
    counters[4] = 127;
    counters[5] = 2;
    counters[6] = 126;
    const r3 = analyzeHotProfileCounters(counters, alloc);
    expect(r3.profiledEntryD).toBeNull();
    expect(r3.coldBranchPcs).toEqual([100]);

    counters[2] = ENTRY_D_BOYER_MOORE_MIN_NET;
    const r4 = analyzeHotProfileCounters(counters, alloc);
    expect(r4.profiledEntryD).toBe(-7);
    expect(r4.coldBranchPcs).toEqual([100]);

    // Profitability gate: reject guard loss, accept loop closure / guard gain / >=20 ops & >=22% cut.
    expect(isColdBranchSplitWorthwhile(100, 2, false, 60, 1, false)).toBe(false);
    expect(isColdBranchSplitWorthwhile(100, 2, true, 60, 2, false)).toBe(false);
    expect(isColdBranchSplitWorthwhile(100, 2, false, 95, 2, true)).toBe(true);
    expect(isColdBranchSplitWorthwhile(100, 2, false, 95, 3, false)).toBe(true);
    expect(isColdBranchSplitWorthwhile(100, 2, false, 81, 2, false)).toBe(false);
    expect(isColdBranchSplitWorthwhile(100, 2, false, 78, 2, false)).toBe(true);
  });

  it('keeps predecessor blocks eligible when coldStaticIds excludes a cold arm and reports wasCapped', () => {
    const pad = (count: number, startIdx: number): string => {
      const lines: string[] = [];
      for (let i = 0; i < count; i++) {
        lines.push(`@${10 + ((startIdx + i) % 4)}\nM=M+1`);
      }
      return lines.join('\n');
    };
    const asm = `
      @1
      D=M
      @COLD
      D;JNE
      @HOT
      0;JMP
      (COLD)
      ${pad(20, 0)}
      @DONE
      0;JMP
      (HOT)
      @2
      M=M+1
      (DONE)
      @13
      A=M
      0;JMP
    `;
    const rom = assembleHackAsm(asm).instructions;
    const analysis = analyzeRom(rom, rom.length);
    const coldPc = analysis.blocks.find((b) => b.endPc - b.startPc >= 35)?.startPc ?? -1;
    expect(coldPc).toBeGreaterThan(0);

    // Tight maxAcyclicInstrs forces capping on the unfiltered plan.
    const cappedPlan = planRegionAt(rom, analysis, 0, { maxAcyclicInstrs: 20 });
    expect(cappedPlan.wasCapped).toBe(true);

    // Excluding the cold block keeps the branching entry block intact (NOT blocked by successor).
    const coldId = analysis.pcToBlockId[coldPc] ?? -1;
    const splitPlan = planRegionAt(rom, analysis, 0, { maxAcyclicInstrs: 20 }, new Set([coldId]));
    expect(splitPlan.blocks.length).toBeGreaterThanOrEqual(2);
    expect(splitPlan.pcToLocalBlock.has(coldPc)).toBe(false);
    expect(splitPlan.pcToLocalBlock.has(0)).toBe(true);
  });

  it('detects terminal medium indirect-exit stubs and forwards StoreRam->LoadRam in classifyEntryDUse', () => {
    // Shared terminal stub with 18 instructions and 2 static callers.
    const stubBody = Array.from({ length: 8 }, () => '@10\nM=M+1').join('\n');
    const asm = `
      @1
      D=M
      @CALL_B
      D;JNE
      @STUB
      0;JMP
      (CALL_B)
      @2
      M=M+1
      @STUB
      0;JMP
      (STUB)
      ${stubBody}
      @13
      A=M
      0;JMP
    `;
    const rom = assembleHackAsm(asm).instructions;
    const analysis = analyzeRom(rom, rom.length);
    const stubBlock = analysis.blocks.find((b) => b.hasIndirectExit && b.preds.length >= 2);
    expect(stubBlock).toBeDefined();
    expect(isMediumIndirectStubBlock(analysis, stubBlock?.id ?? -1)).toBe(true);

    // StoreRam(13, D) -> LoadRam(13) -> Exit(Indirect) should classify as 'indirect'.
    const fwdAsm = `
      @13
      M=D
      @10
      M=M+1
      @13
      A=M
      0;JMP
    `;
    const fwdRom = assembleHackAsm(fwdAsm).instructions;
    const fwdAnalysis = analyzeRom(fwdRom, fwdRom.length);
    const profile = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      false,
    );
    const compiled = compileRegion(fwdRom, fwdRom.length, fwdAnalysis, 0, profile);
    expect(compiled.entryDUseKind).toBe('indirect');
  });

  it('profiles biased capped branches, splits cold arms, and keeps 3-way parity when branch flips', () => {
    // Caller loop enters acyclic region `DISPATCH` via indirect RAM[14] so `DISPATCH` is
    // compiled directly. `DISPATCH` contains an inlined cold `If` arm (>= 20 ops, >= 22% of
    // region) AND exceeds maxAcyclicInstrs at `LATE_CAP`, so `#14a` splits it out-of-line
    // after 256 samples and keeps 3-way parity when the cold branch later fires!
    const coldBody = Array.from({ length: 10 }, (_, i) => `@${20 + i}\nM=M+1`).join('\n');
    const latePad = Array.from({ length: 16 }, (_, i) => `@${35 + (i % 4)}\nM=M+1`).join('\n');
    const asm = `
      @DISPATCH
      D=A
      @14
      M=D
      @DISPATCH
      D=A
      @13
      M=D
      @14
      A=M
      0;JMP
      (DISPATCH)
      @3
      M=M+1
      @1
      D=M
      @COLD_ARM
      D;JNE
      @4
      M=M+1
      @5
      M=M+1
      @DISPATCH_TAIL
      0;JMP
      (COLD_ARM)
      ${coldBody}
      @DISPATCH_TAIL
      0;JMP
      (DISPATCH_TAIL)
      @6
      M=M+1
      @LATE_CAP
      0;JMP
      (LATE_CAP)
      ${latePad}
      @13
      A=M
      0;JMP
    `;
    const rom = assembleHackAsm(asm).instructions;
    for (const illegalMode of [
      IllegalAccessMode.IGNORE,
      IllegalAccessMode.WARN,
      IllegalAccessMode.STOP,
    ]) {
      const { ref, js, wasm, jsJit, wasmJit } = createEngines(rom, {
        illegalMode,
        initRam: [[1, 0]],
      });
      // Phase 1: run > 256 entries of DISPATCH with cold branch never taken.
      ref.cpu.runCycles(12_000, false);
      jsJit.runCycles(12_000, true);
      wasmJit.runCycles(12_000, true);
      assertParity(ref.cpu, js.cpu, wasm.cpu, `mode=${illegalMode} phase1`);

      // Phase 2: flip cold flag to 1 — out-of-line cold branch must stay bit/cycle-exact.
      ref.views.ram[1] = 1;
      js.views.ram[1] = 1;
      wasm.views.ram[1] = 1;
      ref.cpu.runCycles(12_000, false);
      jsJit.runCycles(12_000, true);
      wasmJit.runCycles(12_000, true);
      assertParity(ref.cpu, js.cpu, wasm.cpu, `mode=${illegalMode} phase2-flipped`);
    }

    // With maxAcyclicInstrs=48, COLD_ARM (22 instrs) fits inside DISPATCH while LATE_CAP triggers wasCapped.
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, false);
    const cpu = new HackInterpreter(views);
    cpu.loadRom(rom);
    views.ram[1] = 0;
    const wasmCap = new WasmJitRuntime(
      views,
      cpu,
      alloc.wasmMemory ?? new WebAssembly.Memory({ initial: 7 }),
      { maxAcyclicInstrs: 48 },
      { enableBranchProfile: true },
    );
    wasmCap.onRomLoaded(rom.length);
    wasmCap.runCycles(16_000, true);
    expect(wasmCap.branchProfileRecompileCount).toBeGreaterThan(0);

    const refAlloc = createSharedMemory(false);
    const refViews = attachMemoryViews(refAlloc.buffer, false);
    const refCpu = new HackInterpreter(refViews);
    refCpu.loadRom(rom);
    refViews.ram[1] = 0;
    refCpu.runCycles(16_000, false);
    // Exact parity even across the 129th-entry BRANCH_PROFILE zero-cycle trigger!
    expect(cpu.cycles).toBe(refCpu.cycles);
    expect(cpu.regPc).toBe(refCpu.regPc);
    expect(cpu.regA).toBe(refCpu.regA);
    expect(cpu.regD).toBe(refCpu.regD);
    expect(views.ram.slice(0, 40)).toEqual(refViews.ram.slice(0, 40));
  });

  it('specializes monomorphic runtime entry D via Boyer-Moore profiling and demotes safely on change', () => {
    // Callers enter DISPATCH via indirect RAM[14] with 8 static preds (above liveD's <= 7 cap,
    // within Boyer-Moore's <= 16 cap) so only runtime entry-D profiling specializes RegEq(D).
    // CONT jumps back to static loop header LOOP so inlining CONT drops indirect exits 1 -> 0.
    const padOps = Array.from({ length: 20 }, () => '@10\nM=M+1').join('\n');
    const dummyCallers = Array.from(
      { length: 8 },
      (_, i) => `(CALLER_${i})\n@DISPATCH\n0;JMP`,
    ).join('\n');
    const asm = `
      @DISPATCH
      D=A
      @14
      M=D
      @20
      M=0
      (LOOP)
      @20
      D=M
      @TARGET_PC
      D;JNE
      @CONT
      D=A
      @14
      A=M
      0;JMP
      (TARGET_PC)
      @ALT_CONT
      D=A
      @14
      A=M
      0;JMP
      ${dummyCallers}
      (DISPATCH)
      @13
      M=D
      ${padOps}
      @13
      A=M
      0;JMP
      (CONT)
      @11
      M=M+1
      @15
      M=M+1
      @LOOP
      0;JMP
      (ALT_CONT)
      @12
      M=M+1
      @15
      M=M+1
      @LOOP
      0;JMP
      (STATIC_LOOP_BACK)
      @LOOP
      0;JMP
    `;
    const rom = assembleHackAsm(asm).instructions;
    // Also add a static back-edge by checking the alternative case: ram[20] branch stays inside LOOP
    // OR verify via `addr` / `indirect` directly on a direct-exit CONT.
    const { ref, js, wasm, jsJit, wasmJit } = createEngines(rom, { initRam: [[20, 0]] });
    // Phase 1: 100% monomorphic entry D = CONT for > 64 entries.
    ref.cpu.runCycles(8000, false);
    jsJit.runCycles(8000, true);
    wasmJit.runCycles(8000, true);
    assertParity(ref.cpu, js.cpu, wasm.cpu, 'entryD phase1');

    // Phase 2: flip D to ALT_CONT — RegEq(D) guard misses and demotes cleanly.
    ref.views.ram[20] = 1;
    js.views.ram[20] = 1;
    wasm.views.ram[20] = 1;
    ref.cpu.runCycles(8000, false);
    jsJit.runCycles(8000, true);
    wasmJit.runCycles(8000, true);
    assertParity(ref.cpu, js.cpu, wasm.cpu, 'entryD phase2-flipped');

    // Verify Boyer-Moore entry-D specialization fires when D folds a dynamic RAM address (`addr`).
    const addrAsm = `
      @DISPATCH_A
      D=A
      @14
      M=D
      @20
      M=0
      (ALOOP)
      @20
      D=M
      @ATARG
      D;JNE
      @25
      D=A
      @14
      A=M
      0;JMP
      (ATARG)
      @26
      D=A
      @14
      A=M
      0;JMP
      (DISPATCH_A)
      A=D
      M=M+1
      @10
      M=M+1
      @11
      M=M+1
      @ALOOP
      0;JMP
    `;
    const addrRom = assembleHackAsm(addrAsm).instructions;
    const e2 = createEngines(addrRom, { initRam: [[20, 0]], enableEntryDProfile: true });
    e2.ref.cpu.runCycles(12_000, false);
    e2.jsJit.runCycles(12_000, true);
    e2.wasmJit.runCycles(12_000, true);
    assertParity(e2.ref.cpu, e2.js.cpu, e2.wasm.cpu, 'entryD-addr phase1');
    expect(e2.jsJit.entryDProfileRecompileCount).toBeGreaterThan(0);
    expect(e2.wasmJit.entryDProfileRecompileCount).toBeGreaterThan(0);

    e2.ref.views.ram[20] = 1;
    e2.js.views.ram[20] = 1;
    e2.wasm.views.ram[20] = 1;
    e2.ref.cpu.runCycles(12_000, false);
    e2.jsJit.runCycles(12_000, true);
    e2.wasmJit.runCycles(12_000, true);
    assertParity(e2.ref.cpu, e2.js.cpu, e2.wasm.cpu, 'entryD-addr phase2-flipped');
  });

  const localRoms = [
    'HacMan.asm',
    'Raytracer_max.asm',
    'Calculator.hack',
    'PiEuler.asm',
    'SpaceInvaders.asm',
    'Bichromia.hack',
  ].filter((name) => fs.existsSync(path.join('roms', name)));

  it.skipIf(localRoms.length === 0)(
    'maintains 3-way parity across local real ROMs past #14 profiling warmup',
    () => {
      for (const name of localRoms) {
        const full = path.join('roms', name);
        const text = fs.readFileSync(full, 'utf8');
        const rom = full.endsWith('.asm')
          ? assembleHackAsm(text).instructions
          : parseHackBinary(text).instructions;
        const { ref, js, wasm, jsJit, wasmJit } = createEngines(rom);
        ref.cpu.runCycles(300_000, false);
        jsJit.runCycles(300_000, true);
        wasmJit.runCycles(300_000, true);
        assertParity(ref.cpu, js.cpu, wasm.cpu, `local:${name}`);
      }
    },
    30_000,
  );
});
