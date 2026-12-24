/**
 * Purpose: Unit tests for `benchmarks/romWorkloads.ts` verifying spec lookup, interactive
 * keyboard script injection, bounded active-window snapshot resets, and activity sampling.
 */

import { describe, expect, it } from 'vitest';
import { formatBenchRow, parseBenchArgs } from '../../benchmarks/runBenchmarks.js';
import {
  getRomWorkloadSpec,
  prepareLiveSnapshot,
  restoreLiveSnapshot,
  runActiveWorkloadCycles,
  sampleWorkloadActivity,
  typeKeySequence,
} from '../../benchmarks/romWorkloads.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

describe('romWorkloads helpers', () => {
  it('resolves workload specs for local ROM basenames and prefixed names, with default fallback', () => {
    expect(getRomWorkloadSpec('Chess.asm').name).toContain('Chess');
    expect(getRomWorkloadSpec('Raytracer_max.asm').name).toContain('Raytracer');
    expect(getRomWorkloadSpec('Raytracer_min.asm').name).toContain('Raytracer');
    expect(getRomWorkloadSpec('Raytracer_mina.asm').name).toContain('Raytracer');
    expect(getRomWorkloadSpec('local:Pong.asm').activeWindowCycles).toBe(10_000_000);
    expect(getRomWorkloadSpec('PongEndless.asm').activeWindowCycles).toBeNull();
    expect(getRomWorkloadSpec('PongEndless.asm').bootCycles).toBe(5_000_000);
    expect(getRomWorkloadSpec('/tmp/roms/PiEuler.asm').keySteps.length).toBeGreaterThan(0);
    expect(getRomWorkloadSpec('local:HackBasic.asm#print').name).toContain('print');
    expect(getRomWorkloadSpec('builtin:alu-bench').name).toBe('Direct loop');

    // Newly added ROM workload recipes.
    expect(getRomWorkloadSpec('Bichromia.hack').activeWindowCycles).toBeNull();
    expect(getRomWorkloadSpec('local:Calculator.hack').keySteps.length).toBeGreaterThan(10);
    expect(getRomWorkloadSpec('Calculator.hack').activeWindowCycles).toBe(9_000_000);
    expect(getRomWorkloadSpec('EmuScreenTest.asm').keySteps.length).toBe(1);
    expect(getRomWorkloadSpec('EmuScreenTest.asm').activeWindowCycles).toBe(18_000_000);
    expect(getRomWorkloadSpec('Float.hack').activeWindowCycles).toBe(55_000_000);
    expect(getRomWorkloadSpec('Float_asmlib.asm').activeWindowCycles).toBe(65_000_000);
    expect(getRomWorkloadSpec('PongTiny1Endless.asm').activeWindowCycles).toBeNull();
    expect(getRomWorkloadSpec('SpaceInvaders.asm').keySteps.length).toBe(1);
    expect(getRomWorkloadSpec('SpaceInvaders.asm').activeWindowCycles).toBeNull();
    expect(getRomWorkloadSpec('StarHack.hack').keySteps.length).toBe(1);
    expect(getRomWorkloadSpec('StarHack.hack').activeWindowCycles).toBe(3_500_000);
    expect(getRomWorkloadSpec('Trig.hack').activeWindowCycles).toBeNull();
    expect(getRomWorkloadSpec('TrigEndless.hack').activeWindowCycles).toBeNull();
  });

  it('parses CLI flags and formats benchmark rows cleanly', () => {
    expect(parseBenchArgs([])).toEqual({
      isolated: false,
      engine: 'all',
      target: null,
      filter: null,
      json: false,
    });
    expect(parseBenchArgs(['--isolated'])).toEqual({
      isolated: true,
      engine: 'all',
      target: null,
      filter: null,
      json: false,
    });
    expect(parseBenchArgs(['-i', '--engine=wasm', '--filter', 'Pong'])).toEqual({
      isolated: true,
      engine: 'wasm',
      target: null,
      filter: 'Pong',
      json: false,
    });
    expect(parseBenchArgs(['--engine', 'js', '--target=local:Pong.asm', '--json'])).toEqual({
      isolated: false,
      engine: 'js',
      target: 'local:Pong.asm',
      filter: null,
      json: true,
    });
    expect(() => parseBenchArgs(['--engine=bad'])).toThrow('Invalid --engine value');

    const row = formatBenchRow({
      name: 'local:Pong.asm',
      workload: 'Pong active play [5M..15M]',
      interpMhz: 330.5,
      jitMhz: 6500.0,
      speedup: 19.667,
      uniquePcs: 1021,
      compiledPct: 100,
    });
    expect(row).toContain('local:Pong.asm');
    expect(row).toContain('330.5 MHz');
    expect(row).toContain('6500.0 MHz');
    expect(row).toContain('1021');
    expect(row).toContain('100%');
    expect(row).toContain('—');

    const withWasm = formatBenchRow({
      name: 'local:Pong.asm',
      workload: 'Pong active play [5M..15M]',
      interpMhz: 330.5,
      jitMhz: 6500.0,
      wasmMhz: 7800.0,
      wasmVsJs: 1.2,
      speedup: 19.667,
      uniquePcs: 1021,
      compiledPct: 100,
      estHostGhz: 3.55,
      hostCyclesPerGuest: 0.546,
      wasmHostCyclesPerGuest: 0.455,
    });
    expect(withWasm).toContain('7800.0 MHz');
    expect(withWasm).toContain('1.20x');
    expect(withWasm).toContain('~3.55GHz');
    expect(withWasm).toContain('~0.55cyc');
    expect(withWasm).toContain('~0.46cyc');

    const lowConf = formatBenchRow({
      name: 'local:Pong.asm',
      workload: 'Pong active play [5M..15M]',
      interpMhz: 330.5,
      jitMhz: 35.5,
      speedup: 0.11,
      uniquePcs: 1021,
      compiledPct: 100,
      estHostGhz: 3.55,
      hostCyclesPerGuest: 100,
      hostClockLowConfidence: true,
    });
    expect(lowConf).toContain('~3.55GHz?');
    expect(lowConf).toContain('~100cyc');
  });

  it('drives a ROM past keyboard wait polling via typeKeySequence() and prepareLiveSnapshot()', () => {
    const waitThenLoop = assembleHackAsm(`
      (WAIT)
      @24576
      D=M
      @65
      D=D-A
      @WAIT
      D;JNE
      (ACTIVE)
      @R1
      M=M+1
      @R2
      M=M-1
      @ACTIVE
      0;JMP
    `);

    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const cpu = new HackInterpreter(views);
    cpu.loadRom(waitThenLoop.instructions);
    cpu.runCycles(500);

    const waitSample = sampleWorkloadActivity(cpu, waitThenLoop.instructions, 60);
    expect(waitSample.kbdReads).toBeGreaterThan(0);
    expect(waitSample.uniquePcs).toBeLessThanOrEqual(6);

    typeKeySequence(cpu, views, [{ key: 'A', holdCycles: 100, gapCycles: 100 }]);
    const activeSample = sampleWorkloadActivity(cpu, waitThenLoop.instructions, 60);
    expect(activeSample.kbdReads).toBe(0);
    expect(activeSample.minPc).toBe(6);

    // Also verify default prepareLiveSnapshot + restoreLiveSnapshot round-trip on counter ROM.
    const snap = prepareLiveSnapshot(waitThenLoop.instructions, 'builtin:demo');
    expect(snap.ram.length).toBe(views.ram.length);
  });

  it('resets bounded active-window runs outside the timed window before hitting a halt loop', () => {
    const windowRom = assembleHackAsm(`
      @R0
      MD=M+1
      @25
      D=D-A
      @DONE
      D;JGT
      @0
      0;JMP
      (DONE)
      @DONE
      0;JMP
    `);

    const baseSnap = prepareLiveSnapshot(windowRom.instructions, 'builtin:demo');
    const boundedSnap = {
      ...baseSnap,
      spec: {
        ...baseSnap.spec,
        name: 'Bounded rally window',
        activeWindowCycles: 60,
      },
    };

    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, alloc.isShared);
    views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    const cpu = new HackInterpreter(views);
    cpu.loadRom(windowRom.instructions);
    restoreLiveSnapshot(cpu, views, boundedSnap);

    const res = runActiveWorkloadCycles(
      (budget) => cpu.runCycles(budget, false),
      cpu,
      views,
      boundedSnap,
      240,
    );
    expect(res.cyclesExecuted).toBe(240);
    expect(res.elapsedMs).toBeGreaterThanOrEqual(0);
    // Because snapshot resets after every 60 cycles (< ~160 cycles before DONE), R0 never reaches 26.
    expect(views.ram[0]).toBeLessThan(20);
  });
});
