/**
 * Purpose: Real-life interactive ROM workload specifications and snapshot harness driving Hack
 * programs past boot/menu/keyboard prompts and keeping bounded-run games inside active computation.
 * Public API: WorkloadKeyStep, RomWorkloadSpec, LiveWorkloadSnapshot, WorkloadActivitySample,
 * ROM_WORKLOADS, getRomWorkloadSpec(), setLiveKey(), typeKeySequence(), prepareLiveSnapshot(),
 * restoreLiveSnapshot(), runActiveWorkloadCycles(), sampleWorkloadActivity().
 * Usage: const snap = prepareLiveSnapshot(rom, 'Chess.asm'); runActiveWorkloadCycles(fn, cpu, views, snap, 50_000_000);
 */

import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  InputIndex,
  type SharedMemoryViews,
} from '../src/engine/memory/memoryLayout.js';
import { HackInterpreter, type StepRunResult } from '../src/platforms/hack/interpreter.js';
import {
  HACK_INSTR_C_BIT,
  HACK_KBD_ADDR,
  HACK_INSTR_MEM_READ_BIT,
} from '../src/platforms/hack/isa.js';

/** Single keyboard press-hold-release script step used to reach an active ROM workload. */
export interface WorkloadKeyStep {
  readonly key: string | number;
  readonly holdCycles?: number;
  readonly gapCycles?: number;
}

/** Real-life interactive workload configuration for a ROM. */
export interface RomWorkloadSpec {
  readonly name: string;
  readonly bootCycles: number;
  readonly keySteps: readonly WorkloadKeyStep[];
  readonly postInputCycles?: number;
  readonly heldKey?: number;
  readonly activeWindowCycles: number | null;
  readonly minUniquePcs?: number;
}

/** Deterministic captured CPU + RAM state positioned inside active computation. */
export interface LiveWorkloadSnapshot {
  readonly ram: Int16Array;
  readonly regA: number;
  readonly regD: number;
  readonly regPc: number;
  readonly heldKey: number;
  readonly spec: RomWorkloadSpec;
}

/** Live execution diversity and keyboard-polling telemetry sampled after a benchmark run. */
export interface WorkloadActivitySample {
  readonly uniquePcs: number;
  readonly minPc: number;
  readonly maxPc: number;
  readonly kbdReads: number;
  readonly sampleSteps: number;
}

const DEFAULT_HOLD_CYCLES = 200_000;
const DEFAULT_GAP_CYCLES = 200_000;
const KEY_ENTER = 128;

function stepsFromString(
  text: string,
  holdCycles: number,
  gapCycles: number,
): readonly WorkloadKeyStep[] {
  return Array.from(text, (ch) => ({ key: ch, holdCycles, gapCycles }));
}

const DEFAULT_WORKLOAD_SPEC: RomWorkloadSpec = {
  name: 'Direct loop',
  bootCycles: 0,
  keySteps: [],
  activeWindowCycles: null,
  minUniquePcs: 4,
};

/** Pre-calibrated real-life active workload recipes for local Hack ROMs. */
export const ROM_WORKLOADS: Readonly<Record<string, RomWorkloadSpec>> = {
  'Chess.asm': {
    name: 'Chess L4 search (A2A3)',
    bootCycles: 35_000_000,
    keySteps: [
      { key: 'W', holdCycles: 400_000, gapCycles: 1_500_000 },
      { key: '4', holdCycles: 400_000, gapCycles: 1_500_000 },
      { key: ' ', holdCycles: 400_000, gapCycles: 15_000_000 },
      ...stepsFromString('A2A3\n', 400_000, 600_000),
    ],
    activeWindowCycles: 80_000_000,
    minUniquePcs: 20,
  },
  'Pong.asm': {
    name: 'Pong active play [5M..15M]',
    bootCycles: 5_000_000,
    keySteps: [],
    activeWindowCycles: 10_000_000,
    minUniquePcs: 20,
  },
  'PongEndless.asm': {
    name: 'PongEndless continuous',
    bootCycles: 5_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'PongTiny1.asm': {
    name: 'PongTiny active [0.5M..3.5M]',
    bootCycles: 500_000,
    keySteps: [],
    activeWindowCycles: 3_000_000,
    minUniquePcs: 20,
  },
  'PiEuler.asm': {
    name: 'Pi Euler 1000 digits',
    bootCycles: 12_000_000,
    keySteps: stepsFromString('1000\n', 200_000, 200_000),
    activeWindowCycles: 80_000_000,
    minUniquePcs: 20,
  },
  'HackBasic.asm': {
    name: 'HackBasic 0.3 loop',
    bootCycles: 12_000_000,
    keySteps: stepsFromString(
      '10 I=0\n20 S=0\n30 S=S+I\n40 I=I+1\n50 IF I<10000 THEN GOTO 30\n60 PRINT S\nRUN\n',
      150_000,
      300_000,
    ),
    activeWindowCycles: 80_000_000,
    minUniquePcs: 20,
  },
  'HackBasic.asm#print': {
    name: 'HackBasic 0.3 print loop',
    bootCycles: 12_000_000,
    keySteps: stepsFromString('1?a\n2a=a+1\n3goto 1\nrun\n', 150_000, 300_000),
    postInputCycles: 5_000_000,
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'HackBasic.hack': {
    name: 'HackBasic 0.3 loop',
    bootCycles: 12_000_000,
    keySteps: stepsFromString(
      '10 I=0\n20 S=0\n30 S=S+I\n40 I=I+1\n50 IF I<10000 THEN GOTO 30\n60 PRINT S\nRUN\n',
      150_000,
      300_000,
    ),
    activeWindowCycles: 80_000_000,
    minUniquePcs: 20,
  },
  'HackBasic10.hack': {
    name: 'HackBasic 1.0 loop',
    bootCycles: 12_000_000,
    keySteps: stepsFromString(
      '10 I=0\n20 S=0\n30 S=S+I\n40 I=I+1\n50 IF I<10000 THEN 30\n60 PRINT S\nRUN\n',
      300_000,
      1_000_000,
    ),
    activeWindowCycles: 80_000_000,
    minUniquePcs: 20,
  },
  'Hackenstein3d_asmlib.hack': {
    name: 'Hackenstein 3D rotate',
    bootCycles: 12_000_000,
    keySteps: [{ key: ' ', holdCycles: 300_000, gapCycles: 500_000 }],
    heldKey: 130,
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Life-128.hack': {
    name: 'Life-128 active sim',
    bootCycles: 5_000_000,
    keySteps: [{ key: KEY_ENTER, holdCycles: 100_000, gapCycles: 100_000 }],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'life-128-hibit.hack': {
    name: 'Life-128 hibit sim',
    bootCycles: 5_000_000,
    keySteps: [{ key: KEY_ENTER, holdCycles: 100_000, gapCycles: 100_000 }],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'HacMan.asm': {
    name: 'HacMan live maze',
    bootCycles: 2_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'HacMan_shift3.asm': {
    name: 'HacMan shift3 maze',
    bootCycles: 2_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Raytracer_max.asm': {
    name: 'Raytracer max',
    bootCycles: 2_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Raytracer_min.asm': {
    name: 'Raytracer min',
    bootCycles: 2_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Raytracer_mina.asm': {
    name: 'Raytracer mina',
    bootCycles: 2_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Bichromia.hack': {
    name: 'Bichromia live render',
    bootCycles: 5_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'Calculator.hack': {
    name: 'Calculator FP expression',
    bootCycles: 5_000_000,
    keySteps: [
      ...stepsFromString('10+(3*2.5)/1.7-(8.2*3.14)+42/1.3', 100_000, 150_000),
      { key: KEY_ENTER, holdCycles: 100_000, gapCycles: 10_000 },
    ],
    activeWindowCycles: 9_000_000,
    minUniquePcs: 20,
  },
  'EmuScreenTest.asm': {
    name: 'EmuScreenTest render [3.5M+]',
    bootCycles: 3_500_000,
    keySteps: [{ key: ' ', holdCycles: 100_000, gapCycles: 10_000 }],
    activeWindowCycles: 18_000_000,
    minUniquePcs: 20,
  },
  'Float.hack': {
    name: 'Float benchmark [5M..60M]',
    bootCycles: 5_000_000,
    keySteps: [],
    activeWindowCycles: 55_000_000,
    minUniquePcs: 20,
  },
  'Float_asmlib.asm': {
    name: 'Float asmlib [5M..70M]',
    bootCycles: 5_000_000,
    keySteps: [],
    activeWindowCycles: 65_000_000,
    minUniquePcs: 20,
  },
  'PongTiny1Endless.asm': {
    name: 'PongTiny1Endless continuous',
    bootCycles: 500_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'SpaceInvaders.asm': {
    name: 'SpaceInvaders active play',
    bootCycles: 8_000_000,
    keySteps: [{ key: ' ', holdCycles: 1_000_000, gapCycles: 2_000_000 }],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'StarHack.hack': {
    name: 'StarHack sector gen/render',
    bootCycles: 8_000_000,
    keySteps: [{ key: ' ', holdCycles: 200_000, gapCycles: 10_000 }],
    postInputCycles: 500_000,
    activeWindowCycles: 3_500_000,
    minUniquePcs: 20,
  },
  'Trig.hack': {
    name: 'Trig math render',
    bootCycles: 10_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
  'TrigEndless.hack': {
    name: 'TrigEndless continuous',
    bootCycles: 10_000_000,
    keySteps: [],
    activeWindowCycles: null,
    minUniquePcs: 20,
  },
};

/**
 * Resolves the real-life `RomWorkloadSpec` for a ROM filename or `local:<file>` target name.
 */
export function getRomWorkloadSpec(romName: string): RomWorkloadSpec {
  const stripped = romName.startsWith('local:') ? romName.slice('local:'.length) : romName;
  const base = path.basename(stripped);
  return ROM_WORKLOADS[base] ?? DEFAULT_WORKLOAD_SPEC;
}

/**
 * Updates both the shared keyboard input slot and live `RAM[24576]` register cleanly.
 */
export function setLiveKey(views: SharedMemoryViews, keyCode: number): void {
  const clamped = keyCode & 0xffff;
  views.input[InputIndex.KBD_KEYCODE] = clamped;
  views.ram[HACK_KBD_ADDR] = clamped;
}

/**
 * Drives a sequence of Hack key presses/holds/releases through the Reference Interpreter.
 */
export function typeKeySequence(
  cpu: HackInterpreter,
  views: SharedMemoryViews,
  steps: readonly WorkloadKeyStep[],
): void {
  for (const step of steps) {
    const code =
      typeof step.key === 'number'
        ? step.key
        : step.key === '\n'
          ? KEY_ENTER
          : step.key.charCodeAt(0);
    setLiveKey(views, code);
    cpu.runCycles(step.holdCycles ?? DEFAULT_HOLD_CYCLES, false);
    setLiveKey(views, 0);
    cpu.runCycles(step.gapCycles ?? DEFAULT_GAP_CYCLES, false);
  }
}

/**
 * Boots `instructions` via `HackInterpreter`, replays any scripted inputs for `romName`,
 * and captures an isolated active `LiveWorkloadSnapshot` for repeatable benchmarking & testing.
 */
export function prepareLiveSnapshot(
  instructions: Uint16Array,
  romName: string,
): LiveWorkloadSnapshot {
  const spec = getRomWorkloadSpec(romName);
  const alloc = createSharedMemory(false);
  const views = attachMemoryViews(alloc.buffer, alloc.isShared);
  views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
  const cpu = new HackInterpreter(views);
  cpu.loadRom(instructions);

  if (spec.bootCycles > 0) {
    cpu.runCycles(spec.bootCycles, false);
  }
  if (spec.keySteps.length > 0) {
    typeKeySequence(cpu, views, spec.keySteps);
  }
  if ((spec.postInputCycles ?? 0) > 0) {
    cpu.runCycles(spec.postInputCycles ?? 0, false);
  }

  const heldKey = spec.heldKey ?? 0;
  setLiveKey(views, heldKey);

  return {
    ram: new Int16Array(views.ram),
    regA: cpu.regA,
    regD: cpu.regD,
    regPc: cpu.regPc & 0x7fff,
    heldKey,
    spec,
  };
}

/**
 * Restores `snapshot` into an interpreter/JIT memory + CPU pair, zeroing transient counters.
 */
export function restoreLiveSnapshot(
  cpu: HackInterpreter,
  views: SharedMemoryViews,
  snapshot: LiveWorkloadSnapshot,
): void {
  views.ram.set(snapshot.ram);
  cpu.regA = snapshot.regA;
  cpu.regD = snapshot.regD;
  cpu.regPc = snapshot.regPc & 0x7fff;
  cpu.cycles = 0n;
  cpu.vramWrites = 0n;
  cpu.warningCount = 0;
  cpu.lastFault = null;
  setLiveKey(views, snapshot.heldKey);
}

/**
 * Executes `totalCycles` using `runner(budget)`, periodically restoring `snapshot` outside
 * the measured wall-clock timer whenever `snapshot.spec.activeWindowCycles` is configured.
 */
export function runActiveWorkloadCycles(
  runner: (budget: number) => StepRunResult,
  cpu: HackInterpreter,
  views: SharedMemoryViews,
  snapshot: LiveWorkloadSnapshot,
  totalCycles: number,
): { readonly cyclesExecuted: number; readonly elapsedMs: number } {
  const windowSize = snapshot.spec.activeWindowCycles;
  if (windowSize === null || windowSize <= 0 || totalCycles <= windowSize) {
    const t0 = performance.now();
    const res = runner(totalCycles);
    const elapsedMs = performance.now() - t0;
    return { cyclesExecuted: res.cyclesExecuted, elapsedMs };
  }

  let remaining = totalCycles;
  let executed = 0;
  let totalMs = 0;

  while (remaining > 0) {
    const slice = Math.min(remaining, windowSize);
    const t0 = performance.now();
    const res = runner(slice);
    totalMs += performance.now() - t0;
    executed += res.cyclesExecuted;
    remaining -= slice;
    if (res.fault !== null) {
      break;
    }
    if (remaining > 0) {
      restoreLiveSnapshot(cpu, views, snapshot);
    }
  }

  return { cyclesExecuted: executed, elapsedMs: totalMs };
}

/**
 * Steps `sampleSteps` single cycles from the current CPU state to measure PC diversity and
 * keyboard register (`@24576`) polling ratio, ensuring benchmarks measure genuine execution.
 */
export function sampleWorkloadActivity(
  cpu: HackInterpreter,
  instructions: Uint16Array,
  sampleSteps = 4000,
): WorkloadActivitySample {
  const pcs = new Set<number>();
  let minPc = Number.POSITIVE_INFINITY;
  let maxPc = 0;
  let kbdReads = 0;

  for (let i = 0; i < sampleSteps; i++) {
    const pc = cpu.regPc & 0x7fff;
    pcs.add(pc);
    if (pc < minPc) minPc = pc;
    if (pc > maxPc) maxPc = pc;

    const op = instructions[pc] ?? 0;
    if (
      (op & HACK_INSTR_C_BIT) !== 0 &&
      (op & HACK_INSTR_MEM_READ_BIT) !== 0 &&
      (cpu.regA & 0xffff) === HACK_KBD_ADDR
    ) {
      kbdReads++;
    }
    if (cpu.stepOne() !== null) {
      break;
    }
  }

  return {
    uniquePcs: pcs.size,
    minPc: Number.isFinite(minPc) ? minPc : 0,
    maxPc,
    kbdReads,
    sampleSteps,
  };
}
