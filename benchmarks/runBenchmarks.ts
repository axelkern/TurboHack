/**
 * Purpose: Headless CLI benchmark runner comparing M1 Reference Interpreter vs M3 JS-JIT
 * sustained clock rates (MHz), speedup, active workload diversity, and compiled ROM coverage
 * across built-in demos and any local ROMs discovered under `roms/`, with optional `--isolated`
 * per-ROM subprocess isolation to eliminate cross-ROM V8 callsite/code-cache aging.
 * Public API: BenchCliOptions, BenchResult, parseBenchArgs(), formatBenchRow().
 * Usage: `npm run bench` or `npm run bench:isolated`
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { JsJitRuntime } from '../src/compiler/js/jsRuntime.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
  type SharedMemoryViews,
} from '../src/engine/memory/memoryLayout.js';
import { HostClockProbe } from '../src/engine/runtime/hostClockProbe.js';
import { assembleHackAsm } from '../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../src/platforms/hack/interpreter.js';
import { parseHackBinary } from '../src/platforms/hack/loader.js';
import { BUILTIN_DEMOS } from '../src/platforms/hack/samples/index.js';
import {
  prepareLiveSnapshot,
  restoreLiveSnapshot,
  runActiveWorkloadCycles,
  sampleWorkloadActivity,
} from './romWorkloads.js';

interface BenchTarget {
  readonly name: string;
  readonly instructions: Uint16Array;
}

/** Parsed CLI flags controlling isolation, target filtering, and JSON output. */
export interface BenchCliOptions {
  readonly isolated: boolean;
  readonly target: string | null;
  readonly filter: string | null;
  readonly json: boolean;
}

/** Measured benchmark row for a single ROM workload. */
export interface BenchResult {
  readonly name: string;
  readonly workload: string;
  readonly interpMhz: number;
  readonly jitMhz: number;
  readonly speedup: number;
  readonly uniquePcs: number;
  readonly compiledPct: number;
  readonly estHostGhz?: number;
  readonly hostCyclesPerGuest?: number;
  readonly hostClockLowConfidence?: boolean;
  readonly warn?: string;
}

const INTERP_WARMUP = 2_000_000;
const INTERP_MEASURE = 20_000_000;
const JIT_WARMUP = 2_000_000;
const JIT_STEADY_WARMUP = 200_000_000;
const JIT_MEASURE = 200_000_000;

/**
 * Parses CLI flags (`--isolated`/`-i`, `--target`, `--filter`, `--json`) for the benchmark runner.
 */
export function parseBenchArgs(argv: readonly string[]): BenchCliOptions {
  let isolated = false;
  let target: string | null = null;
  let filter: string | null = null;
  let json = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === undefined) continue;
    if (arg === '--isolated' || arg === '-i') {
      isolated = true;
    } else if (arg === '--json') {
      json = true;
    } else if (arg.startsWith('--target=')) {
      const val = arg.slice('--target='.length);
      if (val.length > 0) target = val;
    } else if (arg === '--target') {
      const next = argv[++i];
      if (next !== undefined && next.length > 0) target = next;
    } else if (arg.startsWith('--filter=')) {
      const val = arg.slice('--filter='.length);
      if (val.length > 0) filter = val;
    } else if (arg === '--filter') {
      const next = argv[++i];
      if (next !== undefined && next.length > 0) filter = next;
    }
  }

  return { isolated, target, filter, json };
}

/**
 * Formats a `BenchResult` into an aligned human-readable summary table row.
 */
export function formatBenchRow(res: BenchResult): string {
  const hostSuffix = res.hostClockLowConfidence ? '?' : '';
  const hostText =
    res.estHostGhz !== undefined && res.estHostGhz > 0
      ? `~${res.estHostGhz.toFixed(2)}GHz${hostSuffix}`
      : '—';
  const hostGuestText =
    res.hostCyclesPerGuest !== undefined && res.hostCyclesPerGuest > 0
      ? res.hostCyclesPerGuest < 10
        ? `~${res.hostCyclesPerGuest.toFixed(2)}cyc`
        : res.hostCyclesPerGuest < 100
          ? `~${res.hostCyclesPerGuest.toFixed(1)}cyc`
          : `~${Math.round(res.hostCyclesPerGuest)}cyc`
      : '—';
  return (
    `${res.name.padEnd(30)} | ${res.workload.padEnd(28)} | ` +
    `${res.interpMhz.toFixed(1).padStart(6)} MHz | ` +
    `${res.jitMhz.toFixed(1).padStart(6)} MHz | ` +
    `${(res.speedup.toFixed(2) + 'x').padStart(8)} | ` +
    String(res.uniquePcs).padStart(5) +
    ' | ' +
    (String(res.compiledPct) + '%').padStart(8) +
    ' | ' +
    hostText.padStart(10) +
    ' | ' +
    hostGuestText.padStart(9)
  );
}

function collectTargets(): BenchTarget[] {
  const targets: BenchTarget[] = [];

  for (const demo of BUILTIN_DEMOS) {
    if (demo.id === 'kbd-sketch') continue;
    const rom = assembleHackAsm(demo.source, `${demo.id}.asm`);
    targets.push({ name: `builtin:${demo.id}`, instructions: rom.instructions });
  }

  const romsDir = path.resolve(process.cwd(), 'roms');
  if (fs.existsSync(romsDir)) {
    for (const file of fs.readdirSync(romsDir).sort()) {
      if (file === 'TestDiagnostics.hack' || file === 'TestHwAluAuto.hack') continue;
      const full = path.join(romsDir, file);
      if (file.endsWith('.asm')) {
        const rom = assembleHackAsm(fs.readFileSync(full, 'utf8'), file);
        targets.push({ name: `local:${file}`, instructions: rom.instructions });
        if (file === 'HackBasic.asm') {
          targets.push({ name: 'local:HackBasic.asm#print', instructions: rom.instructions });
        }
      } else if (file.endsWith('.hack')) {
        const rom = parseHackBinary(fs.readFileSync(full, 'utf8'), file);
        targets.push({ name: `local:${file}`, instructions: rom.instructions });
      }
    }
  }

  return targets;
}

function runSingleTarget(
  target: BenchTarget,
  views: SharedMemoryViews,
  cpu: HackInterpreter,
  jit: JsJitRuntime,
  hostClockProbe: HostClockProbe,
): BenchResult {
  const snapshot = prepareLiveSnapshot(target.instructions, target.name);

  // 1. Interpreter benchmark inside active workload window
  cpu.loadRom(target.instructions);
  restoreLiveSnapshot(cpu, views, snapshot);
  runActiveWorkloadCycles((b) => cpu.runCycles(b, false), cpu, views, snapshot, INTERP_WARMUP);
  restoreLiveSnapshot(cpu, views, snapshot);
  const interpRun = runActiveWorkloadCycles(
    (b) => cpu.runCycles(b, false),
    cpu,
    views,
    snapshot,
    INTERP_MEASURE,
  );
  const interpMhz = interpRun.cyclesExecuted / (interpRun.elapsedMs / 1000) / 1_000_000;

  // 2. JS-JIT benchmark (active warmup + background compile + steady-state warmup + measured run)
  cpu.loadRom(target.instructions);
  jit.onRomLoaded(target.instructions.length);
  restoreLiveSnapshot(cpu, views, snapshot);
  runActiveWorkloadCycles((b) => jit.runCycles(b, false), cpu, views, snapshot, JIT_WARMUP);
  while (jit.compileBackgroundBatch(64) > 0) {
    // Drain priority queue so JIT benchmark measures steady-state compiled throughput.
  }
  restoreLiveSnapshot(cpu, views, snapshot);
  runActiveWorkloadCycles((b) => jit.runCycles(b, false), cpu, views, snapshot, JIT_STEADY_WARMUP);

  restoreLiveSnapshot(cpu, views, snapshot);
  const jitRun = runActiveWorkloadCycles(
    (b) => jit.runCycles(b, false),
    cpu,
    views,
    snapshot,
    JIT_MEASURE,
  );
  const jitMhz = jitRun.cyclesExecuted / (jitRun.elapsedMs / 1000) / 1_000_000;
  const hostSample = hostClockProbe.sampleMedian(3);
  const estHostGhz =
    hostSample !== null ? Number((hostSample.estHostHz / 1e9).toFixed(3)) : undefined;
  const hostCyclesPerGuest =
    hostSample !== null && jitMhz > 0
      ? Number((hostSample.estHostHz / 1e6 / jitMhz).toFixed(3))
      : undefined;
  const hostClockLowConfidence = hostSample?.lowConfidence === true ? true : undefined;
  const speedup = interpMhz > 0 ? jitMhz / interpMhz : 0;
  const compiledPct =
    target.instructions.length > 0
      ? Math.round((jit.getCompiledWordCount() * 100) / target.instructions.length)
      : 0;

  const activity = sampleWorkloadActivity(cpu, target.instructions, 4000);
  const minUnique = snapshot.spec.minUniquePcs ?? 4;
  const warn =
    activity.uniquePcs < minUnique || activity.kbdReads > activity.sampleSteps * 0.05
      ? `  [WARN] ${target.name} may have stalled or polled keyboard (uPC=${activity.uniquePcs}, kbdReads=${activity.kbdReads}/${activity.sampleSteps}, range=${activity.minPc}..${activity.maxPc})`
      : undefined;

  return {
    name: target.name,
    workload: snapshot.spec.name,
    interpMhz,
    jitMhz,
    speedup,
    uniquePcs: activity.uniquePcs,
    compiledPct,
    ...(estHostGhz !== undefined ? { estHostGhz } : {}),
    ...(hostCyclesPerGuest !== undefined ? { hostCyclesPerGuest } : {}),
    ...(hostClockLowConfidence !== undefined ? { hostClockLowConfidence } : {}),
    ...(warn !== undefined ? { warn } : {}),
  };
}

function printTableHeader(isolated: boolean): void {
  const modeSuffix = isolated ? ', Isolated per-ROM V8 processes' : '';
  console.info(
    `TurboHack Benchmark (Real-Life Active Workloads${modeSuffix}): Interpreter (${(INTERP_MEASURE / 1e6).toFixed(0)}M cyc) vs JS-JIT (${(JIT_MEASURE / 1e6).toFixed(0)}M cyc)`,
  );
  console.info(
    '-----------------------------------------------------------------------------------------------------------------------------------------------',
  );
  console.info(
    `${'ROM'.padEnd(30)} | ${'Workload'.padEnd(28)} | ${'Interp'.padStart(10)} | ${'JS-JIT'.padStart(10)} | ${'Speedup'.padStart(8)} | ${'uPC'.padStart(5)} | ${'Compiled'.padStart(8)} | ${'Host'.padStart(10)} | ${'Host/G'.padStart(9)}`,
  );
  console.info(
    '-----------------------------------------------------------------------------------------------------------------------------------------------',
  );
}

function emitResult(res: BenchResult, json: boolean): void {
  if (json) {
    console.info(JSON.stringify(res));
    return;
  }
  console.info(formatBenchRow(res));
  if (res.warn !== undefined) {
    console.warn(res.warn);
  }
}

function main(): void {
  const options = parseBenchArgs(process.argv.slice(2));
  const allTargets = collectTargets();
  const filterLower = options.filter?.toLowerCase() ?? null;
  const targets = allTargets.filter((t) => {
    if (options.target !== null && t.name !== options.target) return false;
    if (filterLower !== null && !t.name.toLowerCase().includes(filterLower)) return false;
    return true;
  });

  if (!options.json) {
    printTableHeader(options.isolated);
  }

  if (options.isolated && options.target === null) {
    const scriptPath = fileURLToPath(import.meta.url);
    for (const target of targets) {
      const stdout = execFileSync(
        process.execPath,
        [...process.execArgv, scriptPath, '--target', target.name, '--json'],
        { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] },
      );
      const lastLine = stdout.trim().split('\n').pop();
      if (!lastLine) {
        throw new Error(`Isolated benchmark produced no JSON output for ${target.name}`);
      }
      const res = JSON.parse(lastLine) as BenchResult;
      emitResult(res, options.json);
    }
    return;
  }

  const alloc = createSharedMemory(true);
  const views = attachMemoryViews(alloc.buffer, alloc.isShared);
  views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
  const cpu = new HackInterpreter(views);
  const jit = new JsJitRuntime(views, cpu);
  const hostClockProbe = new HostClockProbe();

  for (const target of targets) {
    const res = runSingleTarget(target, views, cpu, jit, hostClockProbe);
    emitResult(res, options.json);
  }
}

const isDirectEntry =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectEntry) {
  main();
}
