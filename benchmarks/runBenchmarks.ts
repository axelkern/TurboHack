/**
 * Purpose: Headless CLI benchmark runner comparing Reference Interpreter vs JS-JIT vs WASM-JIT
 * sustained clock rates (MHz), speedup, WASM/JS ratio, active workload diversity, and compiled
 * ROM coverage across built-in demos and local ROMs under `roms/`, with optional `--isolated`
 * per-ROM subprocess isolation to eliminate cross-ROM V8 callsite/code-cache aging.
 * Public API: BenchEngineMode, BenchCliOptions, BenchResult, parseBenchArgs(), formatBenchRow().
 * Usage: `npm run bench`, `npm run bench -- --engine=wasm`, or `npm run bench:isolated`
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { JsJitRuntime } from '../src/compiler/js/jsRuntime.js';
import { isWasmJitSupported } from '../src/compiler/wasm/wasmEncoder.js';
import { WasmJitRuntime } from '../src/compiler/wasm/wasmRuntime.js';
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

/** Which JIT engines to benchmark alongside the Interpreter baseline. */
export type BenchEngineMode = 'all' | 'js' | 'wasm';

/** Parsed CLI flags controlling isolation, engine selection, target filtering, and JSON output. */
export interface BenchCliOptions {
  readonly isolated: boolean;
  readonly engine: BenchEngineMode;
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
  readonly wasmMhz?: number;
  readonly wasmVsJs?: number;
  readonly wasmCompiledPct?: number;
  readonly estHostGhz?: number;
  readonly hostCyclesPerGuest?: number;
  readonly wasmHostCyclesPerGuest?: number;
  readonly hostClockLowConfidence?: boolean;
  readonly warn?: string;
}

const INTERP_WARMUP = 2_000_000;
const INTERP_MEASURE = 20_000_000;
const JIT_WARMUP = 2_000_000;
const JIT_STEADY_WARMUP = 200_000_000;
const JIT_MEASURE = 200_000_000;

function parseEngineMode(raw: string | undefined): BenchEngineMode {
  if (raw === 'js' || raw === 'wasm' || raw === 'all') {
    return raw;
  }
  throw new Error(`Invalid --engine value "${raw ?? ''}" (expected all, js, or wasm)`);
}

/**
 * Parses CLI flags (`--isolated`/`-i`, `--engine`, `--target`, `--filter`, `--json`) for the benchmark runner.
 */
export function parseBenchArgs(argv: readonly string[]): BenchCliOptions {
  let isolated = false;
  let engine: BenchEngineMode = 'all';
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
    } else if (arg.startsWith('--engine=')) {
      engine = parseEngineMode(arg.slice('--engine='.length));
    } else if (arg === '--engine') {
      engine = parseEngineMode(argv[++i]);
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

  return { isolated, engine, target, filter, json };
}

function formatHostGuest(val: number | undefined): string {
  if (val === undefined || val <= 0) return '—';
  if (val < 10) return `~${val.toFixed(2)}cyc`;
  if (val < 100) return `~${val.toFixed(1)}cyc`;
  return `~${Math.round(val)}cyc`;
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
  const jsText = res.jitMhz > 0 ? `${res.jitMhz.toFixed(1)} MHz` : '—';
  const wasmText =
    res.wasmMhz !== undefined && res.wasmMhz > 0 ? `${res.wasmMhz.toFixed(1)} MHz` : '—';
  const ratioText =
    res.wasmVsJs !== undefined && res.wasmVsJs > 0 ? `${res.wasmVsJs.toFixed(2)}x` : '—';
  const compPct = res.jitMhz > 0 ? res.compiledPct : (res.wasmCompiledPct ?? res.compiledPct);
  return (
    `${res.name.padEnd(30)} | ${res.workload.padEnd(28)} | ` +
    `${res.interpMhz.toFixed(1).padStart(6)} MHz | ` +
    `${jsText.padStart(10)} | ` +
    `${wasmText.padStart(10)} | ` +
    `${ratioText.padStart(7)} | ` +
    String(res.uniquePcs).padStart(5) +
    ' | ' +
    (String(compPct) + '%').padStart(8) +
    ' | ' +
    hostText.padStart(10) +
    ' | ' +
    formatHostGuest(res.hostCyclesPerGuest).padStart(9) +
    ' | ' +
    formatHostGuest(res.wasmHostCyclesPerGuest).padStart(9)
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
  wasmJit: WasmJitRuntime | null,
  hostClockProbe: HostClockProbe,
  engine: BenchEngineMode,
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
  let jitMhz = 0;
  let compiledPct = 0;
  if (engine === 'all' || engine === 'js') {
    cpu.loadRom(target.instructions);
    jit.onRomLoaded(target.instructions.length);
    restoreLiveSnapshot(cpu, views, snapshot);
    runActiveWorkloadCycles((b) => jit.runCycles(b, false), cpu, views, snapshot, JIT_WARMUP);
    while (jit.compileBackgroundBatch(64) > 0) {
      // Drain priority queue so JIT benchmark measures steady-state compiled throughput.
    }
    restoreLiveSnapshot(cpu, views, snapshot);
    runActiveWorkloadCycles(
      (b) => jit.runCycles(b, false),
      cpu,
      views,
      snapshot,
      JIT_STEADY_WARMUP,
    );

    restoreLiveSnapshot(cpu, views, snapshot);
    const jitRun = runActiveWorkloadCycles(
      (b) => jit.runCycles(b, false),
      cpu,
      views,
      snapshot,
      JIT_MEASURE,
    );
    jitMhz = jitRun.cyclesExecuted / (jitRun.elapsedMs / 1000) / 1_000_000;
    compiledPct =
      target.instructions.length > 0
        ? Math.round((jit.getCompiledWordCount() * 100) / target.instructions.length)
        : 0;
  }

  // 3. WASM-JIT benchmark (identical warmup & snapshot)
  let wasmMhz: number | undefined;
  let wasmCompiledPct: number | undefined;
  if ((engine === 'all' || engine === 'wasm') && wasmJit !== null) {
    cpu.loadRom(target.instructions);
    wasmJit.onRomLoaded(target.instructions.length);
    restoreLiveSnapshot(cpu, views, snapshot);
    runActiveWorkloadCycles((b) => wasmJit.runCycles(b, false), cpu, views, snapshot, JIT_WARMUP);
    while (wasmJit.compileBackgroundBatch(64) > 0) {
      // Drain priority queue in 64-region batched WASM modules.
    }
    restoreLiveSnapshot(cpu, views, snapshot);
    runActiveWorkloadCycles(
      (b) => wasmJit.runCycles(b, false),
      cpu,
      views,
      snapshot,
      JIT_STEADY_WARMUP,
    );

    restoreLiveSnapshot(cpu, views, snapshot);
    const wasmRun = runActiveWorkloadCycles(
      (b) => wasmJit.runCycles(b, false),
      cpu,
      views,
      snapshot,
      JIT_MEASURE,
    );
    wasmMhz = wasmRun.cyclesExecuted / (wasmRun.elapsedMs / 1000) / 1_000_000;
    wasmCompiledPct =
      target.instructions.length > 0
        ? Math.round((wasmJit.getCompiledWordCount() * 100) / target.instructions.length)
        : 0;
  }

  const hostSample = hostClockProbe.sampleMedian(3);
  const estHostGhz =
    hostSample !== null ? Number((hostSample.estHostHz / 1e9).toFixed(3)) : undefined;
  const hostCyclesPerGuest =
    hostSample !== null && jitMhz > 0
      ? Number((hostSample.estHostHz / 1e6 / jitMhz).toFixed(3))
      : undefined;
  const wasmHostCyclesPerGuest =
    hostSample !== null && wasmMhz !== undefined && wasmMhz > 0
      ? Number((hostSample.estHostHz / 1e6 / wasmMhz).toFixed(3))
      : undefined;
  const hostClockLowConfidence = hostSample?.lowConfidence === true ? true : undefined;
  const primaryMhz = jitMhz > 0 ? jitMhz : (wasmMhz ?? 0);
  const speedup = interpMhz > 0 ? primaryMhz / interpMhz : 0;
  const wasmVsJs = jitMhz > 0 && wasmMhz !== undefined ? wasmMhz / jitMhz : undefined;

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
    ...(wasmMhz !== undefined ? { wasmMhz } : {}),
    ...(wasmVsJs !== undefined ? { wasmVsJs } : {}),
    ...(wasmCompiledPct !== undefined ? { wasmCompiledPct } : {}),
    ...(estHostGhz !== undefined ? { estHostGhz } : {}),
    ...(hostCyclesPerGuest !== undefined ? { hostCyclesPerGuest } : {}),
    ...(wasmHostCyclesPerGuest !== undefined ? { wasmHostCyclesPerGuest } : {}),
    ...(hostClockLowConfidence !== undefined ? { hostClockLowConfidence } : {}),
    ...(warn !== undefined ? { warn } : {}),
  };
}

function printTableHeader(isolated: boolean): void {
  const modeSuffix = isolated ? ', Isolated per-ROM V8 processes' : '';
  console.info(
    `TurboHack Benchmark (Real-Life Active Workloads${modeSuffix}): Interpreter (${(INTERP_MEASURE / 1e6).toFixed(0)}M cyc) vs JS-JIT vs WASM-JIT (${(JIT_MEASURE / 1e6).toFixed(0)}M cyc)`,
  );
  console.info(
    '------------------------------------------------------------------------------------------------------------------------------------------------------------------------',
  );
  console.info(
    `${'ROM'.padEnd(30)} | ${'Workload'.padEnd(28)} | ${'Interp'.padStart(10)} | ${'JS-JIT'.padStart(10)} | ${'WASM-JIT'.padStart(10)} | ${'WASM/JS'.padStart(7)} | ${'uPC'.padStart(5)} | ${'Compiled'.padStart(8)} | ${'Host'.padStart(10)} | ${'JS H/G'.padStart(9)} | ${'Wasm H/G'.padStart(9)}`,
  );
  console.info(
    '------------------------------------------------------------------------------------------------------------------------------------------------------------------------',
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
        [
          ...process.execArgv,
          scriptPath,
          '--target',
          target.name,
          '--engine',
          options.engine,
          '--json',
        ],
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
  const wasmJit =
    alloc.wasmMemory && isWasmJitSupported()
      ? new WasmJitRuntime(views, cpu, alloc.wasmMemory)
      : null;
  const hostClockProbe = new HostClockProbe();

  for (const target of targets) {
    const res = runSingleTarget(target, views, cpu, jit, wasmJit, hostClockProbe, options.engine);
    emitResult(res, options.json);
  }
}

const isDirectEntry =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectEntry) {
  main();
}
