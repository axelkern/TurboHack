/**
 * Purpose: CLI tool to inspect and dump TurboHack compiled WebAssembly (WAT), compiled JavaScript,
 * disassembled Hack ASM, raw/optimized SSA IR, and Structured Control IR for any built-in or
 * file-based ROM.
 * Public API: Executed via `npm run dump-jit -- <rom> [options]`.
 * Usage: `npm run dump-jit -- builtin:alu-bench --stage=wat --comments`
 */

import fs from 'node:fs';
import path from 'node:path';
import { analyzeRom } from '../src/compiler/analyzer/staticAnalyzer.js';
import {
  exportRegionsBundleJs,
  exportRegionsBundleWat,
  inspectRegion,
  type RegionInspection,
} from '../src/compiler/regionInspector.js';
import { makeCompileProfile } from '../src/compiler/profile.js';
import {
  IllegalAccessMode,
  type IllegalAccessModeValue,
} from '../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../src/platforms/hack/assembler.js';
import { parseHackBinary, type HackRomImage } from '../src/platforms/hack/loader.js';
import { buildRomSymbolTable } from '../src/platforms/hack/symbols.js';
import { BUILTIN_DEMOS, getBuiltinDemo } from '../src/platforms/hack/samples/index.js';

type DumpStage = 'asm' | 'raw-ir' | 'opt-ir' | 'structured' | 'js' | 'wat' | 'all';

interface CliArgs {
  readonly romSpec: string;
  readonly pc: number | null;
  readonly stage: DumpStage;
  readonly comments: boolean;
  readonly illegalAccessMode: IllegalAccessModeValue;
  readonly hardwareAlu: boolean;
  readonly countVramWrites: boolean;
  readonly speculativeGuards: boolean;
  readonly allowHighBitJump: boolean;
  readonly outFile: string | null;
}

function printUsage(): void {
  const demoIds = BUILTIN_DEMOS.map((d) => `builtin:${d.id}`).join(', ');
  console.info(`Usage: npm run dump-jit -- <rom-path | builtin:<id>> [options]

Built-in demos: ${demoIds}

Options:
  --pc <num>         Inspect single region starting at decimal or 0x hex PC
  --stage <stage>    asm | raw-ir | opt-ir | structured | js | wat | all (default: js)
  --comments         Include inline block/PC/label/memory comments in JS & WAT
  --mode <mode>      ignore | warn | stop (default: ignore)
  --hw-alu           Enable 64-pattern hardware-compatible ALU profile
  --vram-count       Enable VRAM write telemetry instrumentation
  --no-guards          Disable speculative JIT guards (pointer ranges & threaded-PC)
  --allow-high-bit-jump Allow bit-15 jump addresses (A > 32767) in warn/stop modes
  --out <path>         Write output to file instead of stdout
  -h, --help         Show this help text`);
}

function parseCliArgs(argv: readonly string[]): CliArgs {
  let romSpec: string | null = null;
  let pc: number | null = null;
  let stage: DumpStage = 'js';
  let comments = false;
  let illegalAccessMode: IllegalAccessModeValue = IllegalAccessMode.IGNORE;
  let hardwareAlu = false;
  let countVramWrites = false;
  let speculativeGuards = true;
  let allowHighBitJump = false;
  let outFile: string | null = null;

  const normalizedArgv: string[] = [];
  for (const raw of argv) {
    const eqIdx = raw.startsWith('--') ? raw.indexOf('=') : -1;
    if (eqIdx > 2) {
      normalizedArgv.push(raw.slice(0, eqIdx), raw.slice(eqIdx + 1));
    } else {
      normalizedArgv.push(raw);
    }
  }

  for (let i = 0; i < normalizedArgv.length; i++) {
    const arg = normalizedArgv[i];
    if (!arg) continue;
    if (arg === '-h' || arg === '--help') {
      printUsage();
      process.exit(0);
    }
    if (arg === '--pc') {
      const val = normalizedArgv[++i];
      if (!val) throw new Error('Missing value for --pc');
      const parsed =
        val.startsWith('0x') || val.startsWith('0X')
          ? Number.parseInt(val.slice(2), 16)
          : Number.parseInt(val, 10);
      if (!Number.isFinite(parsed) || parsed < 0 || parsed >= 32768) {
        throw new Error(`Invalid PC "${val}"`);
      }
      pc = parsed;
      continue;
    }
    if (arg === '--stage') {
      const val = normalizedArgv[++i];
      if (
        val !== 'asm' &&
        val !== 'raw-ir' &&
        val !== 'opt-ir' &&
        val !== 'structured' &&
        val !== 'js' &&
        val !== 'wat' &&
        val !== 'all'
      ) {
        throw new Error(`Invalid --stage "${val ?? ''}"`);
      }
      stage = val;
      continue;
    }
    if (arg === '--comments') {
      comments = true;
      continue;
    }
    if (arg === '--mode') {
      const val = normalizedArgv[++i];
      if (val === 'ignore') illegalAccessMode = IllegalAccessMode.IGNORE;
      else if (val === 'warn') illegalAccessMode = IllegalAccessMode.WARN;
      else if (val === 'stop') illegalAccessMode = IllegalAccessMode.STOP;
      else throw new Error(`Invalid --mode "${val ?? ''}"`);
      continue;
    }
    if (arg === '--hw-alu') {
      hardwareAlu = true;
      continue;
    }
    if (arg === '--vram-count') {
      countVramWrites = true;
      continue;
    }
    if (arg === '--no-guards') {
      speculativeGuards = false;
      continue;
    }
    if (arg === '--allow-high-bit-jump') {
      allowHighBitJump = true;
      continue;
    }
    if (arg === '--out') {
      const val = normalizedArgv[++i];
      if (!val) throw new Error('Missing path for --out');
      outFile = val;
      continue;
    }
    if (arg.startsWith('-')) {
      throw new Error(`Unknown option: ${arg}`);
    }
    if (romSpec !== null) {
      throw new Error(`Unexpected extra positional argument: ${arg}`);
    }
    romSpec = arg;
  }

  if (!romSpec) {
    printUsage();
    throw new Error('Missing required ROM path or builtin:<id>');
  }

  return {
    romSpec,
    pc,
    stage,
    comments,
    illegalAccessMode,
    hardwareAlu,
    countVramWrites,
    speculativeGuards,
    allowHighBitJump,
    outFile,
  };
}

function loadTargetRom(spec: string): HackRomImage {
  if (spec.startsWith('builtin:')) {
    const id = spec.slice('builtin:'.length);
    const demo = getBuiltinDemo(id);
    if (demo.id !== id) {
      const valid = BUILTIN_DEMOS.map((d) => d.id).join(', ');
      throw new Error(`Unknown built-in demo "${id}". Available: ${valid}`);
    }
    return assembleHackAsm(demo.source, `${demo.id}.asm`);
  }

  const fullPath = path.resolve(process.cwd(), spec);
  if (!fs.existsSync(fullPath)) {
    throw new Error(`ROM file not found: ${fullPath}`);
  }
  const text = fs.readFileSync(fullPath, 'utf8');
  const baseName = path.basename(fullPath);
  return baseName.toLowerCase().endsWith('.hack')
    ? parseHackBinary(text, baseName)
    : assembleHackAsm(text, baseName);
}

function formatSingleInspection(item: RegionInspection, stage: DumpStage): string {
  const lbl = item.label ? ` (${item.label})` : '';
  const summary = `=== Region PC ${item.entryPc}${lbl} | blocks=${item.blockCount} instrs=${item.instrCount} ir=${item.rawOpCount}->${item.optimizedOpCount} wasm=${item.wasmByteLength}B loop=${item.isLoop} dynamic=${item.isDynamicMidBlock} ===`;
  if (stage === 'wat') return `;; ${summary}\n${item.watSource}`;

  const header = `// ${summary}`;
  if (stage === 'asm') return `${header}\n${item.hackAsm}`;
  if (stage === 'raw-ir') return `${header}\n${item.rawIr}`;
  if (stage === 'opt-ir') return `${header}\n${item.optimizedIr}`;
  if (stage === 'structured') return `${header}\n${item.structuredIr}`;
  if (stage === 'js') return `${header}\n${item.jsSource}`;

  return [
    header,
    '',
    '--- [1. Hack ASM] ---',
    item.hackAsm,
    '',
    '--- [2. Raw SSA IR] ---',
    item.rawIr,
    '',
    '--- [3. Optimized SSA IR] ---',
    item.optimizedIr,
    '',
    '--- [4. Structured Control IR] ---',
    item.structuredIr,
    '',
    '--- [5. Generated JavaScript] ---',
    item.jsSource,
    '',
    '--- [6. Generated WebAssembly (WAT)] ---',
    item.watSource,
  ].join('\n');
}

function main(): void {
  const args = parseCliArgs(process.argv.slice(2));
  const rom = loadTargetRom(args.romSpec);
  const symbols = buildRomSymbolTable(rom);
  const analysis = analyzeRom(rom.instructions, rom.instructions.length);
  const profile = makeCompileProfile(
    args.illegalAccessMode,
    args.countVramWrites,
    args.hardwareAlu,
    false,
    args.speculativeGuards,
    args.allowHighBitJump,
  );

  const entryPcs =
    args.pc !== null
      ? [args.pc]
      : analysis.priorityEntryPcs.filter((p) => p < rom.instructions.length);

  const inspectOpts = {
    includeComments: args.comments,
    labelByPc: symbols.labelByPc,
    aSymbolByPc: symbols.aSymbolByPc,
    ramCommentByAddr: symbols.ramCommentByAddr,
  };
  const inspections = entryPcs.map((entryPc) =>
    inspectRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      entryPc,
      profile,
      inspectOpts,
    ),
  );

  const output =
    args.stage === 'js' && args.pc === null
      ? exportRegionsBundleJs(rom.name, profile, inspections)
      : args.stage === 'wat' && args.pc === null
        ? exportRegionsBundleWat(rom.name, profile, inspections, inspectOpts)
        : inspections.map((item) => formatSingleInspection(item, args.stage)).join('\n\n');

  if (args.outFile) {
    const outPath = path.resolve(process.cwd(), args.outFile);
    fs.writeFileSync(outPath, output, 'utf8');
    console.info(`Wrote ${inspections.length} region(s) to ${outPath}`);
  } else {
    console.info(output);
  }
}

main();
