/**
 * Purpose: Zero-overhead pure compiler inspection and JS export utilities shared between the
 * docked Web UI Inspector and the CLI dump tool (`npm run dump-jit`).
 * Public API: ExitTargetInfo, InspectRegionOptions, RegionInspection, formatHackAsmForPlan(),
 * formatIrRegion(), formatStructuredRegion(), inspectRegion(), exportRegionsBundleJs(),
 * exportRegionsBundleWat().
 * Usage: const info = inspectRegion(rom, len, analysis, entryPc, profile, { includeComments: true });
 */

import { IllegalAccessMode } from '../engine/memory/memoryLayout.js';
import { disassemble } from '../platforms/hack/isa.js';
import { resolveFallbackJumpSymbolAtPc } from '../platforms/hack/symbols.js';
import { type RegionPlan, type RomStaticAnalysis } from './analyzer/staticAnalyzer.js';
import type { ExitTarget, IrOp, IrRegion, IrTerm, PcRange } from './ir/ssaIr.js';
import { emitJsRegion } from './js/jsEmitter.js';
import { compileRegion } from './pipeline.js';
import type { CompileProfile } from './profile.js';
import type { StructuredNode, StructuredRegion } from './structurer/structuredIr.js';
import { disassembleWasmToWat } from './wasm/wasmDisassembler.js';
import { emitWasmRegionBatch, type WasmRegionBatchItem } from './wasm/wasmEmitter.js';
import { detectWasmCapabilities } from './wasm/wasmEncoder.js';

/** Direct exit target reachable from an inspected region. */
export interface ExitTargetInfo {
  readonly pc: number;
  readonly label: string | null;
}

/** Formatting and annotation options for `inspectRegion()`. */
export interface InspectRegionOptions {
  readonly includeComments?: boolean;
  readonly labelByPc?: ReadonlyMap<number, string>;
  readonly aSymbolByPc?: ReadonlyMap<number, string>;
  readonly ramCommentByAddr?: ReadonlyMap<number, string>;
  readonly useTailCalls?: boolean;
}

/** Complete multi-stage compiler inspection payload for one compiled region. */
export interface RegionInspection {
  readonly entryPc: number;
  readonly label: string | null;
  readonly isLoop: boolean;
  readonly isDynamicMidBlock: boolean;
  readonly blockCount: number;
  readonly instrCount: number;
  readonly rawOpCount: number;
  readonly optimizedOpCount: number;
  readonly coveredPcs: readonly number[];
  readonly exitTargets: readonly ExitTargetInfo[];
  readonly structured: StructuredRegion;
  readonly hackAsm: string;
  readonly rawIr: string;
  readonly optimizedIr: string;
  readonly structuredIr: string;
  readonly jsSource: string;
  readonly watSource: string;
  readonly wasmByteLength: number;
}

function formatExitTarget(target: ExitTarget): string {
  return target.kind === 'Direct' ? `Direct(${target.nextPc})` : `Indirect(v${target.targetVal})`;
}

function formatIrOp(op: IrOp): string {
  switch (op.kind) {
    case 'Const16':
      return `v${op.dst} = Const16(${op.value})`;
    case 'GetLocal':
      return `v${op.dst} = GetLocal(${op.slot === 0 ? 'A' : 'D'})`;
    case 'GetGuardBase':
      return `v${op.dst} = GetGuardBase(RAM[${op.ramAddr}])`;
    case 'GetPromoted':
      return `v${op.dst} = GetPromoted(m${op.slot})`;
    case 'SetLocal':
      return `SetLocal(${op.slot === 0 ? 'A' : 'D'}, v${op.val})`;
    case 'SetPromoted':
      return `SetPromoted(m${op.slot}, v${op.val})`;
    case 'AluUnary':
      return `v${op.dst} = ${op.op}(v${op.src})${op.noWrap16 ? ' [noWrap16]' : ''}`;
    case 'AluBinary':
      return `v${op.dst} = ${op.op}(v${op.lhs}, v${op.rhs})${op.noWrap16 ? ' [noWrap16]' : ''}`;
    case 'LoadRam': {
      const addrDesc = op.constAddr !== null ? `${op.regionTag}[${op.constAddr}]` : op.regionTag;
      const safeTag = op.vramGuardSafe ? ', vramSafe' : '';
      return `v${op.dst} = LoadRam(addr=v${op.addr}, ${addrDesc}, ${op.effect}${safeTag})`;
    }
    case 'StoreRam': {
      const addrDesc = op.constAddr !== null ? `${op.regionTag}[${op.constAddr}]` : op.regionTag;
      const safeTag = op.vramGuardSafe ? ', vramSafe' : '';
      return `StoreRam(addr=v${op.addr}, val=v${op.val}, ${addrDesc}, ${op.effect}${safeTag})`;
    }
    case 'AddCycles':
      return `AddCycles(${op.count})`;
    case 'IllegalOpcode':
      return `v${op.dst} = IllegalOpcode(0x${op.opcode.toString(16).padStart(4, '0')}, pc=${op.fault.pc})`;
    case 'CheckJumpTarget': {
      const targetDesc =
        op.constTarget !== null ? `const ${op.constTarget & 0xffff}` : `v${op.target}`;
      const condDesc =
        op.condVal !== undefined && op.cond !== undefined ? ` if v${op.condVal} ${op.cond}` : '';
      return `CheckJumpTarget(${targetDesc}${condDesc}, pc=${op.warnPc})`;
    }
  }
}

function formatIrTerm(term: IrTerm): string {
  switch (term.kind) {
    case 'Jump':
      return `Jump(B${term.targetBlock})`;
    case 'Branch':
      return `Branch(v${term.condVal} ${term.cond} ? B${term.trueBlock} : B${term.falseBlock})`;
    case 'Exit':
      return `Exit(${formatExitTarget(term.target)})`;
    case 'ExitCond':
      return `ExitCond(v${term.condVal} ${term.cond} ? ${formatExitTarget(term.trueTarget)} : ${formatExitTarget(term.falseTarget)})`;
    case 'BranchExit': {
      const exitDesc = formatExitTarget(term.exitTarget);
      return term.internalOnTrue
        ? `BranchExit(v${term.condVal} ${term.cond} ? B${term.internalBlock} : ${exitDesc})`
        : `BranchExit(v${term.condVal} ${term.cond} ? ${exitDesc} : B${term.internalBlock})`;
    }
    case 'PicSwitch': {
      const casesDesc = term.cases
        .map(
          (c) =>
            `${c.targetPc}=>${c.internalBlock !== null ? `B${c.internalBlock}` : `Direct(${c.targetPc})`}`,
        )
        .join(', ');
      return `PicSwitch(v${term.targetVal} & 0x7fff: [${casesDesc}], else ${formatExitTarget(term.fallbackTarget)})`;
    }
  }
}

/**
 * Formats disassembled Hack instructions covered by `plan`, annotated with PCs and optional labels.
 */
export function formatHackAsmForPlan(
  rom: Uint16Array,
  plan: RegionPlan,
  labelByPc?: ReadonlyMap<number, string>,
  aSymbolByPc?: ReadonlyMap<number, string>,
): string {
  const lines: string[] = [];
  for (const spec of plan.blocks) {
    const startLabel = labelByPc?.get(spec.startPc);
    const kindTag = spec.staticBlockId === null ? ' dynamic' : '';
    lines.push(
      `// B${spec.id} [PC ${spec.startPc}..${spec.endPc - 1}]${kindTag}${startLabel ? ` (${startLabel})` : ''}`,
    );
    for (let pc = spec.startPc; pc < spec.endPc; pc++) {
      const lbl = labelByPc?.get(pc);
      if (lbl) {
        lines.push(`(${lbl})`);
      }
      const instr = rom[pc] ?? 0;
      const sym = aSymbolByPc
        ? aSymbolByPc.get(pc)
        : resolveFallbackJumpSymbolAtPc(rom, pc, labelByPc);
      const asm = disassemble(instr, sym);
      lines.push(`  ${String(pc).padStart(5, '0')}: ${asm}`);
    }
  }
  return lines.join('\n');
}

function formatPcRangesDesc(startPc: number, endPc: number, pcRanges?: readonly PcRange[]): string {
  if (pcRanges && pcRanges.length > 1) {
    return pcRanges.map((r) => `${r.startPc}..${r.endPc - 1}`).join(', ');
  }
  return `${startPc}..${endPc - 1}`;
}

/**
 * Formats an SSA `IrRegion` (raw or optimized) into readable structured plain text.
 */
export function formatIrRegion(region: IrRegion): string {
  const lines: string[] = [
    `// IrRegion entry=${region.entryPc} blocks=${region.blocks.length} loop=${region.isLoopRegion}`,
  ];
  for (const block of region.blocks) {
    lines.push(
      `B${block.id} [PC ${formatPcRangesDesc(block.startPc, block.endPc, block.pcRanges)}]:`,
    );
    for (const op of block.ops) {
      lines.push(`  ${formatIrOp(op)}`);
    }
    lines.push(`  -> ${formatIrTerm(block.term)}`);
  }
  return lines.join('\n');
}

/**
 * Formats a lowered `StructuredRegion` control tree into readable indented text.
 */
export function formatStructuredRegion(structured: StructuredRegion): string {
  const lines: string[] = [
    `// StructuredRegion entry=${structured.entryPc} needsEntry=(A:${structured.needsEntryA}, D:${structured.needsEntryD}) writes=(A:${structured.writesA}, D:${structured.writesD}) hasLoop=${structured.hasLoop}`,
  ];

  const visit = (node: StructuredNode, indent: string): void => {
    switch (node.kind) {
      case 'Seq':
        for (const child of node.nodes) {
          visit(child, indent);
        }
        break;
      case 'Ops': {
        const range =
          node.startPc !== undefined && node.endPc !== undefined
            ? ` [PC ${formatPcRangesDesc(node.startPc, node.endPc, node.pcRanges)}]`
            : '';
        let noWrapCount = 0;
        for (const op of node.ops) {
          if ((op.kind === 'AluUnary' || op.kind === 'AluBinary') && op.noWrap16) noWrapCount++;
        }
        const noWrapTag = noWrapCount > 0 ? `, ${noWrapCount} noWrap16` : '';
        lines.push(
          `${indent}Ops(B${node.blockId ?? 0}${range}, ${node.ops.length} ops${noWrapTag})`,
        );
        break;
      }
      case 'Loop': {
        const promoDesc =
          node.promotedSlots && node.promotedSlots.length > 0
            ? ` [promote: ${node.promotedSlots
                .map((s) => {
                  const addrDesc =
                    s.kind === 'ConstRam'
                      ? `ram[${s.ramAddr}]`
                      : s.offset === 0
                        ? `ram[g${s.ramAddr}]`
                        : s.offset > 0
                          ? `ram[g${s.ramAddr}+${s.offset}]`
                          : `ram[g${s.ramAddr}${s.offset}]`;
                  return `m${s.slot}=${addrDesc} ${s.written ? 'rw' : 'ro'}`;
                })
                .join(', ')}]`
            : '';
        const haltTag = node.staticHalt ? ' [static-halt]' : '';
        lines.push(`${indent}Loop ${node.label}${promoDesc}${haltTag} {`);
        visit(node.body, `${indent}  `);
        lines.push(`${indent}}`);
        break;
      }
      case 'If':
        lines.push(`${indent}If (v${node.condVal} ${node.cond}) {`);
        visit(node.thenBranch, `${indent}  `);
        if (node.elseBranch) {
          lines.push(`${indent}} Else {`);
          visit(node.elseBranch, `${indent}  `);
        }
        lines.push(`${indent}}`);
        break;
      case 'SelectIf': {
        const assignDesc = node.assigns
          .map((a) => {
            const tgt =
              a.target.kind === 'Local' ? (a.target.slot === 0 ? 'A' : 'D') : `m${a.target.slot}`;
            const tStr = a.thenVal !== null ? `v${a.thenVal}` : tgt;
            const eStr = a.elseVal !== null ? `v${a.elseVal}` : tgt;
            return `${tgt} = ${tStr} : ${eStr}`;
          })
          .join(', ');
        const opCount = node.thenOps.length + node.elseOps.length;
        const opsTag = opCount > 0 ? `, ops=${opCount}` : '';
        let noWrapCount = 0;
        for (const op of node.thenOps) {
          if ((op.kind === 'AluUnary' || op.kind === 'AluBinary') && op.noWrap16) noWrapCount++;
        }
        for (const op of node.elseOps) {
          if ((op.kind === 'AluUnary' || op.kind === 'AluBinary') && op.noWrap16) noWrapCount++;
        }
        const noWrapTag = noWrapCount > 0 ? `, ${noWrapCount} noWrap16` : '';
        lines.push(
          `${indent}SelectIf(v${node.condVal} ${node.cond}, cyc=${node.thenCycles}/${node.elseCycles}${opsTag}${noWrapTag}) [${assignDesc}]`,
        );
        break;
      }
      case 'Guard': {
        const conds = node.checks.map((c) => {
          if (c.kind === 'RegEq') {
            return `${c.slot === 0 ? 'A' : 'D'} === ${c.expectedValue}`;
          }
          if (c.kind === 'Eq') {
            return `ram[${c.ramAddr}] === ${c.expectedValue}`;
          }
          if (c.kind === 'Disjoint') {
            return `disjoint(ram[${c.ramAddrA}]+[${c.minOffA}..${c.maxOffA}], ram[${c.ramAddrB}]+[${c.minOffB}..${c.maxOffB}])`;
          }
          return `ram[${c.ramAddr}] in [${c.minInclusive}..${c.maxExclusive})`;
        });
        lines.push(`${indent}Guard(${conds.join(' && ')}) {`);
        visit(node.fastBranch, `${indent}  `);
        lines.push(`${indent}} Fallback {`);
        visit(node.fallbackBranch, `${indent}  `);
        lines.push(`${indent}}`);
        break;
      }
      case 'Br':
        lines.push(`${indent}Br ${node.label}`);
        break;
      case 'Break':
        lines.push(`${indent}Break ${node.label}`);
        break;
      case 'Safepoint':
        lines.push(`${indent}Safepoint(resumePc=${node.resumePc})`);
        break;
      case 'SetDispatch':
        lines.push(`${indent}SetDispatch(B${node.targetBlock})`);
        break;
      case 'DispatchLoop':
        lines.push(`${indent}DispatchLoop ${node.label} {`);
        for (const c of node.cases) {
          lines.push(`${indent}  case B${c.blockId}:`);
          visit(c.body, `${indent}    `);
        }
        lines.push(`${indent}}`);
        break;
      case 'Exit': {
        const haltTag = node.staticHalt
          ? ' [static-halt]'
          : node.selfHaltPc !== undefined
            ? ` [self-halt PC=${node.selfHaltPc}]`
            : '';
        lines.push(`${indent}Exit(${formatExitTarget(node.target)})${haltTag}`);
        break;
      }
      case 'ExitCond':
        lines.push(
          `${indent}ExitCond(v${node.condVal} ${node.cond} ? ${formatExitTarget(node.trueTarget)} : ${formatExitTarget(node.falseTarget)})`,
        );
        break;
      case 'SwitchPc':
        lines.push(`${indent}SwitchPc(v${node.targetVal} & 0x7fff) {`);
        for (const c of node.cases) {
          lines.push(`${indent}  case ${c.targetPc}:`);
          visit(c.branch, `${indent}    `);
        }
        lines.push(`${indent}  default:`);
        visit(node.fallbackBranch, `${indent}    `);
        lines.push(`${indent}}`);
        break;
    }
  };

  visit(structured.body, '');
  return lines.join('\n');
}

function collectDirectExitTargets(
  node: StructuredNode,
  labelByPc?: ReadonlyMap<number, string>,
): ExitTargetInfo[] {
  const pcs = new Set<number>();

  const walk = (n: StructuredNode): void => {
    switch (n.kind) {
      case 'Seq':
        for (const child of n.nodes) walk(child);
        break;
      case 'Loop':
        walk(n.body);
        break;
      case 'If':
        walk(n.thenBranch);
        if (n.elseBranch) walk(n.elseBranch);
        break;
      case 'Guard':
        walk(n.fastBranch);
        walk(n.fallbackBranch);
        break;
      case 'DispatchLoop':
        for (const c of n.cases) walk(c.body);
        break;
      case 'Exit':
        if (n.target.kind === 'Direct') pcs.add(n.target.nextPc);
        break;
      case 'ExitCond':
        if (n.trueTarget.kind === 'Direct') pcs.add(n.trueTarget.nextPc);
        if (n.falseTarget.kind === 'Direct') pcs.add(n.falseTarget.nextPc);
        break;
      case 'SwitchPc':
        for (const c of n.cases) walk(c.branch);
        walk(n.fallbackBranch);
        break;
      case 'Ops':
      case 'SelectIf':
      case 'Br':
      case 'Break':
      case 'Safepoint':
      case 'SetDispatch':
        break;
    }
  };

  walk(node);
  return Array.from(pcs)
    .sort((a, b) => a - b)
    .map((pc) => ({ pc, label: labelByPc?.get(pc) ?? null }));
}

function countRegionOps(region: IrRegion): number {
  let count = 0;
  for (const block of region.blocks) {
    count += block.ops.length;
  }
  return count;
}

/**
 * Inspects a single compiled or on-demand ROM region across Hack ASM, raw SSA IR,
 * optimized SSA IR, Structured IR, and generated JavaScript.
 */
export function inspectRegion(
  rom: Uint16Array,
  romLength: number,
  analysis: RomStaticAnalysis,
  entryPc: number,
  profile: CompileProfile,
  options?: InspectRegionOptions,
): RegionInspection {
  const pc = entryPc & 0x7fff;
  const labelByPc = options?.labelByPc;
  const aSymbolByPc = options?.aSymbolByPc;
  const ramCommentByAddr = options?.ramCommentByAddr;
  const {
    plan,
    optimizedIr,
    rawIr: capturedRawIr,
    structured,
  } = compileRegion(rom, romLength, analysis, pc, profile, { captureRawIr: true });
  const rawIrRegion = capturedRawIr ?? optimizedIr;
  const rawOpCount = countRegionOps(rawIrRegion);
  const rawIr = formatIrRegion(rawIrRegion);

  const optimizedOpCount = countRegionOps(optimizedIr);
  const optIrText = formatIrRegion(optimizedIr);

  const structuredIr = formatStructuredRegion(structured);

  const emitted = emitJsRegion(structured, analysis, profile, {
    includeComments: options?.includeComments,
    labelByPc,
    ramCommentByAddr,
  });

  const useTailCalls = options?.useTailCalls ?? detectWasmCapabilities().tailCall;
  const wasmBytes = emitWasmRegionBatch([{ entryPc: pc, structured, profile }], {
    isSharedMemory: profile.isShared,
    useTailCalls,
    killsA: analysis.killsA,
    killsD: analysis.killsD,
  });
  const watSource = disassembleWasmToWat(wasmBytes, {
    includeComments: options?.includeComments,
    labelByPc,
    ramCommentByAddr,
  });

  const instrCount = plan.blocks.reduce((sum, b) => sum + (b.endPc - b.startPc), 0);
  const isDynamicMidBlock = plan.blocks.some((b) => b.staticBlockId === null);

  return {
    entryPc: pc,
    label: labelByPc?.get(pc) ?? null,
    isLoop: structured.hasLoop,
    isDynamicMidBlock,
    blockCount: plan.blocks.length,
    instrCount,
    rawOpCount,
    optimizedOpCount,
    coveredPcs: structured.coveredPcs,
    exitTargets: collectDirectExitTargets(structured.body, labelByPc),
    structured,
    hackAsm: formatHackAsmForPlan(rom, plan, labelByPc, aSymbolByPc),
    rawIr,
    optimizedIr: optIrText,
    structuredIr,
    jsSource: emitted.source,
    watSource,
    wasmByteLength: wasmBytes.length,
  };
}

function profileModeName(profile: CompileProfile): string {
  return profile.illegalAccessMode === IllegalAccessMode.STOP
    ? 'STOP'
    : profile.illegalAccessMode === IllegalAccessMode.WARN
      ? 'WARN'
      : 'IGNORE';
}

/**
 * Formats one or more inspected regions into a standalone readable `.js` bundle file.
 */
export function exportRegionsBundleJs(
  romName: string,
  profile: CompileProfile,
  inspections: readonly RegionInspection[],
): string {
  const modeName = profileModeName(profile);
  const lines: string[] = [
    `// TurboHack Generated JS Export — ROM: ${romName}`,
    `// Profile: illegalAccess=${modeName}, vramWrites=${profile.countVramWrites}, hardwareAlu=${profile.hardwareAlu}, shared=${profile.isShared}, guards=${profile.speculativeGuards}, allowHighBitJump=${profile.allowHighBitJump}`,
    `// Regions: ${inspections.length}`,
    '',
  ];

  for (const item of inspections) {
    const labelSuffix = item.label ? ` (${item.label})` : '';
    lines.push(
      `// === Entry PC ${item.entryPc}${labelSuffix} | ${item.blockCount} block(s), ${item.instrCount} Hack instr(s), ${item.rawOpCount}->${item.optimizedOpCount} IR ops ===`,
    );
    lines.push(`export function region_pc_${item.entryPc}(ram, state) {`);
    for (const bodyLine of item.jsSource.split('\n')) {
      lines.push(bodyLine.length > 0 ? `  ${bodyLine}` : '');
    }
    lines.push('}', '');
  }

  return lines.join('\n');
}

/**
 * Links one or more inspected regions into a single WebAssembly module (enabling direct
 * intra-module `return_call` when tail calls are active) and disassembles it to `.wat`.
 */
export function exportRegionsBundleWat(
  romName: string,
  profile: CompileProfile,
  inspections: readonly RegionInspection[],
  options?: {
    readonly includeComments?: boolean;
    readonly labelByPc?: ReadonlyMap<number, string>;
    readonly ramCommentByAddr?: ReadonlyMap<number, string>;
    readonly useTailCalls?: boolean;
    readonly killsA?: Uint8Array;
    readonly killsD?: Uint8Array;
  },
): string {
  const modeName = profileModeName(profile);
  const seen = new Set<number>();
  const items: WasmRegionBatchItem[] = [];
  for (const item of inspections) {
    if (seen.has(item.entryPc)) continue;
    seen.add(item.entryPc);
    items.push({ entryPc: item.entryPc, structured: item.structured, profile });
  }

  const headerLines = [
    `;; TurboHack Generated WAT Export — ROM: ${romName}`,
    `;; Profile: illegalAccess=${modeName}, vramWrites=${profile.countVramWrites}, hardwareAlu=${profile.hardwareAlu}, shared=${profile.isShared}, guards=${profile.speculativeGuards}, allowHighBitJump=${profile.allowHighBitJump}, plugins=${profile.pluginsEnabled}`,
    `;; Regions: ${items.length}`,
  ];
  if (items.length === 0) {
    return `${headerLines.join('\n')}\n`;
  }

  const useTailCalls = options?.useTailCalls ?? detectWasmCapabilities().tailCall;
  const bytes = emitWasmRegionBatch(items, {
    isSharedMemory: profile.isShared,
    useTailCalls,
    enableDirectCalls: true,
    ...(options?.killsA ? { killsA: options.killsA } : {}),
    ...(options?.killsD ? { killsD: options.killsD } : {}),
  });
  headerLines.push(`;; Binary size: ${bytes.length} bytes`, '');
  headerLines.push(
    disassembleWasmToWat(bytes, {
      includeComments: options?.includeComments,
      labelByPc: options?.labelByPc,
      ramCommentByAddr: options?.ramCommentByAddr,
    }),
  );
  return headerLines.join('\n');
}
