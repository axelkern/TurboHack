/**
 * Purpose: Bounded iterative compiler pipeline orchestrating region selection, SSA lifting,
 * fixed-point optimization, linear-chain fusion, and acyclic indirect-target continuation.
 * Public API: BuiltRegionOptions, BuiltRegionResult, buildOptimizedRegion().
 * Usage: const { plan, optimizedIr } = buildOptimizedRegion(rom, romLength, analysis, entryPc, profile);
 */

import {
  analyzeConstantTripSelfLoop,
  DEFAULT_REGION_PLAN_OPTIONS,
  isMediumIndirectStubBlock,
  isSmallIndirectHelperBlock,
  NO_CONST_A,
  NO_CONST_D,
  planAcyclicContinuation,
  planRegionAt,
  resolveEffectiveMaxAcyclicBlocks,
  type RegionBlockSpec,
  type RegionPlan,
  type RegionPlanOptions,
  type RomStaticAnalysis,
} from './analyzer/staticAnalyzer.js';
import { HACK_KBD_ADDR, HACK_RAM_SIZE, toSigned16 } from '../platforms/hack/isa.js';
import { liftRegion } from './ir/lifter.js';
import { runInterBlockMemoryPass } from './ir/interBlockMemory.js';
import { optimizeRegion } from './ir/optimizer.js';
import {
  LocalSlot,
  type ExitTarget,
  type IrBlock,
  type IrRegion,
  type IrTerm,
  type LocalSlotId,
} from './ir/ssaIr.js';
import {
  areGuardsLoopInvariant,
  checkBackEdgePreservesLowRamConst,
  checkBackEdgePreservesRegConst,
  classifyEntryDUse,
  cloneIrRegion,
  detectEntryRamIndirectExitInfo,
  entryBlockDerefsDynamicRamA,
  hasGuardedPointerCandidate,
  runGuardedPointerSsaPass,
  type EntryDUseKind,
  type GuardedPointerKind,
  type GuardedPointerRange,
} from './ir/guardedPointerSsa.js';
import type { CompileProfile } from './profile.js';
import { lowerBranchlessSelects } from './structurer/branchlessSelect.js';
import { optimizeIntervals } from './structurer/intervalAnalysis.js';
import { promoteLoopScalars } from './structurer/loopScalarPromotion.js';
import { markStaticHalts } from './structurer/staticHalt.js';
import type { StructuredRegion } from './structurer/structuredIr.js';
import { structureRegion, wrapGuardedRegion, type GuardSpec } from './structurer/structurer.js';
import { elideDemandWraps } from './structurer/wrapElision.js';

/** Options controlling trace continuation heuristics, runtime hints, and raw-IR capture. */
export interface BuiltRegionOptions {
  readonly planOptions?: Partial<RegionPlanOptions>;
  readonly captureRawIr?: boolean;
  readonly liveRam?: Int16Array;
  readonly liveA?: number;
  readonly liveD?: number;
  readonly allowRegEq?: boolean;
  readonly allowRegEqA?: boolean;
  readonly allowRegEqD?: boolean;
  readonly observedIndirectTargets?: readonly number[];
  readonly excludedPcs?: readonly number[];
  readonly profiledEntryD?: number;
}

/** Combined plan + optimized IR (plus optional raw IR) produced by `buildOptimizedRegion()`. */
export interface BuiltRegionResult {
  readonly plan: RegionPlan;
  readonly optimizedIr: IrRegion;
  readonly rawIr?: IrRegion;
}

/** Complete compiled region result including guards and lowered `StructuredRegion`. */
export interface CompiledRegionResult extends BuiltRegionResult {
  readonly structured: StructuredRegion;
  readonly guards: readonly GuardSpec[];
  readonly wasCapped: boolean;
  readonly entryDUseKind: EntryDUseKind;
}

function cloneIrBlockShallow(block: IrBlock): IrBlock {
  return {
    id: block.id,
    startPc: block.startPc,
    endPc: block.endPc,
    ...(block.pcRanges ? { pcRanges: [...block.pcRanges] } : {}),
    ops: [...block.ops],
    term: block.term,
    exitA: block.exitA,
    exitD: block.exitD,
    exitConstA: block.exitConstA,
    exitConstD: block.exitConstD,
  };
}

function offsetIrBlock(block: IrBlock, baseId: number): IrBlock {
  let term: IrTerm = block.term;
  if (term.kind === 'Jump') {
    term = { kind: 'Jump', targetBlock: term.targetBlock + baseId };
  } else if (term.kind === 'Branch') {
    term = {
      ...term,
      trueBlock: term.trueBlock + baseId,
      falseBlock: term.falseBlock + baseId,
    };
  } else if (term.kind === 'BranchExit') {
    term = { ...term, internalBlock: term.internalBlock + baseId };
  } else if (term.kind === 'PicSwitch') {
    term = {
      ...term,
      cases: term.cases.map((c) => ({
        targetPc: c.targetPc,
        internalBlock: c.internalBlock !== null ? c.internalBlock + baseId : null,
      })),
    };
  }
  return {
    ...block,
    id: block.id + baseId,
    term,
  };
}

function isDirectPcTarget(target: ExitTarget, pc: number): boolean {
  return target.kind === 'Direct' && target.nextPc === pc;
}

function rewriteTermExitToBlock(term: IrTerm, targetPc: number, targetBlock: number): IrTerm {
  switch (term.kind) {
    case 'Jump':
    case 'Branch':
      return term;
    case 'Exit':
      return isDirectPcTarget(term.target, targetPc) ? { kind: 'Jump', targetBlock } : term;
    case 'BranchExit':
      if (!isDirectPcTarget(term.exitTarget, targetPc)) {
        return term;
      }
      return {
        kind: 'Branch',
        condVal: term.condVal,
        cond: term.cond,
        trueBlock: term.internalOnTrue ? term.internalBlock : targetBlock,
        falseBlock: term.internalOnTrue ? targetBlock : term.internalBlock,
      };
    case 'ExitCond': {
      const hitTrue = isDirectPcTarget(term.trueTarget, targetPc);
      const hitFalse = isDirectPcTarget(term.falseTarget, targetPc);
      if (hitTrue && hitFalse) {
        return { kind: 'Jump', targetBlock };
      }
      if (hitTrue) {
        return {
          kind: 'BranchExit',
          condVal: term.condVal,
          cond: term.cond,
          internalBlock: targetBlock,
          internalOnTrue: true,
          exitTarget: term.falseTarget,
        };
      }
      if (hitFalse) {
        return {
          kind: 'BranchExit',
          condVal: term.condVal,
          cond: term.cond,
          internalBlock: targetBlock,
          internalOnTrue: false,
          exitTarget: term.trueTarget,
        };
      }
      return term;
    }
    case 'PicSwitch': {
      let matched = false;
      const cases = term.cases.slice();
      for (let i = 0; i < cases.length; i++) {
        const c = cases[i];
        if (c?.internalBlock === null && c.targetPc === targetPc) {
          cases[i] = { targetPc: c.targetPc, internalBlock: targetBlock };
          matched = true;
        }
      }
      return matched ? { ...term, cases } : term;
    }
  }
}

function collectDirectExitPcs(blocks: readonly IrBlock[]): number[] {
  const pcs: number[] = [];
  const seen = new Set<number>();
  const addTarget = (t: ExitTarget): void => {
    if (t.kind === 'Direct' && !seen.has(t.nextPc)) {
      seen.add(t.nextPc);
      pcs.push(t.nextPc);
    }
  };
  for (const b of blocks) {
    const t = b.term;
    if (t.kind === 'Exit') {
      addTarget(t.target);
    } else if (t.kind === 'BranchExit') {
      addTarget(t.exitTarget);
    } else if (t.kind === 'ExitCond') {
      addTarget(t.trueTarget);
      addTarget(t.falseTarget);
    } else if (t.kind === 'PicSwitch') {
      for (const c of t.cases) {
        if (c.internalBlock === null && !seen.has(c.targetPc)) {
          seen.add(c.targetPc);
          pcs.push(c.targetPc);
        }
      }
    }
  }
  return pcs;
}

function pcContainedInSpecs(specs: readonly RegionBlockSpec[], pc: number): boolean {
  for (const spec of specs) {
    if (pc >= spec.startPc && pc < spec.endPc) {
      return true;
    }
  }
  return false;
}

function countIndirectExits(region: IrRegion): number {
  let count = 0;
  for (const b of region.blocks) {
    const t = b.term;
    if (t.kind === 'Exit' && t.target.kind === 'Indirect') count++;
    else if (t.kind === 'BranchExit' && t.exitTarget.kind === 'Indirect') count++;
    else if (t.kind === 'ExitCond') {
      if (t.trueTarget.kind === 'Indirect') count++;
      if (t.falseTarget.kind === 'Indirect') count++;
    } else if (t.kind === 'PicSwitch' && t.fallbackTarget.kind === 'Indirect') {
      count++;
    }
  }
  return count;
}

function countRegionOps(region: IrRegion): number {
  let count = 0;
  for (const b of region.blocks) {
    count += b.ops.length;
  }
  return count;
}

function countUnguardedDynamicMemOps(region: IrRegion): number {
  let count = 0;
  for (const b of region.blocks) {
    for (const op of b.ops) {
      if (
        (op.kind === 'LoadRam' || op.kind === 'StoreRam') &&
        op.constAddr === null &&
        !op.pureRamGuardSafe &&
        !op.vramGuardSafe
      ) {
        count++;
      }
    }
  }
  return count;
}

function countTinyIndirectExits(region: IrRegion, analysis: RomStaticAnalysis): number {
  let count = 0;
  for (const targetPc of collectDirectExitPcs(region.blocks)) {
    const tid = analysis.pcToBlockId[targetPc] ?? -1;
    const tb = tid >= 0 ? analysis.blocks[tid] : undefined;
    if (tb && tb.hasIndirectExit && tb.endPc - tb.startPc <= 5) {
      count++;
    }
  }
  return count;
}

interface PipelineResumeState {
  readonly ir: IrRegion;
  readonly planBlocks: readonly RegionBlockSpec[];
  readonly pcToLocalBlock: ReadonlyMap<number, number>;
  readonly excludedStaticIds: ReadonlySet<number>;
  readonly totalInstrs: number;
}

interface InternalBuildConfig {
  readonly options: RegionPlanOptions;
  readonly captureRaw: boolean;
  readonly shouldCapturePreDce?: (ir: IrRegion) => boolean;
  readonly initialPlan: RegionPlan;
  readonly rawInitialIr: IrRegion;
  readonly resumeFrom?: PipelineResumeState;
  readonly useGuardedPointerSsa: boolean;
  readonly entryLowRamConsts?: ReadonlyMap<number, number>;
  readonly entryConstA?: number;
  readonly entryConstD?: number;
  readonly forceInitialOpt?: boolean;
  readonly liveRam?: Int16Array;
  readonly forceLiveEntryA?: boolean;
  readonly forceLiveEntryD?: boolean;
  readonly allowLoopContinuations?: boolean;
  readonly coldStaticIds?: ReadonlySet<number>;
}

const MAX_LOOP_CONTINUATION_HOPS = 2;
const MAX_LOOP_EXTRA_BLOCKS = 6;
const MAX_LOOP_EXTRA_INSTRS = 48;
const MAX_LOOP_EXTRA_STUB_INSTRS = 96;
const MAX_ACYCLIC_STUB_SLACK_INSTRS = 48;
const MAX_HELPER_REINLINE_PER_PC = 3;
const MAX_MED_STUB_REINLINE = 1;
const MAX_UNROLL_TRIPS = 8;

interface GuardedPtrMutable {
  kind: GuardedPointerKind;
  safeLo: number;
  safeHi: number;
  minOffset: number;
  maxOffset: number;
  accessCount: number;
  hasStore: boolean;
}

function buildRangePointersFromMap(
  ptrMap: ReadonlyMap<number, GuardedPtrMutable>,
): GuardedPointerRange[] {
  const list: GuardedPointerRange[] = [];
  for (const [ramAddr, acc] of ptrMap) {
    if (acc.accessCount <= 0) continue;
    const upperLimit = acc.kind === 'VRAM' ? HACK_KBD_ADDR : HACK_RAM_SIZE;
    list.push({
      ramAddr,
      kind: acc.kind,
      safeLo: acc.safeLo,
      safeHi: acc.safeHi,
      minOffset: acc.minOffset,
      maxOffset: acc.maxOffset,
      minInclusive: Math.max(0, acc.safeLo - acc.minOffset),
      maxExclusive: Math.min(upperLimit, acc.safeHi - acc.maxOffset),
      accessCount: acc.accessCount,
      hasStore: acc.hasStore,
    });
  }
  return list;
}

interface InternalBuildOutput {
  readonly plan: RegionPlan;
  readonly optimizedIr: IrRegion;
  readonly rawIr?: IrRegion;
  readonly preDce?: PipelineResumeState;
  readonly usedPointerGuard: boolean;
  readonly pointers: readonly GuardedPointerRange[];
  readonly totalEliminatedMemOps: number;
  readonly totalNewlyGuardedOps: number;
  readonly wasCapped: boolean;
}

function tryCloseLoopOnEntryPc(
  ir: IrRegion,
  entryPc: number,
  entryLowRamConsts?: ReadonlyMap<number, number>,
  entryConstA?: number,
  entryConstD?: number,
): boolean {
  if (!collectDirectExitPcs(ir.blocks).includes(entryPc)) {
    return false;
  }
  if (entryLowRamConsts) {
    for (const [ramAddr, expectedVal] of entryLowRamConsts) {
      if (!checkBackEdgePreservesLowRamConst(ir, ramAddr, expectedVal)) {
        return false;
      }
    }
  }
  if (entryConstA !== undefined && !checkBackEdgePreservesRegConst(ir, LocalSlot.A, entryConstA)) {
    return false;
  }
  if (entryConstD !== undefined && !checkBackEdgePreservesRegConst(ir, LocalSlot.D, entryConstD)) {
    return false;
  }
  for (const block of ir.blocks) {
    block.term = rewriteTermExitToBlock(block.term, entryPc, 0);
  }
  ir.isLoopRegion = true;
  ir.loopHeaderId = 0;
  return true;
}

function runRegionPipeline(
  rom: Uint16Array,
  romLength: number,
  analysis: RomStaticAnalysis,
  profile: CompileProfile,
  cfg: InternalBuildConfig,
): InternalBuildOutput {
  const { options, captureRaw, initialPlan, useGuardedPointerSsa, entryLowRamConsts, resumeFrom } =
    cfg;
  const coldStaticIds = cfg.coldStaticIds;
  const ir = cloneIrRegion(resumeFrom ? resumeFrom.ir : cfg.rawInitialIr);
  const rawBlocks: IrBlock[] | null = captureRaw
    ? cfg.rawInitialIr.blocks.map((b) => cloneIrBlockShallow(b))
    : null;

  let usedPointerGuard = false;
  const ptrMap = new Map<number, GuardedPtrMutable>();
  let totalEliminatedMemOps = 0;
  let totalNewlyGuardedOps = 0;
  let wasCapped = initialPlan.wasCapped === true;
  let loopMedStubCount = 0;
  let acyclicMedStubCount = 0;
  const medStubReinlineCounts = new Map<number, number>();
  const allowBackEdgeId = options.enableIndirectLoopClosing
    ? (initialPlan.blocks[0]?.staticBlockId ?? null)
    : null;

  const allowHelperReinline = entryLowRamConsts !== undefined;
  const helperReinlineCounts = new Map<number, number>();
  const shouldExcludeStaticId = (staticBlockId: number | null): boolean => {
    if (staticBlockId === null || allowHelperReinline) return false;
    return !isSmallIndirectHelperBlock(analysis, staticBlockId);
  };
  const planBlocks: RegionBlockSpec[] = resumeFrom
    ? [...resumeFrom.planBlocks]
    : [...initialPlan.blocks];
  const pcToLocalBlock = new Map<number, number>(
    resumeFrom ? resumeFrom.pcToLocalBlock : initialPlan.pcToLocalBlock,
  );
  const excludedStaticIds = new Set<number>(
    resumeFrom && !allowHelperReinline ? resumeFrom.excludedStaticIds : [],
  );
  let totalInstrs = resumeFrom ? resumeFrom.totalInstrs : 0;
  if (!resumeFrom) {
    for (const spec of initialPlan.blocks) {
      totalInstrs += spec.endPc - spec.startPc;
      if (shouldExcludeStaticId(spec.staticBlockId) && spec.staticBlockId !== null) {
        excludedStaticIds.add(spec.staticBlockId);
      }
    }
  }
  const entryStaticId = initialPlan.blocks[0]?.staticBlockId ?? null;
  if (entryStaticId !== null) {
    excludedStaticIds.add(entryStaticId);
  }

  const applyStackAndReoptimize = (needInitialOpt: boolean): void => {
    if (needInitialOpt) {
      optimizeRegion(ir, profile, {
        enableLinearFusion: options.enableLinearFusion,
        eliminateExitLocals: false,
        maxRounds: 2,
      });
    }
    if (!useGuardedPointerSsa) return;
    for (let pass = 0; pass < 3; pass++) {
      const res = runGuardedPointerSsaPass(ir, profile, entryLowRamConsts, cfg.liveRam);
      totalEliminatedMemOps += res.eliminatedMemOps;
      totalNewlyGuardedOps += res.newlyGuardedOps;
      if (res.guarded) {
        usedPointerGuard = true;
        for (const p of res.pointers) {
          const prev = ptrMap.get(p.ramAddr);
          if (!prev) {
            ptrMap.set(p.ramAddr, {
              kind: p.kind ?? 'PURE_RAM',
              safeLo: p.safeLo,
              safeHi: p.safeHi,
              minOffset: p.minOffset,
              maxOffset: p.maxOffset,
              accessCount: p.accessCount,
              hasStore: p.hasStore,
            });
          } else {
            prev.safeLo = Math.max(prev.safeLo, p.safeLo);
            prev.safeHi = Math.min(prev.safeHi, p.safeHi);
            prev.minOffset = Math.min(prev.minOffset, p.minOffset);
            prev.maxOffset = Math.max(prev.maxOffset, p.maxOffset);
            prev.accessCount = Math.max(prev.accessCount, p.accessCount);
            prev.hasStore = prev.hasStore || p.hasStore;
          }
        }
      }
      if (
        res.eliminatedMemOps === 0 &&
        res.newlyGuardedOps === 0 &&
        res.forwardedLowRamConsts === 0
      ) {
        break;
      }
      const prevBlocks = ir.blocks.length;
      optimizeRegion(ir, profile, {
        enableLinearFusion: options.enableLinearFusion,
        eliminateExitLocals: false,
        maxRounds: 2,
      });
      if (
        ir.blocks.length === prevBlocks &&
        res.eliminatedMemOps === 0 &&
        res.forwardedLowRamConsts === 0
      ) {
        break;
      }
    }
  };

  const finalizeOptimizedRegion = (): void => {
    optimizeRegion(ir, profile, {
      enableLinearFusion: options.enableLinearFusion,
      eliminateExitLocals: true,
      forceLiveEntryA: cfg.forceLiveEntryA,
      forceLiveEntryD: cfg.forceLiveEntryD,
    });
    if (ir.blocks.length > 1 && (usedPointerGuard || entryLowRamConsts !== undefined)) {
      const ibm = runInterBlockMemoryPass(
        ir,
        profile,
        usedPointerGuard ? buildRangePointersFromMap(ptrMap) : undefined,
        entryLowRamConsts,
      );
      if (ibm.changed) {
        totalEliminatedMemOps += ibm.forwardedLoads + ibm.eliminatedStores;
        optimizeRegion(ir, profile, {
          enableLinearFusion: options.enableLinearFusion,
          eliminateExitLocals: true,
          forceLiveEntryA: cfg.forceLiveEntryA,
          forceLiveEntryD: cfg.forceLiveEntryD,
        });
      }
    }
  };

  if (ir.isLoopRegion || options.maxContinuationHops <= 0) {
    applyStackAndReoptimize(!resumeFrom || cfg.forceInitialOpt === true);
    if (
      ir.isLoopRegion &&
      options.maxContinuationHops > 0 &&
      cfg.allowLoopContinuations !== false
    ) {
      const baseLoopBlocks = planBlocks.length;
      const baseLoopInstrs = totalInstrs;
      for (let hop = 0; hop < MAX_LOOP_CONTINUATION_HOPS; hop++) {
        const remBlocks = MAX_LOOP_EXTRA_BLOCKS - (planBlocks.length - baseLoopBlocks);
        const usedExtraInstrs = totalInstrs - baseLoopInstrs;
        const remInstrs = MAX_LOOP_EXTRA_INSTRS - usedExtraInstrs;
        if (remBlocks <= 0) break;

        let chosenPc = -1;
        let chosenSubPlan: RegionPlan | null = null;
        let chosenIsMedStub = false;
        for (const candidatePc of collectDirectExitPcs(ir.blocks)) {
          if (candidatePc >= romLength || pcContainedInSpecs(planBlocks, candidatePc)) {
            continue;
          }
          const candId = analysis.pcToBlockId[candidatePc] ?? -1;
          if (candId >= 0 && coldStaticIds?.has(candId)) {
            continue;
          }
          let subPlan: RegionPlan | null = null;
          if (remInstrs > 0) {
            subPlan = planAcyclicContinuation(
              analysis,
              candidatePc,
              excludedStaticIds,
              remBlocks,
              remInstrs,
              options,
              allowBackEdgeId,
              coldStaticIds,
            );
          }
          if (subPlan) {
            chosenPc = candidatePc;
            chosenSubPlan = subPlan;
            break;
          }
          // P4 #14b: Allow 1 terminal medium indirect-exit stub (e.g. VM_RETURN) in loop epilogues.
          if (candId >= 0 && loopMedStubCount < 1 && isMediumIndirectStubBlock(analysis, candId)) {
            const stubBlock = analysis.blocks[candId];
            const stubLen = stubBlock ? stubBlock.endPc - stubBlock.startPc : 0;
            if (stubLen > 0 && usedExtraInstrs + stubLen <= MAX_LOOP_EXTRA_STUB_INSTRS) {
              const stubPlan = planAcyclicContinuation(
                analysis,
                candidatePc,
                excludedStaticIds,
                remBlocks,
                stubLen,
                options,
                allowBackEdgeId,
                coldStaticIds,
              );
              if (stubPlan) {
                chosenPc = candidatePc;
                chosenSubPlan = stubPlan;
                chosenIsMedStub = true;
                break;
              }
            }
          }
        }
        if (!chosenSubPlan || chosenPc < 0) break;
        if (chosenIsMedStub) {
          loopMedStubCount++;
        }

        const subIr = liftRegion(rom, romLength, chosenSubPlan, profile, ir.nextValId);
        const baseIrId = ir.blocks.length;
        const basePlanId = planBlocks.length;
        const baseRawId = rawBlocks ? rawBlocks.length : 0;

        for (let i = 0; i < baseIrId; i++) {
          const block = ir.blocks[i];
          if (block) {
            block.term = rewriteTermExitToBlock(block.term, chosenPc, baseIrId);
          }
        }
        for (const subBlock of subIr.blocks) {
          ir.blocks.push(offsetIrBlock(subBlock, baseIrId));
        }
        ir.nextValId = subIr.nextValId;

        if (rawBlocks) {
          for (let i = 0; i < baseRawId; i++) {
            const block = rawBlocks[i];
            if (block) {
              block.term = rewriteTermExitToBlock(block.term, chosenPc, baseRawId);
            }
          }
          for (const subBlock of subIr.blocks) {
            rawBlocks.push(offsetIrBlock(cloneIrBlockShallow(subBlock), baseRawId));
          }
        }

        for (const subSpec of chosenSubPlan.blocks) {
          const localId = basePlanId + subSpec.id;
          planBlocks.push({
            id: localId,
            startPc: subSpec.startPc,
            endPc: subSpec.endPc,
            staticBlockId: subSpec.staticBlockId,
          });
          pcToLocalBlock.set(subSpec.startPc, localId);
          totalInstrs += subSpec.endPc - subSpec.startPc;
          if (subSpec.staticBlockId !== null) {
            excludedStaticIds.add(subSpec.staticBlockId);
          }
        }

        applyStackAndReoptimize(true);

        // Rewire in-loop helper returns that resolve back to a block already in the loop region.
        let rewiredReturn = false;
        const tryRewire = (block: IrBlock, targetPc: number): boolean => {
          const existingLocal = pcToLocalBlock.get(targetPc);
          if (existingLocal === undefined || existingLocal >= ir.blocks.length) {
            return false;
          }
          const nextTerm = rewriteTermExitToBlock(block.term, targetPc, existingLocal);
          if (nextTerm !== block.term) {
            block.term = nextTerm;
            return true;
          }
          return false;
        };
        for (let i = baseIrId; i < ir.blocks.length; i++) {
          const block = ir.blocks[i];
          if (!block) continue;
          const t = block.term;
          if (t.kind === 'Exit' && t.target.kind === 'Direct') {
            if (tryRewire(block, t.target.nextPc)) rewiredReturn = true;
          } else if (t.kind === 'BranchExit' && t.exitTarget.kind === 'Direct') {
            if (tryRewire(block, t.exitTarget.nextPc)) rewiredReturn = true;
          } else if (t.kind === 'ExitCond') {
            if (t.trueTarget.kind === 'Direct' && tryRewire(block, t.trueTarget.nextPc)) {
              rewiredReturn = true;
            }
            if (t.falseTarget.kind === 'Direct' && tryRewire(block, t.falseTarget.nextPc)) {
              rewiredReturn = true;
            }
          }
        }
        if (rewiredReturn) {
          applyStackAndReoptimize(true);
        }
      }
    }
    if (!ir.isLoopRegion && options.enableIndirectLoopClosing) {
      tryCloseLoopOnEntryPc(
        ir,
        initialPlan.entryPc,
        entryLowRamConsts,
        cfg.entryConstA,
        cfg.entryConstD,
      );
    }
    const preDce =
      cfg.shouldCapturePreDce?.(ir) === true
        ? {
            ir: cloneIrRegion(ir),
            planBlocks: [...planBlocks],
            pcToLocalBlock: new Map(pcToLocalBlock),
            excludedStaticIds: new Set(excludedStaticIds),
            totalInstrs,
          }
        : undefined;
    finalizeOptimizedRegion();
    return {
      plan: {
        entryPc: initialPlan.entryPc,
        blocks: planBlocks,
        pcToLocalBlock,
        isLoopRegion: ir.isLoopRegion,
        loopHeaderLocalId: ir.loopHeaderId,
      },
      optimizedIr: ir,
      ...(preDce ? { preDce } : {}),
      usedPointerGuard,
      pointers: buildRangePointersFromMap(ptrMap),
      totalEliminatedMemOps,
      totalNewlyGuardedOps,
      wasCapped,
      ...(rawBlocks
        ? {
            rawIr: {
              entryPc: initialPlan.entryPc,
              blocks: rawBlocks,
              isLoopRegion: initialPlan.isLoopRegion,
              loopHeaderId: initialPlan.loopHeaderLocalId,
              nextValId: ir.nextValId,
            },
          }
        : {}),
    };
  }

  applyStackAndReoptimize(!resumeFrom || cfg.forceInitialOpt === true);

  let closedOnEntry = false;
  for (let hop = 0; hop < options.maxContinuationHops; hop++) {
    const directExitPcs = collectDirectExitPcs(ir.blocks);
    const hasNonEntryDirectExit = directExitPcs.some((candidatePc) => {
      if (
        candidatePc === initialPlan.entryPc ||
        candidatePc >= romLength ||
        pcContainedInSpecs(planBlocks, candidatePc)
      ) {
        return false;
      }
      const candId = analysis.pcToBlockId[candidatePc] ?? -1;
      return candId < 0 || !coldStaticIds?.has(candId);
    });
    if (
      !hasNonEntryDirectExit &&
      options.enableIndirectLoopClosing &&
      tryCloseLoopOnEntryPc(
        ir,
        initialPlan.entryPc,
        entryLowRamConsts,
        cfg.entryConstA,
        cfg.entryConstD,
      )
    ) {
      closedOnEntry = true;
      break;
    }

    const remainingBlocks = options.maxAcyclicBlocks - planBlocks.length;
    const remainingInstrs = options.maxAcyclicInstrs - totalInstrs;
    if (remainingBlocks <= 0 || remainingInstrs <= 0) {
      if (hasNonEntryDirectExit) {
        wasCapped = true;
      }
      break;
    }

    let chosenPc = -1;
    let chosenSubPlan: RegionPlan | null = null;
    let chosenIsReinline = false;
    let chosenIsMedStub = false;
    for (const candidatePc of directExitPcs) {
      if (candidatePc >= romLength || candidatePc === initialPlan.entryPc) {
        continue;
      }
      const candId = analysis.pcToBlockId[candidatePc] ?? -1;
      if (candId >= 0 && coldStaticIds?.has(candId)) {
        continue;
      }
      const alreadyInRegion = pcContainedInSpecs(planBlocks, candidatePc);
      const isMedStub = candId >= 0 && isMediumIndirectStubBlock(analysis, candId);
      const canReinlineHelper =
        alreadyInRegion &&
        candId >= 0 &&
        isSmallIndirectHelperBlock(analysis, candId) &&
        (helperReinlineCounts.get(candidatePc) ?? 0) < MAX_HELPER_REINLINE_PER_PC;
      const canReinlineMedStub =
        alreadyInRegion &&
        isMedStub &&
        coldStaticIds !== undefined &&
        coldStaticIds.size > 0 &&
        acyclicMedStubCount < 1 &&
        (medStubReinlineCounts.get(candidatePc) ?? 0) < MAX_MED_STUB_REINLINE;
      if (alreadyInRegion && !canReinlineHelper && !canReinlineMedStub) {
        continue;
      }
      const planExcluded =
        (canReinlineHelper || canReinlineMedStub) && excludedStaticIds.has(candId)
          ? (() => {
              const copy = new Set(excludedStaticIds);
              copy.delete(candId);
              return copy;
            })()
          : excludedStaticIds;
      let subPlan = planAcyclicContinuation(
        analysis,
        candidatePc,
        planExcluded,
        remainingBlocks,
        remainingInstrs,
        options,
        allowBackEdgeId,
        coldStaticIds,
      );
      let usedMedStubSlack = false;
      if (!subPlan && isMedStub && candId >= 0) {
        const stubBlock = analysis.blocks[candId];
        const stubLen = stubBlock ? stubBlock.endPc - stubBlock.startPc : 0;
        if (
          stubLen > remainingInstrs &&
          acyclicMedStubCount < 1 &&
          stubLen <= remainingInstrs + MAX_ACYCLIC_STUB_SLACK_INSTRS
        ) {
          subPlan = planAcyclicContinuation(
            analysis,
            candidatePc,
            planExcluded,
            remainingBlocks,
            stubLen,
            options,
            allowBackEdgeId,
            coldStaticIds,
          );
          usedMedStubSlack = subPlan !== null;
        }
      }
      if (!subPlan && !alreadyInRegion && candId >= 0) {
        const startBlock = analysis.blocks[candId];
        if (
          startBlock &&
          !excludedStaticIds.has(candId) &&
          !analysis.loopsByHeader.has(candId) &&
          startBlock.endPc - startBlock.startPc > remainingInstrs
        ) {
          wasCapped = true;
        }
      }
      if (subPlan) {
        chosenPc = candidatePc;
        chosenSubPlan = subPlan;
        chosenIsReinline = canReinlineHelper || canReinlineMedStub;
        chosenIsMedStub = isMedStub && (canReinlineMedStub || usedMedStubSlack);
        if (subPlan.wasCapped) {
          wasCapped = true;
        }
        break;
      }
    }

    if (!chosenSubPlan || chosenPc < 0) {
      // P3 #11b: Unroll tiny constant-trip 1-block self-loops (e.g. RT$$LOCALS$LOOP, 1 <= D <= 8)
      // straight-line into the caller so constant propagation folds them to the fallthrough PC.
      let unrolled = false;
      for (const candidatePc of directExitPcs) {
        if (candidatePc >= romLength) continue;
        const candId = analysis.pcToBlockId[candidatePc] ?? -1;
        if (candId < 0 || analysis.loopsByHeader.get(candId)?.blockIds.size !== 1) continue;
        const srcBlk = ir.blocks.find((block) => {
          if (block.exitConstD === null) return false;
          const t = block.term;
          return (
            (t.kind === 'Exit' && isDirectPcTarget(t.target, candidatePc)) ||
            (t.kind === 'BranchExit' && isDirectPcTarget(t.exitTarget, candidatePc)) ||
            (t.kind === 'ExitCond' &&
              (isDirectPcTarget(t.trueTarget, candidatePc) ||
                isDirectPcTarget(t.falseTarget, candidatePc)))
          );
        });
        if (srcBlk?.exitConstD == null) continue;
        const loopInfo = analyzeConstantTripSelfLoop(
          rom,
          analysis,
          candidatePc,
          srcBlk.exitConstD,
          MAX_UNROLL_TRIPS,
        );
        if (!loopInfo) continue;
        const loopLen = loopInfo.block.endPc - loopInfo.block.startPc;
        if (loopInfo.trips > remainingBlocks || loopInfo.trips * loopLen > remainingInstrs) {
          continue;
        }
        const entryD = srcBlk.exitConstD;
        const baseIrId = ir.blocks.length;
        const basePlanId = planBlocks.length;
        const baseRawId = rawBlocks ? rawBlocks.length : 0;
        const singlePlan: RegionPlan = {
          entryPc: candidatePc,
          blocks: [
            {
              id: 0,
              startPc: loopInfo.block.startPc,
              endPc: loopInfo.block.endPc,
              staticBlockId: candId,
            },
          ],
          pcToLocalBlock: new Map(),
          isLoopRegion: false,
          loopHeaderLocalId: null,
        };
        for (let i = 0; i < baseIrId; i++) {
          const block = ir.blocks[i];
          if (block?.exitConstD === entryD) {
            block.term = rewriteTermExitToBlock(block.term, candidatePc, baseIrId);
          }
        }
        for (let k = 0; k < loopInfo.trips; k++) {
          const copyIr = liftRegion(rom, romLength, singlePlan, profile, ir.nextValId);
          const copyBlock = copyIr.blocks[0];
          if (!copyBlock) break;
          ir.nextValId = copyIr.nextValId;
          ir.blocks.push(offsetIrBlock(copyBlock, baseIrId + k));
          if (rawBlocks) {
            rawBlocks.push(offsetIrBlock(cloneIrBlockShallow(copyBlock), baseRawId + k));
          }
          planBlocks.push({
            id: basePlanId + k,
            startPc: loopInfo.block.startPc,
            endPc: loopInfo.block.endPc,
            staticBlockId: candId,
          });
          totalInstrs += loopLen;
        }
        for (let k = 0; k < loopInfo.trips - 1; k++) {
          const block = ir.blocks[baseIrId + k];
          if (block) {
            block.term = rewriteTermExitToBlock(block.term, candidatePc, baseIrId + k + 1);
          }
          if (rawBlocks) {
            const rBlk = rawBlocks[baseRawId + k];
            if (rBlk) {
              rBlk.term = rewriteTermExitToBlock(rBlk.term, candidatePc, baseRawId + k + 1);
            }
          }
        }
        if (rawBlocks) {
          for (let i = 0; i < baseRawId; i++) {
            const block = rawBlocks[i];
            if (block && ir.blocks[i]?.exitConstD === entryD) {
              block.term = rewriteTermExitToBlock(block.term, candidatePc, baseRawId);
            }
          }
        }
        applyStackAndReoptimize(true);
        // Only continue past an unrolled prologue loop when its fallthrough is a tiny
        // indirect-return tail (e.g. `RT$$LOCALS` -> `INC$PC$D`), so non-threaded function
        // bodies keep a clean `SP > LCL` disjoint boundary after local-slot allocation.
        const ftId = analysis.pcToBlockId[loopInfo.fallthroughPc & 0x7fff] ?? -1;
        const ftBlk = ftId >= 0 ? analysis.blocks[ftId] : undefined;
        const ftIsReturnTail =
          ftBlk !== undefined &&
          ftBlk.endPc - ftBlk.startPc <= 12 &&
          (ftBlk.hasIndirectExit ||
            ftBlk.succDirect.some((sid) => {
              const staticBlock = analysis.blocks[sid];
              return (
                staticBlock !== undefined &&
                staticBlock.hasIndirectExit &&
                staticBlock.endPc - staticBlock.startPc <= 12
              );
            }));
        if (!ftIsReturnTail && ftId >= 0) {
          excludedStaticIds.add(ftId);
        }
        unrolled = ftIsReturnTail;
        break;
      }
      if (!unrolled) {
        break;
      }
      continue;
    }

    if (chosenIsReinline) {
      if (chosenIsMedStub) {
        medStubReinlineCounts.set(chosenPc, (medStubReinlineCounts.get(chosenPc) ?? 0) + 1);
      } else {
        helperReinlineCounts.set(chosenPc, (helperReinlineCounts.get(chosenPc) ?? 0) + 1);
      }
    }
    if (chosenIsMedStub) {
      acyclicMedStubCount++;
    }

    const subIr = liftRegion(rom, romLength, chosenSubPlan, profile, ir.nextValId);
    const baseIrId = ir.blocks.length;
    const basePlanId = planBlocks.length;
    const baseRawId = rawBlocks ? rawBlocks.length : 0;

    for (let i = 0; i < baseIrId; i++) {
      const block = ir.blocks[i];
      if (block) {
        block.term = rewriteTermExitToBlock(block.term, chosenPc, baseIrId);
      }
    }
    for (const subBlock of subIr.blocks) {
      ir.blocks.push(offsetIrBlock(subBlock, baseIrId));
    }
    ir.nextValId = subIr.nextValId;

    if (rawBlocks) {
      for (let i = 0; i < baseRawId; i++) {
        const block = rawBlocks[i];
        if (block) {
          block.term = rewriteTermExitToBlock(block.term, chosenPc, baseRawId);
        }
      }
      for (const subBlock of subIr.blocks) {
        rawBlocks.push(offsetIrBlock(cloneIrBlockShallow(subBlock), baseRawId));
      }
    }

    for (const subSpec of chosenSubPlan.blocks) {
      const localId = basePlanId + subSpec.id;
      planBlocks.push({
        id: localId,
        startPc: subSpec.startPc,
        endPc: subSpec.endPc,
        staticBlockId: subSpec.staticBlockId,
      });
      pcToLocalBlock.set(subSpec.startPc, localId);
      totalInstrs += subSpec.endPc - subSpec.startPc;
      if (shouldExcludeStaticId(subSpec.staticBlockId) && subSpec.staticBlockId !== null) {
        excludedStaticIds.add(subSpec.staticBlockId);
      }
    }
    if (allowHelperReinline || chosenIsReinline) {
      const subEntryStaticId = chosenSubPlan.blocks[0]?.staticBlockId ?? null;
      if (subEntryStaticId !== null && !chosenIsReinline) {
        excludedStaticIds.add(subEntryStaticId);
      }
    }

    applyStackAndReoptimize(true);
  }

  if (!closedOnEntry && options.enableIndirectLoopClosing) {
    tryCloseLoopOnEntryPc(
      ir,
      initialPlan.entryPc,
      entryLowRamConsts,
      cfg.entryConstA,
      cfg.entryConstD,
    );
  }

  const preDce =
    cfg.shouldCapturePreDce?.(ir) === true
      ? {
          ir: cloneIrRegion(ir),
          planBlocks: [...planBlocks],
          pcToLocalBlock: new Map(pcToLocalBlock),
          excludedStaticIds: new Set(excludedStaticIds),
          totalInstrs,
        }
      : undefined;

  finalizeOptimizedRegion();

  const finalPlan: RegionPlan = {
    entryPc: initialPlan.entryPc,
    blocks: planBlocks,
    pcToLocalBlock,
    isLoopRegion: ir.isLoopRegion,
    loopHeaderLocalId: ir.loopHeaderId,
  };

  return {
    plan: finalPlan,
    optimizedIr: ir,
    ...(preDce ? { preDce } : {}),
    usedPointerGuard,
    pointers: buildRangePointersFromMap(ptrMap),
    totalEliminatedMemOps,
    totalNewlyGuardedOps,
    wasCapped,
    ...(rawBlocks
      ? {
          rawIr: {
            entryPc: initialPlan.entryPc,
            blocks: rawBlocks,
            isLoopRegion: false,
            loopHeaderId: null,
            nextValId: ir.nextValId,
          },
        }
      : {}),
  };
}

/**
 * Selects, lifts, fuses, and optimizes an SSA IR region starting at `entryPc`,
 * iteratively continuing acyclic traces across newly resolved direct exits.
 */
export function buildOptimizedRegion(
  rom: Uint16Array,
  romLength: number,
  analysis: RomStaticAnalysis,
  entryPc: number,
  profile: CompileProfile,
  options?: BuiltRegionOptions,
): BuiltRegionResult {
  const mergedPlanOptions: RegionPlanOptions = {
    ...DEFAULT_REGION_PLAN_OPTIONS,
    ...options?.planOptions,
  };
  const planOptions: RegionPlanOptions = {
    ...mergedPlanOptions,
    maxAcyclicBlocks: resolveEffectiveMaxAcyclicBlocks(
      analysis,
      mergedPlanOptions,
      options?.planOptions?.maxAcyclicBlocks !== undefined,
    ),
  };
  const initialPlan = planRegionAt(rom, analysis, entryPc, planOptions);
  const rawInitialIr = liftRegion(rom, romLength, initialPlan, profile, 0);
  const res = runRegionPipeline(rom, romLength, analysis, profile, {
    options: planOptions,
    captureRaw: options?.captureRawIr === true,
    initialPlan,
    rawInitialIr,
    useGuardedPointerSsa: false,
  });
  if (res.optimizedIr.blocks.length > 1) {
    const ibm = runInterBlockMemoryPass(res.optimizedIr, profile);
    if (ibm.changed) {
      optimizeRegion(res.optimizedIr, profile, {
        enableLinearFusion: planOptions.enableLinearFusion,
        eliminateExitLocals: true,
      });
    }
  }
  return {
    plan: res.plan,
    optimizedIr: res.optimizedIr,
    ...(res.rawIr ? { rawIr: res.rawIr } : {}),
  };
}

function countPlanInstrs(plan: RegionPlan): number {
  let count = 0;
  for (const b of plan.blocks) {
    count += b.endPc - b.startPc;
  }
  return count;
}

function canWrapGuardedLoop(
  fast: StructuredRegion,
  fallback: StructuredRegion,
  hoistLoopGuards: boolean,
): boolean {
  if (!fast.hasLoop || hoistLoopGuards) return true;
  return fast.body.kind === 'Loop' && fallback.body.kind !== 'DispatchLoop';
}

function buildPointerGuards(
  optimizedIr: IrRegion,
  pointers: readonly GuardedPointerRange[],
): GuardSpec[] | null {
  const byAddr = new Map<number, GuardedPointerRange>();
  for (const p of pointers) {
    byAddr.set(p.ramAddr, p);
  }
  for (const b of optimizedIr.blocks) {
    for (const op of b.ops) {
      if (op.kind === 'GetGuardBase' && !byAddr.has(op.ramAddr)) {
        const interval = optimizedIr.guardSafeByPtr?.get(op.ramAddr);
        if (!interval || interval.lo >= interval.hi) {
          return null;
        }
        byAddr.set(op.ramAddr, {
          ramAddr: op.ramAddr,
          kind: interval.lo >= HACK_RAM_SIZE ? 'VRAM' : 'PURE_RAM',
          safeLo: interval.lo,
          safeHi: interval.hi,
          minOffset: 0,
          maxOffset: 0,
          minInclusive: interval.lo,
          maxExclusive: interval.hi,
          accessCount: 0,
          hasStore: false,
        });
      }
    }
  }

  const ordered = Array.from(byAddr.values()).sort((a, b) => a.ramAddr - b.ramAddr);
  if (ordered.length === 0) {
    return null;
  }

  const guards: GuardSpec[] = [];
  for (const p of ordered) {
    if (p.safeLo >= p.safeHi) {
      return null;
    }
    const upperLimit = p.kind === 'VRAM' ? HACK_KBD_ADDR : HACK_RAM_SIZE;
    const minInclusive = Math.max(0, p.safeLo - p.minOffset);
    const maxExclusive = Math.min(upperLimit, p.safeHi - p.maxOffset);
    if (minInclusive >= maxExclusive) {
      return null;
    }
    guards.push({
      kind: 'Range',
      ramAddr: p.ramAddr,
      minInclusive,
      maxExclusive,
    });
  }

  // Pairwise Disjoint checks apply only between pure-RAM pointers (VRAM [16384..24576) is strictly
  // disjoint from pure RAM [0..16384), and VRAM pointers never alias-forward/DSE against each other).
  const dereferenced = ordered.filter((p) => p.accessCount > 0 && p.kind !== 'VRAM');
  for (let i = 0; i < dereferenced.length; i++) {
    const ptrA = dereferenced[i];
    if (!ptrA) continue;
    for (let j = i + 1; j < dereferenced.length; j++) {
      const ptrB = dereferenced[j];
      if (!ptrB || (!ptrA.hasStore && !ptrB.hasStore)) continue;
      // Non-overlapping safe intervals are already proven disjoint by their Range guards.
      if (ptrA.safeHi <= ptrB.safeLo || ptrB.safeHi <= ptrA.safeLo) continue;
      guards.push({
        kind: 'Disjoint',
        ramAddrA: ptrA.ramAddr,
        ramAddrB: ptrB.ramAddr,
        minOffA: ptrA.minOffset,
        maxOffA: ptrA.maxOffset,
        minOffB: ptrB.minOffset,
        maxOffB: ptrB.maxOffset,
      });
    }
  }

  return guards;
}

function injectPicSwitchTargets(
  resume: PipelineResumeState,
  targets: readonly number[],
): PipelineResumeState | null {
  const uniqueTargets: number[] = [];
  for (const t of targets) {
    const masked = t & 0x7fff;
    if (!uniqueTargets.includes(masked)) uniqueTargets.push(masked);
  }
  if (uniqueTargets.length === 0) {
    return null;
  }

  const clonedIr = cloneIrRegion(resume.ir);
  let rewroteAny = false;
  for (const b of clonedIr.blocks) {
    if (b.term.kind === 'Exit' && b.term.target.kind === 'Indirect') {
      const targetVal = b.term.target.targetVal;
      b.term = {
        kind: 'PicSwitch',
        targetVal,
        cases: uniqueTargets.map((targetPc) => ({ targetPc, internalBlock: null })),
        fallbackTarget: { kind: 'Indirect', targetVal },
      };
      rewroteAny = true;
    }
  }
  if (!rewroteAny) {
    return null;
  }
  return {
    ...resume,
    ir: clonedIr,
  };
}

function injectEntryConstReg(
  resume: PipelineResumeState,
  slot: LocalSlotId,
  expectedVal: number,
): PipelineResumeState | null {
  const clonedIr = cloneIrRegion(resume.ir);
  const b0 = clonedIr.blocks[0];
  if (!b0) return null;
  const val = toSigned16(expectedVal);
  let replaced = false;
  for (let i = 0; i < b0.ops.length; i++) {
    const op = b0.ops[i];
    if (!op) continue;
    if (op.kind === 'SetLocal' && op.slot === slot) {
      break;
    }
    if (op.kind === 'GetLocal' && op.slot === slot) {
      b0.ops[i] = { kind: 'Const16', dst: op.dst, value: val };
      replaced = true;
    }
  }
  if (!replaced) {
    return null;
  }
  return {
    ...resume,
    ir: clonedIr,
  };
}

function resolveEntryConstACandidate(
  analysis: RomStaticAnalysis,
  pc: number,
  ir: IrRegion,
  isIndirectRoot: boolean,
  options?: BuiltRegionOptions,
): number | null {
  if (
    options?.allowRegEq === false ||
    options?.allowRegEqA === false ||
    !entryBlockDerefsDynamicRamA(ir)
  ) {
    return null;
  }
  if (options?.liveA !== undefined) {
    return options.liveA >= 0 && options.liveA < HACK_RAM_SIZE ? options.liveA : null;
  }
  const staticA = analysis.entryConstA[pc] ?? NO_CONST_A;
  if (staticA !== NO_CONST_A && staticA >= 0 && staticA < HACK_RAM_SIZE) {
    return staticA;
  }
  if (
    isIndirectRoot &&
    analysis.dominantIndirectExitA !== null &&
    analysis.dominantIndirectExitA >= 0 &&
    analysis.dominantIndirectExitA < HACK_RAM_SIZE
  ) {
    return analysis.dominantIndirectExitA;
  }
  return null;
}

interface EntryConstDCandidate {
  readonly value: number;
  readonly useKind: EntryDUseKind;
  readonly isStatic: boolean;
  readonly isProfiled: boolean;
}

function resolveEntryConstDCandidate(
  analysis: RomStaticAnalysis,
  pc: number,
  ir: IrRegion,
  dominantIndirectRamAddr: number | null,
  entryPreds: number,
  options?: BuiltRegionOptions,
): EntryConstDCandidate | null {
  if (options?.allowRegEq === false || options?.allowRegEqD === false) {
    return null;
  }
  const useKind = classifyEntryDUse(ir);
  if (useKind === 'none') {
    return null;
  }
  const staticD = analysis.entryConstD[pc] ?? NO_CONST_D;
  if (staticD !== NO_CONST_D) {
    return { value: toSigned16(staticD), useKind, isStatic: true, isProfiled: false };
  }
  if (dominantIndirectRamAddr !== null && useKind !== 'data') {
    const domD = analysis.dominantIndirectExitDByRamAddr.get(dominantIndirectRamAddr);
    if (domD !== undefined) {
      return { value: toSigned16(domD), useKind, isStatic: true, isProfiled: false };
    }
  }
  if (
    options?.profiledEntryD !== undefined &&
    (useKind === 'indirect' || useKind === 'addr' || useKind === 'branch')
  ) {
    return {
      value: toSigned16(options.profiledEntryD),
      useKind,
      isStatic: false,
      isProfiled: true,
    };
  }
  if (options?.liveD !== undefined && useKind === 'indirect' && entryPreds <= 7) {
    return { value: toSigned16(options.liveD), useKind, isStatic: false, isProfiled: false };
  }
  return null;
}

function isGuardedPointerSsaWorthwhile(
  spec: InternalBuildOutput,
  baseline: InternalBuildOutput,
  baseIndirectCount: number,
  baseOpCount: number,
  allowRegEqModestWin: boolean,
): boolean {
  const resolvedIndirect = countIndirectExits(spec.optimizedIr) < baseIndirectCount;
  const closedLoop = spec.optimizedIr.isLoopRegion && !baseline.optimizedIr.isLoopRegion;
  const specOpCount = countRegionOps(spec.optimizedIr);
  const vramAccessCount = spec.pointers.reduce(
    (sum, p) => sum + (p.kind === 'VRAM' ? p.accessCount : 0),
    0,
  );
  const worthwhileVram =
    vramAccessCount >= 2 &&
    (spec.optimizedIr.isLoopRegion ||
      spec.totalEliminatedMemOps >= 2 ||
      specOpCount <= Math.floor(baseOpCount * 0.92));
  const worthwhileLoop =
    spec.optimizedIr.isLoopRegion &&
    (spec.totalNewlyGuardedOps >= 4 || spec.totalEliminatedMemOps >= 2);
  const worthwhileDseReduction =
    spec.totalNewlyGuardedOps >= 4 &&
    baseOpCount - specOpCount >= 4 &&
    specOpCount <= Math.floor(baseOpCount * 0.85);
  const worthwhileModest =
    allowRegEqModestWin &&
    spec.totalEliminatedMemOps >= 2 &&
    specOpCount <= Math.floor(baseOpCount * 0.88);
  return (
    closedLoop ||
    resolvedIndirect ||
    worthwhileVram ||
    worthwhileLoop ||
    worthwhileDseReduction ||
    worthwhileModest ||
    (spec.totalEliminatedMemOps >= 4 && specOpCount <= Math.floor(baseOpCount * 0.88)) ||
    spec.totalEliminatedMemOps >= 8
  );
}

/**
 * Compiles `entryPc` with baseline exact passes plus speculative Milestone 3 specializations
 * (guarded pointer ranges/disjointness, `GuardEq` threaded-PC tracing, profile-guided indirect
 * target PICs, and indirect loop closing) when enabled in `profile.speculativeGuards` and
 * provably beneficial.
 */
export function compileRegion(
  rom: Uint16Array,
  romLength: number,
  analysis: RomStaticAnalysis,
  entryPc: number,
  profile: CompileProfile,
  options?: BuiltRegionOptions,
): CompiledRegionResult {
  const mergedPlanOptions: RegionPlanOptions = {
    ...DEFAULT_REGION_PLAN_OPTIONS,
    ...options?.planOptions,
  };
  const planOptions: RegionPlanOptions = {
    ...mergedPlanOptions,
    maxAcyclicBlocks: resolveEffectiveMaxAcyclicBlocks(
      analysis,
      mergedPlanOptions,
      options?.planOptions?.maxAcyclicBlocks !== undefined,
    ),
  };
  const pc = entryPc & 0x7fff;
  const allowSpeculativeGuards = profile.speculativeGuards;
  const observedTargets = options?.observedIndirectTargets;
  const hasObservedTargets = observedTargets !== undefined && observedTargets.length > 0;
  let coldStaticIds: Set<number> | undefined;
  const rootStaticId = analysis.pcToBlockId[pc] ?? -1;
  if (options?.excludedPcs && options.excludedPcs.length > 0) {
    for (const exPc of options.excludedPcs) {
      const exId = analysis.pcToBlockId[exPc & 0x7fff] ?? -1;
      if (exId >= 0 && exId !== rootStaticId) {
        coldStaticIds ??= new Set<number>();
        coldStaticIds.add(exId);
      }
    }
  }
  const initialPlan = planRegionAt(rom, analysis, pc, planOptions, coldStaticIds);
  const rawInitialIr = liftRegion(rom, romLength, initialPlan, profile, 0);
  const entryStaticId = initialPlan.blocks[0]?.staticBlockId ?? -1;
  const entryPreds = entryStaticId >= 0 ? (analysis.blocks[entryStaticId]?.preds.length ?? 0) : 0;
  const isIndirectThreadedRoot = entryStaticId >= 0 && entryPreds === 0;

  const shouldCaptureBaselinePreDce = (ir: IrRegion): boolean =>
    allowSpeculativeGuards &&
    (hasObservedTargets ||
      (planOptions.enableGuardedPointerSsa &&
        (hasGuardedPointerCandidate(ir) ||
          entryBlockDerefsDynamicRamA(ir) ||
          classifyEntryDUse(ir) !== 'none')) ||
      (planOptions.enableGuardedTracing &&
        !ir.isLoopRegion &&
        ((pc > 0 && isIndirectThreadedRoot && detectEntryRamIndirectExitInfo(ir, false) !== null) ||
          classifyEntryDUse(ir) !== 'none')));

  let baseline = runRegionPipeline(rom, romLength, analysis, profile, {
    options: planOptions,
    captureRaw: options?.captureRawIr === true,
    shouldCapturePreDce: shouldCaptureBaselinePreDce,
    initialPlan,
    rawInitialIr,
    useGuardedPointerSsa: false,
    coldStaticIds,
  });
  let fallbackStructured = structureRegion(baseline.optimizedIr);
  if (
    initialPlan.isLoopRegion &&
    baseline.plan.blocks.length > initialPlan.blocks.length &&
    fallbackStructured.body.kind === 'DispatchLoop'
  ) {
    baseline = runRegionPipeline(rom, romLength, analysis, profile, {
      options: planOptions,
      captureRaw: options?.captureRawIr === true,
      shouldCapturePreDce: shouldCaptureBaselinePreDce,
      initialPlan,
      rawInitialIr,
      useGuardedPointerSsa: false,
      allowLoopContinuations: false,
      coldStaticIds,
    });
    fallbackStructured = structureRegion(baseline.optimizedIr);
  }
  const baseIndirectCount = countIndirectExits(baseline.optimizedIr);
  const baseOpCount = countRegionOps(baseline.optimizedIr);
  const entryDUseKind = classifyEntryDUse(baseline.preDce?.ir ?? baseline.optimizedIr);

  let cleanLoopBaseline: {
    readonly output: InternalBuildOutput;
    readonly structured: StructuredRegion;
    readonly indirectCount: number;
    readonly opCount: number;
  } | null = null;
  const getCleanLoopBaseline = (): {
    readonly output: InternalBuildOutput;
    readonly structured: StructuredRegion;
    readonly indirectCount: number;
    readonly opCount: number;
  } | null => {
    if (!initialPlan.isLoopRegion || baseline.plan.blocks.length <= initialPlan.blocks.length) {
      return null;
    }
    if (!cleanLoopBaseline) {
      const output = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        shouldCapturePreDce: shouldCaptureBaselinePreDce,
        initialPlan,
        rawInitialIr,
        useGuardedPointerSsa: false,
        allowLoopContinuations: false,
        coldStaticIds,
      });
      cleanLoopBaseline = {
        output,
        structured: structureRegion(output.optimizedIr),
        indirectCount: countIndirectExits(output.optimizedIr),
        opCount: countRegionOps(output.optimizedIr),
      };
    }
    return cleanLoopBaseline;
  };

  const finishResult = (
    plan: RegionPlan,
    optimizedIr: IrRegion,
    structured: StructuredRegion,
    guards: readonly GuardSpec[],
    wasCapped: boolean,
  ): CompiledRegionResult => ({
    plan,
    optimizedIr,
    ...(baseline.rawIr ? { rawIr: baseline.rawIr } : {}),
    structured: elideDemandWraps(
      lowerBranchlessSelects(
        optimizeIntervals(
          promoteLoopScalars(markStaticHalts(structured, rom, romLength, profile), profile),
          profile,
        ),
        { scope: planOptions.branchlessSelectScope ?? 'all' },
      ),
      profile,
    ),
    guards,
    wasCapped,
    entryDUseKind,
  });

  // M3b: GuardEq (profile-guided observed `ram[r] === val`, or static `ram[r] === entryPc`) +
  // optional layout-agnostic guarded pointer SSA.
  if (
    allowSpeculativeGuards &&
    planOptions.enableGuardedTracing &&
    !baseline.optimizedIr.isLoopRegion
  ) {
    const profileMonoTarget =
      observedTargets?.length === 1 ? (observedTargets[0] ?? 0) & 0x7fff : null;
    const entryRamInfo =
      profileMonoTarget !== null
        ? detectEntryRamIndirectExitInfo(baseline.optimizedIr, true)
        : pc > 0 && isIndirectThreadedRoot
          ? detectEntryRamIndirectExitInfo(baseline.optimizedIr, false)
          : null;

    if (entryRamInfo !== null) {
      const liveRam = options?.liveRam;
      let expectedValue = pc;
      if (profileMonoTarget !== null) {
        const liveVal =
          liveRam && entryRamInfo.ramAddr < liveRam.length
            ? liveRam[entryRamInfo.ramAddr]
            : undefined;
        expectedValue =
          liveVal !== undefined && ((liveVal + entryRamInfo.offset) & 0x7fff) === profileMonoTarget
            ? liveVal
            : (profileMonoTarget - entryRamInfo.offset) & 0x7fff;
      }

      const entryMap = new Map<number, number>([[entryRamInfo.ramAddr, expectedValue]]);
      const spec = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        initialPlan,
        rawInitialIr,
        resumeFrom: baseline.preDce,
        useGuardedPointerSsa: planOptions.enableGuardedPointerSsa,
        entryLowRamConsts: entryMap,
        liveRam: options?.liveRam,
        forceLiveEntryA: fallbackStructured.needsEntryA,
        forceLiveEntryD: fallbackStructured.needsEntryD,
        coldStaticIds,
      });
      const fastStructured = structureRegion(spec.optimizedIr);
      const resolvedIndirect = countIndirectExits(spec.optimizedIr) < baseIndirectCount;
      const closedLoop = spec.optimizedIr.isLoopRegion && !baseline.optimizedIr.isLoopRegion;
      const extraInstrs = countPlanInstrs(spec.plan) - countPlanInstrs(baseline.plan);
      const extraBlocks = spec.plan.blocks.length - baseline.plan.blocks.length;
      const worthwhileEq =
        profileMonoTarget !== null
          ? closedLoop
          : closedLoop ||
            extraBlocks >= 3 ||
            (extraBlocks >= 2 && extraInstrs >= 8) ||
            (resolvedIndirect && extraInstrs >= 4);

      const ptrGuards = spec.usedPointerGuard
        ? buildPointerGuards(spec.optimizedIr, spec.pointers)
        : [];
      if (ptrGuards !== null && worthwhileEq) {
        if (baseline.preDce) {
          const candD = resolveEntryConstDCandidate(
            analysis,
            pc,
            baseline.preDce.ir,
            entryRamInfo.ramAddr,
            entryPreds,
            options,
          );
          if (
            candD !== null &&
            (candD.useKind === 'addr' || candD.useKind === 'indirect' || candD.useKind === 'branch')
          ) {
            const regDResume = injectEntryConstReg(baseline.preDce, LocalSlot.D, candD.value);
            if (regDResume) {
              const specWithD = runRegionPipeline(rom, romLength, analysis, profile, {
                options: planOptions,
                captureRaw: false,
                initialPlan,
                rawInitialIr,
                resumeFrom: regDResume,
                useGuardedPointerSsa: planOptions.enableGuardedPointerSsa,
                entryLowRamConsts: entryMap,
                entryConstD: candD.value,
                forceInitialOpt: true,
                liveRam: options?.liveRam,
                forceLiveEntryA: fallbackStructured.needsEntryA,
                forceLiveEntryD: true,
                coldStaticIds,
              });
              const ptrGuardsWithD = specWithD.usedPointerGuard
                ? buildPointerGuards(specWithD.optimizedIr, specWithD.pointers)
                : [];
              const dLoopOk =
                !specWithD.optimizedIr.isLoopRegion ||
                checkBackEdgePreservesRegConst(specWithD.optimizedIr, LocalSlot.D, candD.value);
              const addsTinyIndirectSplit =
                countTinyIndirectExits(specWithD.optimizedIr, analysis) >
                countTinyIndirectExits(spec.optimizedIr, analysis);
              const improvesM3b =
                !addsTinyIndirectSplit &&
                (countUnguardedDynamicMemOps(specWithD.optimizedIr) <
                  countUnguardedDynamicMemOps(spec.optimizedIr) ||
                  countIndirectExits(specWithD.optimizedIr) <
                    countIndirectExits(spec.optimizedIr) ||
                  (specWithD.optimizedIr.isLoopRegion && !spec.optimizedIr.isLoopRegion) ||
                  countRegionOps(specWithD.optimizedIr) <=
                    Math.floor(countRegionOps(spec.optimizedIr) * 0.9));
              if (ptrGuardsWithD !== null && dLoopOk && improvesM3b) {
                const fastWithD = structureRegion(specWithD.optimizedIr);
                const guardsWithD: GuardSpec[] = [
                  { kind: 'Eq', ramAddr: entryRamInfo.ramAddr, expectedValue },
                  { kind: 'RegEq', slot: LocalSlot.D, expectedValue: candD.value },
                  ...ptrGuardsWithD,
                ];
                const hoistWithD =
                  fastWithD.hasLoop && areGuardsLoopInvariant(specWithD.optimizedIr, guardsWithD);
                if (canWrapGuardedLoop(fastWithD, fallbackStructured, hoistWithD)) {
                  return finishResult(
                    specWithD.plan,
                    specWithD.optimizedIr,
                    wrapGuardedRegion(guardsWithD, fastWithD, fallbackStructured, hoistWithD),
                    guardsWithD,
                    specWithD.wasCapped,
                  );
                }
              }
            }
          }
        }
        const guards: GuardSpec[] = [
          { kind: 'Eq', ramAddr: entryRamInfo.ramAddr, expectedValue },
          ...ptrGuards,
        ];
        const hoistGuards =
          fastStructured.hasLoop && areGuardsLoopInvariant(spec.optimizedIr, guards);
        if (canWrapGuardedLoop(fastStructured, fallbackStructured, hoistGuards)) {
          return finishResult(
            spec.plan,
            spec.optimizedIr,
            wrapGuardedRegion(guards, fastStructured, fallbackStructured, hoistGuards),
            guards,
            spec.wasCapped,
          );
        }
      }
    }
  }

  // M3d: Profile-guided Indirect-Exit Target PIC (`PicSwitch` / `SwitchPc`, up to 3 hot targets)
  // for jump tables, shift ladders, bytecode dispatchers, and bimorphic/trimorphic indirect exits.
  if (
    allowSpeculativeGuards &&
    planOptions.enableGuardedTracing &&
    hasObservedTargets &&
    baseIndirectCount > 0 &&
    !baseline.optimizedIr.isLoopRegion &&
    baseline.preDce
  ) {
    const picResume = injectPicSwitchTargets(baseline.preDce, observedTargets);
    if (picResume) {
      let spec = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        initialPlan,
        rawInitialIr,
        resumeFrom: picResume,
        useGuardedPointerSsa: planOptions.enableGuardedPointerSsa,
        liveRam: options?.liveRam,
        forceLiveEntryA: fallbackStructured.needsEntryA,
        forceLiveEntryD: fallbackStructured.needsEntryD,
        coldStaticIds,
      });
      const isWorthwhilePic = (candidate: InternalBuildOutput): boolean =>
        candidate.optimizedIr.isLoopRegion && !baseline.optimizedIr.isLoopRegion;

      if (isWorthwhilePic(spec)) {
        // Only pay the Range/Disjoint guard + duplicated fallback cost inside a PIC region
        // when guarded pointer SSA eliminates a meaningful number of memory operations.
        if (spec.usedPointerGuard && spec.totalEliminatedMemOps < 4) {
          spec = runRegionPipeline(rom, romLength, analysis, profile, {
            options: planOptions,
            captureRaw: false,
            initialPlan,
            rawInitialIr,
            resumeFrom: picResume,
            useGuardedPointerSsa: false,
            liveRam: options?.liveRam,
            forceLiveEntryA: fallbackStructured.needsEntryA,
            forceLiveEntryD: fallbackStructured.needsEntryD,
            coldStaticIds,
          });
        }
        const fastStructured = structureRegion(spec.optimizedIr);
        if (spec.usedPointerGuard) {
          const ptrGuards = buildPointerGuards(spec.optimizedIr, spec.pointers);
          const hoistGuards =
            ptrGuards !== null &&
            fastStructured.hasLoop &&
            areGuardsLoopInvariant(spec.optimizedIr, ptrGuards);
          if (
            ptrGuards !== null &&
            canWrapGuardedLoop(fastStructured, fallbackStructured, hoistGuards)
          ) {
            return finishResult(
              spec.plan,
              spec.optimizedIr,
              wrapGuardedRegion(ptrGuards, fastStructured, fallbackStructured, hoistGuards),
              ptrGuards,
              spec.wasCapped,
            );
          }
        } else if (isWorthwhilePic(spec)) {
          return finishResult(spec.plan, spec.optimizedIr, fastStructured, [], spec.wasCapped);
        }
      }
    }
  }

  // M3c: Entry-register `RegEq(A)` specialization (unlocking Stack SSA & indirect exits on
  // `A=0;JMP` / `AM=M-1` patterns) followed by layout-agnostic Guarded Pointer SSA.
  if (allowSpeculativeGuards && planOptions.enableGuardedPointerSsa && baseline.preDce) {
    const tryRegACandidate = (
      bOut: InternalBuildOutput,
      bFallback: StructuredRegion,
      bIndirect: number,
      bOps: number,
    ): CompiledRegionResult | null => {
      if (!bOut.preDce) return null;
      const candidateA = resolveEntryConstACandidate(
        analysis,
        pc,
        bOut.preDce.ir,
        isIndirectThreadedRoot,
        options,
      );
      if (
        candidateA === null ||
        (bOut.preDce.ir.isLoopRegion &&
          !checkBackEdgePreservesRegConst(bOut.preDce.ir, LocalSlot.A, candidateA))
      ) {
        return null;
      }
      const regResume = injectEntryConstReg(bOut.preDce, LocalSlot.A, candidateA);
      if (!regResume) return null;
      const spec = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        initialPlan,
        rawInitialIr,
        resumeFrom: regResume,
        useGuardedPointerSsa: true,
        entryConstA: candidateA,
        forceInitialOpt: true,
        liveRam: options?.liveRam,
        forceLiveEntryA: true,
        forceLiveEntryD: bFallback.needsEntryD,
        allowLoopContinuations: false,
        coldStaticIds,
      });
      const fastStructured = structureRegion(spec.optimizedIr);
      if (fastStructured.body.kind === 'DispatchLoop') {
        return null;
      }
      const ptrGuards = spec.usedPointerGuard
        ? buildPointerGuards(spec.optimizedIr, spec.pointers)
        : [];
      if (ptrGuards !== null && isGuardedPointerSsaWorthwhile(spec, bOut, bIndirect, bOps, true)) {
        const guards: GuardSpec[] = [
          { kind: 'RegEq', slot: LocalSlot.A, expectedValue: candidateA },
          ...ptrGuards,
        ];
        const hoistGuards =
          fastStructured.hasLoop && areGuardsLoopInvariant(spec.optimizedIr, guards);
        if (canWrapGuardedLoop(fastStructured, bFallback, hoistGuards)) {
          return finishResult(
            spec.plan,
            spec.optimizedIr,
            wrapGuardedRegion(guards, fastStructured, bFallback, hoistGuards),
            guards,
            spec.wasCapped,
          );
        }
      }
      return null;
    };

    const primaryRes = tryRegACandidate(
      baseline,
      fallbackStructured,
      baseIndirectCount,
      baseOpCount,
    );
    if (primaryRes) {
      return primaryRes;
    }
    const cleanLoop = getCleanLoopBaseline();
    if (cleanLoop?.output.preDce) {
      const retryRes = tryRegACandidate(
        cleanLoop.output,
        cleanLoop.structured,
        cleanLoop.indirectCount,
        cleanLoop.opCount,
      );
      if (retryRes) {
        return retryRes;
      }
    }
  }

  // M3c: Entry-register `RegEq(D)` specialization (folding dynamic `d`-offset RAM accesses and
  // resolving indirect `d` exits) followed by layout-agnostic Guarded Pointer SSA.
  if (allowSpeculativeGuards && planOptions.enableGuardedPointerSsa && baseline.preDce) {
    const tryRegDCandidate = (
      bOut: InternalBuildOutput,
      bFallback: StructuredRegion,
      bIndirect: number,
      bOps: number,
    ): CompiledRegionResult | null => {
      if (!bOut.preDce) return null;
      const candD = resolveEntryConstDCandidate(
        analysis,
        pc,
        bOut.preDce.ir,
        null,
        entryPreds,
        options,
      );
      if (
        candD === null ||
        (bOut.preDce.ir.isLoopRegion &&
          !checkBackEdgePreservesRegConst(bOut.preDce.ir, LocalSlot.D, candD.value))
      ) {
        return null;
      }
      const regDResume = injectEntryConstReg(bOut.preDce, LocalSlot.D, candD.value);
      if (!regDResume) return null;
      const spec = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        initialPlan,
        rawInitialIr,
        resumeFrom: regDResume,
        useGuardedPointerSsa: true,
        entryConstD: candD.value,
        forceInitialOpt: true,
        liveRam: options?.liveRam,
        forceLiveEntryA: bFallback.needsEntryA,
        forceLiveEntryD: true,
        allowLoopContinuations: false,
        coldStaticIds,
      });
      const fastStructured = structureRegion(spec.optimizedIr);
      if (fastStructured.body.kind === 'DispatchLoop') {
        return null;
      }
      const ptrGuards = spec.usedPointerGuard
        ? buildPointerGuards(spec.optimizedIr, spec.pointers)
        : [];
      const baseDynMem = countUnguardedDynamicMemOps(bOut.optimizedIr);
      const specDynMem = countUnguardedDynamicMemOps(spec.optimizedIr);
      const resolvedIndirect = countIndirectExits(spec.optimizedIr) < bIndirect;
      const closedLoop = spec.optimizedIr.isLoopRegion && !bOut.optimizedIr.isLoopRegion;
      const extraInstrs = countPlanInstrs(spec.plan) - countPlanInstrs(bOut.plan);
      const specOpCount = countRegionOps(spec.optimizedIr);
      const addsTinyIndirectSplit =
        countTinyIndirectExits(spec.optimizedIr, analysis) >
        countTinyIndirectExits(bOut.optimizedIr, analysis);
      const worthwhileD =
        !addsTinyIndirectSplit &&
        (closedLoop ||
          (resolvedIndirect &&
            (extraInstrs >= 4 || spec.plan.blocks.length > bOut.plan.blocks.length)) ||
          (specDynMem < baseDynMem &&
            (spec.optimizedIr.isLoopRegion ||
              specOpCount <= Math.floor(bOps * 0.95) ||
              spec.totalNewlyGuardedOps > 0)) ||
          ((candD.isStatic || candD.isProfiled) &&
            bOps - specOpCount >= 4 &&
            specOpCount <= Math.floor(bOps * 0.85)));
      if (ptrGuards !== null && worthwhileD) {
        const guards: GuardSpec[] = [
          { kind: 'RegEq', slot: LocalSlot.D, expectedValue: candD.value },
          ...ptrGuards,
        ];
        const hoistGuards =
          fastStructured.hasLoop && areGuardsLoopInvariant(spec.optimizedIr, guards);
        if (canWrapGuardedLoop(fastStructured, bFallback, hoistGuards)) {
          return finishResult(
            spec.plan,
            spec.optimizedIr,
            wrapGuardedRegion(guards, fastStructured, bFallback, hoistGuards),
            guards,
            spec.wasCapped,
          );
        }
      }
      return null;
    };

    const primaryRes = tryRegDCandidate(
      baseline,
      fallbackStructured,
      baseIndirectCount,
      baseOpCount,
    );
    if (primaryRes) {
      return primaryRes;
    }
    const cleanLoop = getCleanLoopBaseline();
    if (cleanLoop?.output.preDce) {
      const retryRes = tryRegDCandidate(
        cleanLoop.output,
        cleanLoop.structured,
        cleanLoop.indirectCount,
        cleanLoop.opCount,
      );
      if (retryRes) {
        return retryRes;
      }
    }
  }

  // M3c: Layout-agnostic Guarded Pointer SSA (`Range` + symmetric `Disjoint` checks).
  if (
    allowSpeculativeGuards &&
    planOptions.enableGuardedPointerSsa &&
    hasGuardedPointerCandidate(baseline.optimizedIr)
  ) {
    const tryGuardedLoopCandidate = (
      bOut: InternalBuildOutput,
      bFallback: StructuredRegion,
      bIndirect: number,
      bOps: number,
    ): CompiledRegionResult | null => {
      const spec = runRegionPipeline(rom, romLength, analysis, profile, {
        options: planOptions,
        captureRaw: false,
        initialPlan,
        rawInitialIr,
        resumeFrom: bOut.preDce,
        useGuardedPointerSsa: true,
        liveRam: options?.liveRam,
        forceLiveEntryA: bFallback.needsEntryA,
        forceLiveEntryD: bFallback.needsEntryD,
        allowLoopContinuations: false,
        coldStaticIds,
      });
      const fastStructured = structureRegion(spec.optimizedIr);
      if (fastStructured.body.kind === 'DispatchLoop') {
        return null;
      }
      const worthwhile = isGuardedPointerSsaWorthwhile(spec, bOut, bIndirect, bOps, false);
      const ptrGuards = spec.usedPointerGuard
        ? buildPointerGuards(spec.optimizedIr, spec.pointers)
        : null;
      const hoistGuards =
        ptrGuards !== null &&
        fastStructured.hasLoop &&
        areGuardsLoopInvariant(spec.optimizedIr, ptrGuards);
      if (
        ptrGuards !== null &&
        worthwhile &&
        canWrapGuardedLoop(fastStructured, bFallback, hoistGuards)
      ) {
        return finishResult(
          spec.plan,
          spec.optimizedIr,
          wrapGuardedRegion(ptrGuards, fastStructured, bFallback, hoistGuards),
          ptrGuards,
          spec.wasCapped,
        );
      }
      return null;
    };

    const primaryRes = tryGuardedLoopCandidate(
      baseline,
      fallbackStructured,
      baseIndirectCount,
      baseOpCount,
    );
    if (primaryRes) {
      return primaryRes;
    }
    const cleanLoop = getCleanLoopBaseline();
    if (cleanLoop && hasGuardedPointerCandidate(cleanLoop.output.optimizedIr)) {
      const retryRes = tryGuardedLoopCandidate(
        cleanLoop.output,
        cleanLoop.structured,
        cleanLoop.indirectCount,
        cleanLoop.opCount,
      );
      if (retryRes) {
        return retryRes;
      }
    }
  }

  if (baseline.optimizedIr.blocks.length > 1) {
    const ibm = runInterBlockMemoryPass(baseline.optimizedIr, profile);
    if (ibm.changed) {
      optimizeRegion(baseline.optimizedIr, profile, {
        enableLinearFusion: planOptions.enableLinearFusion,
        eliminateExitLocals: true,
      });
      fallbackStructured = structureRegion(baseline.optimizedIr);
    }
  }
  return finishResult(
    baseline.plan,
    baseline.optimizedIr,
    fallbackStructured,
    [],
    baseline.wasCapped,
  );
}
