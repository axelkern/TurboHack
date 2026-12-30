/**
 * Purpose: Unit tests for the zero-dependency binary-to-WAT disassembler covering miss stub,
 * dispatch modules (tail-call & loop-trampoline), Ignore/Warn/Stop/MMIO-plugin region batches,
 * direct intra-module `return_call`, `br_table`, SLEB128 negatives, inline comments, and errors.
 */

import { describe, expect, it } from 'vitest';
import { analyzeRom } from '../../src/compiler/analyzer/staticAnalyzer.js';
import { compileRegion } from '../../src/compiler/pipeline.js';
import { makeCompileProfile } from '../../src/compiler/profile.js';
import type { StructuredRegion } from '../../src/compiler/structurer/structuredIr.js';
import { disassembleWasmToWat } from '../../src/compiler/wasm/wasmDisassembler.js';
import {
  emitWasmDispatchModule,
  emitWasmMissStubModule,
  emitWasmRegionBatch,
} from '../../src/compiler/wasm/wasmEmitter.js';
import {
  detectWasmCapabilities,
  encodeFuncExport,
  encodeFuncType,
  encodeFunctionBody,
  encodeSection,
  encodeVec,
  encodeWasmModule,
  WasmCodeWriter,
  WasmOp,
  WasmSectionId,
  WasmValType,
} from '../../src/compiler/wasm/wasmEncoder.js';
import { IllegalAccessMode } from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';

describe('wasmDisassembler', () => {
  it('disassembles miss stub and both tail-call and trampoline dispatch modules', () => {
    const missWat = disassembleWasmToWat(emitWasmMissStubModule());
    expect(missWat).toContain('(module');
    expect(missWat).toContain('(export "m" (func $m))');
    expect(missWat).toContain('i32.const 65536');
    expect(missWat).toContain('local.get $pc');
    expect(missWat).toContain('i32.or');

    const tailWat = disassembleWasmToWat(emitWasmDispatchModule(false, true));
    expect(tailWat).toContain('(import "env" "mem" (memory 7 16))');
    expect(tailWat).toContain('(import "env" "tbl" (table 32768 funcref))');
    expect(tailWat).toContain('(export "d" (func $d))');
    expect(tailWat).toContain('call_indirect (type 0)');
    expect(tailWat).not.toContain('loop');

    const loopWat = disassembleWasmToWat(emitWasmDispatchModule(true, false));
    expect(loopWat).toContain('(import "env" "mem" (memory 7 16 shared))');
    expect(loopWat).toContain('loop');
    expect(loopWat).toContain('br 1');
  });

  it('disassembles Ignore, Warn, Stop, MMIO plugin regions, and inline memory/label comments', () => {
    const rom = assembleHackAsm(
      `
      @24576
      D=M
      @16384
      M=D
      @24600
      D=M
      @24608
      M=D
      @R0
      M=D
      (DONE)
      @DONE
      0;JMP
      `,
      'wat-modes.asm',
    );
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);

    // Ignore mode (no function imports) + inline memory/label annotations.
    const ignoreProf = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const ignoreReg = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      ignoreProf,
    );
    const ignoreBytes = emitWasmRegionBatch(
      [{ entryPc: 0, structured: ignoreReg.structured, profile: ignoreProf }],
      { isSharedMemory: false, useTailCalls: true },
    );
    const ignoreWat = disassembleWasmToWat(ignoreBytes, {
      includeComments: true,
      labelByPc: rom.labelByPc,
      ramCommentByAddr: new Map([
        [0, 'SP'],
        [16, 'counter'],
      ]),
    });
    expect(ignoreWat).toContain('$region_pc_0');
    expect(ignoreWat).not.toContain('$env.onWarn');
    expect(ignoreWat).not.toContain('$env.mmioRead');
    expect(ignoreWat).toContain(';; RAM[0] (SP) / RAM base');
    expect(ignoreWat).toContain(';; VRAM[0] (RAM[16384])');
    expect(ignoreWat).toContain(';; KBD (RAM[24576])');

    // Active plugin MMIO comment on call $env.mmioRead.
    const pluginProfComment = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      true,
    );
    const pluginRegComment = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      pluginProfComment,
    );
    const pluginWatComment = disassembleWasmToWat(
      emitWasmRegionBatch(
        [{ entryPc: 0, structured: pluginRegComment.structured, profile: pluginProfComment }],
        { isSharedMemory: false, useTailCalls: true },
      ),
      {
        includeComments: true,
        ramCommentByAddr: new Map([[24600, 'RTC+0 Year']]),
      },
    );
    expect(pluginWatComment).toContain('call $env.mmioRead ;; RTC+0 Year (RAM[24600])');

    // Warn mode imports and calls $env.onWarn.
    const warnProf = makeCompileProfile(IllegalAccessMode.WARN, false, false, false);
    const warnReg = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, warnProf);
    const warnWat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: warnReg.structured, profile: warnProf }], {
        isSharedMemory: false,
        useTailCalls: true,
      }),
      { includeComments: true },
    );
    expect(warnWat).toContain('(import "env" "onWarn"');
    expect(warnWat).toContain('call $env.onWarn');
    expect(warnWat).toContain(';; scratch.warnings');

    // Stop mode emits fault scratch stores with readable comments.
    const stopProf = makeCompileProfile(IllegalAccessMode.STOP, false, false, false);
    const stopReg = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, stopProf);
    const stopWat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: stopReg.structured, profile: stopProf }], {
        isSharedMemory: false,
        useTailCalls: true,
      }),
      { includeComments: true },
    );
    expect(stopWat).toContain(';; scratch.faultCode');
    expect(stopWat).toContain(';; scratch.faultAddr');

    // Active MMIO plugins import and call $env.mmioRead and $env.mmioWrite.
    const pluginProf = makeCompileProfile(
      IllegalAccessMode.IGNORE,
      false,
      false,
      false,
      true,
      false,
      true,
    );
    const pluginReg = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      pluginProf,
    );
    const pluginWat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: pluginReg.structured, profile: pluginProf }], {
        isSharedMemory: false,
        useTailCalls: true,
      }),
    );
    expect(pluginWat).toContain('(import "env" "mmioRead"');
    expect(pluginWat).toContain('(import "env" "mmioWrite"');
    expect(pluginWat).toContain('call $env.mmioRead');
    expect(pluginWat).toContain('call $env.mmioWrite');
  });

  it('disassembles direct intra-module return_call with symbolic target names and label comments', () => {
    if (!detectWasmCapabilities().tailCall) {
      return;
    }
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
      'wat-direct.asm',
    );
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const prof = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const opts = {
      planOptions: { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
    };
    const r0 = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, prof, opts);
    const r4 = compileRegion(rom.instructions, rom.instructions.length, analysis, 4, prof, opts);

    const bytes = emitWasmRegionBatch(
      [
        { entryPc: 0, structured: r0.structured, profile: prof },
        { entryPc: 4, structured: r4.structured, profile: prof },
      ],
      { isSharedMemory: false, useTailCalls: true, enableDirectCalls: true },
    );
    const wat = disassembleWasmToWat(bytes, { includeComments: true, labelByPc: rom.labelByPc });
    expect(wat).toContain('return_call $region_pc_4 ;; TARGET');
    expect(wat).toContain('(func $region_pc_4 (type 0)');
  });

  it('disassembles br_table, select, i32.extend16_s, and negative SLEB128 i32.const cleanly', () => {
    const profile = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const dispatchRegion: StructuredRegion = {
      entryPc: 0,
      needsEntryA: false,
      needsEntryD: false,
      writesA: false,
      writesD: false,
      hasLoop: true,
      coveredPcs: [0, 1],
      body: {
        kind: 'DispatchLoop',
        label: 'D0',
        cases: [
          {
            blockId: 0,
            body: { kind: 'SetDispatch', targetBlock: 1 },
          },
          {
            blockId: 1,
            body: { kind: 'Exit', target: { kind: 'Direct', nextPc: 0 } },
          },
        ],
      },
    };
    const dispatchWat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: dispatchRegion, profile }], {
        isSharedMemory: false,
        useTailCalls: true,
      }),
    );
    expect(dispatchWat).toContain('br_table ');

    const fnType = encodeFuncType([WasmValType.I32], [WasmValType.I32]);
    const code = new WasmCodeWriter(24);
    code.localGet(0);
    code.i32Const(-42);
    code.localGet(0);
    code.op(WasmOp.SELECT);
    code.op(WasmOp.I32_EXTEND16_S);
    code.end();
    const customBytes = encodeWasmModule([
      encodeSection(WasmSectionId.TYPE, encodeVec([fnType])),
      encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0])),
      encodeSection(WasmSectionId.EXPORT, encodeVec([encodeFuncExport('f', 0)])),
      encodeSection(WasmSectionId.CODE, encodeVec([encodeFunctionBody(0, code.toUint8Array())])),
    ]);
    const customWat = disassembleWasmToWat(customBytes);
    expect(customWat).toContain('i32.const -42');
    expect(customWat).toContain('select');
    expect(customWat).toContain('i32.extend16_s');
  });

  it('rejects malformed or truncated WASM binaries with clear errors', () => {
    expect(() => disassembleWasmToWat(new Uint8Array([0, 1, 2]))).toThrow(/too short/i);
    expect(() => disassembleWasmToWat(new Uint8Array([1, 2, 3, 4, 1, 0, 0, 0]))).toThrow(
      /invalid wasm magic/i,
    );
    expect(() =>
      disassembleWasmToWat(new Uint8Array([0x00, 0x61, 0x73, 0x6d, 2, 0, 0, 0])),
    ).toThrow(/unsupported wasm binary version/i);
    expect(() =>
      disassembleWasmToWat(new Uint8Array([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 1, 10, 1])),
    ).toThrow(/unexpected eof/i);
  });

  it('elides dead A/D registers on hot tail-call exits while preserving cold and fault exits', () => {
    if (!detectWasmCapabilities().tailCall) {
      return;
    }
    const rom = assembleHackAsm(
      `
      @R0
      D=M
      @1234
      A=A+1
      @TARGET
      0;JMP
      (TARGET)
      @77
      D=A
      @R1
      M=D
      (DONE)
      @DONE
      0;JMP
      `,
      'kills-ad.asm',
    );
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const targetPc = 6;
    expect(analysis.killsA[targetPc]).toBe(1);
    expect(analysis.killsD[targetPc]).toBe(1);

    const opts = {
      planOptions: { maxAcyclicBlocks: 1, maxContinuationHops: 0, enableLinearFusion: false },
    };
    const ignoreProf = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const r0 = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      0,
      ignoreProf,
      opts,
    );
    const rT = compileRegion(
      rom.instructions,
      rom.instructions.length,
      analysis,
      targetPc,
      ignoreProf,
      opts,
    );

    const withKills = disassembleWasmToWat(
      emitWasmRegionBatch(
        [
          { entryPc: 0, structured: r0.structured, profile: ignoreProf },
          { entryPc: targetPc, structured: rT.structured, profile: ignoreProf },
        ],
        {
          isSharedMemory: false,
          useTailCalls: true,
          killsA: analysis.killsA,
          killsD: analysis.killsD,
        },
      ),
    );
    const fn0 = withKills.split('(func $region_pc_6')[0] ?? '';
    // Hot branch passes (targetPc, 0, 0, budget) via return_call.
    expect(fn0).toMatch(
      /i32\.const 6\s+i32\.const 0\s+i32\.const 0\s+local\.get \d+\s+return_call \$region_pc_6/,
    );
    // Cold return (budget <= 0) keeps exact D loaded from RAM[0] (not i32.const 0).
    expect(fn0).toMatch(/i32\.const 6\s+i32\.const 6\s+local\.get \d+\s+local\.get \d+\s+return/);

    // WARN and STOP modes never elide A/D even when killsA/killsD are set.
    for (const mode of [IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      const prof = makeCompileProfile(mode, false, false, false);
      const mr0 = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, prof, opts);
      const mrT = compileRegion(
        rom.instructions,
        rom.instructions.length,
        analysis,
        targetPc,
        prof,
        opts,
      );
      const wat = disassembleWasmToWat(
        emitWasmRegionBatch(
          [
            { entryPc: 0, structured: mr0.structured, profile: prof },
            { entryPc: targetPc, structured: mrT.structured, profile: prof },
          ],
          {
            isSharedMemory: false,
            useTailCalls: true,
            killsA: analysis.killsA,
            killsD: analysis.killsD,
          },
        ),
      );
      const mFn0 = wat.split('(func $region_pc_6')[0] ?? '';
      expect(mFn0).not.toMatch(/i32\.const 6\s+i32\.const 0\s+i32\.const 0/);
    }
  });

  it('folds guarded stack offsets via hoisted g<<1 byte base and shrinks single-use stack forwarding', () => {
    // Promoted stack loop reading/writing RAM[SP-1] and RAM[SP-2].
    const stackRom = assembleHackAsm(
      `
      (LOOP)
      @SP
      A=M-1
      D=M
      A=A-1
      M=D+M
      @LOOP
      0;JMP
      `,
      'guarded-fold.asm',
    );
    const liveRam = new Int16Array(32768);
    liveRam[0] = 258;
    const stackAnalysis = analyzeRom(stackRom.instructions, stackRom.instructions.length);
    const prof = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const stackReg = compileRegion(
      stackRom.instructions,
      stackRom.instructions.length,
      stackAnalysis,
      0,
      prof,
      { liveRam },
    );
    const stackWat = disassembleWasmToWat(
      emitWasmRegionBatch([{ entryPc: 0, structured: stackReg.structured, profile: prof }], {
        isSharedMemory: false,
        useTailCalls: true,
      }),
    );
    // Hoisted byte base (g << 1) feeds offset=4094 (SP-1) and offset=4092 (SP-2) directly.
    expect(stackWat).toContain('i32.shl');
    expect(stackWat).toContain('i32.load16_s offset=4094');
    expect(stackWat).toContain('i32.load16_s offset=4092');
    expect(stackWat).toContain('i32.store16 offset=4092');

    // Straight-line single-use chain: stack forwarding emits fewer bytes & fewer local.set ops.
    const chainRom = assembleHackAsm(
      `
      @R0
      D=M
      D=D+1
      D=D+1
      @R1
      D=D+M
      @R2
      M=D
      (DONE)
      @DONE
      0;JMP
      `,
      'stack-fwd.asm',
    );
    const chainAnalysis = analyzeRom(chainRom.instructions, chainRom.instructions.length);
    const chainReg = compileRegion(
      chainRom.instructions,
      chainRom.instructions.length,
      chainAnalysis,
      0,
      prof,
    );
    const noFwd = emitWasmRegionBatch(
      [{ entryPc: 0, structured: chainReg.structured, profile: prof }],
      { isSharedMemory: false, useTailCalls: true, enableStackForwarding: false },
    );
    const withFwd = emitWasmRegionBatch(
      [{ entryPc: 0, structured: chainReg.structured, profile: prof }],
      { isSharedMemory: false, useTailCalls: true, enableStackForwarding: true },
    );
    expect(withFwd.length).toBeLessThan(noFwd.length);
    const setsNoFwd = (disassembleWasmToWat(noFwd).match(/local\.set/g) ?? []).length;
    const setsWithFwd = (disassembleWasmToWat(withFwd).match(/local\.set/g) ?? []).length;
    expect(setsWithFwd).toBeLessThan(setsNoFwd);
  });

  it('splits top-level Guard fallbacks out-of-line for smaller hot functions', () => {
    const rom = assembleHackAsm(
      `
      @R1
      A=M
      D=M
      @R2
      A=M
      M=D
      @R1
      A=M
      D=M
      @R2
      A=M
      M=M+D
      @R1
      A=M
      D=M
      @R2
      A=M
      M=M+D
      @R1
      A=M
      D=M
      @R2
      A=M
      M=M+D
      (DONE)
      @DONE
      0;JMP
      `,
      'ool-guard.asm',
    );
    const liveRam = new Int16Array(32768);
    liveRam[1] = 200;
    liveRam[2] = 300;
    const analysis = analyzeRom(rom.instructions, rom.instructions.length);
    const prof = makeCompileProfile(IllegalAccessMode.IGNORE, false, false, false);
    const reg = compileRegion(rom.instructions, rom.instructions.length, analysis, 0, prof, {
      liveRam,
    });
    expect(reg.structured.body.kind).toBe('Guard');

    const inlineBytes = emitWasmRegionBatch(
      [{ entryPc: 0, structured: reg.structured, profile: prof }],
      { isSharedMemory: false, useTailCalls: true, outOfLineGuardFallback: false },
    );
    const oolTailBytes = emitWasmRegionBatch(
      [{ entryPc: 0, structured: reg.structured, profile: prof }],
      { isSharedMemory: false, useTailCalls: true, outOfLineGuardFallback: true },
    );
    const oolCallBytes = emitWasmRegionBatch(
      [{ entryPc: 0, structured: reg.structured, profile: prof }],
      { isSharedMemory: false, useTailCalls: false, outOfLineGuardFallback: true },
    );

    const inlineWat = disassembleWasmToWat(inlineBytes);
    const oolTailWat = disassembleWasmToWat(oolTailBytes);
    const oolCallWat = disassembleWasmToWat(oolCallBytes);

    expect(inlineWat).not.toContain('(func $func_1');
    expect(oolTailWat).toContain('(func $func_1');
    expect(oolTailWat).toContain('return_call $func_1');
    expect(oolCallWat).toContain('(func $func_1');
    expect(oolCallWat).toMatch(/call \$func_1\s+return/);

    // Hot region function shrinks when fallbackBranch moves out-of-line.
    const inlineHot = inlineWat.split('(func $region_pc_0')[1] ?? '';
    const oolHot =
      (oolTailWat.split('(func $region_pc_0')[1] ?? '').split('(func $func_1')[0] ?? '';
    expect(oolHot.length).toBeLessThan(inlineHot.length);
  });
});
