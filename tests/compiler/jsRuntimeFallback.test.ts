/**
 * Purpose: Verifies that `JsJitRuntime` safely catches unexpected speculative-compilation errors
 * and falls back to non-speculative compilation with exact Interpreter parity instead of crashing.
 */

import { describe, expect, it, vi } from 'vitest';
import type * as PipelineModule from '../../src/compiler/pipeline.js';

vi.mock('../../src/compiler/pipeline.js', async (importOriginal) => {
  const actual = await importOriginal<typeof PipelineModule>();
  const wrappedCompile: typeof PipelineModule.compileRegion = (
    rom,
    romLength,
    analysis,
    entryPc,
    profile,
    options,
  ) => {
    if (profile.speculativeGuards) {
      throw new Error('Simulated speculative compiler failure');
    }
    return actual.compileRegion(rom, romLength, analysis, entryPc, profile, options);
  };
  return {
    ...actual,
    compileRegion: vi.fn(wrappedCompile),
  };
});

import * as jsEmitter from '../../src/compiler/js/jsEmitter.js';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  IllegalAccessMode,
} from '../../src/engine/memory/memoryLayout.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';

describe('JsJitRuntime compile safety fallback', () => {
  it('recovers via non-speculative fallback when speculative compilation throws', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const rom = assembleHackAsm(`
        @5
        D=A
        @R0
        M=D
        (LOOP)
        @R1
        M=M+1
        @R0
        DM=M-1
        @LOOP
        D;JGT
        (HALT)
        @HALT
        0;JMP
      `);

      const refAlloc = createSharedMemory(false);
      const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
      const jitAlloc = createSharedMemory(false);
      const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);

      refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
      jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

      const refCpu = new HackInterpreter(refViews);
      const jitCpu = new HackInterpreter(jitViews);
      const jit = new JsJitRuntime(jitViews, jitCpu);

      refCpu.loadRom(rom.instructions);
      jitCpu.loadRom(rom.instructions);
      jit.onRomLoaded(rom.instructions.length);

      // Run > EXACT_SAFETY_MARGIN (300) cycles so JIT compilation is invoked.
      const refRes = refCpu.runCycles(500, false);
      const jitRes = jit.runCycles(500, true);

      expect(warnSpy).toHaveBeenCalled();
      expect(jitRes.fault).toBeNull();
      expect(jitRes.cyclesExecuted).toBe(refRes.cyclesExecuted);
      expect(jitCpu.regA).toBe(refCpu.regA);
      expect(jitCpu.regD).toBe(refCpu.regD);
      expect(jitCpu.regPc).toBe(refCpu.regPc);
      expect(jitViews.ram[0]).toBe(refViews.ram[0]);
      expect(jitViews.ram[1]).toBe(refViews.ram[1]);
      expect(jitViews.ram[1]).toBe(5);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('yields cleanly after the active outer poll quantum when EXTERNAL_EVENT_EPOCH bumps mid-slice', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const origEmit = jsEmitter.emitJsRegion;
    let bumped = false;
    const emitSpy = vi
      .spyOn(jsEmitter, 'emitJsRegion')
      .mockImplementation((structured, analysis, profile, options) => {
        const res = origEmit(structured, analysis, profile, options);
        const origFn = res.fn;
        return {
          ...res,
          fn: (ram, state) => {
            if (!bumped && jitViews.ctrl[CtrlIndex.EXTERNAL_EVENT_EPOCH] === 0) {
              bumped = true;
              Atomics.add(jitViews.ctrl, CtrlIndex.EXTERNAL_EVENT_EPOCH, 1);
            }
            return origFn(ram, state);
          },
        };
      });

    const rom = assembleHackAsm(`
      @R0
      M=0
      (LOOP)
      @R0
      M=M+1
      @LOOP
      0;JMP
    `);

    const refAlloc = createSharedMemory(true);
    const refViews = attachMemoryViews(refAlloc.buffer, refAlloc.isShared);
    const jitAlloc = createSharedMemory(true);
    const jitViews = attachMemoryViews(jitAlloc.buffer, jitAlloc.isShared);
    refViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;
    jitViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = IllegalAccessMode.IGNORE;

    try {
      const refCpu = new HackInterpreter(refViews);
      const jitCpu = new HackInterpreter(jitViews);
      const jit = new JsJitRuntime(jitViews, jitCpu);
      refCpu.loadRom(rom.instructions);
      jitCpu.loadRom(rom.instructions);
      jit.onRomLoaded(rom.instructions.length);
      jit.setSafepointPollCycles(4096);

      const jitRes = jit.runCycles(20_000, false);
      expect(bumped).toBe(true);
      expect(jitRes.fault).toBeNull();
      expect(jitRes.cyclesExecuted).toBeGreaterThanOrEqual(4096);
      expect(jitRes.cyclesExecuted).toBeLessThan(8192);

      refCpu.runCycles(jitRes.cyclesExecuted, false);
      expect(jitCpu.regA).toBe(refCpu.regA);
      expect(jitCpu.regD).toBe(refCpu.regD);
      expect(jitCpu.regPc).toBe(refCpu.regPc);
      expect(jitCpu.cycles).toBe(refCpu.cycles);
      expect(jitViews.ram[0]).toBe(refViews.ram[0]);
    } finally {
      emitSpy.mockRestore();
      warnSpy.mockRestore();
    }
  });
});
