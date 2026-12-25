/**
 * Purpose: Comprehensive unit and differential tests for the MMIO plugin framework (`MmioBus`,
 * `registry`, `RtcPlugin`, `RngPlugin`), HaltDetector safety, Illegal Access enforcement for
 * unmapped/read-only/writable MMIO addresses, and live `Plugin Demo (RTC + RNG)` 3-way parity
 * between Interpreter, JS-JIT, and WASM-JIT.
 */

import { describe, expect, it } from 'vitest';
import { JsJitRuntime } from '../../src/compiler/js/jsRuntime.js';
import { WasmJitRuntime } from '../../src/compiler/wasm/wasmRuntime.js';
import {
  readPluginConfigJson,
  writePluginConfigJson,
} from '../../src/engine/memory/controlProtocol.js';
import {
  attachMemoryViews,
  createSharedMemory,
  CtrlIndex,
  ErrorCode,
  IllegalAccessMode,
  InputIndex,
  type IllegalAccessModeValue,
  type SharedMemoryViews,
} from '../../src/engine/memory/memoryLayout.js';
import { MmioBus, validatePluginsConfig } from '../../src/engine/plugins/mmioBus.js';
import {
  applyPluginsConfigToBus,
  BUILTIN_PLUGINS,
  getDefaultPluginOptions,
  getDefaultPluginsConfig,
  isPluginConfigAtDefault,
  sanitizePluginsConfig,
} from '../../src/engine/plugins/registry.js';
import {
  RNG_DEFAULT_BASE_ADDR,
  RNG_PLUGIN_ID,
  RNG_WORD_COUNT,
  RngPlugin,
} from '../../src/engine/plugins/rngPlugin.js';
import {
  RTC_DEFAULT_BASE_ADDR,
  RTC_PLUGIN_ID,
  RTC_WORD_COUNT,
  RtcPlugin,
} from '../../src/engine/plugins/rtcPlugin.js';
import {
  MMIO_PLUGIN_MAX_ADDR,
  MMIO_PLUGIN_MIN_ADDR,
  MMIO_UNMAPPED,
  MmioWriteResult,
  type PluginsConfig,
} from '../../src/engine/plugins/types.js';
import { probeLoopState } from '../../src/engine/runtime/haltDetector.js';
import { assembleHackAsm } from '../../src/platforms/hack/assembler.js';
import { HackInterpreter } from '../../src/platforms/hack/interpreter.js';
import { getBuiltinDemo } from '../../src/platforms/hack/samples/index.js';

function createHarness(
  illegalMode: IllegalAccessModeValue,
  mmioBus: MmioBus | null = null,
): { views: SharedMemoryViews; cpu: HackInterpreter; jit: JsJitRuntime } {
  const alloc = createSharedMemory(false);
  const views = attachMemoryViews(alloc.buffer, false);
  views.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = illegalMode;
  const cpu = new HackInterpreter(views, mmioBus);
  const jit = new JsJitRuntime(views, cpu, undefined, mmioBus);
  return { views, cpu, jit };
}

function makeFixedRtcBus(
  wallMs: number,
  baseAddr = RTC_DEFAULT_BASE_ADDR,
): {
  bus: MmioBus;
  rtc: RtcPlugin;
  setWallMs: (next: number) => void;
} {
  let currentMs = wallMs;
  const rtc = new RtcPlugin(() => currentMs);
  rtc.configure({ timezone: 'utc', includeMicroseconds: true });
  const bus = new MmioBus();
  bus.setMounted([{ startAddr: baseAddr, endAddr: baseAddr + RTC_WORD_COUNT - 1, instance: rtc }]);
  return {
    bus,
    rtc,
    setWallMs: (next: number) => {
      currentMs = next;
    },
  };
}

function makeFixedPluginsBus(
  wallMs: number,
  fixedSeed = 42,
): { bus: MmioBus; rtc: RtcPlugin; rng: RngPlugin } {
  const rtc = new RtcPlugin(() => wallMs);
  rtc.configure({ timezone: 'utc', includeMicroseconds: true });

  let seq = 0x1000;
  const rng = new RngPlugin((buf) => {
    for (let i = 0; i < buf.length; i++) {
      buf[i] = seq & 0xffff;
      seq = (seq + 0x1111) & 0xffff;
    }
  });
  rng.configure({ seedMode: 'fixed', fixedSeed });

  const bus = new MmioBus();
  bus.setMounted([
    {
      startAddr: RTC_DEFAULT_BASE_ADDR,
      endAddr: RTC_DEFAULT_BASE_ADDR + RTC_WORD_COUNT - 1,
      instance: rtc,
    },
    {
      startAddr: RNG_DEFAULT_BASE_ADDR,
      endAddr: RNG_DEFAULT_BASE_ADDR + RNG_WORD_COUNT - 1,
      instance: rng,
    },
  ]);
  return { bus, rtc, rng };
}

describe('RtcPlugin', () => {
  it('exposes all 8 UTC date/time fields with phase-locked ms and µs', () => {
    // 2026-12-31T23:59:59.987654Z
    const baseMs = Date.UTC(2026, 11, 31, 23, 59, 59, 987) + 0.654;
    const rtc = new RtcPlugin(() => baseMs);
    rtc.configure({ timezone: 'utc', includeMicroseconds: true });

    expect(rtc.read(0)).toBe(2026);
    expect(rtc.read(1)).toBe(12);
    expect(rtc.read(2)).toBe(31);
    expect(rtc.read(3)).toBe(23);
    expect(rtc.read(4)).toBe(59);
    expect(rtc.read(5)).toBe(59);
    expect(rtc.read(6)).toBe(987);
    expect(rtc.read(7)).toBe(654);

    // Turning off includeMicroseconds zeroes word +7 cleanly.
    rtc.configure({ timezone: 'utc', includeMicroseconds: false });
    expect(rtc.read(6)).toBe(987);
    expect(rtc.read(7)).toBe(0);
  });

  it('prevents torn reads across midnight rollover via 8-bit readMask smart-latch', () => {
    let nowMs = Date.UTC(2026, 11, 31, 23, 59, 59, 999) + 0.999;
    const rtc = new RtcPlugin(() => nowMs);
    rtc.configure({ timezone: 'utc', includeMicroseconds: true });

    expect(rtc.read(0)).toBe(2026);
    nowMs = Date.UTC(2027, 0, 1, 0, 0, 0, 1) + 0.002;

    expect(rtc.read(1)).toBe(12);
    expect(rtc.read(2)).toBe(31);
    expect(rtc.read(3)).toBe(23);
    expect(rtc.read(4)).toBe(59);
    expect(rtc.read(5)).toBe(59);
    expect(rtc.read(6)).toBe(999);
    expect(rtc.read(7)).toBe(999);

    expect(rtc.inspect(0)).toBe(2027);

    expect(rtc.read(0)).toBe(2027);
    expect(rtc.read(1)).toBe(1);
    expect(rtc.read(2)).toBe(1);
    expect(rtc.read(5)).toBe(0);
    expect(rtc.read(6)).toBe(1);
    expect(rtc.read(7)).toBe(2);
  });

  it('refreshes live on repeated single-register polling and rejects writes', () => {
    let nowMs = Date.UTC(2026, 5, 15, 12, 30, 10, 0);
    const rtc = new RtcPlugin(() => nowMs);
    rtc.configure({ timezone: 'utc', includeMicroseconds: true });

    expect(rtc.read(5)).toBe(10);
    nowMs += 1_000;
    expect(rtc.read(5)).toBe(11);
    expect(rtc.write()).toBe(false);
  });
});

describe('RngPlugin', () => {
  it('buffers OS CSPRNG entropy, refills cleanly, latches 4 words independently, and rejects writes', () => {
    let refillCount = 0;
    let nextVal = 0x0001;
    const rng = new RngPlugin((buf) => {
      refillCount++;
      for (let i = 0; i < buf.length; i++) {
        buf[i] = nextVal & 0xffff;
        nextVal = (nextVal + 1) & 0xffff;
      }
    });
    rng.configure({ seedMode: 'fixed', fixedSeed: 7 });
    expect(refillCount).toBe(0); // Fixed seed must not pull from CSPRNG until +0..+3 read.

    // First 64-bit read triggers one 2048-word pool refill and latches words 1,2,3,4.
    expect([rng.read(0), rng.read(1), rng.read(2), rng.read(3)]).toEqual([1, 2, 3, 4]);
    expect(refillCount).toBe(1);

    // Repeating offset +0 draws a fresh 64-bit value (5,6,7,8).
    expect(rng.read(0)).toBe(5);
    expect(rng.inspect(0)).toBe(5); // Side-effect-free peek.
    expect([rng.read(1), rng.read(2), rng.read(3)]).toEqual([6, 7, 8]);

    // Exhaust pool (2048 words = 512 draws of 4 words -> 510 more draws triggers refill #2).
    for (let i = 0; i < 511; i++) {
      rng.read(0);
    }
    expect(refillCount).toBe(2);

    // CSPRNG bank (+0..+3) is strictly read-only.
    expect(rng.write(0, 123)).toBe(false);
    expect(rng.write(3, 456)).toBe(false);

    // Default Web Crypto instance produces real non-constant entropy.
    const liveRng = new RngPlugin();
    const d1 = [liveRng.read(0), liveRng.read(1), liveRng.read(2), liveRng.read(3)];
    const d2 = [liveRng.read(0), liveRng.read(1), liveRng.read(2), liveRng.read(3)];
    expect(d1).not.toEqual(d2);
  });

  it('produces deterministic xoshiro256** sequences, supports live MMIO seed writes, and independent latches', () => {
    const a = new RngPlugin();
    const b = new RngPlugin();
    a.configure({ seedMode: 'fixed', fixedSeed: 12345 });
    b.configure({ seedMode: 'fixed', fixedSeed: 12345 });

    const seqA = [a.read(4), a.read(5), a.read(6), a.read(7)];
    const seqB = [b.read(4), b.read(5), b.read(6), b.read(7)];
    expect(seqA).toEqual(seqB);

    // Reset restores identical deterministic sequence.
    a.reset();
    expect([a.read(4), a.read(5), a.read(6), a.read(7)]).toEqual(seqA);

    // Writing PRNG seed words (+4..+7) succeeds and re-expands identically across instances.
    expect(a.write(4, 0x1357)).toBe(true);
    expect(a.write(5, 0x2468)).toBe(true);
    expect(a.write(6, 0x0ace)).toBe(true);
    expect(a.write(7, -1)).toBe(true);

    expect(b.write(4, 0x1357)).toBe(true);
    expect(b.write(5, 0x2468)).toBe(true);
    expect(b.write(6, 0x0ace)).toBe(true);
    expect(b.write(7, -1)).toBe(true);

    const seededA = [a.read(4), a.read(5), a.read(6), a.read(7)];
    const seededB = [b.read(4), b.read(5), b.read(6), b.read(7)];
    expect(seededA).toEqual(seededB);
    expect(seededA).not.toEqual(seqA);

    // Reading CSPRNG bank does NOT disturb the PRNG latch!
    a.reset();
    const p0 = a.read(4);
    a.read(0);
    a.read(0);
    expect([p0, a.read(5), a.read(6), a.read(7)]).toEqual(seqA);
  });
});

describe('MmioBus & plugin registry', () => {
  it('validates bounds and detects overlapping active plugin windows (RTC + RNG)', () => {
    const overlapping: PluginsConfig = {
      masterEnabled: true,
      plugins: {
        rtc: { enabled: true, baseAddr: 24600, options: {} },
        rng: { enabled: true, baseAddr: 24604, options: {} },
      },
    };
    expect(validatePluginsConfig(overlapping, BUILTIN_PLUGINS).length).toBe(1);

    const outOfBounds: PluginsConfig = {
      masterEnabled: true,
      plugins: {
        rtc: { enabled: true, baseAddr: MMIO_PLUGIN_MAX_ADDR, options: {} },
        rng: { enabled: false, baseAddr: MMIO_PLUGIN_MIN_ADDR, options: {} },
      },
    };
    expect(validatePluginsConfig(outOfBounds, BUILTIN_PLUGINS).length).toBe(1);

    const valid: PluginsConfig = {
      masterEnabled: true,
      plugins: {
        rtc: { enabled: true, baseAddr: 24600, options: {} },
        rng: { enabled: true, baseAddr: 24608, options: {} },
      },
    };
    expect(validatePluginsConfig(valid, BUILTIN_PLUGINS)).toEqual([]);
  });

  it('defaults masterEnabled to false and sanitizes malformed RTC + RNG configs safely', () => {
    const def = getDefaultPluginsConfig();
    expect(def.masterEnabled).toBe(false);
    expect(def.plugins[RTC_PLUGIN_ID]?.baseAddr).toBe(RTC_DEFAULT_BASE_ADDR);
    expect(def.plugins[RNG_PLUGIN_ID]?.baseAddr).toBe(RNG_DEFAULT_BASE_ADDR);

    const sanitized = sanitizePluginsConfig({
      masterEnabled: 'yes',
      plugins: {
        rtc: {
          enabled: 'yes',
          baseAddr: 123,
          options: { timezone: 'mars', includeMicroseconds: 'nope' },
        },
        rng: {
          enabled: false,
          baseAddr: 99999,
          options: { seedMode: 'quantum', fixedSeed: -50 },
        },
      },
    });
    expect(sanitized.masterEnabled).toBe(false);
    expect(sanitized.plugins[RTC_PLUGIN_ID]?.baseAddr).toBe(RTC_DEFAULT_BASE_ADDR);
    expect(sanitized.plugins[RTC_PLUGIN_ID]?.options.timezone).toBe('local');
    expect(sanitized.plugins[RNG_PLUGIN_ID]?.enabled).toBe(false);
    expect(sanitized.plugins[RNG_PLUGIN_ID]?.baseAddr).toBe(RNG_DEFAULT_BASE_ADDR);
    expect(sanitized.plugins[RNG_PLUGIN_ID]?.options.seedMode).toBe('auto');
    expect(sanitized.plugins[RNG_PLUGIN_ID]?.options.fixedSeed).toBe(0);
  });

  it('detects whether plugin address and options match descriptor defaults', () => {
    const rtcDesc = BUILTIN_PLUGINS.find((d) => d.id === RTC_PLUGIN_ID);
    expect(rtcDesc).toBeDefined();
    if (!rtcDesc) return;

    const defaults = getDefaultPluginOptions(rtcDesc);
    expect(
      isPluginConfigAtDefault(rtcDesc, {
        enabled: true,
        baseAddr: rtcDesc.defaultBaseAddr,
        options: defaults,
      }),
    ).toBe(true);
    // Toggling enabled alone still counts as default settings.
    expect(
      isPluginConfigAtDefault(rtcDesc, {
        enabled: false,
        baseAddr: rtcDesc.defaultBaseAddr,
        options: defaults,
      }),
    ).toBe(true);
    // Missing entry, changed baseAddr, or changed option reports false.
    expect(isPluginConfigAtDefault(rtcDesc, undefined)).toBe(false);
    expect(
      isPluginConfigAtDefault(rtcDesc, {
        enabled: true,
        baseAddr: rtcDesc.defaultBaseAddr + 1,
        options: defaults,
      }),
    ).toBe(false);
    expect(
      isPluginConfigAtDefault(rtcDesc, {
        enabled: true,
        baseAddr: rtcDesc.defaultBaseAddr,
        options: { ...defaults, timezone: 'utc' },
      }),
    ).toBe(false);
  });

  it('round-trips plugin JSON through the shared-memory plugin config mailbox', () => {
    const alloc = createSharedMemory(false);
    const views = attachMemoryViews(alloc.buffer, false);
    const json = JSON.stringify(getDefaultPluginsConfig());
    expect(writePluginConfigJson(views, json)).toBe(true);
    expect(readPluginConfigJson(views)).toBe(json);
  });

  it('returns unmapped sentinels and READ_ONLY / HANDLED write status properly', () => {
    const bus = new MmioBus();
    expect(bus.isActive()).toBe(false);
    expect(bus.readFast(24600)).toBe(MMIO_UNMAPPED);
    expect(bus.writeFast(24600, 42)).toBe(MmioWriteResult.UNMAPPED);

    const cfg = getDefaultPluginsConfig();
    expect(applyPluginsConfigToBus(bus, { ...cfg, masterEnabled: true })).toBe(true);
    expect(bus.isActive()).toBe(true);
    expect(bus.getActiveCount()).toBe(2);
    expect(bus.readFast(24599)).toBe(MMIO_UNMAPPED);
    expect(bus.readFast(24600)).toBeGreaterThan(2000);
    expect(bus.writeFast(24600, 123)).toBe(MmioWriteResult.READ_ONLY);
    expect(bus.writeFast(24608, 123)).toBe(MmioWriteResult.READ_ONLY);
    expect(bus.writeFast(24612, 123)).toBe(MmioWriteResult.HANDLED);
    expect(bus.readFast(24616)).toBe(MMIO_UNMAPPED);
  });
});

describe('Plugin CPU / JIT / HaltDetector integration', () => {
  it('enforces illegal read/write semantics and allows writable PRNG seeding in WARN/STOP', () => {
    const readAsm = `
      @24600
      D=M
      (END)
      @END
      0;JMP
    `;
    const readRom = assembleHackAsm(readAsm, 'read-rtc');

    for (const engine of ['interp', 'jit'] as const) {
      const h = createHarness(IllegalAccessMode.STOP, new MmioBus());
      h.cpu.loadRom(readRom.instructions);
      h.jit.onRomLoaded(readRom.instructions.length);
      const res = engine === 'interp' ? h.cpu.runCycles(10) : h.jit.runCycles(10, true);
      expect(res.fault?.code).toBe(ErrorCode.ILLEGAL_RAM_READ);
      expect(res.fault?.address).toBe(24600);
    }

    // Writing read-only CSPRNG (24608) faults in STOP mode.
    const writeCsprngRom = assembleHackAsm('@24608\nM=1\n(E)\n@E\n0;JMP', 'write-csprng');
    for (const engine of ['interp', 'jit'] as const) {
      const { bus } = makeFixedPluginsBus(Date.UTC(2026, 6, 4, 15, 22, 33, 456));
      const h = createHarness(IllegalAccessMode.STOP, bus);
      h.cpu.loadRom(writeCsprngRom.instructions);
      h.jit.onRomLoaded(writeCsprngRom.instructions.length);
      const res = engine === 'interp' ? h.cpu.runCycles(10) : h.jit.runCycles(10, true);
      expect(res.fault?.code).toBe(ErrorCode.ILLEGAL_RAM_WRITE);
      expect(res.fault?.address).toBe(24608);
    }

    // Writing PRNG seed registers (24612..24615) is legal in STOP mode with exact Interp/JIT parity.
    const seedAsm = `
      @1234
      D=A
      @24612
      M=D
      @24612
      D=M
      @0
      M=D
      @24613
      D=M
      @1
      M=D
      @24614
      D=M
      @2
      M=D
      @24615
      D=M
      @3
      M=D
      (E)
      @E
      0;JMP
    `;
    const seedRom = assembleHackAsm(seedAsm, 'seed-prng');
    const interpH = createHarness(
      IllegalAccessMode.STOP,
      makeFixedPluginsBus(Date.UTC(2026, 6, 4, 15, 22, 33, 456)).bus,
    );
    const jitH = createHarness(
      IllegalAccessMode.STOP,
      makeFixedPluginsBus(Date.UTC(2026, 6, 4, 15, 22, 33, 456)).bus,
    );
    interpH.cpu.loadRom(seedRom.instructions);
    jitH.cpu.loadRom(seedRom.instructions);
    jitH.jit.onRomLoaded(seedRom.instructions.length);

    expect(interpH.cpu.runCycles(40).fault).toBeNull();
    expect(jitH.jit.runCycles(40, true).fault).toBeNull();
    expect(Array.from(jitH.views.ram.subarray(0, 4))).toEqual(
      Array.from(interpH.views.ram.subarray(0, 4)),
    );
  });

  it('aborts HaltDetector on active MMIO polling loops so RTC/RNG loops never falsely halt', () => {
    const asm = `
      (POLL)
      @24605
      D=M
      @POLL
      0;JMP
    `;
    const rom = assembleHackAsm(asm, 'poll-rtc');
    const { bus } = makeFixedRtcBus(Date.UTC(2026, 6, 4, 15, 22, 33, 0));
    const h = createHarness(IllegalAccessMode.IGNORE, bus);
    h.cpu.loadRom(rom.instructions);

    expect(probeLoopState(h.views, h.cpu.romLength, 0, 0, 0, { mmioBus: bus }).kind).toBe('none');
    expect(probeLoopState(h.views, h.cpu.romLength, 0, 0, 0, { mmioBus: new MmioBus() }).kind).toBe(
      'halt',
    );
  });

  it('runs Plugin Demo (RTC + RNG) with exact Interpreter/JS-JIT parity (RTC-only and keypress RNG)', () => {
    const demo = getBuiltinDemo('plugin-demo');
    const rom = assembleHackAsm(demo.source, demo.name);
    const fixedTime = Date.UTC(2026, 11, 23, 21, 46, 49, 123) + 0.456;

    // 1. RTC-only mode with NO keypress -> 0 warnings/faults in STOP mode, RNG rows stay dashes (16).
    const rtcOnlyInterp = createHarness(IllegalAccessMode.STOP, makeFixedRtcBus(fixedTime).bus);
    const rtcOnlyJit = createHarness(IllegalAccessMode.STOP, makeFixedRtcBus(fixedTime).bus);
    rtcOnlyInterp.cpu.loadRom(rom.instructions);
    rtcOnlyJit.cpu.loadRom(rom.instructions);
    rtcOnlyJit.jit.onRomLoaded(rom.instructions.length);

    expect(rtcOnlyInterp.cpu.runCycles(250_000).fault).toBeNull();
    expect(rtcOnlyJit.jit.runCycles(250_000, true).fault).toBeNull();
    expect(rtcOnlyInterp.cpu.warningCount).toBe(0);
    expect(rtcOnlyJit.cpu.warningCount).toBe(0);
    expect(rtcOnlyJit.views.ram.subarray(0, 24576)).toEqual(
      rtcOnlyInterp.views.ram.subarray(0, 24576),
    );
    expect(Array.from(rtcOnlyInterp.views.ram.subarray(16, 24))).toEqual([
      2026, 12, 23, 21, 46, 49, 123, 456,
    ]);
    for (let i = 126; i <= 157; i++) {
      expect(rtcOnlyInterp.views.ram[i]).toBe(16);
    }

    // 2. Both RTC + deterministic RNG active, inject keypress (KBD = 32) -> exact parity & decoded hex!
    for (const mode of [IllegalAccessMode.IGNORE, IllegalAccessMode.WARN, IllegalAccessMode.STOP]) {
      const interpH = createHarness(mode, makeFixedPluginsBus(fixedTime, 42).bus);
      const jitH = createHarness(mode, makeFixedPluginsBus(fixedTime, 42).bus);
      interpH.views.input[InputIndex.KBD_KEYCODE] = 32;
      jitH.views.input[InputIndex.KBD_KEYCODE] = 32;
      interpH.cpu.loadRom(rom.instructions);
      jitH.cpu.loadRom(rom.instructions);
      jitH.jit.onRomLoaded(rom.instructions.length);

      expect(interpH.cpu.runCycles(250_000).fault).toBeNull();
      expect(jitH.jit.runCycles(250_000, true).fault).toBeNull();
      expect(interpH.cpu.warningCount).toBe(0);
      expect(jitH.cpu.warningCount).toBe(0);
      expect(jitH.cpu.cycles).toBe(interpH.cpu.cycles);
      expect(jitH.cpu.regPc).toBe(interpH.cpu.regPc);
      expect(jitH.views.ram.subarray(0, 24576)).toEqual(interpH.views.ram.subarray(0, 24576));

      // CSPRNG words came from deterministic test stream: 0x1000, 0x2111, 0x3222, 0x4333 -> MSW first!
      expect(Array.from(interpH.views.ram.subarray(126, 142))).toEqual([
        4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0,
      ]);
      // PRNG slots must all be valid hex nibbles (0..15), not dashes.
      for (let i = 142; i <= 157; i++) {
        const g = interpH.views.ram[i] ?? -1;
        expect(g).toBeGreaterThanOrEqual(0);
        expect(g).toBeLessThanOrEqual(15);
      }

      // 3-way WASM-JIT parity on the same Plugin Demo (RTC + RNG) workload.
      const wasmAlloc = createSharedMemory(false);
      if (wasmAlloc.wasmMemory) {
        const wasmViews = attachMemoryViews(wasmAlloc.buffer, false);
        wasmViews.ctrl[CtrlIndex.ILLEGAL_ACCESS_MODE] = mode;
        wasmViews.input[InputIndex.KBD_KEYCODE] = 32;
        const wasmBus = makeFixedPluginsBus(fixedTime, 42).bus;
        const wasmCpu = new HackInterpreter(wasmViews, wasmBus);
        const wasmJit = new WasmJitRuntime(wasmViews, wasmCpu, wasmAlloc.wasmMemory, undefined, {
          mmioBus: wasmBus,
        });
        wasmCpu.loadRom(rom.instructions);
        wasmJit.onRomLoaded(rom.instructions.length);
        expect(wasmJit.runCycles(250_000, true).fault).toBeNull();
        expect(wasmCpu.warningCount).toBe(0);
        expect(wasmCpu.cycles).toBe(interpH.cpu.cycles);
        expect(wasmCpu.regPc).toBe(interpH.cpu.regPc);
        expect(wasmViews.ram.subarray(0, 24576)).toEqual(interpH.views.ram.subarray(0, 24576));
      }
    }
  });
});
