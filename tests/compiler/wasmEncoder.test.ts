/**
 * Purpose: Unit tests for the zero-dependency binary WebAssembly encoder covering LEB128 varints,
 * sign extension, `br_table`, multi-value returns, active element segments, memory imports, and
 * runtime capability detection.
 */

import { describe, expect, it } from 'vitest';
import {
  detectWasmCapabilities,
  encodeActiveElemSegment,
  encodeFuncExport,
  encodeFuncImport,
  encodeFuncType,
  encodeFunctionBody,
  encodeMemoryImport,
  encodeSection,
  encodeTableImport,
  encodeVec,
  encodeWasmModule,
  isWasmJitSupported,
  WasmByteWriter,
  WasmCodeWriter,
  WasmOp,
  WasmSectionId,
  WasmValType,
} from '../../src/compiler/wasm/wasmEncoder.js';

describe('wasmEncoder', () => {
  it('encodes ULEB128 and SLEB128 boundary values accurately and executes them in WASM', () => {
    const uleb = new WasmByteWriter();
    uleb.writeUleb128(0);
    uleb.writeUleb128(127);
    uleb.writeUleb128(128);
    uleb.writeUleb128(624485);
    expect(Array.from(uleb.toUint8Array())).toEqual([0x00, 0x7f, 0x80, 0x01, 0xe5, 0x8e, 0x26]);

    const sleb = new WasmByteWriter();
    sleb.writeSleb128(0);
    sleb.writeSleb128(63);
    sleb.writeSleb128(64);
    sleb.writeSleb128(-1);
    sleb.writeSleb128(-64);
    sleb.writeSleb128(-65);
    sleb.writeSleb128(-123456);
    expect(Array.from(sleb.toUint8Array())).toEqual([
      0x00, 0x3f, 0xc0, 0x00, 0x7f, 0x40, 0xbf, 0x7f, 0xc0, 0xbb, 0x78,
    ]);

    const testValues = [
      0, 1, -1, 63, 64, -64, -65, 127, 128, 32767, -32768, 65535, 65536, 0x7fffffff, -0x80000000,
    ];
    const typeSec = encodeSection(
      WasmSectionId.TYPE,
      encodeVec([encodeFuncType([], [WasmValType.I32])]),
    );
    const funcSec = encodeSection(
      WasmSectionId.FUNCTION,
      encodeVec(testValues.map(() => new Uint8Array([0]))),
    );
    const exportSec = encodeSection(
      WasmSectionId.EXPORT,
      encodeVec(testValues.map((_, i) => encodeFuncExport(`c${i}`, i))),
    );
    const bodies = testValues.map((v) => {
      const code = new WasmCodeWriter(8);
      code.i32Const(v);
      code.end();
      return encodeFunctionBody(0, code.toUint8Array());
    });
    const codeSec = encodeSection(WasmSectionId.CODE, encodeVec(bodies));
    const mod = new WebAssembly.Module(
      encodeWasmModule([typeSec, funcSec, exportSec, codeSec]) as BufferSource,
    );
    const inst = new WebAssembly.Instance(mod);
    const exportsObj = inst.exports as Record<string, () => number>;

    for (let i = 0; i < testValues.length; i++) {
      expect(exportsObj[`c${i}`]?.()).toBe(testValues[i]);
    }
  });

  it('encodes i32.extend16_s, br_table, and multi-value returns', () => {
    const typeSec = encodeSection(
      WasmSectionId.TYPE,
      encodeVec([
        encodeFuncType([WasmValType.I32], [WasmValType.I32]),
        encodeFuncType(
          [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
          [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
        ),
      ]),
    );
    const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([2, 0, 1]));
    const exportSec = encodeSection(
      WasmSectionId.EXPORT,
      encodeVec([encodeFuncExport('ext', 0), encodeFuncExport('mv', 1)]),
    );

    const extCode = new WasmCodeWriter();
    extCode.block();
    extCode.block();
    extCode.block();
    extCode.localGet(0);
    extCode.brTable([0, 1], 2);
    extCode.end();
    extCode.i32Const(0x8001);
    extCode.op(WasmOp.I32_EXTEND16_S);
    extCode.ret();
    extCode.end();
    extCode.i32Const(42);
    extCode.ret();
    extCode.end();
    extCode.i32Const(-7);
    extCode.end();

    const mvCode = new WasmCodeWriter();
    mvCode.localGet(3);
    mvCode.localGet(2);
    mvCode.localGet(1);
    mvCode.localGet(0);
    mvCode.end();

    const codeSec = encodeSection(
      WasmSectionId.CODE,
      encodeVec([
        encodeFunctionBody(0, extCode.toUint8Array()),
        encodeFunctionBody(0, mvCode.toUint8Array()),
      ]),
    );

    const mod = new WebAssembly.Module(
      encodeWasmModule([typeSec, funcSec, exportSec, codeSec]) as BufferSource,
    );
    const inst = new WebAssembly.Instance(mod);
    const ext = inst.exports.ext as (x: number) => number;
    const mv = inst.exports.mv as (a: number, b: number, c: number, d: number) => number[];

    expect(ext(0)).toBe(-32767);
    expect(ext(1)).toBe(42);
    expect(ext(9)).toBe(-7);
    expect(mv(10, 20, 30, 40)).toEqual([40, 30, 20, 10]);
  });

  it('installs functions into an imported WebAssembly.Table via active element segments and validates shared/unshared memories', () => {
    const typeSec = encodeSection(
      WasmSectionId.TYPE,
      encodeVec([encodeFuncType([], [WasmValType.I32])]),
    );
    const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0]));
    const elemSec = encodeSection(
      WasmSectionId.ELEMENT,
      encodeVec([encodeActiveElemSegment(5, [0])]),
    );
    const code = new WasmCodeWriter();
    code.i32Const(12345);
    code.end();
    const codeSec = encodeSection(
      WasmSectionId.CODE,
      encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
    );

    // Unshared memory
    const unsharedMem = new WebAssembly.Memory({ initial: 1, maximum: 2 });
    const table = new WebAssembly.Table({ initial: 8, element: 'anyfunc' });
    const unsharedImport = encodeSection(
      WasmSectionId.IMPORT,
      encodeVec([
        encodeMemoryImport('env', 'mem', 1, 2, false),
        encodeTableImport('env', 'tbl', 8),
      ]),
    );
    const unsharedMod = new WebAssembly.Module(
      encodeWasmModule([typeSec, unsharedImport, funcSec, elemSec, codeSec]) as BufferSource,
    );
    new WebAssembly.Instance(unsharedMod, { env: { mem: unsharedMem, tbl: table } });
    expect((table.get(5) as () => number)()).toBe(12345);

    // Shared memory (when supported by runtime)
    const caps = detectWasmCapabilities();
    if (caps.sharedMemory) {
      const sharedMem = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true });
      const sharedImport = encodeSection(
        WasmSectionId.IMPORT,
        encodeVec([
          encodeMemoryImport('env', 'mem', 1, 2, true),
          encodeTableImport('env', 'tbl', 8),
        ]),
      );
      const sharedMod = new WebAssembly.Module(
        encodeWasmModule([typeSec, sharedImport, funcSec, elemSec, codeSec]) as BufferSource,
      );
      new WebAssembly.Instance(sharedMod, { env: { mem: sharedMem, tbl: table } });
      expect((table.get(5) as () => number)()).toBe(12345);
    }
  });

  it('reports consistent capability flags via detectWasmCapabilities() and isWasmJitSupported()', () => {
    const caps = detectWasmCapabilities();
    expect(caps.supported).toBe(true);
    expect(caps.multiValue).toBe(true);
    expect(caps.signExt).toBe(true);
    expect(isWasmJitSupported()).toBe(true);
    expect(detectWasmCapabilities()).toBe(caps);
  });

  it('encodes function imports and direct call opcodes into valid callable modules', () => {
    const typeImported = encodeFuncType([WasmValType.I32, WasmValType.I32], [WasmValType.I32]);
    const typeCaller = encodeFuncType([WasmValType.I32], [WasmValType.I32]);
    const typeSec = encodeSection(WasmSectionId.TYPE, encodeVec([typeImported, typeCaller]));
    const importSec = encodeSection(
      WasmSectionId.IMPORT,
      encodeVec([encodeFuncImport('env', 'add', 0)]),
    );
    const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 1]));
    const exportSec = encodeSection(WasmSectionId.EXPORT, encodeVec([encodeFuncExport('f', 1)]));

    const code = new WasmCodeWriter(16);
    code.localGet(0);
    code.i32Const(100);
    code.call(0);
    code.end();
    const codeSec = encodeSection(
      WasmSectionId.CODE,
      encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
    );

    const bytes = encodeWasmModule([typeSec, importSec, funcSec, exportSec, codeSec]);
    expect(WebAssembly.validate(bytes as BufferSource)).toBe(true);
    const mod = new WebAssembly.Module(bytes as BufferSource);
    const inst = new WebAssembly.Instance(mod, {
      env: { add: (a: number, b: number) => (a + b) | 0 },
    });
    const f = inst.exports.f as (x: number) => number;
    expect(f(23)).toBe(123);
  });

  it('encodes direct return_call tail calls into valid executable modules when supported', () => {
    if (!detectWasmCapabilities().tailCall) {
      return;
    }
    const fnType = encodeFuncType([WasmValType.I32], [WasmValType.I32]);
    const typeSec = encodeSection(WasmSectionId.TYPE, encodeVec([fnType]));
    const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([2, 0, 0]));
    const exportSec = encodeSection(
      WasmSectionId.EXPORT,
      encodeVec([encodeFuncExport('entry', 0)]),
    );

    const caller = new WasmCodeWriter(16);
    caller.localGet(0);
    caller.i32Const(10);
    caller.op(WasmOp.I32_ADD);
    caller.returnCall(1);
    caller.end();

    const callee = new WasmCodeWriter(16);
    callee.localGet(0);
    callee.i32Const(5);
    callee.op(WasmOp.I32_ADD);
    callee.end();

    const codeSec = encodeSection(
      WasmSectionId.CODE,
      encodeVec([
        encodeFunctionBody(0, caller.toUint8Array()),
        encodeFunctionBody(0, callee.toUint8Array()),
      ]),
    );
    const bytes = encodeWasmModule([typeSec, funcSec, exportSec, codeSec]);
    expect(WebAssembly.validate(bytes as BufferSource)).toBe(true);
    expect(bytes.includes(WasmOp.RETURN_CALL)).toBe(true);

    const mod = new WebAssembly.Module(bytes as BufferSource);
    const inst = new WebAssembly.Instance(mod);
    const entry = inst.exports.entry as (x: number) => number;
    expect(entry(27)).toBe(42);
  });
});
