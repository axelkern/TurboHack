/**
 * Purpose: Zero-dependency binary WebAssembly module encoder with LEB128 encoding, section
 * builders, control/memory/ALU opcode helpers, and cached runtime capability detection.
 * Public API: WasmValType, WasmSectionId, WasmOp, WasmCapabilities, WasmByteWriter,
 * WasmCodeWriter, encodeSection(), encodeFuncType(), encodeFuncImport(), encodeMemoryImport(),
 * encodeTableImport(), encodeFuncExport(), encodeActiveElemSegment(), encodeFunctionBody(),
 * encodeWasmModule(), detectWasmCapabilities(), isWasmJitSupported().
 * Usage: const bytes = encodeWasmModule([typeSec, funcSec, exportSec, codeSec]);
 */

/** WebAssembly value and block-result type byte encodings. */
export const WasmValType = {
  I32: 0x7f,
  FUNCREF: 0x70,
  VOID: 0x40,
} as const;
export type WasmValTypeValue = (typeof WasmValType)[keyof typeof WasmValType];

/** WebAssembly binary section identifiers. */
export const WasmSectionId = {
  TYPE: 1,
  IMPORT: 2,
  FUNCTION: 3,
  TABLE: 4,
  MEMORY: 5,
  GLOBAL: 6,
  EXPORT: 7,
  START: 8,
  ELEMENT: 9,
  CODE: 10,
} as const;
export type WasmSectionIdValue = (typeof WasmSectionId)[keyof typeof WasmSectionId];

/** Subset of WebAssembly MVP + sign-extension + tail-call opcodes used by TurboHack. */
export const WasmOp = {
  UNREACHABLE: 0x00,
  NOP: 0x01,
  BLOCK: 0x02,
  LOOP: 0x03,
  IF: 0x04,
  ELSE: 0x05,
  END: 0x0b,
  BR: 0x0c,
  BR_IF: 0x0d,
  BR_TABLE: 0x0e,
  RETURN: 0x0f,
  CALL: 0x10,
  CALL_INDIRECT: 0x11,
  RETURN_CALL: 0x12,
  RETURN_CALL_INDIRECT: 0x13,
  DROP: 0x1a,
  SELECT: 0x1b,
  LOCAL_GET: 0x20,
  LOCAL_SET: 0x21,
  LOCAL_TEE: 0x22,
  I32_LOAD: 0x28,
  I32_LOAD16_S: 0x2e,
  I32_STORE: 0x36,
  I32_STORE16: 0x3b,
  I32_CONST: 0x41,
  I32_EQZ: 0x45,
  I32_EQ: 0x46,
  I32_NE: 0x47,
  I32_LT_S: 0x48,
  I32_LT_U: 0x49,
  I32_GT_S: 0x4a,
  I32_GT_U: 0x4b,
  I32_LE_S: 0x4c,
  I32_LE_U: 0x4d,
  I32_GE_S: 0x4e,
  I32_GE_U: 0x4f,
  I32_ADD: 0x6a,
  I32_SUB: 0x6b,
  I32_AND: 0x71,
  I32_OR: 0x72,
  I32_XOR: 0x73,
  I32_SHL: 0x74,
  I32_SHR_S: 0x75,
  I32_SHR_U: 0x76,
  I32_EXTEND16_S: 0xc1,
} as const;
export type WasmOpValue = (typeof WasmOp)[keyof typeof WasmOp];

/** Detected WebAssembly runtime feature support. */
export interface WasmCapabilities {
  readonly supported: boolean;
  readonly multiValue: boolean;
  readonly signExt: boolean;
  readonly tailCall: boolean;
  readonly sharedMemory: boolean;
}

const WASM_MAGIC_HEADER = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
const textEncoder = new TextEncoder();

/**
 * Growable byte buffer supporting LEB128 varints and UTF-8 length-prefixed names.
 */
export class WasmByteWriter {
  private buf: Uint8Array;
  private pos = 0;

  constructor(initialCapacity = 256) {
    this.buf = new Uint8Array(Math.max(16, initialCapacity));
  }

  /** Number of bytes currently written. */
  get length(): number {
    return this.pos;
  }

  private ensure(extra: number): void {
    const needed = this.pos + extra;
    if (needed <= this.buf.length) return;
    let nextLen = this.buf.length * 2;
    while (nextLen < needed) {
      nextLen *= 2;
    }
    const next = new Uint8Array(nextLen);
    next.set(this.buf.subarray(0, this.pos));
    this.buf = next;
  }

  /** Appends a single raw byte (`0..255`). */
  writeByte(b: number): void {
    this.ensure(1);
    this.buf[this.pos++] = b & 0xff;
  }

  /** Appends all bytes from `bytes`. */
  writeBytes(bytes: Uint8Array | readonly number[]): void {
    const len = bytes.length;
    if (len === 0) return;
    this.ensure(len);
    if (bytes instanceof Uint8Array) {
      this.buf.set(bytes, this.pos);
    } else {
      for (let i = 0; i < len; i++) {
        this.buf[this.pos + i] = (bytes[i] ?? 0) & 0xff;
      }
    }
    this.pos += len;
  }

  /** Encodes an unsigned 32-bit integer as LEB128. */
  writeUleb128(value: number): void {
    let v = value >>> 0;
    do {
      let byte = v & 0x7f;
      v >>>= 7;
      if (v !== 0) {
        byte |= 0x80;
      }
      this.writeByte(byte);
    } while (v !== 0);
  }

  /** Encodes a signed 32-bit integer as LEB128. */
  writeSleb128(value: number): void {
    let v = value | 0;
    let more = true;
    while (more) {
      let byte = v & 0x7f;
      v >>= 7;
      if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) {
        more = false;
      } else {
        byte |= 0x80;
      }
      this.writeByte(byte);
    }
  }

  /** Encodes a UTF-8 string prefixed by its byte length as ULEB128. */
  writeString(str: string): void {
    const encoded = textEncoder.encode(str);
    this.writeUleb128(encoded.length);
    this.writeBytes(encoded);
  }

  /** Returns a tightly sized copy of the written bytes. */
  toUint8Array(): Uint8Array {
    return this.buf.slice(0, this.pos);
  }
}

/**
 * Convenience instruction writer extending `WasmByteWriter` with typed WASM op helpers.
 */
export class WasmCodeWriter extends WasmByteWriter {
  /** Emits a zero-immediate opcode. */
  op(opcode: WasmOpValue): void {
    this.writeByte(opcode);
  }

  /** Emits `i32.const` with signed 32-bit LEB128 immediate. */
  i32Const(val: number): void {
    this.writeByte(WasmOp.I32_CONST);
    this.writeSleb128(val);
  }

  /** Emits `local.get idx`. */
  localGet(idx: number): void {
    this.writeByte(WasmOp.LOCAL_GET);
    this.writeUleb128(idx);
  }

  /** Emits `local.set idx`. */
  localSet(idx: number): void {
    this.writeByte(WasmOp.LOCAL_SET);
    this.writeUleb128(idx);
  }

  /** Emits `local.tee idx`. */
  localTee(idx: number): void {
    this.writeByte(WasmOp.LOCAL_TEE);
    this.writeUleb128(idx);
  }

  /** Emits `i32.load align offset`. */
  i32Load(offset: number, align = 2): void {
    this.writeByte(WasmOp.I32_LOAD);
    this.writeUleb128(align);
    this.writeUleb128(offset);
  }

  /** Emits `i32.load16_s align offset`. */
  i32Load16S(offset: number, align = 1): void {
    this.writeByte(WasmOp.I32_LOAD16_S);
    this.writeUleb128(align);
    this.writeUleb128(offset);
  }

  /** Emits `i32.store align offset`. */
  i32Store(offset: number, align = 2): void {
    this.writeByte(WasmOp.I32_STORE);
    this.writeUleb128(align);
    this.writeUleb128(offset);
  }

  /** Emits `i32.store16 align offset`. */
  i32Store16(offset: number, align = 1): void {
    this.writeByte(WasmOp.I32_STORE16);
    this.writeUleb128(align);
    this.writeUleb128(offset);
  }

  /** Opens a void-typed `block`. */
  block(blockType: number = WasmValType.VOID): void {
    this.writeByte(WasmOp.BLOCK);
    this.writeByte(blockType);
  }

  /** Opens a void-typed `loop`. */
  loop(blockType: number = WasmValType.VOID): void {
    this.writeByte(WasmOp.LOOP);
    this.writeByte(blockType);
  }

  /** Opens a void-typed `if`. */
  ifVoid(): void {
    this.writeByte(WasmOp.IF);
    this.writeByte(WasmValType.VOID);
  }

  /** Emits `else`. */
  elseOp(): void {
    this.writeByte(WasmOp.ELSE);
  }

  /** Emits `end`. */
  end(): void {
    this.writeByte(WasmOp.END);
  }

  /** Emits `br depth`. */
  br(depth: number): void {
    this.writeByte(WasmOp.BR);
    this.writeUleb128(depth);
  }

  /** Emits `br_if depth`. */
  brIf(depth: number): void {
    this.writeByte(WasmOp.BR_IF);
    this.writeUleb128(depth);
  }

  /** Emits `br_table` targeting `targets` and falling back to `defaultTarget`. */
  brTable(targets: readonly number[], defaultTarget: number): void {
    this.writeByte(WasmOp.BR_TABLE);
    this.writeUleb128(targets.length);
    for (const target of targets) {
      this.writeUleb128(target);
    }
    this.writeUleb128(defaultTarget);
  }

  /** Emits `return`. */
  ret(): void {
    this.writeByte(WasmOp.RETURN);
  }

  /** Emits `call_indirect typeIdx tableIdx`. */
  callIndirect(typeIdx: number, tableIdx = 0): void {
    this.writeByte(WasmOp.CALL_INDIRECT);
    this.writeUleb128(typeIdx);
    this.writeUleb128(tableIdx);
  }

  /** Emits `call funcIdx`. */
  call(funcIdx: number): void {
    this.writeByte(WasmOp.CALL);
    this.writeUleb128(funcIdx);
  }

  /** Emits tail-call `return_call funcIdx`. */
  returnCall(funcIdx: number): void {
    this.writeByte(WasmOp.RETURN_CALL);
    this.writeUleb128(funcIdx);
  }

  /** Emits tail-call `return_call_indirect typeIdx tableIdx`. */
  returnCallIndirect(typeIdx: number, tableIdx = 0): void {
    this.writeByte(WasmOp.RETURN_CALL_INDIRECT);
    this.writeUleb128(typeIdx);
    this.writeUleb128(tableIdx);
  }
}

/** Wraps a raw section payload with its section ID and ULEB128 byte length. */
export function encodeSection(id: WasmSectionIdValue, payload: Uint8Array): Uint8Array {
  const writer = new WasmByteWriter(payload.length + 6);
  writer.writeByte(id);
  writer.writeUleb128(payload.length);
  writer.writeBytes(payload);
  return writer.toUint8Array();
}

/** Encodes a single `func` type signature entry (`0x60 vec(params) vec(results)`). */
export function encodeFuncType(
  params: readonly WasmValTypeValue[],
  results: readonly WasmValTypeValue[],
): Uint8Array {
  const w = new WasmByteWriter(params.length + results.length + 4);
  w.writeByte(0x60);
  w.writeUleb128(params.length);
  for (const p of params) w.writeByte(p);
  w.writeUleb128(results.length);
  for (const r of results) w.writeByte(r);
  return w.toUint8Array();
}

/** Encodes a function import descriptor referencing `typeIdx`. */
export function encodeFuncImport(mod: string, name: string, typeIdx: number): Uint8Array {
  const w = new WasmByteWriter(mod.length + name.length + 10);
  w.writeString(mod);
  w.writeString(name);
  w.writeByte(0x00); // func import kind
  w.writeUleb128(typeIdx);
  return w.toUint8Array();
}

/** Encodes a memory import descriptor (`shared ? 0x03 : 0x01` limits). */
export function encodeMemoryImport(
  mod: string,
  name: string,
  minPages: number,
  maxPages: number,
  shared: boolean,
): Uint8Array {
  const w = new WasmByteWriter(mod.length + name.length + 12);
  w.writeString(mod);
  w.writeString(name);
  w.writeByte(0x02); // memory import kind
  w.writeByte(shared ? 0x03 : 0x01);
  w.writeUleb128(minPages);
  w.writeUleb128(maxPages);
  return w.toUint8Array();
}

/** Encodes a `funcref` table import descriptor with minimum size `minEntries`. */
export function encodeTableImport(mod: string, name: string, minEntries: number): Uint8Array {
  const w = new WasmByteWriter(mod.length + name.length + 12);
  w.writeString(mod);
  w.writeString(name);
  w.writeByte(0x01); // table import kind
  w.writeByte(WasmValType.FUNCREF);
  w.writeByte(0x00); // min-only limits
  w.writeUleb128(minEntries);
  return w.toUint8Array();
}

/** Encodes a function export entry. */
export function encodeFuncExport(name: string, funcIdx: number): Uint8Array {
  const w = new WasmByteWriter(name.length + 8);
  w.writeString(name);
  w.writeByte(0x00); // func export kind
  w.writeUleb128(funcIdx);
  return w.toUint8Array();
}

/** Encodes an active element segment installing `funcIndices` starting at `tableOffset`. */
export function encodeActiveElemSegment(
  tableOffset: number,
  funcIndices: readonly number[],
): Uint8Array {
  const w = new WasmByteWriter(funcIndices.length * 2 + 12);
  w.writeByte(0x00); // active segment targeting table 0
  w.writeByte(WasmOp.I32_CONST);
  w.writeSleb128(tableOffset);
  w.writeByte(WasmOp.END);
  w.writeUleb128(funcIndices.length);
  for (const idx of funcIndices) {
    w.writeUleb128(idx);
  }
  return w.toUint8Array();
}

/** Encodes a length-prefixed function body with `extraI32Locals` `i32` local slots. */
export function encodeFunctionBody(extraI32Locals: number, codeBytes: Uint8Array): Uint8Array {
  const body = new WasmByteWriter(codeBytes.length + 12);
  if (extraI32Locals > 0) {
    body.writeUleb128(1); // 1 local declaration group
    body.writeUleb128(extraI32Locals);
    body.writeByte(WasmValType.I32);
  } else {
    body.writeUleb128(0);
  }
  body.writeBytes(codeBytes);
  const raw = body.toUint8Array();

  const out = new WasmByteWriter(raw.length + 5);
  out.writeUleb128(raw.length);
  out.writeBytes(raw);
  return out.toUint8Array();
}

/** Prepends the WASM binary magic/version header and concatenates encoded sections. */
export function encodeWasmModule(sections: readonly Uint8Array[]): Uint8Array {
  let total = WASM_MAGIC_HEADER.length;
  for (const sec of sections) total += sec.length;
  const out = new Uint8Array(total);
  out.set(WASM_MAGIC_HEADER, 0);
  let offset = WASM_MAGIC_HEADER.length;
  for (const sec of sections) {
    out.set(sec, offset);
    offset += sec.length;
  }
  return out;
}

/** Encodes a vector section body from pre-encoded items. */
export function encodeVec(items: readonly Uint8Array[]): Uint8Array {
  let total = 5;
  for (const item of items) total += item.length;
  const w = new WasmByteWriter(total);
  w.writeUleb128(items.length);
  for (const item of items) w.writeBytes(item);
  return w.toUint8Array();
}

let cachedCapabilities: WasmCapabilities | null = null;

function buildMultiValueProbe(): Uint8Array {
  const typeSec = encodeSection(
    WasmSectionId.TYPE,
    encodeVec([
      encodeFuncType([WasmValType.I32, WasmValType.I32], [WasmValType.I32, WasmValType.I32]),
    ]),
  );
  const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0]));
  const code = new WasmCodeWriter(8);
  code.localGet(1);
  code.localGet(0);
  code.end();
  const codeSec = encodeSection(
    WasmSectionId.CODE,
    encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
  );
  return encodeWasmModule([typeSec, funcSec, codeSec]);
}

function buildSignExtProbe(): Uint8Array {
  const typeSec = encodeSection(
    WasmSectionId.TYPE,
    encodeVec([encodeFuncType([WasmValType.I32], [WasmValType.I32])]),
  );
  const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0]));
  const code = new WasmCodeWriter(8);
  code.localGet(0);
  code.op(WasmOp.I32_EXTEND16_S);
  code.end();
  const codeSec = encodeSection(
    WasmSectionId.CODE,
    encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
  );
  return encodeWasmModule([typeSec, funcSec, codeSec]);
}

function buildTailCallProbe(): Uint8Array {
  const typeSec = encodeSection(
    WasmSectionId.TYPE,
    encodeVec([encodeFuncType([WasmValType.I32], [WasmValType.I32])]),
  );
  const importSec = encodeSection(
    WasmSectionId.IMPORT,
    encodeVec([encodeTableImport('e', 't', 1)]),
  );
  const funcSec = encodeSection(WasmSectionId.FUNCTION, new Uint8Array([1, 0]));
  const code = new WasmCodeWriter(12);
  code.localGet(0);
  code.localGet(0);
  code.returnCallIndirect(0, 0);
  code.end();
  const codeSec = encodeSection(
    WasmSectionId.CODE,
    encodeVec([encodeFunctionBody(0, code.toUint8Array())]),
  );
  return encodeWasmModule([typeSec, importSec, funcSec, codeSec]);
}

function buildSharedMemProbe(): Uint8Array {
  const importSec = encodeSection(
    WasmSectionId.IMPORT,
    encodeVec([encodeMemoryImport('e', 'm', 1, 2, true)]),
  );
  return encodeWasmModule([importSec]);
}

function safeValidate(bytes: Uint8Array): boolean {
  try {
    return WebAssembly.validate(bytes as BufferSource);
  } catch {
    return false;
  }
}

/**
 * Probes WebAssembly feature support once and caches the result for the lifetime of the realm.
 */
export function detectWasmCapabilities(): WasmCapabilities {
  if (cachedCapabilities) {
    return cachedCapabilities;
  }
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
    cachedCapabilities = {
      supported: false,
      multiValue: false,
      signExt: false,
      tailCall: false,
      sharedMemory: false,
    };
    return cachedCapabilities;
  }
  cachedCapabilities = {
    supported: true,
    multiValue: safeValidate(buildMultiValueProbe()),
    signExt: safeValidate(buildSignExtProbe()),
    tailCall: safeValidate(buildTailCallProbe()),
    sharedMemory: safeValidate(buildSharedMemProbe()),
  };
  return cachedCapabilities;
}

/** Returns `true` when the runtime supports all baseline features required by WASM JIT. */
export function isWasmJitSupported(): boolean {
  const caps = detectWasmCapabilities();
  return caps.supported && caps.multiValue && caps.signExt;
}
