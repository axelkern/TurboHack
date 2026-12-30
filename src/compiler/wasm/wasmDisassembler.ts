/**
 * Purpose: Zero-dependency binary WebAssembly (.wasm) to standard WebAssembly Text (WAT)
 * disassembler supporting all sections and opcodes emitted by TurboHack's WASM backend,
 * with optional memory-offset and entry-PC label comments.
 * Public API: DisassembleWasmOptions, disassembleWasmToWat().
 * Usage: const wat = disassembleWasmToWat(wasmBytes, { includeComments: true, labelByPc });
 */

import {
  KBD_OFFSET,
  RAM_OFFSET,
  RAM_PADDED_WORDS,
  VRAM_WORD_OFFSET,
  VRAM_WORDS,
  WASM_SCRATCH_A,
  WASM_SCRATCH_BUDGET,
  WASM_SCRATCH_D,
  WASM_SCRATCH_FAST_HALT,
  WASM_SCRATCH_FAULT_ADDR,
  WASM_SCRATCH_FAULT_CODE,
  WASM_SCRATCH_SOURCE_PC,
  WASM_SCRATCH_VRAM_WRITES,
  WASM_SCRATCH_WARNINGS,
} from '../../engine/memory/memoryLayout.js';

/** Formatting and annotation options for `disassembleWasmToWat()`. */
export interface DisassembleWasmOptions {
  readonly includeComments?: boolean;
  readonly labelByPc?: ReadonlyMap<number, string>;
  readonly ramCommentByAddr?: ReadonlyMap<number, string>;
}

interface FuncType {
  readonly params: readonly number[];
  readonly results: readonly number[];
}

interface FuncImport {
  readonly mod: string;
  readonly name: string;
  readonly typeIdx: number;
  readonly symName: string;
}

interface ExportEntry {
  readonly name: string;
  readonly kind: number;
  readonly idx: number;
}

interface ElemEntry {
  readonly offset: number;
  readonly funcIndices: readonly number[];
}

interface MemOpcodeSpec {
  readonly mnemonic: string;
  readonly naturalAlign: number;
}

const WASM_MAGIC_0 = 0x00;
const WASM_MAGIC_1 = 0x61;
const WASM_MAGIC_2 = 0x73;
const WASM_MAGIC_3 = 0x6d;

const SCRATCH_NAMES = new Map<number, string>([
  [WASM_SCRATCH_VRAM_WRITES, 'scratch.vramWrites'],
  [WASM_SCRATCH_FAST_HALT, 'scratch.fastHalt'],
  [WASM_SCRATCH_SOURCE_PC, 'scratch.sourcePc'],
  [WASM_SCRATCH_A, 'scratch.a'],
  [WASM_SCRATCH_D, 'scratch.d'],
  [WASM_SCRATCH_BUDGET, 'scratch.budget'],
  [WASM_SCRATCH_FAULT_CODE, 'scratch.faultCode'],
  [WASM_SCRATCH_FAULT_ADDR, 'scratch.faultAddr'],
  [WASM_SCRATCH_WARNINGS, 'scratch.warnings'],
]);

const REGION_PARAM_NAMES: readonly string[] = ['$pc', '$a', '$d', '$budget'];

const MEM_OPCODES: ReadonlyMap<number, MemOpcodeSpec> = new Map<number, MemOpcodeSpec>([
  [0x28, { mnemonic: 'i32.load', naturalAlign: 2 }],
  [0x2c, { mnemonic: 'i32.load8_s', naturalAlign: 0 }],
  [0x2d, { mnemonic: 'i32.load8_u', naturalAlign: 0 }],
  [0x2e, { mnemonic: 'i32.load16_s', naturalAlign: 1 }],
  [0x2f, { mnemonic: 'i32.load16_u', naturalAlign: 1 }],
  [0x36, { mnemonic: 'i32.store', naturalAlign: 2 }],
  [0x3a, { mnemonic: 'i32.store8', naturalAlign: 0 }],
  [0x3b, { mnemonic: 'i32.store16', naturalAlign: 1 }],
]);

const SIMPLE_OPCODES: ReadonlyMap<number, string> = new Map<number, string>([
  [0x00, 'unreachable'],
  [0x01, 'nop'],
  [0x0f, 'return'],
  [0x1a, 'drop'],
  [0x1b, 'select'],
  [0x45, 'i32.eqz'],
  [0x46, 'i32.eq'],
  [0x47, 'i32.ne'],
  [0x48, 'i32.lt_s'],
  [0x49, 'i32.lt_u'],
  [0x4a, 'i32.gt_s'],
  [0x4b, 'i32.gt_u'],
  [0x4c, 'i32.le_s'],
  [0x4d, 'i32.le_u'],
  [0x4e, 'i32.ge_s'],
  [0x4f, 'i32.ge_u'],
  [0x6a, 'i32.add'],
  [0x6b, 'i32.sub'],
  [0x6c, 'i32.mul'],
  [0x71, 'i32.and'],
  [0x72, 'i32.or'],
  [0x73, 'i32.xor'],
  [0x74, 'i32.shl'],
  [0x75, 'i32.shr_s'],
  [0x76, 'i32.shr_u'],
  [0xc0, 'i32.extend8_s'],
  [0xc1, 'i32.extend16_s'],
]);

const textDecoder = new TextDecoder();

class WasmByteReader {
  private readonly bytes: Uint8Array;
  private readonly end: number;
  pos: number;

  constructor(bytes: Uint8Array, start = 0, end = bytes.length) {
    this.bytes = bytes;
    this.pos = start;
    this.end = end;
  }

  get remaining(): number {
    return this.end - this.pos;
  }

  readByte(): number {
    if (this.pos >= this.end) {
      throw new RangeError(`Unexpected EOF in WASM binary at byte offset ${this.pos}`);
    }
    return this.bytes[this.pos++] ?? 0;
  }

  readBytes(len: number): Uint8Array {
    if (this.pos + len > this.end) {
      throw new RangeError(
        `Unexpected EOF in WASM binary at byte offset ${this.pos} (need ${len} bytes)`,
      );
    }
    const slice = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  readUleb128(): number {
    let result = 0;
    let shift = 0;
    for (;;) {
      const byte = this.readByte();
      result |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) {
        return result >>> 0;
      }
      shift += 7;
      if (shift >= 35) {
        throw new RangeError(`ULEB128 overflow in WASM binary at byte offset ${this.pos}`);
      }
    }
  }

  readSleb128(): number {
    let result = 0;
    let shift = 0;
    let byte = 0;
    do {
      byte = this.readByte();
      result |= (byte & 0x7f) << shift;
      shift += 7;
      if (shift >= 35 && (byte & 0x80) !== 0) {
        throw new RangeError(`SLEB128 overflow in WASM binary at byte offset ${this.pos}`);
      }
    } while ((byte & 0x80) !== 0);
    if (shift < 32 && (byte & 0x40) !== 0) {
      result |= ~0 << shift;
    }
    return result | 0;
  }

  readString(): string {
    const len = this.readUleb128();
    return textDecoder.decode(this.readBytes(len));
  }
}

function formatValType(code: number): string {
  switch (code) {
    case 0x7f:
      return 'i32';
    case 0x7e:
      return 'i64';
    case 0x7d:
      return 'f32';
    case 0x7c:
      return 'f64';
    case 0x70:
      return 'funcref';
    case 0x6f:
      return 'externref';
    default:
      return `0x${code.toString(16)}`;
  }
}

function formatFuncTypeClause(type: FuncType, paramNames?: readonly string[]): string {
  const parts: string[] = [];
  if (paramNames?.length === type.params.length) {
    for (let i = 0; i < type.params.length; i++) {
      parts.push(`(param ${paramNames[i]} ${formatValType(type.params[i] ?? 0x7f)})`);
    }
  } else if (type.params.length > 0) {
    parts.push(`(param ${type.params.map(formatValType).join(' ')})`);
  }
  if (type.results.length > 0) {
    parts.push(`(result ${type.results.map(formatValType).join(' ')})`);
  }
  return parts.join(' ');
}

function formatLimits(reader: WasmByteReader): string {
  const flags = reader.readByte();
  const min = reader.readUleb128();
  if ((flags & 0x01) === 0) {
    return `${min}`;
  }
  const max = reader.readUleb128();
  return (flags & 0x02) !== 0 ? `${min} ${max} shared` : `${min} ${max}`;
}

function annotateMemoryOffset(
  offset: number,
  ramCommentByAddr?: ReadonlyMap<number, string>,
): string {
  const scratch = SCRATCH_NAMES.get(offset);
  if (scratch) {
    return scratch;
  }
  if (offset === KBD_OFFSET) {
    return 'KBD (RAM[24576])';
  }
  if (offset === RAM_OFFSET) {
    const sym = ramCommentByAddr?.get(0);
    return sym ? `RAM[0] (${sym}) / RAM base` : 'RAM[0] / RAM base';
  }
  const ramEnd = RAM_OFFSET + RAM_PADDED_WORDS * 2;
  if (offset > RAM_OFFSET && offset < ramEnd && ((offset - RAM_OFFSET) & 1) === 0) {
    const word = (offset - RAM_OFFSET) >>> 1;
    if (word >= VRAM_WORD_OFFSET && word < VRAM_WORD_OFFSET + VRAM_WORDS) {
      return `VRAM[${word - VRAM_WORD_OFFSET}] (RAM[${word}])`;
    }
    const sym = ramCommentByAddr?.get(word);
    return sym ? `RAM[${word}] (${sym})` : `RAM[${word}]`;
  }
  return '';
}

function isRegionSignature(type: FuncType | undefined): boolean {
  return type?.params.length === 4 && type.params.every((p) => p === 0x7f);
}

function escapeWatString(str: string): string {
  return str.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function formatBlockType(reader: WasmByteReader, types: readonly FuncType[]): string {
  const next = reader.readSleb128();
  if (next === -64) {
    // 0x40 signed -> empty block type
    return '';
  }
  if (next < 0) {
    return ` (result ${formatValType(next & 0x7f)})`;
  }
  const t = types[next];
  if (!t) {
    return ` (type ${next})`;
  }
  const clause = formatFuncTypeClause(t);
  return clause ? ` ${clause}` : '';
}

/**
 * Disassembles a binary WebAssembly module into readable, valid WAT text.
 * Throws on invalid magic/version, truncated payloads, or unrecognized opcodes.
 */
export function disassembleWasmToWat(bytes: Uint8Array, options?: DisassembleWasmOptions): string {
  if (bytes.length < 8) {
    throw new RangeError(`WASM binary too short (${bytes.length} bytes; expected >= 8)`);
  }
  if (
    bytes[0] !== WASM_MAGIC_0 ||
    bytes[1] !== WASM_MAGIC_1 ||
    bytes[2] !== WASM_MAGIC_2 ||
    bytes[3] !== WASM_MAGIC_3
  ) {
    throw new Error('Invalid WASM magic header (expected \\0asm)');
  }
  const version =
    ((bytes[4] ?? 0) |
      ((bytes[5] ?? 0) << 8) |
      ((bytes[6] ?? 0) << 16) |
      ((bytes[7] ?? 0) << 24)) >>>
    0;
  if (version !== 1) {
    throw new Error(`Unsupported WASM binary version: ${version}`);
  }

  const includeComments = options?.includeComments === true;
  const labelByPc = options?.labelByPc;
  const ramCommentByAddr = options?.ramCommentByAddr;

  const types: FuncType[] = [];
  const funcImports: FuncImport[] = [];
  const otherImportLines: string[] = [];
  const definedFuncTypeIndices: number[] = [];
  const exports: ExportEntry[] = [];
  const elemEntries: ElemEntry[] = [];
  const codeBodies: Uint8Array[] = [];

  const reader = new WasmByteReader(bytes, 8, bytes.length);
  while (reader.remaining > 0) {
    const secId = reader.readByte();
    const secSize = reader.readUleb128();
    const secBytes = reader.readBytes(secSize);
    const sr = new WasmByteReader(secBytes);

    switch (secId) {
      case 1: {
        // TYPE
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          const form = sr.readByte();
          if (form !== 0x60) {
            throw new Error(`Unsupported WASM type form: 0x${form.toString(16)}`);
          }
          const paramCount = sr.readUleb128();
          const params: number[] = [];
          for (let p = 0; p < paramCount; p++) params.push(sr.readByte());
          const resultCount = sr.readUleb128();
          const results: number[] = [];
          for (let r = 0; r < resultCount; r++) results.push(sr.readByte());
          types.push({ params, results });
        }
        break;
      }
      case 2: {
        // IMPORT
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          const mod = sr.readString();
          const name = sr.readString();
          const kind = sr.readByte();
          if (kind === 0x00) {
            const typeIdx = sr.readUleb128();
            funcImports.push({ mod, name, typeIdx, symName: `$${mod}.${name}` });
          } else if (kind === 0x01) {
            const elemType = sr.readByte();
            const limits = formatLimits(sr);
            otherImportLines.push(
              `  (import "${escapeWatString(mod)}" "${escapeWatString(name)}" (table ${limits} ${formatValType(elemType)}))`,
            );
          } else if (kind === 0x02) {
            const limits = formatLimits(sr);
            otherImportLines.push(
              `  (import "${escapeWatString(mod)}" "${escapeWatString(name)}" (memory ${limits}))`,
            );
          } else if (kind === 0x03) {
            const valType = sr.readByte();
            const mut = sr.readByte();
            const typeStr = mut !== 0 ? `(mut ${formatValType(valType)})` : formatValType(valType);
            otherImportLines.push(
              `  (import "${escapeWatString(mod)}" "${escapeWatString(name)}" (global ${typeStr}))`,
            );
          } else {
            throw new Error(`Unsupported WASM import kind: ${kind}`);
          }
        }
        break;
      }
      case 3: {
        // FUNCTION
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          definedFuncTypeIndices.push(sr.readUleb128());
        }
        break;
      }
      case 7: {
        // EXPORT
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          const name = sr.readString();
          const kind = sr.readByte();
          const idx = sr.readUleb128();
          exports.push({ name, kind, idx });
        }
        break;
      }
      case 9: {
        // ELEMENT
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          const flags = sr.readUleb128();
          if (flags !== 0x00) {
            throw new Error(`Unsupported WASM element segment flags: ${flags}`);
          }
          const initOp = sr.readByte();
          if (initOp !== 0x41) {
            throw new Error(
              `Unsupported WASM element offset init opcode: 0x${initOp.toString(16)}`,
            );
          }
          const offset = sr.readSleb128();
          const endOp = sr.readByte();
          if (endOp !== 0x0b) {
            throw new Error(
              `Expected END after WASM element offset expr, got 0x${endOp.toString(16)}`,
            );
          }
          const fnCount = sr.readUleb128();
          const funcIndices: number[] = [];
          for (let j = 0; j < fnCount; j++) {
            funcIndices.push(sr.readUleb128());
          }
          elemEntries.push({ offset, funcIndices });
        }
        break;
      }
      case 10: {
        // CODE
        const count = sr.readUleb128();
        for (let i = 0; i < count; i++) {
          const bodySize = sr.readUleb128();
          codeBodies.push(sr.readBytes(bodySize));
        }
        break;
      }
      default:
        // Skip custom/unrecognized metadata sections cleanly.
        break;
    }
  }

  const funcNames: string[] = funcImports.map((imp) => imp.symName);
  const entryPcByFuncIdx = new Map<number, number>();
  for (const elem of elemEntries) {
    for (let j = 0; j < elem.funcIndices.length; j++) {
      const fIdx = elem.funcIndices[j];
      if (fIdx !== undefined) {
        entryPcByFuncIdx.set(fIdx, elem.offset + j);
      }
    }
  }

  const exportNameByFuncIdx = new Map<number, string>();
  for (const exp of exports) {
    if (exp.kind === 0x00 && !exportNameByFuncIdx.has(exp.idx)) {
      exportNameByFuncIdx.set(exp.idx, exp.name);
    }
  }

  const importFuncCount = funcImports.length;
  for (let i = 0; i < definedFuncTypeIndices.length; i++) {
    const fIdx = importFuncCount + i;
    const pc = entryPcByFuncIdx.get(fIdx);
    const expName = exportNameByFuncIdx.get(fIdx);
    if (pc !== undefined) {
      funcNames[fIdx] = `$region_pc_${pc}`;
    } else if (expName) {
      funcNames[fIdx] = `$${expName}`;
    } else {
      funcNames[fIdx] = `$func_${fIdx}`;
    }
  }

  const lines: string[] = ['(module'];

  for (const t of types) {
    const clause = formatFuncTypeClause(t);
    lines.push(`  (type (func${clause ? ` ${clause}` : ''}))`);
  }

  for (const line of otherImportLines) {
    lines.push(line);
  }
  for (const imp of funcImports) {
    lines.push(
      `  (import "${escapeWatString(imp.mod)}" "${escapeWatString(imp.name)}" (func ${imp.symName} (type ${imp.typeIdx})))`,
    );
  }

  for (const elem of elemEntries) {
    const refs = elem.funcIndices.map((idx) => funcNames[idx] ?? `${idx}`).join(' ');
    lines.push(`  (elem (i32.const ${elem.offset}) func ${refs})`);
  }

  for (const exp of exports) {
    if (exp.kind === 0x00) {
      const target = funcNames[exp.idx] ?? `${exp.idx}`;
      lines.push(`  (export "${escapeWatString(exp.name)}" (func ${target}))`);
    }
  }

  for (let i = 0; i < codeBodies.length; i++) {
    const bodyBytes = codeBodies[i];
    const typeIdx = definedFuncTypeIndices[i] ?? 0;
    const funcType = types[typeIdx];
    if (!bodyBytes || !funcType) continue;

    const fIdx = importFuncCount + i;
    const funcName = funcNames[fIdx] ?? `$func_${fIdx}`;
    const useRegionNames = isRegionSignature(funcType);
    const paramNames = useRegionNames ? REGION_PARAM_NAMES : undefined;
    const sigClause = formatFuncTypeClause(funcType, paramNames);
    const entryPc = entryPcByFuncIdx.get(fIdx);
    const label = entryPc !== undefined ? labelByPc?.get(entryPc) : undefined;
    const headerComment = includeComments && entryPc !== undefined && label ? ` ;; ${label}` : '';

    lines.push(
      `  (func ${funcName} (type ${typeIdx})${sigClause ? ` ${sigClause}` : ''}${headerComment}`,
    );

    const br = new WasmByteReader(bodyBytes);
    const localGroups = br.readUleb128();
    const extraLocals: string[] = [];
    for (let g = 0; g < localGroups; g++) {
      const count = br.readUleb128();
      const valType = formatValType(br.readByte());
      for (let c = 0; c < count; c++) {
        extraLocals.push(valType);
      }
    }
    if (extraLocals.length > 0) {
      lines.push(`    (local ${extraLocals.join(' ')})`);
    }

    const formatLocalIdx = (idx: number): string =>
      useRegionNames && idx >= 0 && idx < REGION_PARAM_NAMES.length
        ? (REGION_PARAM_NAMES[idx] ?? `${idx}`)
        : `${idx}`;

    let depth = 0;
    let lastConstI32: number | null = null;
    const indent = (d: number): string => '    ' + '  '.repeat(Math.max(0, d));

    while (br.remaining > 0) {
      const opOffset = br.pos;
      const op = br.readByte();
      const prevConstI32 = lastConstI32;
      lastConstI32 = null;

      if (op === 0x0b) {
        // end
        if (depth === 0) {
          break;
        }
        depth--;
        lines.push(`${indent(depth)}end`);
        continue;
      }
      if (op === 0x05) {
        // else
        lines.push(`${indent(depth - 1)}else`);
        continue;
      }
      if (op === 0x02 || op === 0x03 || op === 0x04) {
        const kw = op === 0x02 ? 'block' : op === 0x03 ? 'loop' : 'if';
        const bt = formatBlockType(br, types);
        lines.push(`${indent(depth)}${kw}${bt}`);
        depth++;
        continue;
      }
      if (op === 0x0c || op === 0x0d) {
        const kw = op === 0x0c ? 'br' : 'br_if';
        lines.push(`${indent(depth)}${kw} ${br.readUleb128()}`);
        continue;
      }
      if (op === 0x0e) {
        const count = br.readUleb128();
        const targets: number[] = [];
        for (let t = 0; t < count; t++) targets.push(br.readUleb128());
        const def = br.readUleb128();
        lines.push(
          `${indent(depth)}br_table ${targets.length > 0 ? `${targets.join(' ')} ` : ''}${def}`,
        );
        continue;
      }
      if (op === 0x10 || op === 0x12) {
        const kw = op === 0x10 ? 'call' : 'return_call';
        const calleeIdx = br.readUleb128();
        const target = funcNames[calleeIdx] ?? `${calleeIdx}`;
        const calleePc = entryPcByFuncIdx.get(calleeIdx);
        const calleeLabel =
          includeComments && calleePc !== undefined ? labelByPc?.get(calleePc) : undefined;
        let mmioNote = '';
        if (
          includeComments &&
          !calleeLabel &&
          target === '$env.mmioRead' &&
          prevConstI32 !== null
        ) {
          const sym = ramCommentByAddr?.get(prevConstI32);
          if (sym) {
            mmioNote = `${sym} (RAM[${prevConstI32}])`;
          }
        }
        const comment = calleeLabel ?? mmioNote;
        lines.push(`${indent(depth)}${kw} ${target}${comment ? ` ;; ${comment}` : ''}`);
        continue;
      }
      if (op === 0x11 || op === 0x13) {
        const kw = op === 0x11 ? 'call_indirect' : 'return_call_indirect';
        const tIdx = br.readUleb128();
        const tableIdx = br.readUleb128();
        lines.push(`${indent(depth)}${kw}${tableIdx !== 0 ? ` ${tableIdx}` : ''} (type ${tIdx})`);
        continue;
      }
      if (op === 0x20 || op === 0x21 || op === 0x22) {
        const kw = op === 0x20 ? 'local.get' : op === 0x21 ? 'local.set' : 'local.tee';
        lines.push(`${indent(depth)}${kw} ${formatLocalIdx(br.readUleb128())}`);
        continue;
      }
      if (op === 0x23 || op === 0x24) {
        const kw = op === 0x23 ? 'global.get' : 'global.set';
        lines.push(`${indent(depth)}${kw} ${br.readUleb128()}`);
        continue;
      }
      if (op === 0x41) {
        const val = br.readSleb128();
        lastConstI32 = val;
        lines.push(`${indent(depth)}i32.const ${val}`);
        continue;
      }

      const memSpec = MEM_OPCODES.get(op);
      if (memSpec) {
        const alignLog2 = br.readUleb128();
        const offset = br.readUleb128();
        const args: string[] = [];
        if (offset !== 0) args.push(`offset=${offset}`);
        if (alignLog2 !== memSpec.naturalAlign) args.push(`align=${1 << alignLog2}`);
        const note = includeComments ? annotateMemoryOffset(offset, ramCommentByAddr) : '';
        lines.push(
          `${indent(depth)}${memSpec.mnemonic}${args.length > 0 ? ` ${args.join(' ')}` : ''}${note ? ` ;; ${note}` : ''}`,
        );
        continue;
      }

      const simple = SIMPLE_OPCODES.get(op);
      if (simple) {
        lines.push(`${indent(depth)}${simple}`);
        continue;
      }

      throw new Error(
        `Unsupported WASM opcode 0x${op.toString(16).padStart(2, '0')} in func ${funcName} at body byte offset ${opOffset}`,
      );
    }

    lines.push('  )');
  }

  lines.push(')');
  return lines.join('\n');
}
