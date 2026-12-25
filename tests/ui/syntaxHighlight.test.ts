/**
 * Purpose: Unit tests for the zero-dependency XSS-safe syntax highlighter tokenizer across
 * generated JS, Hack ASM, and SSA/Structured IR languages.
 */

import { describe, expect, it } from 'vitest';
import { tokenizeCode, type HighlightLanguage } from '../../src/ui/syntaxHighlight.js';

describe('syntaxHighlight', () => {
  it('losslessly preserves every character of input across js, asm, and ir languages', () => {
    const samples: Record<HighlightLanguage, string> = {
      js: "// B0\n'use strict';\nL0: for (;;) {\n  const v0 = ((state[0] + -1) << 16) >> 16;\n  if (Atomics.load(ctrl, 3) !== 0) return 2;\n}",
      asm: '// B0 [PC 0..3]\n(LOOP)\n  00000: @R0\n  00001: D=M-1;JGT\n',
      ir: 'B0 [PC 0..2]:\n  v0 = LoadRam(addr=v1, RAM_CONST[0], PURE_RAM)\n  Loop L0 {\n    Safepoint(resumePc=0)\n  }',
      wat: '(module\n  ;; header\n  (; block ;)\n  (import "env" "mem" (memory 7 16))\n  (func $region_pc_0 (param $pc i32)\n    i32.load16_s offset=4096\n    i32.const -1\n    return_call $region_pc_4)\n)',
    };

    for (const lang of ['js', 'asm', 'ir', 'wat'] as const) {
      const code = samples[lang];
      const tokens = tokenizeCode(code, lang);
      expect(tokens.map((t) => t.text).join('')).toBe(code);
    }
  });

  it('classifies comments, keywords, numbers, strings, and labels accurately', () => {
    const jsTokens = tokenizeCode("// hdr\n'use strict';\nL0: return 42;", 'js');
    expect(jsTokens.some((t) => t.kind === 'comment' && t.text === '// hdr')).toBe(true);
    expect(jsTokens.some((t) => t.kind === 'string' && t.text === "'use strict'")).toBe(true);
    expect(jsTokens.some((t) => t.kind === 'label' && t.text === 'L0:')).toBe(true);
    expect(jsTokens.some((t) => t.kind === 'keyword' && t.text === 'return')).toBe(true);
    expect(jsTokens.some((t) => t.kind === 'number' && t.text === '42')).toBe(true);

    const asmTokens = tokenizeCode('(INNER)\n  00010: @INNER\n  00011: D;JGT', 'asm');
    expect(asmTokens.some((t) => t.kind === 'label' && t.text === '(INNER)')).toBe(true);
    expect(asmTokens.some((t) => t.kind === 'label' && t.text === '@INNER')).toBe(true);
    expect(asmTokens.some((t) => t.kind === 'keyword' && t.text === 'JGT')).toBe(true);

    const watTokens = tokenizeCode(
      ';; line\n(; blk ;)\n"env" $region_pc_0 i32.load16_s return_call -42',
      'wat',
    );
    expect(watTokens.some((t) => t.kind === 'comment' && t.text === ';; line')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'comment' && t.text === '(; blk ;)')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'string' && t.text === '"env"')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'label' && t.text === '$region_pc_0')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'keyword' && t.text === 'i32.load16_s')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'keyword' && t.text === 'return_call')).toBe(true);
    expect(watTokens.some((t) => t.kind === 'number' && t.text === '-42')).toBe(true);
  });
});
