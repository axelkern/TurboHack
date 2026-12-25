/**
 * Purpose: Unit tests for `src/ui/dom.ts` covering element lookup and missing-ID error reporting.
 * Public API: Vitest suite covering dom.ts.
 * Usage: `npm test -- tests/ui/dom.test.ts`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { requireElement } from '../../src/ui/dom.js';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('requireElement', () => {
  it('returns the matching element when present', () => {
    const fakeButton = { id: 'btn-test' } as unknown as HTMLElement;
    vi.stubGlobal('document', {
      getElementById: (id: string) => (id === 'btn-test' ? fakeButton : null),
    });

    expect(requireElement('btn-test')).toBe(fakeButton);
  });

  it('throws a descriptive error when the element is missing', () => {
    vi.stubGlobal('document', {
      getElementById: () => null,
    });

    expect(() => requireElement('missing-el')).toThrow('Missing required DOM element: #missing-el');
  });

  it('defaults #opt-exec-mode to Wasm JIT (value="2") while keeping JS JIT selectable and defaults JIT Inspector to ASM + WAT', () => {
    const html = fs.readFileSync(path.resolve(process.cwd(), 'index.html'), 'utf8');
    const selectMatch = /<select id="opt-exec-mode"[\s\S]*?<\/select>/.exec(html);
    expect(selectMatch).not.toBeNull();
    const selectHtml = selectMatch?.[0] ?? '';
    expect(selectHtml).toMatch(/<option value="2" selected>/);
    expect(selectHtml).toContain('<option value="1">JS JIT (Recompiler)</option>');
    expect(selectHtml).toContain('<option value="0">Reference Interpreter</option>');
    expect(html).toContain('data-jit-view="split-wat"');
    expect(html).toContain('data-jit-view="wat"');
  });
});
