/**
 * Purpose: Unit tests for `src/ui/dom.ts` covering element lookup and missing-ID error reporting.
 * Public API: Vitest suite covering dom.ts.
 * Usage: `npm test -- tests/ui/dom.test.ts`.
 */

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
});
