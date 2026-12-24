/**
 * Purpose: Unit tests for HackKeyboardController (ordered rollover stack, dead-key composition,
 * AltGr/macOS Option support, opt-in Tab capture, Caps-Lock override, blur clearing) and paste
 * script parser.
 */

import { describe, expect, it } from 'vitest';
import {
  formatHackKeyState,
  HackKeyboardController,
  parsePasteScript,
  TAB_HACK_KEYCODE,
} from '../../../src/platforms/hack/keyboard.js';

describe('keyboard', () => {
  it('preserves active key on overlapping rollover regardless of release order', () => {
    const kbd = new HackKeyboardController();

    // Case 1: press A, press B, release B -> returns to A, release A -> 0.
    expect(kbd.handleKeyDown({ code: 'KeyA', key: 'a' })).toBe(97);
    expect(kbd.handleKeyDown({ code: 'KeyB', key: 'b' })).toBe(98);
    expect(kbd.handleKeyUp({ code: 'KeyB', key: 'b' })).toBe(97);
    expect(kbd.handleKeyUp({ code: 'KeyA', key: 'a' })).toBe(0);

    // Case 2: press A, press B, release A -> stays on B, release B -> 0.
    expect(kbd.handleKeyDown({ code: 'KeyA', key: 'a' })).toBe(97);
    expect(kbd.handleKeyDown({ code: 'KeyB', key: 'b' })).toBe(98);
    expect(kbd.handleKeyUp({ code: 'KeyA', key: 'a' })).toBe(98);
    expect(kbd.handleKeyUp({ code: 'KeyB', key: 'b' })).toBe(0);
  });

  it('handles US-International dead keys via Dead + compositionend and ignores repeats', () => {
    const kbd = new HackKeyboardController();

    // Repeat is ignored.
    expect(kbd.handleKeyDown({ code: 'KeyA', key: 'a', repeat: true })).toBeNull();

    // Dead quote key followed by Space produces ASCII quote (34) via compositionend.
    expect(kbd.handleKeyDown({ code: 'Quote', key: 'Dead' })).toBeNull();
    expect(kbd.handleCompositionEnd('"')).toBe(34);
    expect(kbd.handleKeyUp({ code: 'Space', key: ' ' })).toBe(0);

    // Caps-Lock override uppercases printable characters.
    kbd.setCapsLockOverride(true);
    expect(kbd.handleKeyDown({ code: 'KeyZ', key: 'z' })).toBe(90);
    expect(kbd.clear()).toBe(0);
  });

  it('supports opt-in Tab capture as ASCII 9 and AltGr / macOS Option ASCII keys', () => {
    const kbd = new HackKeyboardController();

    // Tab is ignored by default and captured as ASCII 9 when opted in.
    expect(kbd.isCaptureTab()).toBe(false);
    expect(kbd.handleKeyDown({ code: 'Tab', key: 'Tab' })).toBeNull();
    kbd.setCaptureTab(true);
    expect(kbd.isCaptureTab()).toBe(true);
    expect(kbd.handleKeyDown({ code: 'Tab', key: 'Tab' })).toBe(TAB_HACK_KEYCODE);
    expect(kbd.handleKeyUp({ code: 'Tab', key: 'Tab' })).toBe(0);

    // Windows AltGr (ctrlKey + altKey, altGraph: true) allows printable ASCII and Dead keys.
    const altGrChars: readonly [string, string][] = [
      ['KeyQ', '@'],
      ['Digit7', '{'],
      ['Digit8', '['],
      ['Minus', '\\'],
      ['BracketRight', '~'],
      ['IntlBackslash', '|'],
    ];
    for (const [code, key] of altGrChars) {
      expect(kbd.handleKeyDown({ code, key, ctrlKey: true, altKey: true, altGraph: true })).toBe(
        key.charCodeAt(0),
      );
      expect(kbd.handleKeyUp({ code, key })).toBe(0);
    }
    expect(
      kbd.isIgnoredModifierCombo({
        code: 'BracketRight',
        key: 'Dead',
        ctrlKey: true,
        altKey: true,
        altGraph: true,
      }),
    ).toBe(false);
    // Non-ASCII AltGr (€) and browser/OS shortcuts remain ignored.
    expect(
      kbd.handleKeyDown({ code: 'KeyE', key: '€', ctrlKey: true, altKey: true, altGraph: true }),
    ).toBeNull();
    expect(
      kbd.isIgnoredModifierCombo({ code: 'Delete', key: 'Delete', ctrlKey: true, altKey: true }),
    ).toBe(true);
    expect(kbd.handleKeyDown({ code: 'KeyC', key: 'c', ctrlKey: true })).toBeNull();
    expect(kbd.handleKeyDown({ code: 'KeyW', key: 'w', metaKey: true })).toBeNull();
    expect(kbd.handleKeyDown({ code: 'Enter', key: 'Enter', altKey: true })).toBeNull();

    // macOS Option allows printable ASCII and Dead keys; non-Mac Alt+F remains ignored.
    expect(kbd.handleKeyDown({ code: 'Digit5', key: '[', altKey: true, isMac: true })).toBe(
      '['.charCodeAt(0),
    );
    expect(kbd.handleKeyUp({ code: 'Digit5', key: '[' })).toBe(0);
    expect(kbd.handleKeyDown({ code: 'KeyL', key: '@', altKey: true, isMac: true })).toBe(
      '@'.charCodeAt(0),
    );
    expect(kbd.handleKeyUp({ code: 'KeyL', key: '@' })).toBe(0);
    expect(
      kbd.isIgnoredModifierCombo({ code: 'KeyN', key: 'Dead', altKey: true, isMac: true }),
    ).toBe(false);
    expect(kbd.handleKeyDown({ code: 'KeyF', key: 'f', altKey: true, isMac: false })).toBeNull();
  });

  it('formats live Hack keyboard state values as key label plus dec/hex', () => {
    expect(formatHackKeyState(0)).toBe('— (0 / 0x00)');
    expect(formatHackKeyState(TAB_HACK_KEYCODE)).toBe('TAB (9 / 0x09)');
    expect(formatHackKeyState(32)).toBe('SPC (32 / 0x20)');
    expect(formatHackKeyState(65)).toBe("'A' (65 / 0x41)");
    expect(formatHackKeyState(47)).toBe("'/' (47 / 0x2F)");
    expect(formatHackKeyState(128)).toBe('ENT (128 / 0x80)');
    expect(formatHackKeyState(129)).toBe('BS (129 / 0x81)');
    expect(formatHackKeyState(130)).toBe('← (130 / 0x82)');
    expect(formatHackKeyState(131)).toBe('↑ (131 / 0x83)');
    expect(formatHackKeyState(132)).toBe('→ (132 / 0x84)');
    expect(formatHackKeyState(133)).toBe('↓ (133 / 0x85)');
    expect(formatHackKeyState(134)).toBe('Home (134 / 0x86)');
    expect(formatHackKeyState(135)).toBe('End (135 / 0x87)');
    expect(formatHackKeyState(136)).toBe('PgUp (136 / 0x88)');
    expect(formatHackKeyState(137)).toBe('PgDn (137 / 0x89)');
    expect(formatHackKeyState(138)).toBe('Ins (138 / 0x8A)');
    expect(formatHackKeyState(139)).toBe('Del (139 / 0x8B)');
    expect(formatHackKeyState(140)).toBe('Esc (140 / 0x8C)');
    expect(formatHackKeyState(141)).toBe('F1 (141 / 0x8D)');
    expect(formatHackKeyState(152)).toBe('F12 (152 / 0x98)');
    expect(formatHackKeyState(200)).toBe('Key (200 / 0xC8)');
  });

  it('parses paste scripts with CRLF/LF, backtick escapes (including tab), and release zeros', () => {
    const keys = parsePasteScript('Hi\r\n`tab``esc``f10```', true);
    expect(Array.from(keys)).toEqual([
      72,
      0, // H
      105,
      0, // i
      128,
      0, // CRLF -> Enter
      TAB_HACK_KEYCODE,
      0, // `tab`
      140,
      0, // `esc`
      150,
      0, // `f10`
      96,
      0, // `` -> literal backtick
    ]);

    const noRelease = parsePasteScript('AB`enter`', false);
    expect(Array.from(noRelease)).toEqual([65, 66, 128]);
  });
});
