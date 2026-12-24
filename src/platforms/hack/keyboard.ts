/**
 * Purpose: Manages Nand2Tetris Hack keyboard mapping with an ordered key-rollover stack,
 * browser dead-key / US-International composition support, AltGr / macOS Option ASCII support,
 * opt-in Tab capture, Caps-Lock override, live key formatting, and paste script parsing.
 * Public API: TAB_HACK_KEYCODE, formatHackKeyState(), HackKeyboardController, parsePasteScript(),
 * mapSpecialKeyName().
 * Usage: const kbd = new HackKeyboardController(); const code = kbd.handleKeyDown({ code: 'KeyA', key: 'a', repeat: false });
 */

/** Minimal keyboard event shape for DOM-free unit testing and browser event handling. */
export interface KeyboardInputEventLike {
  readonly code: string;
  readonly key: string;
  readonly repeat?: boolean;
  readonly ctrlKey?: boolean;
  readonly altKey?: boolean;
  readonly metaKey?: boolean;
  readonly altGraph?: boolean;
  readonly isMac?: boolean;
}

/** Non-standard Hack keycode sent when opt-in Tab capturing is enabled. */
export const TAB_HACK_KEYCODE = 9;

const SPECIAL_KEY_LABELS: Readonly<Record<number, string>> = {
  128: 'ENT',
  129: 'BS',
  130: '←',
  131: '↑',
  132: '→',
  133: '↓',
  134: 'Home',
  135: 'End',
  136: 'PgUp',
  137: 'PgDn',
  138: 'Ins',
  139: 'Del',
  140: 'Esc',
};

/**
 * Formats a Hack keyboard register value as a compact label with decimal and hex codes
 * (e.g. `— (0 / 0x00)`, `'A' (65 / 0x41)`, `ENT (128 / 0x80)`).
 */
export function formatHackKeyState(keycode: number): string {
  const k = keycode & 0xffff;
  const hex = `0x${k.toString(16).toUpperCase().padStart(2, '0')}`;
  if (k === 0) return `— (0 / ${hex})`;
  if (k === TAB_HACK_KEYCODE) return `TAB (9 / ${hex})`;
  if (k === 32) return `SPC (32 / ${hex})`;
  if (k >= 33 && k <= 126) return `'${String.fromCharCode(k)}' (${k} / ${hex})`;
  const special = SPECIAL_KEY_LABELS[k];
  if (special !== undefined) return `${special} (${k} / ${hex})`;
  if (k >= 141 && k <= 152) return `F${k - 140} (${k} / ${hex})`;
  return `Key (${k} / ${hex})`;
}

const SPECIAL_KEY_BY_DOM_KEY: Readonly<Record<string, number>> = {
  Enter: 128,
  Backspace: 129,
  ArrowLeft: 130,
  ArrowUp: 131,
  ArrowRight: 132,
  ArrowDown: 133,
  Home: 134,
  End: 135,
  PageUp: 136,
  PageDown: 137,
  Insert: 138,
  Delete: 139,
  Escape: 140,
  F1: 141,
  F2: 142,
  F3: 143,
  F4: 144,
  F5: 145,
  F6: 146,
  F7: 147,
  F8: 148,
  F9: 149,
  F10: 150,
  F11: 151,
  F12: 152,
};

const PASTE_ESCAPE_MAP: Readonly<Record<string, number>> = {
  tab: TAB_HACK_KEYCODE,
  newline: 128,
  enter: 128,
  cr: 128,
  lf: 128,
  backspace: 129,
  bs: 129,
  left: 130,
  up: 131,
  right: 132,
  down: 133,
  home: 134,
  end: 135,
  pageup: 136,
  pgup: 136,
  pagedown: 137,
  pgdn: 137,
  insert: 138,
  ins: 138,
  delete: 139,
  del: 139,
  escape: 140,
  esc: 140,
  f1: 141,
  f2: 142,
  f3: 143,
  f4: 144,
  f5: 145,
  f6: 146,
  f7: 147,
  f8: 148,
  f9: 149,
  f10: 150,
  f11: 151,
  f12: 152,
};

/** Maps a backtick paste escape token (e.g. `"enter"`, `"f10"`) to its Hack keycode, or `null`. */
export function mapSpecialKeyName(name: string): number | null {
  return PASTE_ESCAPE_MAP[name.trim().toLowerCase()] ?? null;
}

/**
 * Parses a paste text string into Hack keycodes.
 * Supports CRLF/LF -> 128, backtick escapes (e.g. `` `enter` ``, `` `f10` ``), `` `` `` -> literal `` ` ``,
 * and optional `sendRelease` (`0` appended after each keycode).
 */
export function parsePasteScript(text: string, sendRelease = true): Uint16Array {
  const out: number[] = [];
  const push = (code: number): void => {
    out.push(code);
    if (sendRelease) {
      out.push(0);
    }
  };

  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === undefined) break;

    if (ch === '`') {
      if (text[i + 1] === '`') {
        push('`'.charCodeAt(0));
        i += 2;
        continue;
      }
      const closeIdx = text.indexOf('`', i + 1);
      if (closeIdx !== -1) {
        const special = mapSpecialKeyName(text.slice(i + 1, closeIdx));
        if (special !== null) {
          push(special);
          i = closeIdx + 1;
          continue;
        }
      }
      push('`'.charCodeAt(0));
      i++;
      continue;
    }

    if (ch === '\r') {
      if (text[i + 1] === '\n') {
        i++;
      }
      push(128);
      i++;
      continue;
    }

    if (ch === '\n') {
      push(128);
      i++;
      continue;
    }

    const code = ch.charCodeAt(0);
    if (code >= 32 && code <= 126) {
      push(code);
    }
    i++;
  }

  return Uint16Array.from(out);
}

interface ActiveKeyEntry {
  readonly code: string;
  readonly hackKey: number;
}

/**
 * Stateful keyboard controller maintaining an ordered rollover stack and dead-key state.
 */
export class HackKeyboardController {
  private readonly stack: ActiveKeyEntry[] = [];
  private deadKeyPending = false;
  private capsLockOverride = false;
  private captureTab = false;
  private customMap = new Map<string, number>();

  /** Toggles or sets Caps-Lock uppercase override for printable ASCII keys. */
  setCapsLockOverride(enabled: boolean): void {
    this.capsLockOverride = enabled;
  }

  /** Returns current Caps-Lock override state. */
  isCapsLockOverride(): boolean {
    return this.capsLockOverride;
  }

  /** Toggles or sets opt-in capturing of the `Tab` key as ASCII 9. */
  setCaptureTab(enabled: boolean): void {
    this.captureTab = enabled;
  }

  /** Returns current opt-in `Tab` key capture state. */
  isCaptureTab(): boolean {
    return this.captureTab;
  }

  /**
   * Returns `true` when the key combination represents a browser/OS shortcut that should be
   * ignored. Allows Windows/Linux `AltGr` (`altGraph` or `ctrlKey && altKey`) and macOS
   * `Option` printable/dead-key symbols so international layouts can type `@ [ ] { } \ ~ |`.
   */
  isIgnoredModifierCombo(event: KeyboardInputEventLike): boolean {
    if (event.metaKey) {
      return true;
    }
    const isAltGr = event.altGraph === true || (event.ctrlKey === true && event.altKey === true);
    if (event.ctrlKey && !isAltGr) {
      return true;
    }
    if (isAltGr) {
      return !(event.key === 'Dead' || event.key === 'Process' || event.key.length === 1);
    }
    if (event.altKey) {
      return !(
        event.isMac === true &&
        (event.key === 'Dead' || event.key === 'Process' || event.key.length === 1)
      );
    }
    return false;
  }

  /** Sets optional custom `KeyboardEvent.code -> hackKeyCode` overrides (M5 remapping ready). */
  setCustomMapping(map: ReadonlyMap<string, number>): void {
    this.customMap = new Map(map);
  }

  /** Current effective Hack keycode (`0` if no keys pressed). */
  getCurrentKeyCode(): number {
    const top = this.stack[this.stack.length - 1];
    return top ? top.hackKey : 0;
  }

  /**
   * Handles a `keydown` event, returning the updated Hack keycode (or `null` if event is a dead-key
   * prefix, repeat, or browser modifier shortcut that should be ignored).
   */
  handleKeyDown(event: KeyboardInputEventLike): number | null {
    if (this.isIgnoredModifierCombo(event)) {
      return null;
    }
    if (event.repeat) {
      return null;
    }
    if (event.key === 'Dead' || event.key === 'Process') {
      this.deadKeyPending = true;
      return null;
    }

    const hackKey = this.resolveHackKey(event.code, event.key);
    if (hackKey === null) {
      return null;
    }

    // If a dead key resolved via space/vowel/quote, clear pending flag cleanly.
    this.deadKeyPending = false;

    const existingIdx = this.stack.findIndex((entry) => entry.code === event.code);
    if (existingIdx !== -1) {
      this.stack.splice(existingIdx, 1);
    }
    this.stack.push({ code: event.code, hackKey });
    return this.getCurrentKeyCode();
  }

  /**
   * Handles browser `compositionend` (used when US-International dead keys compose e.g. `"` or `'`).
   * Records a transient active entry keyed by `code` (or `'Composition'`) so subsequent `keyup`
   * releases it cleanly, or pulses it if no `code` is attached.
   */
  handleCompositionEnd(data: string, code = 'Composition'): number | null {
    this.deadKeyPending = false;
    if (data.length === 0) {
      return null;
    }
    const ch = data[data.length - 1];
    if (!ch) {
      return null;
    }
    const hackKey = this.resolvePrintable(ch);
    if (hackKey === null) {
      return null;
    }

    const existingIdx = this.stack.findIndex((entry) => entry.code === code);
    if (existingIdx !== -1) {
      this.stack.splice(existingIdx, 1);
    }
    this.stack.push({ code, hackKey });
    return this.getCurrentKeyCode();
  }

  /**
   * Handles a `keyup` event, removing only the matching physical `code` from the rollover stack
   * so releasing an earlier key never drops a still-held second key.
   */
  handleKeyUp(event: Pick<KeyboardInputEventLike, 'code' | 'key'>): number {
    const idx = this.stack.findIndex((entry) => entry.code === event.code);
    if (idx !== -1) {
      this.stack.splice(idx, 1);
    }
    // Also remove any transient composition entry when space/quote releases after a dead key.
    if (this.deadKeyPending || this.stack.some((entry) => entry.code === 'Composition')) {
      const compIdx = this.stack.findIndex((entry) => entry.code === 'Composition');
      if (compIdx !== -1 && (event.code === 'Space' || event.key === ' ' || idx === -1)) {
        this.stack.splice(compIdx, 1);
      }
      this.deadKeyPending = false;
    }
    return this.getCurrentKeyCode();
  }

  /** Clears all pressed keys (e.g. on window `blur` or reset). */
  clear(): number {
    this.stack.length = 0;
    this.deadKeyPending = false;
    return 0;
  }

  private resolveHackKey(code: string, key: string): number | null {
    const custom = this.customMap.get(code);
    if (custom !== undefined) {
      return custom;
    }

    if (key === 'Tab') {
      return this.captureTab ? TAB_HACK_KEYCODE : null;
    }

    const special = SPECIAL_KEY_BY_DOM_KEY[key];
    if (special !== undefined) {
      return special;
    }

    if (key.length === 1) {
      return this.resolvePrintable(key);
    }

    return null;
  }

  private resolvePrintable(ch: string): number | null {
    const effective = this.capsLockOverride ? ch.toUpperCase() : ch;
    const charCode = effective.charCodeAt(0);
    if (charCode >= 32 && charCode <= 126) {
      return charCode;
    }
    return null;
  }
}
