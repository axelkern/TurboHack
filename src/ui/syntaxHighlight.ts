/**
 * Purpose: Zero-dependency XSS-safe tokenizer and DOM renderer for syntax-highlighting
 * generated JavaScript, SSA/Structured IR, and disassembled Hack assembly using strictly textContent.
 * Public API: HighlightLanguage, TokenKind, CodeToken, tokenizeCode(), renderHighlightedCode().
 * Usage: renderHighlightedCode(codeEl, jsSource, 'js');
 */

/** Supported languages for the JIT Code Inspector syntax highlighter. */
export type HighlightLanguage = 'js' | 'asm' | 'ir';

/** Token categories mapped to CSS `.tok-<kind>` theme classes. */
export type TokenKind = 'plain' | 'comment' | 'keyword' | 'number' | 'string' | 'label' | 'op';

/** Single lexical token whose concatenated `text` equals the original input losslessly. */
export interface CodeToken {
  readonly kind: TokenKind;
  readonly text: string;
}

const JS_KEYWORDS = new Set([
  'use',
  'strict',
  'const',
  'let',
  'if',
  'else',
  'for',
  'switch',
  'case',
  'default',
  'continue',
  'return',
  'break',
  'Atomics',
  'ram',
  'state',
  'ctrl',
  'expectedEpoch',
]);

const IR_KEYWORDS = new Set([
  'Const16',
  'GetLocal',
  'SetLocal',
  'LoadRam',
  'StoreRam',
  'AddCycles',
  'AluUnary',
  'AluBinary',
  'IllegalOpcode',
  'CheckJumpTarget',
  'Loop',
  'If',
  'Else',
  'Safepoint',
  'DispatchLoop',
  'Exit',
  'ExitCond',
  'Jump',
  'Branch',
  'BranchExit',
  'Br',
  'Ops',
  'SetDispatch',
  'Direct',
  'Indirect',
  'PURE_RAM',
  'VOLATILE_MMIO',
  'RAM_CONST',
  'VRAM_CONST',
  'KBD_CONST',
  'DYNAMIC',
  'Not',
  'Neg',
  'Inc',
  'Dec',
  'Add',
  'Sub',
  'And',
  'Or',
  'Shl',
  'JGT',
  'JEQ',
  'JGE',
  'JLT',
  'JNE',
  'JLE',
]);

const ASM_KEYWORDS = new Set(['JGT', 'JEQ', 'JGE', 'JLT', 'JNE', 'JLE', 'JMP']);

function isIdentStart(ch: string): boolean {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_' || ch === '$';
}

function isIdentPart(ch: string): boolean {
  return isIdentStart(ch) || (ch >= '0' && ch <= '9') || ch === '.' || ch === ':';
}

function isDigit(ch: string): boolean {
  return ch >= '0' && ch <= '9';
}

function isHexDigit(ch: string): boolean {
  return isDigit(ch) || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

/**
 * Losslessly tokenizes source text for `'js'`, `'asm'`, or `'ir'` into typed tokens.
 */
export function tokenizeCode(code: string, lang: HighlightLanguage): readonly CodeToken[] {
  const tokens: CodeToken[] = [];
  const len = code.length;
  let i = 0;

  const push = (kind: TokenKind, text: string): void => {
    const prev = tokens[tokens.length - 1];
    if (prev?.kind === kind) {
      tokens[tokens.length - 1] = { kind, text: prev.text + text };
    } else {
      tokens.push({ kind, text });
    }
  };

  while (i < len) {
    const ch = code[i] ?? '';
    const next = code[i + 1] ?? '';

    // Line comments (`// ...`) across all languages.
    if (ch === '/' && next === '/') {
      let end = code.indexOf('\n', i);
      if (end < 0) end = len;
      push('comment', code.slice(i, end));
      i = end;
      continue;
    }

    // Single-quoted strings in JS.
    if (lang === 'js' && ch === "'") {
      let j = i + 1;
      while (j < len && code[j] !== "'" && code[j] !== '\n') {
        if (code[j] === '\\' && j + 1 < len) j += 2;
        else j++;
      }
      if (j < len && code[j] === "'") j++;
      push('string', code.slice(i, j));
      i = j;
      continue;
    }

    // Hack assembly `(LABEL)` declarations and `@SYMBOL` A-instructions.
    if (lang === 'asm') {
      if (ch === '(' && (i === 0 || code[i - 1] === '\n')) {
        const close = code.indexOf(')', i);
        if (close > i && !code.slice(i, close).includes('\n')) {
          push('label', code.slice(i, close + 1));
          i = close + 1;
          continue;
        }
      }
      if (ch === '@') {
        let j = i + 1;
        while (j < len && (isIdentPart(code[j] ?? '') || isDigit(code[j] ?? ''))) {
          j++;
        }
        push('label', code.slice(i, j));
        i = j;
        continue;
      }
    }

    // Hex/binary/decimal integers (preserve negative `-` sign when attached in IR/JS).
    if (
      isDigit(ch) ||
      (ch === '-' && isDigit(next) && (i === 0 || !isIdentPart(code[i - 1] ?? '')))
    ) {
      let j = i + (ch === '-' ? 1 : 0);
      if (code[j] === '0' && (code[j + 1] === 'x' || code[j + 1] === 'X')) {
        j += 2;
        while (j < len && isHexDigit(code[j] ?? '')) j++;
      } else if (code[j] === '0' && (code[j + 1] === 'b' || code[j + 1] === 'B')) {
        j += 2;
        while (j < len && (code[j] === '0' || code[j] === '1')) j++;
      } else {
        while (j < len && isDigit(code[j] ?? '')) j++;
      }
      push('number', code.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers and keywords.
    if (isIdentStart(ch)) {
      let j = i + 1;
      while (j < len) {
        const c = code[j] ?? '';
        if (
          (c >= 'a' && c <= 'z') ||
          (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') ||
          c === '_' ||
          c === '$'
        ) {
          j++;
        } else {
          break;
        }
      }
      const word = code.slice(i, j);
      if (lang === 'js') {
        if (code[j] === ':' && /^L\d+$/.test(word)) {
          push('label', code.slice(i, j + 1));
          i = j + 1;
          continue;
        }
        push(JS_KEYWORDS.has(word) ? 'keyword' : 'plain', word);
      } else if (lang === 'ir') {
        if (/^(B\d+|L\d+)$/.test(word)) {
          push('label', word);
        } else {
          push(IR_KEYWORDS.has(word) ? 'keyword' : 'plain', word);
        }
      } else {
        push(ASM_KEYWORDS.has(word) ? 'keyword' : 'plain', word);
      }
      i = j;
      continue;
    }

    // Operators & punctuation vs whitespace.
    if ('=<>!&|+-~;?:'.includes(ch)) {
      push('op', ch);
      i++;
      continue;
    }

    push('plain', ch);
    i++;
  }

  return tokens;
}

/**
 * Safely renders syntax-highlighted code into `container` using DOM text nodes only (never `innerHTML`).
 */
export function renderHighlightedCode(
  container: HTMLElement,
  code: string,
  lang: HighlightLanguage,
): void {
  const frag = document.createDocumentFragment();
  const tokens = tokenizeCode(code, lang);
  for (const tok of tokens) {
    if (tok.kind === 'plain') {
      frag.appendChild(document.createTextNode(tok.text));
    } else {
      const span = document.createElement('span');
      span.className = `tok-${tok.kind}`;
      span.textContent = tok.text;
      frag.appendChild(span);
    }
  }
  container.replaceChildren(frag);
}
