/**
 * Purpose: Unified 8-word Random Generator MMIO plugin providing a 64-bit OS CSPRNG bank
 * (`+0..+3`, read-only, buffered Web Crypto entropy) and a 64-bit deterministic `xoshiro256**`
 * PRNG bank (`+4..+7`, readable & writable seed) with independent 4-bit `readMask` smart-latching.
 * Public API: RNG_PLUGIN_ID, RNG_DEFAULT_BASE_ADDR, RNG_WORD_COUNT, RngSeedMode, RngPluginOptions,
 * RNG_PLUGIN_DESCRIPTOR, RngPlugin.
 * Usage: const rng = new RngPlugin(); const trueLo = rng.read(0); const prngLo = rng.read(4);
 */

import type { MmioPluginInstance, PluginDescriptor, PluginOptionValue } from './types.js';

/** Unique identifier for the built-in Random Generator plugin. */
export const RNG_PLUGIN_ID = 'rng';

/** Default base MMIO address (`24608..24615`, immediately after RTC `24600..24607`). */
export const RNG_DEFAULT_BASE_ADDR = 24608;

/** Number of contiguous 16-bit Hack words occupied by the RNG register block. */
export const RNG_WORD_COUNT = 8;

/** Seeding policy applied to the PRNG bank on plugin configure or CPU Reset. */
export type RngSeedMode = 'auto' | 'fixed';

/** Typed options accepted by `RngPlugin`. */
export interface RngPluginOptions {
  readonly seedMode: RngSeedMode;
  readonly fixedSeed: number;
}

const CSPRNG_BANK_WORDS = 4;
const PRNG_BANK_WORDS = 4;
const ENTROPY_POOL_WORDS = 2048; // 4 KiB per OS entropy refill call.
const DEFAULT_FIXED_SEED = 1;
const MAX_FIXED_SEED = 2_147_483_647;

const MASK_64 = 0xffff_ffff_ffff_ffffn;
const SPLITMIX_INC = 0x9e37_79b9_7f4a_7c15n;
const SPLITMIX_MUL1 = 0xbf58_476d_1ce4_e5b9n;
const SPLITMIX_MUL2 = 0x94d0_49bb_1331_11ebn;

function defaultFillEntropy(buf: Uint16Array): void {
  const cryptoObj = (
    globalThis as { crypto?: { getRandomValues?: (arr: Uint16Array) => Uint16Array } }
  ).crypto;
  if (cryptoObj && typeof cryptoObj.getRandomValues === 'function') {
    cryptoObj.getRandomValues(buf);
    return;
  }
  for (let i = 0; i < buf.length; i++) {
    buf[i] = Math.floor(Math.random() * 65536) & 0xffff;
  }
}

function rotl64(x: bigint, k: bigint): bigint {
  return ((x << k) | (x >> (64n - k))) & MASK_64;
}

function toSigned16(val: number): number {
  return (val << 16) >> 16;
}

function unpack64IntoInt16(value: bigint, out: Int16Array): void {
  out[0] = toSigned16(Number(value & 0xffffn));
  out[1] = toSigned16(Number((value >> 16n) & 0xffffn));
  out[2] = toSigned16(Number((value >> 32n) & 0xffffn));
  out[3] = toSigned16(Number((value >> 48n) & 0xffffn));
}

/**
 * 8-word Random Generator peripheral:
 * - `+0..+3`: 64-bit OS CSPRNG (read-only; buffered `crypto.getRandomValues()`, 4-bit smart-latch).
 * - `+4..+7`: 64-bit `xoshiro256**` PRNG (4-bit smart-latch; writing updates seed and re-expands).
 */
export class RngPlugin implements MmioPluginInstance {
  readonly descriptor: PluginDescriptor = RNG_PLUGIN_DESCRIPTOR;
  private readonly fillEntropy: (buf: Uint16Array) => void;
  private readonly entropyPool = new Uint16Array(ENTROPY_POOL_WORDS);
  private poolCursor = ENTROPY_POOL_WORDS;

  private readonly csprngLatched = new Int16Array(CSPRNG_BANK_WORDS);
  private csprngReadMask = 0;

  private readonly prngState = new BigUint64Array(4);
  private readonly seedWords = new Uint16Array(PRNG_BANK_WORDS);
  private readonly prngLatched = new Int16Array(PRNG_BANK_WORDS);
  private prngReadMask = 0;
  private prngInitialized = false;

  private seedMode: RngSeedMode = 'auto';
  private fixedSeed = DEFAULT_FIXED_SEED;

  /** Constructs an RNG instance with an optional injected entropy filler for deterministic tests. */
  constructor(fillEntropy: (buf: Uint16Array) => void = defaultFillEntropy) {
    this.fillEntropy = fillEntropy;
  }

  /** Applies PRNG seeding options, re-seeds `xoshiro256**`, and clears both read latches. */
  configure(options: Readonly<Record<string, PluginOptionValue>>): void {
    this.seedMode = options.seedMode === 'fixed' ? 'fixed' : 'auto';
    const rawSeed = options.fixedSeed;
    this.fixedSeed =
      typeof rawSeed === 'number' && Number.isFinite(rawSeed)
        ? Math.max(0, Math.min(MAX_FIXED_SEED, Math.trunc(rawSeed)))
        : DEFAULT_FIXED_SEED;
    this.reset();
  }

  /** Re-seeds the PRNG according to `seedMode` and clears both banks' smart-latch masks. */
  reset(): void {
    this.csprngReadMask = 0;
    this.prngReadMask = 0;
    this.reseedPrng();
  }

  /** Reads a signed 16-bit word from CSPRNG (`0..3`) or PRNG (`4..7`) with independent latching. */
  read(offset: number): number {
    const idx = offset | 0;
    if (idx >= 0 && idx < CSPRNG_BANK_WORDS) {
      const bit = 1 << idx;
      if (this.csprngReadMask === 0 || (this.csprngReadMask & bit) !== 0) {
        this.drawCsprng64();
        this.csprngReadMask = bit;
      } else {
        this.csprngReadMask |= bit;
      }
      return this.csprngLatched[idx] ?? 0;
    }

    if (idx >= CSPRNG_BANK_WORDS && idx < RNG_WORD_COUNT) {
      if (!this.prngInitialized) {
        this.reseedPrng();
      }
      const sub = idx - CSPRNG_BANK_WORDS;
      const bit = 1 << sub;
      if (this.prngReadMask === 0 || (this.prngReadMask & bit) !== 0) {
        unpack64IntoInt16(this.nextPrng64(), this.prngLatched);
        this.prngReadMask = bit;
      } else {
        this.prngReadMask |= bit;
      }
      return this.prngLatched[sub] ?? 0;
    }

    return 0;
  }

  /**
   * Rejects writes to the read-only CSPRNG bank (`0..3`).
   * Accepts writes to the PRNG seed bank (`4..7`), immediately re-expanding `xoshiro256**`.
   */
  write(offset: number, value: number): boolean {
    const idx = offset | 0;
    if (idx < CSPRNG_BANK_WORDS || idx >= RNG_WORD_COUNT) {
      return false;
    }
    const sub = idx - CSPRNG_BANK_WORDS;
    this.seedWords[sub] = value & 0xffff;
    const seed64 =
      BigInt(this.seedWords[0] ?? 0) |
      (BigInt(this.seedWords[1] ?? 0) << 16n) |
      (BigInt(this.seedWords[2] ?? 0) << 32n) |
      (BigInt(this.seedWords[3] ?? 0) << 48n);
    this.seedFrom64(seed64);
    this.prngInitialized = true;
    this.prngReadMask = 0;
    return true;
  }

  /** Side-effect-free peek for CPU HUD / debugger display (consumes no entropy or PRNG steps). */
  inspect(offset: number): number {
    const idx = offset | 0;
    if (idx >= 0 && idx < CSPRNG_BANK_WORDS) {
      return this.csprngLatched[idx] ?? 0;
    }
    if (idx >= CSPRNG_BANK_WORDS && idx < RNG_WORD_COUNT) {
      return this.prngLatched[idx - CSPRNG_BANK_WORDS] ?? 0;
    }
    return 0;
  }

  private drawPoolWord(): number {
    if (this.poolCursor >= ENTROPY_POOL_WORDS) {
      this.fillEntropy(this.entropyPool);
      this.poolCursor = 0;
    }
    const word = this.entropyPool[this.poolCursor] ?? 0;
    this.poolCursor++;
    return word;
  }

  private drawCsprng64(): void {
    this.csprngLatched[0] = toSigned16(this.drawPoolWord());
    this.csprngLatched[1] = toSigned16(this.drawPoolWord());
    this.csprngLatched[2] = toSigned16(this.drawPoolWord());
    this.csprngLatched[3] = toSigned16(this.drawPoolWord());
  }

  private reseedPrng(): void {
    this.prngInitialized = true;
    if (this.seedMode === 'fixed') {
      const seed64 = BigInt(this.fixedSeed >>> 0);
      this.seedWords[0] = Number(seed64 & 0xffffn);
      this.seedWords[1] = Number((seed64 >> 16n) & 0xffffn);
      this.seedWords[2] = Number((seed64 >> 32n) & 0xffffn);
      this.seedWords[3] = Number((seed64 >> 48n) & 0xffffn);
      this.seedFrom64(seed64);
      return;
    }

    const w0 = this.drawPoolWord();
    const w1 = this.drawPoolWord();
    const w2 = this.drawPoolWord();
    const w3 = this.drawPoolWord();
    this.seedWords[0] = w0;
    this.seedWords[1] = w1;
    this.seedWords[2] = w2;
    this.seedWords[3] = w3;
    const seed64 = BigInt(w0) | (BigInt(w1) << 16n) | (BigInt(w2) << 32n) | (BigInt(w3) << 48n);
    this.seedFrom64(seed64);
  }

  private seedFrom64(seed: bigint): void {
    let x = seed & MASK_64;
    for (let i = 0; i < 4; i++) {
      x = (x + SPLITMIX_INC) & MASK_64;
      let z = x;
      z = ((z ^ (z >> 30n)) * SPLITMIX_MUL1) & MASK_64;
      z = ((z ^ (z >> 27n)) * SPLITMIX_MUL2) & MASK_64;
      this.prngState[i] = (z ^ (z >> 31n)) & MASK_64;
    }
    this.prngLatched.fill(0);
  }

  private nextPrng64(): bigint {
    let s0 = this.prngState[0] ?? 0n;
    let s1 = this.prngState[1] ?? 0n;
    let s2 = this.prngState[2] ?? 0n;
    let s3 = this.prngState[3] ?? 0n;

    const result = (rotl64((s1 * 5n) & MASK_64, 7n) * 9n) & MASK_64;
    const t = (s1 << 17n) & MASK_64;

    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= t;
    s3 = rotl64(s3, 45n);

    this.prngState[0] = s0;
    this.prngState[1] = s1;
    this.prngState[2] = s2;
    this.prngState[3] = s3;
    return result;
  }
}

/** Static descriptor for the built-in Random Generator plugin. */
export const RNG_PLUGIN_DESCRIPTOR: PluginDescriptor = {
  id: RNG_PLUGIN_ID,
  name: 'Random Generator (CSPRNG + PRNG)',
  description:
    '8-word RNG: +0..+3 read-only 64-bit OS CSPRNG (Web Crypto), +4..+7 seedable 64-bit xoshiro256** PRNG.',
  defaultEnabled: true,
  defaultBaseAddr: RNG_DEFAULT_BASE_ADDR,
  wordCount: RNG_WORD_COUNT,
  registerLabels: [
    'CSPRNG W0',
    'CSPRNG W1',
    'CSPRNG W2',
    'CSPRNG W3',
    'PRNG W0 (seed/read)',
    'PRNG W1 (seed/read)',
    'PRNG W2 (seed/read)',
    'PRNG W3 (seed/read)',
  ],
  options: [
    {
      kind: 'select',
      key: 'seedMode',
      label: 'PRNG Seed Mode',
      defaultValue: 'auto',
      choices: [
        { value: 'auto', label: 'Auto (OS CSPRNG on Reset)' },
        { value: 'fixed', label: 'Fixed Seed (Deterministic)' },
      ],
    },
    {
      kind: 'number',
      key: 'fixedSeed',
      label: 'Fixed PRNG Seed',
      description: 'Used when PRNG Seed Mode is Fixed Seed.',
      defaultValue: DEFAULT_FIXED_SEED,
      min: 0,
      max: MAX_FIXED_SEED,
      step: 1,
    },
  ],
  createInstance: () => new RngPlugin(),
};
