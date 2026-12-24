/**
 * Purpose: Curated speed preset detents and exact Hz/MHz conversion helpers supporting
 * slider stops from 0.001 to 5,000 MHz and exact numeric entry from 0.000001 MHz (1 Hz) to 10,000 MHz.
 * Public API: MIN_SPEED_MHZ, MAX_SLIDER_MHZ, MAX_INPUT_MHZ, MAX_TARGET_HZ, SPEED_PRESETS_MHZ,
 * SLIDER_STEPS, clampSpeedMhz(), sliderPosToMhz(), mhzToSliderPos(), stepSpeedMhz(), mhzToTargetHz(), formatMhzInput().
 * Usage: const mhz = sliderPosToMhz(sliderValue); host.setTargetSpeedHz(mhzToTargetHz(mhz));
 */

export const MIN_SPEED_MHZ = 0.000001; // 1 Hz exact floor
export const MAX_SLIDER_MHZ = 5000;
export const MAX_INPUT_MHZ = 10_000;
export const MAX_TARGET_HZ = 10_000_000_000;

/**
 * 43 clean human-friendly speed detents weighted heavily on practical 1–500 MHz targets
 * (~16% of track below 1 MHz, ~54% in 1–100 MHz, ~30% in 125–5,000 MHz).
 */
export const SPEED_PRESETS_MHZ: readonly number[] = [
  0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25,
  30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 2500, 3000,
  4000, 5000,
];

export const SLIDER_STEPS = SPEED_PRESETS_MHZ.length - 1;

/**
 * Clamps a numeric MHz input into the supported `[0.000001, 10000]` range (`1 Hz..10 GHz`).
 */
export function clampSpeedMhz(mhz: number): number {
  if (!Number.isFinite(mhz)) {
    return MIN_SPEED_MHZ;
  }
  return Math.min(MAX_INPUT_MHZ, Math.max(MIN_SPEED_MHZ, mhz));
}

/**
 * Maps a slider detent index `[0..SLIDER_STEPS]` to its clean MHz preset value.
 */
export function sliderPosToMhz(pos: number): number {
  const idx = Math.min(SLIDER_STEPS, Math.max(0, Math.round(pos)));
  return SPEED_PRESETS_MHZ[idx] ?? 2;
}

/**
 * Maps an arbitrary MHz value back onto the nearest slider detent index `[0..SLIDER_STEPS]` in log space.
 */
export function mhzToSliderPos(mhz: number): number {
  const minPreset = SPEED_PRESETS_MHZ[0] ?? 0.001;
  const clamped = Math.min(MAX_SLIDER_MHZ, Math.max(minPreset, Number.isFinite(mhz) ? mhz : 2));
  const targetLog = Math.log10(clamped);

  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < SPEED_PRESETS_MHZ.length; i++) {
    const preset = SPEED_PRESETS_MHZ[i] ?? minPreset;
    const dist = Math.abs(Math.log10(preset) - targetLog);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Steps `currentMhz` up (`1`) or down (`-1`) onto the adjacent curated preset detent
 * (and in clean 1,000 MHz steps between `5,000` and `10,000` MHz).
 */
export function stepSpeedMhz(currentMhz: number, direction: 1 | -1): number {
  const cur = clampSpeedMhz(currentMhz);
  const minPreset = SPEED_PRESETS_MHZ[0] ?? 0.001;
  const maxPreset = SPEED_PRESETS_MHZ[SLIDER_STEPS] ?? MAX_SLIDER_MHZ;

  if (direction > 0) {
    if (cur >= maxPreset * (1 - 1e-9)) {
      return Math.min(MAX_INPUT_MHZ, (Math.floor(cur / 1000 + 1e-9) + 1) * 1000);
    }
    const threshold = cur * (1 + 1e-9);
    for (const preset of SPEED_PRESETS_MHZ) {
      if (preset > threshold) {
        return preset;
      }
    }
    return maxPreset;
  }

  if (cur > maxPreset * (1 + 1e-9)) {
    return Math.max(maxPreset, (Math.ceil(cur / 1000 - 1e-9) - 1) * 1000);
  }
  const threshold = cur * (1 - 1e-9);
  for (let i = SPEED_PRESETS_MHZ.length - 1; i >= 0; i--) {
    const preset = SPEED_PRESETS_MHZ[i] ?? minPreset;
    if (preset < threshold) {
      return preset;
    }
  }
  return minPreset;
}

/**
 * Converts a target speed in MHz into integer Hz (`1..10_000_000_000`).
 */
export function mhzToTargetHz(mhz: number): number {
  const clamped = clampSpeedMhz(mhz);
  return Math.max(1, Math.min(MAX_TARGET_HZ, Math.round(clamped * 1_000_000)));
}

/**
 * Formats a MHz value preserving up to 1 Hz precision (`6` decimal places) without trailing zeros
 * or scientific notation.
 */
export function formatMhzInput(mhz: number): string {
  const clamped = clampSpeedMhz(mhz);
  const rounded = Math.round(clamped * 1_000_000) / 1_000_000;
  return rounded.toFixed(6).replace(/\.?0+$/, '');
}
