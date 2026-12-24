/**
 * Purpose: WebGL2 1-bit monochrome Hack screen renderer (with Canvas 2D fallback) supporting
 * custom colors, built-in CRT presets (CIE P1/P39 Emerald, Sirius 1 P39, CRT P31, Dark Mono,
 * Amber P3), fg/bg swap, linear-light sRGB brightness/contrast with phosphor overdrive bloom,
 * and interpolation modes.
 * Public API: HackScreenRenderer, DisplayStyleSettings, DisplayOverlayCorner, DisplayOverlaySettings,
 * DEFAULT_DISPLAY_OVERLAY, CanvasOverlayMetrics, CanvasOverlayRect, computeCanvasOverlayMetrics,
 * computeCanvasOverlayRect, DisplayPresetId, DisplayPresetOption, DISPLAY_PRESETS,
 * DEFAULT_DISPLAY_STYLE, CIE_P1_EMERALD_STYLE, SIRIUS_1_P39_STYLE, CRT_P31_STYLE,
 * DARK_MONO_STYLE, AMBER_CRT_STYLE, getDisplayPreset, matchDisplayPresetId, resolveDisplayColors.
 * Usage: const renderer = new HackScreenRenderer(canvas); renderer.uploadAndDraw(vramU8);
 */

import { HACK_SCREEN_HEIGHT, HACK_SCREEN_WIDTH } from '../../platforms/hack/isa.js';
import { VRAM_BYTES } from '../memory/memoryLayout.js';

export { HACK_SCREEN_HEIGHT, HACK_SCREEN_WIDTH };
export const VRAM_TEXTURE_WIDTH = 64; // 64 bytes/row * 8 bits = 512 px

/** Interpolation filter options for display scaling. */
export type InterpolationMode = 'nearest' | 'bilinear' | 'bicubic';

/** Screen corner where the canvas-composited frequency overlay is drawn. */
export type DisplayOverlayCorner = 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right';

/** Optional frequency overlay composited directly into the canvas drawing buffer. */
export interface DisplayOverlaySettings {
  readonly enabled: boolean;
  readonly text: string;
  readonly corner: DisplayOverlayCorner;
  readonly color: string;
  readonly outline: string;
}

/** Disabled default canvas overlay settings. */
export const DEFAULT_DISPLAY_OVERLAY: DisplayOverlaySettings = {
  enabled: false,
  text: '',
  corner: 'top-left',
  color: '#10853b',
  outline: '#ffffff',
};

/** Pixel sizing and inset padding metrics for the canvas-composited overlay. */
export interface CanvasOverlayMetrics {
  readonly fontPx: number;
  readonly strokePx: number;
  readonly padX: number;
  readonly padY: number;
}

/** Pixel rectangle where the rasterized overlay sprite is drawn inside the canvas. */
export interface CanvasOverlayRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/**
 * Computes responsive physical-pixel font size, outline stroke width, and corner padding
 * for the canvas-composited overlay. Scales smoothly across 1x–4K and narrow portrait windows.
 */
export function computeCanvasOverlayMetrics(
  canvasWidth: number,
  canvasHeight: number,
): CanvasOverlayMetrics {
  const safeW = Math.max(1, Math.round(canvasWidth));
  const safeH = Math.max(1, Math.round(canvasHeight));
  const refDim = Math.min(safeH, safeW * 0.6);
  const fontPx = Math.max(13, Math.min(56, Math.round(refDim * 0.031)));
  const strokePx = Math.max(1.5, Math.min(5, Math.round(fontPx * 0.13 * 2) / 2));
  const padX = Math.max(8, Math.min(28, Math.round(refDim * 0.022)));
  const padY = Math.max(6, Math.min(24, Math.round(refDim * 0.018)));
  return { fontPx, strokePx, padX, padY };
}

/**
 * Computes the clamped top-left pixel destination rectangle for drawing an overlay sprite
 * in the requested corner of a `canvasWidth × canvasHeight` buffer.
 */
export function computeCanvasOverlayRect(
  canvasWidth: number,
  canvasHeight: number,
  boxWidth: number,
  boxHeight: number,
  corner: DisplayOverlayCorner,
  padX: number,
  padY: number,
): CanvasOverlayRect {
  const maxX = Math.max(0, canvasWidth - boxWidth);
  const maxY = Math.max(0, canvasHeight - boxHeight);
  const rawX = corner === 'top-right' || corner === 'bottom-right' ? maxX - padX : padX;
  const rawY = corner === 'bottom-left' || corner === 'bottom-right' ? maxY - padY : padY;
  return {
    x: Math.round(Math.max(0, Math.min(maxX, rawX))),
    y: Math.round(Math.max(0, Math.min(maxY, rawY))),
    width: boxWidth,
    height: boxHeight,
  };
}

/** Visual styling configuration for the monochrome Hack display. */
export interface DisplayStyleSettings {
  readonly fgColor: string;
  readonly bgColor: string;
  readonly swapColors: boolean;
  readonly brightness: number; // 0..200 (%)
  readonly contrast: number; // 0..200 (%)
  readonly interpolation: InterpolationMode;
}

/** Standard Hack black-on-white display preset. */
export const DEFAULT_DISPLAY_STYLE: DisplayStyleSettings = {
  fgColor: '#000000',
  bgColor: '#ffffff',
  swapColors: false,
  brightness: 100,
  contrast: 100,
  interpolation: 'nearest',
};

/**
 * Physically derived CIE 1931 P1 / IBM 5151 P39 emerald phosphor preset
 * (`x ≈ 0.21, y ≈ 0.71` projected toward D65 onto sRGB gamut boundary over dark green CRT glass).
 */
export const CIE_P1_EMERALD_STYLE: DisplayStyleSettings = {
  fgColor: '#00ff85',
  bgColor: '#07140b',
  swapColors: false,
  brightness: 88,
  contrast: 95,
  interpolation: 'nearest',
};

/**
 * ACT Sirius 1 / Victor 9000 P39 green phosphor + Sunflex anti-glare filter preset.
 * Uses a near-black charcoal glass floor (`#050b06`, `rgb(5, 11, 6)`) at 100% brightness that
 * lifts into a visible green raster glow (`rgb(12, 22, 14)`) with white-green bloom
 * (`rgb(145, 255, 145)` / `rgb(197, 255, 197)`) when pushed toward 150%. Contrast maps 86% to
 * factory boot (`rgb(43, 220, 43)`), 100% to High Intensity (`#33ff33`), and 55% to
 * Half-Intensity / Dim (`rgb(25, 142, 26)`).
 */
export const SIRIUS_1_P39_STYLE: DisplayStyleSettings = {
  fgColor: '#33ff33',
  bgColor: '#050b06',
  swapColors: false,
  brightness: 100,
  contrast: 86,
  interpolation: 'nearest',
};

/**
 * In-gamut EIA P31 classic green terminal phosphor preset (`x ≈ 0.287, y ≈ 0.521`, ZnS:Cu)
 * over dark green-tinted CRT glass.
 */
export const CRT_P31_STYLE: DisplayStyleSettings = {
  fgColor: '#3dff6f',
  bgColor: '#09170d',
  swapColors: false,
  brightness: 90,
  contrast: 95,
  interpolation: 'nearest',
};

/** High-contrast dark monochrome preset (soft off-white on charcoal). */
export const DARK_MONO_STYLE: DisplayStyleSettings = {
  fgColor: '#e6edf3',
  bgColor: '#0d1117',
  swapColors: false,
  brightness: 100,
  contrast: 100,
  interpolation: 'nearest',
};

/** Classic P3 warm amber phosphor CRT preset. */
export const AMBER_CRT_STYLE: DisplayStyleSettings = {
  fgColor: '#ffb000',
  bgColor: '#1b1200',
  swapColors: false,
  brightness: 90,
  contrast: 95,
  interpolation: 'nearest',
};

/** Identifiers for built-in monochrome display presets. */
export type DisplayPresetId = 'default' | 'sirius1' | 'p1-cie' | 'p31' | 'dark' | 'amber';

/** Display preset metadata entry for UI dropdowns and preset matching. */
export interface DisplayPresetOption {
  readonly id: DisplayPresetId;
  readonly label: string;
  readonly style: DisplayStyleSettings;
}

/** Ordered list of built-in display presets shown in Settings. */
export const DISPLAY_PRESETS: readonly DisplayPresetOption[] = [
  { id: 'default', label: 'Hack Default', style: DEFAULT_DISPLAY_STYLE },
  { id: 'sirius1', label: 'Sirius 1 / V9000 P39', style: SIRIUS_1_P39_STYLE },
  { id: 'p1-cie', label: 'CIE P1/P39 Emerald', style: CIE_P1_EMERALD_STYLE },
  { id: 'p31', label: 'CRT P31 Terminal', style: CRT_P31_STYLE },
  { id: 'dark', label: 'Dark Mono', style: DARK_MONO_STYLE },
  { id: 'amber', label: 'Amber P3', style: AMBER_CRT_STYLE },
];

/** Looks up a built-in display preset by ID, or undefined for custom/unknown values. */
export function getDisplayPreset(id: string): DisplayPresetOption | undefined {
  return DISPLAY_PRESETS.find((preset) => preset.id === id);
}

/**
 * Returns the built-in preset ID matching the given style's color and tone settings
 * (ignoring `interpolation`), or `null` when customized.
 */
export function matchDisplayPresetId(style: DisplayStyleSettings): DisplayPresetId | null {
  const fg = style.fgColor.trim().toLowerCase();
  const bg = style.bgColor.trim().toLowerCase();
  for (const preset of DISPLAY_PRESETS) {
    if (
      preset.style.fgColor.toLowerCase() === fg &&
      preset.style.bgColor.toLowerCase() === bg &&
      preset.style.swapColors === style.swapColors &&
      preset.style.brightness === style.brightness &&
      preset.style.contrast === style.contrast
    ) {
      return preset.id;
    }
  }
  return null;
}

interface RgbFloat {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

function parseHexColor(hex: string, fallback: RgbFloat): RgbFloat {
  const match = /^#?([0-9a-fA-F]{6})$/.exec(hex.trim());
  if (!match?.[1]) {
    return fallback;
  }
  const value = Number.parseInt(match[1], 16);
  return {
    r: ((value >>> 16) & 0xff) / 255,
    g: ((value >>> 8) & 0xff) / 255,
    b: (value & 0xff) / 255,
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linearToSrgb(c: number): number {
  const clamped = clamp01(c);
  if (clamped >= 1) {
    return 1;
  }
  return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * clamped ** (1 / 2.4) - 0.055;
}

/**
 * Converts linear-light RGB back to sRGB with a soft-knee beam-overdrive bloom when any
 * channel exceeds 1.0, reproducing CRT white-green / white-amber bloom at high gain.
 */
function applyOverdriveBloom(lin: RgbFloat): RgbFloat {
  const maxCh = Math.max(lin.r, lin.g, lin.b);
  if (maxCh <= 1) {
    return {
      r: linearToSrgb(lin.r),
      g: linearToSrgb(lin.g),
      b: linearToSrgb(lin.b),
    };
  }
  const excess = maxCh - 1;
  const bloom = (excess / (excess + 2.5)) * 0.55;
  return {
    r: linearToSrgb(lin.r + bloom),
    g: linearToSrgb(lin.g + bloom),
    b: linearToSrgb(lin.b + bloom),
  };
}

/**
 * Computes effective foreground & background RGB floats after swap, linear-light sRGB
 * brightness/contrast scaling (with symmetric dark-on-light contrast), and soft-knee
 * phosphor overdrive bloom above 100%.
 */
export function resolveDisplayColors(style: DisplayStyleSettings): {
  readonly fg: RgbFloat;
  readonly bg: RgbFloat;
} {
  let fg = parseHexColor(style.fgColor, { r: 0, g: 0, b: 0 });
  let bg = parseHexColor(style.bgColor, { r: 1, g: 1, b: 1 });

  if (style.swapColors) {
    const tmp = fg;
    fg = bg;
    bg = tmp;
  }

  // Exact identity preserves literal hex presets (e.g. Hack Default #000000 on #ffffff).
  if (style.brightness === 100 && style.contrast === 100) {
    return { fg, bg };
  }

  const brightGain = (Math.max(0, style.brightness) / 100) ** 2.2;
  const bgLin: RgbFloat = {
    r: srgbToLinear(bg.r) * brightGain,
    g: srgbToLinear(bg.g) * brightGain,
    b: srgbToLinear(bg.b) * brightGain,
  };
  const fgBase: RgbFloat = {
    r: srgbToLinear(fg.r) * brightGain,
    g: srgbToLinear(fg.g) * brightGain,
    b: srgbToLinear(fg.b) * brightGain,
  };

  // Match perceptual dimming below 100% for both dark-on-light and light-on-dark palettes.
  const c = Math.max(0, style.contrast) / 100;
  const bgLum = 0.2126 * bgLin.r + 0.7152 * bgLin.g + 0.0722 * bgLin.b;
  const fgLum = 0.2126 * fgBase.r + 0.7152 * fgBase.g + 0.0722 * fgBase.b;
  const cGain = fgLum < bgLum && c < 1 ? 1 - (1 - c) ** 2.2 : c ** 2.2;
  const fgLin: RgbFloat = {
    r: Math.max(0, bgLin.r + (fgBase.r - bgLin.r) * cGain),
    g: Math.max(0, bgLin.g + (fgBase.g - bgLin.g) * cGain),
    b: Math.max(0, bgLin.b + (fgBase.b - bgLin.b) * cGain),
  };

  return {
    fg: applyOverdriveBloom(fgLin),
    bg: applyOverdriveBloom(bgLin),
  };
}

const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  // Full-screen triangle from gl_VertexID (0, 1, 2)
  float x = float((gl_VertexID & 1) << 2) - 1.0;
  float y = 1.0 - float((gl_VertexID & 2) << 1);
  vUv = vec2((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;
precision highp usampler2D;

uniform usampler2D uVram;
uniform vec3 uFgColor;
uniform vec3 uBgColor;
uniform int uInterpMode; // 0 = nearest, 1 = bilinear, 2 = bicubic

in vec2 vUv;
out vec4 outColor;

float sampleBit(ivec2 coord) {
  ivec2 clamped = clamp(coord, ivec2(0, 0), ivec2(511, 255));
  int byteX = clamped.x >> 3;
  int bitIdx = clamped.x & 7;
  uint byteVal = texelFetch(uVram, ivec2(byteX, clamped.y), 0).r;
  return float((byteVal >> uint(bitIdx)) & 1u);
}

float cubicWeight(float x) {
  float ax = abs(x);
  if (ax <= 1.0) {
    return 1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0;
  }
  if (ax < 2.0) {
    return -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0;
  }
  return 0.0;
}

void main() {
  vec2 texPos = vUv * vec2(512.0, 256.0) - vec2(0.5);
  float ink;

  if (uInterpMode == 0) {
    ivec2 px = ivec2(floor(vUv * vec2(512.0, 256.0)));
    ink = sampleBit(px);
  } else if (uInterpMode == 1) {
    ivec2 p0 = ivec2(floor(texPos));
    vec2 f = fract(texPos);
    float b00 = sampleBit(p0);
    float b10 = sampleBit(p0 + ivec2(1, 0));
    float b01 = sampleBit(p0 + ivec2(0, 1));
    float b11 = sampleBit(p0 + ivec2(1, 1));
    ink = mix(mix(b00, b10, f.x), mix(b01, b11, f.x), f.y);
  } else {
    ivec2 p0 = ivec2(floor(texPos));
    vec2 f = fract(texPos);
    float sum = 0.0;
    float wSum = 0.0;
    for (int j = -1; j <= 2; j++) {
      float wy = cubicWeight(float(j) - f.y);
      for (int i = -1; i <= 2; i++) {
        float wx = cubicWeight(float(i) - f.x);
        float w = wx * wy;
        sum += sampleBit(p0 + ivec2(i, j)) * w;
        wSum += w;
      }
    }
    ink = clamp(sum / max(wSum, 0.0001), 0.0, 1.0);
  }

  vec3 color = mix(uBgColor, uFgColor, ink);
  outColor = vec4(color, 1.0);
}
`;

const OVERLAY_VERTEX_SHADER_SRC = `#version 300 es
precision highp float;
uniform vec4 uRect; // x0, yTop, x1, yBottom in NDC
out vec2 vUv;
void main() {
  float u = float(gl_VertexID & 1);
  float v = float((gl_VertexID >> 1) & 1);
  vUv = vec2(u, v);
  gl_Position = vec4(mix(uRect.x, uRect.z, u), mix(uRect.y, uRect.w, v), 0.0, 1.0);
}
`;

const OVERLAY_FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;
uniform sampler2D uOverlay;
in vec2 vUv;
out vec4 outColor;
void main() {
  outColor = texture(uOverlay, vUv);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL2 shader');
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) ?? 'Unknown shader error';
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile error: ${info}`);
  }
  return shader;
}

/**
 * Renders the 512x256 1-bit Hack VRAM onto an HTMLCanvasElement or OffscreenCanvas
 * using WebGL2 (with automatic Canvas 2D fallback).
 */
export class HackScreenRenderer {
  private readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private gl: WebGL2RenderingContext | null = null;
  private ctx2d: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null = null;
  private stagingCanvas: HTMLCanvasElement | OffscreenCanvas | null = null;
  private stagingCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null = null;
  private imageData2d: ImageData | null = null;

  private program: WebGLProgram | null = null;
  private overlayProgram: WebGLProgram | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private texture: WebGLTexture | null = null;
  private overlayTexture: WebGLTexture | null = null;
  private uFgLoc: WebGLUniformLocation | null = null;
  private uBgLoc: WebGLUniformLocation | null = null;
  private uInterpLoc: WebGLUniformLocation | null = null;
  private uOverlayRectLoc: WebGLUniformLocation | null = null;

  private overlayCanvas: HTMLCanvasElement | OffscreenCanvas | null = null;
  private overlayCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null = null;
  private overlay: DisplayOverlaySettings = { ...DEFAULT_DISPLAY_OVERLAY };
  private overlayRasterKey = '';
  private overlayTexWidth = 0;
  private overlayTexHeight = 0;
  private overlayUploadedToGl = false;

  private style: DisplayStyleSettings = { ...DEFAULT_DISPLAY_STYLE };
  private textureAllocated = false;
  private readonly lastVram = new Uint8Array(VRAM_BYTES);

  /**
   * Initializes the renderer on the provided canvas.
   */
  constructor(canvas: HTMLCanvasElement | OffscreenCanvas) {
    this.canvas = canvas;
    this.initContext();
  }

  /** Returns which graphics backend is active on this renderer instance. */
  getBackendName(): 'WebGL2' | 'Canvas2D' {
    return this.gl ? 'WebGL2' : 'Canvas2D';
  }

  private initContext(): void {
    const glOpts: WebGLContextAttributes = {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      // Retain the composited buffer so right-click Save/Copy image works even when paused.
      preserveDrawingBuffer: true,
      powerPreference: 'default',
    };
    const gl =
      typeof HTMLCanvasElement !== 'undefined' && this.canvas instanceof HTMLCanvasElement
        ? this.canvas.getContext('webgl2', glOpts)
        : (this.canvas as OffscreenCanvas).getContext('webgl2', glOpts);

    if (gl) {
      try {
        this.initWebGl2(gl);
        this.gl = gl;
        return;
      } catch (err) {
        console.warn('WebGL2 init failed, falling back to Canvas2D:', err);
      }
    }

    const ctx2d =
      typeof HTMLCanvasElement !== 'undefined' && this.canvas instanceof HTMLCanvasElement
        ? this.canvas.getContext('2d', { alpha: false })
        : (this.canvas as OffscreenCanvas).getContext('2d', { alpha: false });
    if (!ctx2d) {
      throw new Error('Neither WebGL2 nor 2D canvas context is available');
    }
    this.ctx2d = ctx2d;
    const staging =
      typeof OffscreenCanvas !== 'undefined'
        ? new OffscreenCanvas(HACK_SCREEN_WIDTH, HACK_SCREEN_HEIGHT)
        : document.createElement('canvas');
    staging.width = HACK_SCREEN_WIDTH;
    staging.height = HACK_SCREEN_HEIGHT;
    const stagingCtx =
      typeof HTMLCanvasElement !== 'undefined' && staging instanceof HTMLCanvasElement
        ? staging.getContext('2d', { alpha: false })
        : (staging as OffscreenCanvas).getContext('2d', { alpha: false });
    if (!stagingCtx) {
      throw new Error('Failed to create Canvas2D staging surface');
    }
    this.stagingCanvas = staging;
    this.stagingCtx = stagingCtx;
    this.imageData2d = stagingCtx.createImageData(HACK_SCREEN_WIDTH, HACK_SCREEN_HEIGHT);
  }

  private initWebGl2(gl: WebGL2RenderingContext): void {
    const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(program) ?? 'Unknown link error';
      gl.deleteProgram(program);
      throw new Error(`WebGL2 program link error: ${info}`);
    }

    const vao = gl.createVertexArray();
    const texture = gl.createTexture();

    const ovs = compileShader(gl, gl.VERTEX_SHADER, OVERLAY_VERTEX_SHADER_SRC);
    const ofs = compileShader(gl, gl.FRAGMENT_SHADER, OVERLAY_FRAGMENT_SHADER_SRC);
    const overlayProgram = gl.createProgram();
    gl.attachShader(overlayProgram, ovs);
    gl.attachShader(overlayProgram, ofs);
    gl.linkProgram(overlayProgram);
    gl.deleteShader(ovs);
    gl.deleteShader(ofs);

    if (!gl.getProgramParameter(overlayProgram, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(overlayProgram) ?? 'Unknown overlay link error';
      gl.deleteProgram(overlayProgram);
      gl.deleteProgram(program);
      gl.deleteTexture(texture);
      gl.deleteVertexArray(vao);
      throw new Error(`WebGL2 overlay program link error: ${info}`);
    }

    const overlayTexture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, overlayTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.useProgram(overlayProgram);
    const uOverlayLoc = gl.getUniformLocation(overlayProgram, 'uOverlay');
    if (uOverlayLoc) {
      gl.uniform1i(uOverlayLoc, 1);
    }
    this.uOverlayRectLoc = gl.getUniformLocation(overlayProgram, 'uRect');
    this.overlayProgram = overlayProgram;
    this.overlayTexture = overlayTexture;

    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.program = program;
    this.vao = vao;
    this.texture = texture;

    gl.useProgram(program);
    const uVramLoc = gl.getUniformLocation(program, 'uVram');
    if (uVramLoc) {
      gl.uniform1i(uVramLoc, 0);
    }
    this.uFgLoc = gl.getUniformLocation(program, 'uFgColor');
    this.uBgLoc = gl.getUniformLocation(program, 'uBgColor');
    this.uInterpLoc = gl.getUniformLocation(program, 'uInterpMode');
    this.applyStyleUniforms(gl);
  }

  private applyStyleUniforms(gl: WebGL2RenderingContext): void {
    const { fg, bg } = resolveDisplayColors(this.style);
    gl.useProgram(this.program);
    if (this.uFgLoc) {
      gl.uniform3f(this.uFgLoc, fg.r, fg.g, fg.b);
    }
    if (this.uBgLoc) {
      gl.uniform3f(this.uBgLoc, bg.r, bg.g, bg.b);
    }
    if (this.uInterpLoc) {
      const mode =
        this.style.interpolation === 'nearest'
          ? 0
          : this.style.interpolation === 'bilinear'
            ? 1
            : 2;
      gl.uniform1i(this.uInterpLoc, mode);
    }
  }

  /** Updates display colors/brightness/contrast/interpolation and redraws cached VRAM. */
  setStyle(style: DisplayStyleSettings): void {
    this.style = { ...style };
    if (this.gl) {
      this.applyStyleUniforms(this.gl);
    }
    this.drawCached();
  }

  /** Updates the canvas-composited frequency overlay and optionally redraws cached VRAM. */
  setOverlay(overlay: DisplayOverlaySettings, redraw = true): void {
    this.overlay = { ...overlay };
    if (redraw) {
      this.drawCached();
    }
  }

  /** Resizes the backing canvas viewport and optionally redraws cached VRAM. */
  resize(width: number, height: number, redraw = true): void {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this.gl) {
      this.gl.viewport(0, 0, this.gl.drawingBufferWidth, this.gl.drawingBufferHeight);
    }
    if (redraw) {
      this.drawCached();
    }
  }

  /** Uploads a 16 KiB VRAM snapshot and draws it to the canvas. */
  uploadAndDraw(vramBytes: Uint8Array): void {
    this.lastVram.set(vramBytes);
    if (this.gl && this.texture) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      if (!this.textureAllocated) {
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.R8UI,
          VRAM_TEXTURE_WIDTH,
          HACK_SCREEN_HEIGHT,
          0,
          gl.RED_INTEGER,
          gl.UNSIGNED_BYTE,
          this.lastVram,
        );
        this.textureAllocated = true;
      } else {
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          0,
          VRAM_TEXTURE_WIDTH,
          HACK_SCREEN_HEIGHT,
          gl.RED_INTEGER,
          gl.UNSIGNED_BYTE,
          this.lastVram,
        );
      }
      this.drawGl(gl);
      return;
    }

    this.draw2d();
  }

  /** Redraws the most recently uploaded VRAM frame (e.g. after resize or palette change). */
  drawCached(): void {
    if (this.gl) {
      if (!this.textureAllocated) {
        this.uploadAndDraw(this.lastVram);
      } else {
        this.drawGl(this.gl);
      }
    } else {
      this.draw2d();
    }
  }

  private ensureOverlayRaster(canvasW: number, canvasH: number): CanvasOverlayMetrics | null {
    if (!this.overlay.enabled || this.overlay.text.length === 0) {
      return null;
    }
    const metrics = computeCanvasOverlayMetrics(canvasW, canvasH);
    const key = `${this.overlay.text}|${this.overlay.color}|${this.overlay.outline}|${metrics.fontPx}|${metrics.strokePx}`;
    if (key === this.overlayRasterKey && this.overlayCanvas && this.overlayTexWidth > 0) {
      return metrics;
    }

    if (!this.overlayCanvas || !this.overlayCtx) {
      const surface =
        typeof OffscreenCanvas !== 'undefined'
          ? new OffscreenCanvas(1, 1)
          : typeof document !== 'undefined'
            ? document.createElement('canvas')
            : null;
      if (!surface) {
        return null;
      }
      const ctx =
        typeof HTMLCanvasElement !== 'undefined' && surface instanceof HTMLCanvasElement
          ? surface.getContext('2d', { alpha: true })
          : (surface as OffscreenCanvas).getContext('2d', { alpha: true });
      if (!ctx) {
        return null;
      }
      this.overlayCanvas = surface;
      this.overlayCtx = ctx;
    }

    const ctx = this.overlayCtx;
    const font = `700 ${metrics.fontPx}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
    ctx.font = font;
    const tm = ctx.measureText(this.overlay.text);
    const margin = Math.ceil(metrics.strokePx) + 2;
    const leftOverflow = Math.max(0, Math.ceil(tm.actualBoundingBoxLeft));
    const rightBound = Math.max(tm.width, tm.actualBoundingBoxRight);
    const textW = Math.ceil(leftOverflow + rightBound);
    const ascent = Math.ceil(tm.actualBoundingBoxAscent || metrics.fontPx * 0.85);
    const descent = Math.ceil(tm.actualBoundingBoxDescent || metrics.fontPx * 0.2);
    const boxW = Math.max(1, textW + margin * 2);
    const boxH = Math.max(1, ascent + descent + margin * 2);

    this.overlayCanvas.width = boxW;
    this.overlayCanvas.height = boxH;

    ctx.clearRect(0, 0, boxW, boxH);
    ctx.font = font;
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    ctx.lineJoin = 'round';
    ctx.miterLimit = 2;
    ctx.lineWidth = metrics.strokePx * 2;
    ctx.strokeStyle = this.overlay.outline;
    ctx.strokeText(this.overlay.text, margin + leftOverflow, margin + ascent);
    ctx.fillStyle = this.overlay.color;
    ctx.fillText(this.overlay.text, margin + leftOverflow, margin + ascent);

    this.overlayTexWidth = boxW;
    this.overlayTexHeight = boxH;
    this.overlayRasterKey = key;
    this.overlayUploadedToGl = false;
    return metrics;
  }

  private drawOverlayGl(gl: WebGL2RenderingContext): void {
    const w = gl.drawingBufferWidth;
    const h = gl.drawingBufferHeight;
    if (w <= 0 || h <= 0 || !this.overlayProgram || !this.overlayTexture) {
      return;
    }
    const metrics = this.ensureOverlayRaster(w, h);
    if (!metrics || !this.overlayCanvas) {
      return;
    }

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.overlayTexture);
    if (!this.overlayUploadedToGl) {
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        this.overlayCanvas as TexImageSource,
      );
      this.overlayUploadedToGl = true;
    }

    const rect = computeCanvasOverlayRect(
      w,
      h,
      this.overlayTexWidth,
      this.overlayTexHeight,
      this.overlay.corner,
      metrics.padX,
      metrics.padY,
    );
    const x0 = (rect.x / w) * 2 - 1;
    const x1 = ((rect.x + rect.width) / w) * 2 - 1;
    const yTop = 1 - (rect.y / h) * 2;
    const yBottom = 1 - ((rect.y + rect.height) / h) * 2;

    gl.useProgram(this.overlayProgram);
    gl.bindVertexArray(this.vao);
    if (this.uOverlayRectLoc) {
      gl.uniform4f(this.uOverlayRectLoc, x0, yTop, x1, yBottom);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disable(gl.BLEND);
  }

  private drawGl(gl: WebGL2RenderingContext): void {
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (this.overlay.enabled && this.overlay.text.length > 0) {
      this.drawOverlayGl(gl);
    }
  }

  private draw2d(): void {
    if (!this.ctx2d || !this.stagingCanvas || !this.stagingCtx || !this.imageData2d) {
      return;
    }
    const { fg, bg } = resolveDisplayColors(this.style);
    const fgR = Math.round(fg.r * 255);
    const fgG = Math.round(fg.g * 255);
    const fgB = Math.round(fg.b * 255);
    const bgR = Math.round(bg.r * 255);
    const bgG = Math.round(bg.g * 255);
    const bgB = Math.round(bg.b * 255);

    const data = this.imageData2d.data;
    for (let byteIdx = 0; byteIdx < VRAM_BYTES; byteIdx++) {
      const b = this.lastVram[byteIdx] ?? 0;
      const basePx = byteIdx * 32;
      for (let bit = 0; bit < 8; bit++) {
        const on = (b & (1 << bit)) !== 0;
        const p = basePx + bit * 4;
        data[p] = on ? fgR : bgR;
        data[p + 1] = on ? fgG : bgG;
        data[p + 2] = on ? fgB : bgB;
        data[p + 3] = 255;
      }
    }

    this.stagingCtx.putImageData(this.imageData2d, 0, 0);
    this.ctx2d.imageSmoothingEnabled = this.style.interpolation !== 'nearest';
    if ('imageSmoothingQuality' in this.ctx2d) {
      this.ctx2d.imageSmoothingQuality = this.style.interpolation === 'bicubic' ? 'high' : 'medium';
    }
    this.ctx2d.drawImage(this.stagingCanvas, 0, 0, this.canvas.width, this.canvas.height);
    if (this.overlay.enabled && this.overlay.text.length > 0) {
      const metrics = this.ensureOverlayRaster(this.canvas.width, this.canvas.height);
      if (metrics && this.overlayCanvas) {
        const rect = computeCanvasOverlayRect(
          this.canvas.width,
          this.canvas.height,
          this.overlayTexWidth,
          this.overlayTexHeight,
          this.overlay.corner,
          metrics.padX,
          metrics.padY,
        );
        this.ctx2d.drawImage(this.overlayCanvas, rect.x, rect.y);
      }
    }
  }

  /** Releases WebGL resources. */
  dispose(): void {
    if (this.gl) {
      if (this.overlayTexture) this.gl.deleteTexture(this.overlayTexture);
      if (this.overlayProgram) this.gl.deleteProgram(this.overlayProgram);
      if (this.texture) this.gl.deleteTexture(this.texture);
      if (this.vao) this.gl.deleteVertexArray(this.vao);
      if (this.program) this.gl.deleteProgram(this.program);
    }
  }
}
