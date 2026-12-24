/**
 * Purpose: Built-in original `.asm` demo and benchmark ROMs bundled cleanly in TurboHack
 * (publicly distributable with zero third-party ROM dependencies).
 * Public API: BUILTIN_DEMOS, getBuiltinDemo().
 * Usage: const demo = getBuiltinDemo('alu-bench');
 */

import { PLUGIN_DEMO_ASM } from './pluginDemo.js';

/** Built-in sample ROM descriptor. */
export interface BuiltinDemo {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly source: string;
}

const ALU_BENCH_ASM = `// TurboHack Built-In Demo: ALU Tight Loop Benchmark
// Runs continuous arithmetic + countdown inner loops and increments R0 (iteration counter).
@R0
M=0
(OUTER)
  @1000
  D=A
  @R1
  M=D
(INNER)
  @R1
  MD=M-1
  @INNER
  D;JGT
  @R0
  M=M+1
  @OUTER
  0;JMP
`;

const SCREEN_WAVE_ASM = `// TurboHack Built-In Demo: Screen Checkerboard Wave
// Continuously animates a fast XOR/alternating pattern across the 512x256 VRAM (8192 words).
@R0
M=0
(FRAME)
  @16384
  D=A
  @R1
  M=D
  @R0
  D=M
  @R2
  M=D
(SCAN)
  @R2
  D=M
  @R1
  A=M
  M=D
  @R2
  M=-M
  M=M-1
  @R1
  MD=M+1
  @24576
  D=D-A
  @SCAN
  D;JLT
  @R0
  M=M+1
  @FRAME
  0;JMP
`;

const STACK_CALL_ASM = `// TurboHack Built-In Demo: VM-Style Stack & Indirect Return Stress
// Exercises SP=256, subroutine calls via R15 return address, and A=0;JMP set-on-jump.
@256
D=A
@SP
M=D
@R1
M=0

(MAIN_LOOP)
  @R1
  D=M
  @SP
  A=M
  M=D
  @SP
  M=M+1
  @7
  D=A
  @SP
  A=M
  M=D
  @SP
  M=M+1
  @RET_ADD
  D=A
  @FN_ADD
  A=0;JMP
(RET_ADD)
  @SP
  AM=M-1
  D=M
  @R1
  M=D
  @MAIN_LOOP
  0;JMP

(FN_ADD)
  @R15
  M=D
  @SP
  AM=M-1
  D=M
  @SP
  A=M-1
  M=D+M
  @R15
  A=M
  A=0;JMP
`;

const KBD_SKETCH_ASM = `// TurboHack Built-In Demo: Interactive Keyboard Visualizer
// Polls RAM[24576] (KBD): draws diagonal strokes while a key is pressed, clears on Space (32).
@16384
D=A
@R0
M=D

(POLL)
  @KBD
  D=M
  @IDLE
  D;JEQ
  @32
  D=D-A
  @CLEAR_SCREEN
  D;JEQ
  // Draw active key bitmask into rotating VRAM word
  @KBD
  D=M
  @R1
  M=D
  @R0
  A=M
  M=D
  @R0
  MD=M+1
  @24576
  D=D-A
  @POLL
  D;JLT
  @16384
  D=A
  @R0
  M=D
  @POLL
  0;JMP

(IDLE)
  // Blink top-left pixel gently to show CPU is alive
  @16384
  M=M+1
  @POLL
  0;JMP

(CLEAR_SCREEN)
  @16384
  D=A
  @R2
  M=D
(CLEAR_LOOP)
  @R2
  A=M
  M=0
  @R2
  MD=M+1
  @24576
  D=D-A
  @CLEAR_LOOP
  D;JLT
  @16384
  D=A
  @R0
  M=D
  @POLL
  0;JMP
`;

/** All built-in original demo ROMs. */
export const BUILTIN_DEMOS: readonly BuiltinDemo[] = [
  {
    id: 'screen-wave',
    name: 'Screen Wave (VRAM)',
    description: 'Animates the 512x256 Hack framebuffer continuously.',
    source: SCREEN_WAVE_ASM,
  },
  {
    id: 'kbd-sketch',
    name: 'Keyboard Sketch (MMIO)',
    description: 'Polls KBD (24576), draws strokes on keypress, Space clears.',
    source: KBD_SKETCH_ASM,
  },
  {
    id: 'plugin-demo',
    name: 'Plugin Demo (RTC + RNG)',
    description:
      'Live 7-segment RTC (24600..24607) + keypress-triggered 64-bit CSPRNG & PRNG hex (24608..24615).',
    source: PLUGIN_DEMO_ASM,
  },
  {
    id: 'alu-bench',
    name: 'ALU Tight Loop (Bench)',
    description: 'Pure register/counter loop for measuring raw emulation MHz.',
    source: ALU_BENCH_ASM,
  },
  {
    id: 'stack-call',
    name: 'Stack & Call Stress (Bench)',
    description: 'VM-style stack arithmetic and indirect return jumps via R15.',
    source: STACK_CALL_ASM,
  },
];

/** Finds a built-in demo by ID, defaulting to the first demo if omitted. */
export function getBuiltinDemo(id?: string): BuiltinDemo {
  const found = BUILTIN_DEMOS.find((d) => d.id === id);
  const first = BUILTIN_DEMOS[0];
  if (!first) {
    throw new Error('No built-in demos configured');
  }
  return found ?? first;
}
