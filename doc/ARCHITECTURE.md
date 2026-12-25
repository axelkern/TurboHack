# TurboHack — High-Performance Recompiling Hack Emulator Architecture

> **Status:** Living Architecture Reference (`v0.4.x`)  
> **Target Platform:** Nand2Tetris Hack Computer (`.hack`, `.asm`, optional `.vm` extension)  
> **Primary Runtime:** Browser Web App (GitHub Pages + local Vite dev server), core strictly decoupled for future PWA / Tauri standalone packaging

---

## 1. Overview & Agreed Design Decisions

**TurboHack** is a cycle-exact, high-throughput Nand2Tetris Hack emulator built around a multi-stage **static analysis + dynamic recompilation** pipeline. Instead of interpreting instructions in a loop at peak speed, TurboHack lifts Hack machine code into a **shared Structured SSA Intermediate Representation (IR)**, performs aggressive target-agnostic optimizations (register promotion, constant propagation, algebraic folding, dead-code elimination, loop structuring, and runtime-guarded memory/stack optimizations), and emits **native JavaScript functions (Step 1)** and **WebAssembly bytecode modules (Step 2)** running inside a zero-copy shared-memory multi-worker architecture.

### Key Architectural Decisions

| # | Area | Decision |
|---|---|---|
| 1 | **Deployment & Standalone Path** | Web-first static app for GitHub Pages using `coi-serviceworker` for COOP/COEP (`SharedArrayBuffer` + `Atomics`), with automatic non-SAB fallback (`ArrayBuffer` + `postMessage`). Engine/compiler/platform core strictly decoupled from DOM/UI so PWA or Tauri packaging requires zero core rewrites. |
| 2 | **Compilation Lifecycle & Dispatch** | Whole-ROM static analysis + pure demand-driven incremental region recompiler into a **32,768-slot direct PC dispatch table** (`blocks[pc]` in JS / `WebAssembly.Table(32768)` in WASM): Reference Interpreter handles initial ROM load until first execution, both JS-JIT and WASM-JIT compile only reached regions on demand with live `(RAM, A, D)` runtime hints (no blind background precompilation of dead cold code), and WASM uses two-tier hot-working-set consolidation (bounded full primary consolidation + non-destructive delta batches). |
| 3 | **Compiler Pipeline (Step 1 & 2)** | **Shared Structured SSA IR**: `CFG -> SSA & Opts -> Structured Control IR ->` thin JS emitter (Step 1) and thin WASM binary emitter (Step 2), ensuring identical semantics and fair JS-vs-WASM benchmarks. Includes SSA doubling-to-shift folding and generic **Value-Specialized Guarded Tracing** (`if (ram[r] === entryPc)`) in M3 for sound, zero-hardcoding unthreading of `R15`-style threaded code & VM returns. |
| 4 | **Correctness Contract & Unified Loop** | 100% cycle- and bit-exact by default (including runtime-guarded Memory/Stack SSA with fallback if guards fail). Compile-time specialization separates zero-branch `ignore` mode (padded 64K RAM) from `warn`/`stop` bounds-checked modes. Unified `max` vs `sync` loop via a single counted in-place safepoint budget (zero sync math in the hot loop). Speculative/HLE passes are opt-in flags only. |
| 5 | **Video & Telemetry** | `OffscreenCanvas` Display Worker + WebGL2 fragment shader reads the 16 KB VRAM directly from shared memory at display refresh rate and diffs it off-thread (zero JIT store overhead). Optional VRAM write counting is emitted only when detailed telemetry/profiler mode is active. |
| 6 | **Keyboard & Paste Suite** | Ordered key-rollover stack (`A` -> `A,B` -> release `B` -> returns to `A`; release `A` -> `0`), browser-native dead-key / US-International composition (`e.key === 'Dead'` + `compositionend`), Caps-Lock override, and Clipboard Keystroke Paste (with `` `key` `` escapes, optional `0` release, Persistent Paste on Reset) via a zero-overhead SPSC paste FIFO (side-effect-free for OSD/debugger reads). |
| 7 | **Extensibility & Plugin Design** | Pragmatic modular layering (`engine/`, `compiler/`, `platforms/hack/`, `ui/`). Reserves `IRQ_FLAGS` and compile-time MMIO/device hook slots with zero runtime overhead on standard Hack. |
| 8 | **Tech Stack & UI** | Strict TypeScript + Vite + Vitest + ESLint/Prettier; Vanilla TypeScript + modern HTML/CSS UI (zero runtime framework dependencies, minimal bundle, deterministic canvas/hotkey control, draggable translucent OSDs). |
| 9 | **Debugging & Two-Tier Profiler** | Hybrid zero-overhead breakpoints/safepoints (`materialize -> service -> reload`) + exact cycle targets (`run until cycle X`). Two-tier Profiler (M5): full Interpreter Call-Tree & Memory Profiler (Hotspot/Calls/Reverse/Tree, call-overhead split, stack/heap/fragmentation, KBD stats, CSV heatmaps) PLUS optional lightweight **JIT PC-Sampling** at safepoints. |
| 10 | **Testing & Benchmarks** | Unit tests mirroring `src/`, 3-way differential fuzz and program tests (`WASM-JIT === JS-JIT === Interpreter`), built-in original `.asm` demo/benchmark ROMs, and headless CLI MHz benchmarks (`npm run bench` / `npm run bench:isolated`). |

---

## 2. System Architecture & Execution Domains

TurboHack isolates execution into three concurrent domains backed by a single unified `WebAssembly.Memory({ initial: 7, maximum: 16, shared: true })` (448 KiB initial, expandable up to 1 MiB).

> **API Constraint Note:** Browsers do not allow wrapping an existing `SharedArrayBuffer` into a `WebAssembly.Memory`. Therefore, TurboHack **always allocates `WebAssembly.Memory` first** (with `shared: true` when `crossOriginIsolated` is active) and extracts `.buffer` so both the JS JIT and WASM JIT operate on the exact same byte offsets.

```mermaid
flowchart TB
    subgraph MainThread["Main Thread (UI, Input & Lifecycle)"]
        UI["Vanilla TS UI, Overlays & Debugger"]
        KBD["Keyboard Capture (KeyboardEvent.code)"]
    end

    subgraph SharedMem["Shared WebAssembly.Memory (448 KiB Initial SAB)"]
        CTRL["Control & Epochs (Cache Lines 0-1)"]
        MMIO["Input & MMIO (Cache Line 2)"]
        SEQLOCK["Seqlock CPU Snapshot (Cache Lines 3-4)"]
        RAM["Padded Hack RAM (128 KiB: RAM + 16 KiB VRAM + KBD + Padding)"]
        ROM["Hack ROM (64 KiB) & Hit Counters (128 KiB)"]
    end

    subgraph CPUWorker["CPU Worker Thread (Execution & Recompilation)"]
        INTERP["Reference Interpreter & Profiler"]
        ANALYZER["Whole-ROM Analyzer & Demand-Driven SSA Compiler"]
        JIT["JS JIT & WASM JIT Dispatchers"]
    end

    subgraph DisplayWorker["Display Worker Thread (OffscreenCanvas + WebGL2)"]
        DIFF["Off-Thread Uint32 VRAM Diff (4,096 words)"]
        SHADER["WebGL2 Shader (1-bit LSB Unpack, Palette, CRT)"]
    end

    UI -- "Atomics commands & wake" --> CTRL
    KBD -- "Atomics KBD_KEYCODE & INPUT_EPOCH" --> MMIO
    SEQLOCK -- "Lock-free Seqlock read (15-60 Hz)" --> UI
    CTRL <--> CPUWorker
    MMIO --> CPUWorker
    CPUWorker <--> RAM
    ROM --> CPUWorker
    CPUWorker -- "Publishes consistent state" --> SEQLOCK
    RAM -- "Direct 16 KiB VRAM read at VSync" --> DIFF
    DIFF -- "Upload R16UI texture only if dirty" --> SHADER
```

### Graceful Fallbacks
- **Non-SAB Fallback (`!crossOriginIsolated`)**: If a browser environment blocks service workers (e.g., strict private browsing) and `SharedArrayBuffer` is unavailable, `SharedMemoryHost` falls back to a standard `ArrayBuffer` owned by the CPU Worker, communicating input/commands/snapshots/VRAM frames over `postMessage` on bounded intervals. All compiler and CPU internals remain identical.
- **No `OffscreenCanvas` Fallback**: If `HTMLCanvasElement.transferControlToOffscreen` is unavailable, the WebGL2 renderer runs on the Main Thread inside `requestAnimationFrame`, reading the same shared VRAM buffer.

---

## 3. Exact Shared Memory Layout & Concurrency Protocol

Total initial allocation: **7 WebAssembly pages = `458,752` bytes (`0x00000..0x6FFFF`, 448 KiB)**.  
Control regions use **128-byte cache-line padding** to eliminate false sharing across both 64-byte (x86-64) and 128-byte (Apple Silicon) cache lines.

### Unified Memory Map

| Byte Range | Size | Alignment | Typed View | Region & Purpose |
|---|---|---|---|---|
| `0x00000..0x0007F` | 128 B | 128 B | `Int32Array(32)` | **Cache Line 0: Host-to-CPU Control & Epochs** |
| `0x00080..0x000FF` | 128 B | 128 B | `Int32Array(32)` | **Cache Line 1: CPU-to-Host Status & ACK** |
| `0x00100..0x0017F` | 128 B | 128 B | `Int32Array(32)` | **Cache Line 2: Input & MMIO** |
| `0x00180..0x0027F` | 256 B | 128 B | Mixed (`Int32`/`BigUint64`/`Float64`) | **Cache Lines 3–4: Seqlock CPU Snapshot** |
| `0x00280..0x003FF` | 384 B | 8 B | `Uint8Array` | Reserved metadata / future AudioWorklet SPSC header / device table |
| `0x00400..0x00FFF` | 3 KiB | 1 KiB | `Int32Array` + `Uint8Array` | **I/O Plugin Config Mailbox** (`0x00400`: byte length, `0x00404..0x00BFF`: UTF-8 JSON payload for live `SET_PLUGINS_CONFIG` reloads) & reserved audio metadata |
| `0x01000..0x20FFF` | 128 KiB | 4 KiB | `Int16Array(65536)` | **Padded Hack RAM** (Main RAM + Screen VRAM + KBD + Padding) |
| `0x21000..0x30FFF` | 64 KiB | 4 KiB | `Uint16Array(32768)` | **Hack ROM** (32K 16-bit instructions) |
| `0x31000..0x50FFF` | 128 KiB | 4 KiB | `Uint32Array(32768)` | **Execution / Profiler Hit Counters** (1 `u32` per ROM PC) |
| `0x51000..0x5FFFF` | 60 KiB | 4 KiB | `Uint8Array` | **WASM Dispatcher State, Warning Log & JIT Log** |
| `0x60000..0x6FFFF` | 64 KiB | 64 KiB | `Uint16Array(32768)` | **SPSC Paste FIFO Ring Buffer** (`32,768` entries, `& 32767` wraparound) |

### Cache Line 0 — Host-to-CPU Control & Epochs (`0x00000..0x0007F`, `Int32Array`)

| Index | Byte Offset | Symbol | Description |
|---|---|---|---|
| `[0]` | `0x0000` | `COMMAND_EPOCH` | Monotonically incremented by Main Thread when issuing a command |
| `[1]` | `0x0004` | `COMMAND_TYPE` | `0=NONE, 1=PAUSE, 2=RESUME, 3=RESET (arg0=ResetRamMode: 0=KEEP, 1=CLEAR, 2=RANDOM; arg1=optional uint32 seed), 4=FULL_RESET (alias for CLEAR), 5=STEP, 6=SET_SPEED, 7=SET_MODE, 8=SET_ILLEGAL_MODE, 9=SET_REG, 10=SET_RAM, 11=SET_BREAKPOINTS, 12=RUN_CYCLES, 13=RUN_UNTIL_CYCLE, 14=LOAD_ROM` |
| `[2]` | `0x0008` | `WAKE_EPOCH` | Monotonically incremented before `Atomics.notify` to prevent wait/notify races |
| `[3]` | `0x000C` | `EXTERNAL_EVENT_EPOCH` | Monotonically incremented on pause, speed/mode change, input, or IRQ |
| `[4]` | `0x0010` | `DESIRED_RUN_STATE` | `0=PAUSED`, `1=RUNNING` |
| `[5]` | `0x0014` | `TARGET_SPEED_HZ` | `0=unrestricted`, `1..2_000_000_000` Hz (supports exact `0.001 MHz = 1000 Hz`) |
| `[6]` | `0x0018` | `EXECUTION_MODE` | `0=INTERPRETER`, `1=JS_JIT`, `2=WASM_JIT`, `3=PROFILER` |
| `[7]` | `0x001C` | `ILLEGAL_ACCESS_MODE` | `0=IGNORE`, `1=WARN`, `2=STOP` |
| `[8]` | `0x0020` | `TELEMETRY_FLAGS` | Bit 0: count VRAM writes, Bit 1: publish live Seqlock snapshots, Bit 2: JIT PC-Sampling at safepoints, Bit 3: measure host CPU clock (`MEASURE_HOST_CLOCK`) |
| `[9]` | `0x0024` | `IRQ_FLAGS` | Reserved bitmask for future interrupt-driven device plugins |
| `[10..12]` | `0x0028..0x0030` | `CMD_ARG0..2` | Command payload words (e.g., register ID/value, RAM addr/val, target cycle) |
| `[13]` | `0x0034` | `CPU_FEATURE_FLAGS` | Bit 0: `HARDWARE_ALU` (64-pattern `ALU.hdl`), Bit 1: `DISABLE_SPECULATIVE_GUARDS`, Bit 2: `DETECT_HALT` (ON by default), Bit 3: `SMART_KBD_IDLE` (0% CPU sleep in pure keyboard waits, ON by default) |

### Cache Line 1 — CPU-to-Host Status & ACK (`0x00080..0x000FF`, `Int32Array`)

| Index | Byte Offset | Symbol | Description |
|---|---|---|---|
| `[0]` | `0x0080` | `ACK_EPOCH` | Updated by CPU Worker to match `COMMAND_EPOCH` after processing |
| `[1]` | `0x0084` | `ACTUAL_RUN_STATE` | `0=PAUSED, 1=RUNNING, 2=SLEEPING_THROTTLED, 3=STOPPED_ERROR, 4=STOPPED_BREAKPOINT, 5=HALTED, 6=WAITING_KBD` |
| `[2]` | `0x0088` | `COMPILED_ROM_WORDS` | Number of ROM instructions covered by compiled blocks |
| `[3]` | `0x008C` | `TOTAL_ROM_WORDS` | Active loaded ROM word count (`0..32768`) |
| `[4]` | `0x0090` | `ERROR_CODE` | `0=NONE, 1=ILLEGAL_RAM_READ, 2=ILLEGAL_RAM_WRITE, 3=ILLEGAL_PC` |
| `[5]` | `0x0094` | `ERROR_PC` | PC at fault |
| `[6]` | `0x0098` | `ERROR_ADDR` | Faulting RAM/ROM address |
| `[7]` | `0x009C` | `WARNING_COUNT` | Cumulative illegal access warnings in `WARN` mode |
| `[8]` | `0x00A0` | `SAFEPOINT_POLL_CYCLES` | Active outer JIT safepoint poll quantum (`4,096..1,048,576`) |
| `[9]` | `0x00A4` | `HOST_CLOCK_KHZ` | Estimated host CPU clock in kHz (`0` = unavailable/unmeasured) |
| `[10]` | `0x00A8` | `HOST_CLOCK_FLAGS` | Bit 0: `VALID`, Bit 1: `LOW_CONFIDENCE` (`mul+xor` cross-check diverged >20%) |
| `[11]` | `0x00AC` | `HOST_CLOCK_RATIO_MILLI` | Calibration `mul+xor / add+xor` ratio scaled by `1000` (e.g., `970` = `0.97×`) |
| `[12]` | `0x00B0` | `HOST_CLOCK_SEQ` | Monotonic counter incremented on each completed WASM host-clock probe sample |
| `[13]` | `0x00B4` | `STATS_EPOCH` | Monotonic counter incremented on `INIT`, `LOAD_ROM`, `RESET`, and `FULL_RESET` |

### Cache Line 2 — Input & MMIO (`0x00100..0x0017F`, `Int32Array`)

| Index | Byte Offset | Symbol | Description |
|---|---|---|---|
| `[0]` | `0x0100` | `INPUT_EPOCH` | Incremented by Main Thread when keyboard or paste state changes |
| `[1]` | `0x0104` | `KBD_KEYCODE` | Current 16-bit Hack keycode (`0` or `32..152`) |
| `[2]` | `0x0108` | `PASTE_STREAMING` | Producer-owned: `1` while overflow chunks remain beyond `PASTE_TAIL`, else `0` |
| `[3]` | `0x010C` | `PASTE_HEAD` | Consumer-owned: ring buffer read index (`0..32767` mod `32768`) |
| `[4]` | `0x0110` | `PASTE_TAIL` | Producer-owned: ring buffer write index (`0..32767` mod `32768`) |
| `[5]` | `0x0114` | `PASTE_CLEAR_WORD` | Producer-owned: packed `(clearGen << 16) \| discardUpToTail` |
| `[6]` | `0x0118` | `PASTE_ACK_CLEAR_GEN` | Consumer-owned: last 16-bit `clearGen` acknowledged by advancing `PASTE_HEAD` |
| `[7..31]` | `0x011C..0x017C` | `RESERVED_IO` | Reserved for future plugin MMIO / audio / SPSC headers |

### Cache Lines 3–4 — Seqlock CPU Snapshot (`0x00180..0x0027F`)

| Byte Offset | Type | Field | Notes |
|---|---|---|---|
| `0x00180` | `Int32` | `SNAPSHOT_SEQ` | Odd = CPU write in progress, Even = stable snapshot |
| `0x00184` | `Int32` | `REG_A` | 16-bit signed `A` register (`-32768..32767`) |
| `0x00188` | `Int32` | `REG_D` | 16-bit signed `D` register (`-32768..32767`) |
| `0x0018C` | `Int32` | `REG_PC` | 15-bit `PC` (`0..32767`) |
| `0x00190` | `Int32` | `REG_M` | Cached `RAM[A]` value if `0 <= A <= 24576` |
| `0x00194` | `Int32` | `REG_M_VALID` | `1` if `REG_M` is in bounds, else `0` |
| `0x00198` | `Int32` | `CURRENT_OPCODE` | 16-bit instruction word at `ROM[PC]` |
| `0x0019C` | `Int32` | `ACTUAL_MODE` | Active execution mode |
| `0x001A0..0x001A7` | `BigUint64` | `CYCLES` | Exact emulated cycles since reset (8-byte aligned) |
| `0x001A8..0x001AF` | `BigUint64` | `VRAM_WRITES` | Total writes to `16384..24575` when telemetry enabled (8-byte aligned) |
| `0x001B0..0x001B7` | `Float64` | `ELAPSED_MS` | Active emulation milliseconds since reset (excludes paused time) |
| `0x001B8..0x001BF` | `Float64` | `INSTANT_HZ` | Windowed effective clock rate |
| `0x001C0..0x001C7` | `Float64` | `AVG_HZ` | Lifetime average frequency (`CYCLES / (ELAPSED_MS / 1000)`) |
| `0x001C8..0x001CF` | `Float64` | `INSTANT_VRAM_WRITES_PER_SEC` | Rolling recent VRAM write rate (`512 ms` window) |
| `0x001D0..0x001D7` | `Float64` | `SEGMENT_AVG_HZ` | Average frequency since last reset or speed/mode change |
| `0x001D8..0x001DF` | `Float64` | `ACTIVE_BURST_HZ` | Smoothed active burst speed (excludes pacing sleeps & idle waits) |
| `0x001E0..0x001E7` | `Float64` | `ACTIVE_EXEC_MS` | Cumulative CPU slice execution time (ms) since last Reset / ROM load |
| `0x001E8..0x001EF` | `Float64` | `THROTTLED_SLEEP_MS` | Cumulative paced throttle sleep time (ms) since last Reset / ROM load |
| `0x001F0..0x001F7` | `Float64` | `KBD_IDLE_MS` | Cumulative `WAITING_KBD` sleep time (ms) since last Reset / ROM load |
| `0x001F8..0x001FF` | `Float64` | `PAUSED_HALTED_MS` | Cumulative paused/halted/faulted park time (ms) since last Reset / ROM load |

### Padded Hack RAM Sub-Layout (`0x01000..0x20FFF`, `Int16Array(65536)`)

| Byte Offset | Hack Address | Size | Region |
|---|---|---|---|
| `0x01000..0x08FFF` | `0..16383` (`0x0000..0x3FFF`) | 32 KiB | Main Data RAM |
| `0x09000..0x0CFFF` | `16384..24575` (`0x4000..0x5FFF`) | 16 KiB | Screen VRAM (`512×256` 1-bit monochrome) |
| `0x0D000..0x0D001` | `24576` (`0x6000`) | 2 B | Keyboard MMIO Register |
| `0x0D002..0x20FFF` | `24577..65535` (`0x6001..0xFFFF`) | ~80 KiB | Zeroed scratch padding for branch-free `ram[a & 0xFFFF]` in `IGNORE` mode |

### Concurrency & Power Protocols

1. **In-Place Dual-Budget Safepoints (No LICM Hazard, No Frame Teardown)**:
   - Unbounded loops and long straight-line blocks maintain two local register countdowns:
     - **Outer Runtime Quantum (`pollQuantum`, `v0.3.49`):** Compiled JS region functions take only `(ram, state)` and check pure `if (b <= 0)` at loop safepoints (zero `nextPoll` variable, zero `Atomics.load` inside compiled loops). `JsJitRuntime.runCycles()` runs in outer chunks bounded by `pollQuantum` (adaptive power-of-2 stride in `[4,096 .. 1,048,576]`, `65,536` deterministic CLI/test default, managed by `SafepointPollController` targeting `0.5 ms` / ≤ 1 ms worst-case interrupt latency) and executes a single `Atomics.load(ctrl, EXTERNAL_EVENT_EPOCH) !== expectedEpoch` check between chunks.
     - `guestEventBudget`: pure local arithmetic countdown for exact cycle targets (`RUN_CYCLES` / `RUN_UNTIL_CYCLE`) and future deterministic guest timers/IRQs, decoupling host polling overhead from guest timing accuracy.
   - Statically bounded short loops (e.g., `< 16` iterations) omit safepoints completely.
   - When a safepoint fires:
     ```ts
     materializeState();           // Flush A, D, PC, cycles to CPU state
     const action = serviceSafepoint(); // Publish Seqlock snapshot, sync KBD, handle pause/timers
     if (action === EXIT_REGION) return EXIT_REGION;
     reloadState();                // Reload A, D, PC, cycles (picks up GUI debugger edits!)
     ```
2. **Zero-Power Pause & Low-Power Pacing (Unified `max` vs `sync` Loop)**:
   - **Single Compiled Loop for `max` and `sync` Modes**: Both unrestricted (`TARGET_SPEED_HZ = 0`) and synchronized (`TARGET_SPEED_HZ > 0`) execution share the **exact same compiled blocks** and counted in-place safepoint register (`safepointBudget -= n`). In `max` mode, `safepointBudget` counts down to `Atomics.load(EXTERNAL_EVENT_EPOCH)` with zero pacing math in the hot loop; in `sync` mode, `safepointBudget` is simply capped to the 2 ms slice quota and timed `Atomics.wait` runs inside `serviceSafepoint()`.
   - **Paused / Auto-Halted / Keyboard-Idle Sleep (`0%` CPU)**: CPU Worker sets `ACTUAL_RUN_STATE = 0 (PAUSED)`, `5 (HALTED)`, or `6 (WAITING_KBD)` when `HaltDetector` proves a deterministic zero-VRAM periodic loop via copy-on-write 1-period Interpreter verification outside the hot JIT loop (`kbdReads === 0` → `HALTED`; `kbdReads > 0` → `WAITING_KBD`) and parks via `Atomics.wait(ctrl, WAKE_EPOCH, seenWakeEpoch)` (guarded by a Dekker `SeqCst` wake-source check for `WAITING_KBD`), while `RuntimeHost` suspends display RAF and polling timers (plus `clockMeter` on `WAITING_KBD`). Host threads increment `WAKE_EPOCH` before calling `Atomics.notify`, and guard `Atomics.notify` behind `ACTUAL_RUN_STATE` (`PAUSED`, `SLEEPING_THROTTLED`, `STOPPED_*`, `HALTED`, `WAITING_KBD`) so running frames never incur futex syscall overhead. Clicking Run after an auto-halt suppresses re-halting until Reset or ROM reload; any key press, key release, paste, or command wakes `WAITING_KBD` immediately.
   - **Throttled (`0.001 MHz .. max`)**: CPU executes short `1–2 ms` cycle bursts (`CYCLES_PER_SLICE = TARGET_SPEED_HZ * 0.002`), measures remaining wall-clock time, sets `ACTUAL_RUN_STATE = 2 (SLEEPING_THROTTLED)`, and sleeps via timed `Atomics.wait(ctrl, WAKE_EPOCH, seenWakeEpoch, sleepMs)`. Very low speeds (`< 100 kHz`) automatically run in Reference Interpreter mode to keep single-millisecond responsiveness.
   - **Re-anchoring & Debt Cap**: Wall-clock baselines explicitly re-anchor on pause, resume, or speed changes, and cap catch-up debt (e.g., max `50 ms`) after browser tab suspension so resuming never triggers a turbo catch-up burst. Unrestricted mode never fakes or fast-forwards cycles.
3. **Lock-Free Live Snapshots (Seqlock)**:
   - CPU increments `SNAPSHOT_SEQ` (odd), writes registers/cycles/rates, and increments `SNAPSHOT_SEQ` again (even).
   - Main Thread loops until two consecutive reads of `SNAPSHOT_SEQ` match and are even, guaranteeing tear-free UI reads at 15–60 Hz without pausing or interrupting the CPU.

---

## 4. Hack Hardware Semantics & Edge Cases

TurboHack strictly follows the Nand2Tetris Hack specification (`CPU.hdl`):

- **Word & PC Width**: `A`, `D`, and `M` are 16-bit signed two's-complement values (`-32768..32767`). `PC` is 15-bit unsigned (`0..32767`, wrapping modulo `32768`).
- **Simultaneous Clock-Edge C-Instruction Semantics**:
  - **Reference Interpreter (Ordered Update — No `oldA` Needed)**: Evaluates `alu` first (reading `M = RAM[A]` only when `a-bit (bit 12) === 1`, so `D=A` with out-of-bounds `A` does **not** fault), then updates `PC` (using current `A & 0x7FFF`), then writes `M = alu` (`RAM[A]`), and **last** writes `A = alu` and `D = alu`. This natural execution order matches `CPU.hdl` without needing an `oldA` temporary for `A=A+1; JMP`, `A=D;JMP`, `AD=1;JMP`, or `AM=M+1; JGT` (common in optimizing-compiler and threaded-interpreter output).
  - **SSA Lifter / Compiler**: Captures the pre-update SSA value of `A` for `StoreRam` and `Jump` targets before rebinding `A`'s SSA version.
- **Standard 28-Op ALU + Optional Hardware-Compatible 64-Pattern ALU**:
  - Fast-paths all 28 standard Hack ALU encodings by default; undocumented `c1..c6` bit patterns are controlled by the **Hardware-Compatible ALU** toggle (`CPU_FEATURE_FLAGS` bit 0):
    - **Reference Interpreter**: When enabled, undocumented `c1..c6` patterns evaluate the exact 6-bit `(zx, nx, zy, ny, f, no)` `ALU.hdl` truth table; when disabled, they follow `ILLEGAL_ACCESS_MODE` (`ignore`/`warn`/`stop`).
    - **SSA Compiler (JS-JIT & WASM-JIT)**: Directly lowers all 64 `(zx, nx, zy, ny, f, no)` combinations into canonical SSA operations so extended opcodes receive full constant/algebraic/Stack-SSA optimization across both JIT backends.
  - **Bit-Level Liveness**: Uses exact ALU control bits (`zx === 0` implies `D` read; `zy === 0 || destM || jump` implies `A` read).
- **`.asm` / `.hack` Syntax & Disassembler Compatibility**:
  - Assembler accepts both 1st-edition (`MD`, `AMD`) and 2nd-edition (`DM`, `ADM`) destinations, commutative ALU forms (`A+D`/`D+A`, etc.), full-line and inline `//` comments (space- or tab-separated), and symbol identifiers matching `[A-Za-z0-9_.$:]+` (supporting `$` / `$$` labels generated by optimizing compilers). Disassembler emits 1st-edition `MD`/`AMD` for Nand2Tetris compatibility.
- **Single-Branch Bounds Checking (`WARN` / `STOP` modes)**:
  - Keeping `A` sign-extended in 32-bit `i32` allows a single unsigned comparison:
    - Read fault if `(a >>> 0) > 24576`.
    - Write fault if `(a >>> 0) >= 24576` (protects read-only Keyboard `24576` and out-of-range RAM).
  - In `IGNORE` mode, reads use `ram[a & 0xFFFF]` (safe via 64K padded RAM) and writes to `24576` or out-of-range scratch are harmless or immediately overridden on KBD sync.
- **Out-of-ROM Execution & High-Bit Jump Targets**:
  - When `PC >= romLength`: `STOP` halts with `ERROR_CODE = ILLEGAL_PC` (`ERROR_ADDR = pc`); `WARN` increments `WARNING_COUNT` once per fault/edge and executes `0x0000` (`@0`); `IGNORE` executes `0x0000` (`@0`) silently.
  - On taken jumps with `A > 32767` (bit 15 set / signed `A < 0`): `IGNORE` silently masks `a & 0x7fff` (0% overhead); `WARN` / `STOP` (unless opt-in `CpuFeatureFlag.ALLOW_HIGH_BIT_JUMP` is set) emit/check `CheckJumpTarget` after `StoreRam` and before `A`/`D`/cycle commit, reporting `ErrorCode.ILLEGAL_PC` with `addr = a & 0xffff` (`32768..65535`, formatted as `jump target <dec> / 0x<hex>`). Untaken conditional jumps never warn or fault.
- **Keyboard MMIO (`RAM[24576]`), Rollover Stack, Dead Keys & SPSC Paste**:
  - **Ordered Rollover Stack**: Main Thread maintains an ordered list of currently pressed Hack keys (`pressed A -> [A]`, `pressed B -> [A,B]=B`, `release B -> [A]=A`, `release A -> []=0`, window `blur -> []=0`) so key releases never leave a held second key stuck at `0`.
  - **Dead Keys (US-International) & Caps-Lock**: Handles browser `KeyboardEvent.key === 'Dead'` and `compositionend` events cleanly so dead-key characters (e.g., `"`, `'`, `` ` ``, `~`, `^` on US-International layouts) emit the intended ASCII keycode, plus an optional Caps-Lock override toggle and custom key remapping in M5.
  - **SPSC Paste FIFO (`0x60000..0x6FFFF`)**: Supports pasting text with backtick special-key escapes (`` `enter` ``, `` `esc` ``, `` `f1` ``..`` `f12` ``, `` `` `` for literal `` ` ``), optional automatic `0` release between keys, and Auto-paste on Reset (current ROM). Uses a strict single-writer **32,768-word** `Uint16` ring buffer (`PASTE_TAIL` / `PASTE_STREAMING` / `PASTE_CLEAR_WORD` written solely by the producer; `PASTE_HEAD` / `PASTE_ACK_CLEAR_GEN` written solely by the consumer). Scripts larger than 32,767 events stream on demand via outbound `PASTE_NEED_DATA` messages (zero polling timers); if the CPU reads `RAM[24576]` while waiting for the next chunk, `HackInterpreter.runChecked()` bails out at the exact instruction PC (`pasteNeedsRefill: true`) and parks on `Atomics.wait` until the refill arrives, guaranteeing zero lost events and zero live/zero keys leaking between pasted events.
  - **Side-Effect-Free OSD/Debugger Reads**: UI overlays and the profiler inspect `KBD_KEYCODE` / `RAM[24576]` directly without ever popping from the SPSC Paste FIFO.
  - Main Thread writes `KBD_KEYCODE` atomically, bumps `INPUT_EPOCH`, and writes `RAM[24576]`. CPU Worker refreshes `RAM[24576]` from `KBD_KEYCODE` whenever `INPUT_EPOCH` advances (and on safepoints) so stray guest writes in `IGNORE` mode cannot permanently corrupt the keyboard register.
- **Screen VRAM (`RAM[16384..24575]`)**:
  - `512 × 256` monochrome pixels = `8,192` 16-bit words (`32` words per row, `16` pixels per word).
  - Pixel `(x, y)` maps to bit `x & 15` (LSB-first) of `RAM[16384 + (y << 5) + (x >>> 4)]` (`1` = foreground, `0` = background).

---

## 5. Compiler Pipeline & Shared Structured SSA IR

Both Step 1 (JS Recompiler) and Step 2 (WASM Recompiler) consume the **exact same target-agnostic Structured SSA IR**, guaranteeing identical optimizations and verifiable equivalence.

```
Hack ROM (Uint16[32768])
  │
  ▼ [1. Whole-ROM Static Analyzer]
  │   CFG, Jump Targets, Natural Loops, Whole-ROM Liveness (A, D)
  ▼
  │ [2. On-Demand Region Compiler] ◄── Live (RAM, A, D) Hints & Indirect Targets
  │   Compiles only executed regions (WASM adds two-tier module consolidation)
  ▼
  │ [3. SSA Lifter & Optimizer]
  │   Register Promotion, Constant Prop, Algebraic Fold, DCE, Lazy Flush
  │   (M3: Guarded Stack/Memory SSA, Inlining, Opt-in HLE)
  ▼
  │ [4. Control-Flow Structurer]
  │   Lowers CFG -> Structured Tree (Block, Loop, If/Else, Br, BrIf, BrTable)
  ▼
  ├──► [5a. JS Backend (M2)]   ──► Monomorphic | 0 functions (new Function)
  └──► [5b. WASM Backend (M4)] ──► Binary WASM modules + Shared WebAssembly.Table
```

### Stage 1: Whole-ROM Static Analysis
- Decodes the immutable 32K ROM once on load, identifying:
  - Direct jump targets (`@imm` immediately preceding a jump, or static `A` propagation through simple moves).
  - Fall-through targets after conditional jumps.
  - Hinted indirect return/dispatch targets (`@retAddr; D=A` patterns pushed to stack).
- Builds basic blocks, dominators, natural loops, and computes **cross-block liveness (`liveIn` / `liveOut`)** for `A` and `D` so block exits flush only live registers.

### Stage 2: Pure Demand-Driven Compilation & 32K Direct Dispatch Table
- Execution begins immediately in the Reference Interpreter on ROM load.
- **32,768-Slot Direct PC Dispatch Table**: Both JS (`blocks: BlockFn[32768]`) and WASM (`WebAssembly.Table({ initial: 32768, element: 'anyfunc' })`) index directly by guest `PC` (`0..32767`) with uncompiled slots pointing to a shared `compileMissStub`. This provides O(1) indirect dispatch with zero hashing and **automatically compiles arbitrary computed jump targets** (such as `Math2.shl` / `Math2.sar` / `2^y` shift ladders) on first runtime hit without any hard-coded ROM patterns.
- Both JS-JIT and WASM-JIT compile **purely on demand** as PCs execute (with live `RAM`/`A`/`D` specialization hints and zero wasted cold/dead-code compilation). `COMPILED_ROM_WORDS / TOTAL_ROM_WORDS` reports active executed-code coverage, while the JIT Code Inspector still analyzes the entire ROM statically and compiles any inspected PC on demand.
- In WASM-JIT, **two-tier hot-working-set consolidation** eliminates cross-instance `call_indirect` overhead without late V8 TurboFan wipes: Tier 1 performs a full primary consolidation on initial quiet/burst or major (`>= 50%`) expansion (capped at `3` full links, `2M`-cycle quiet window); Tier 2 packs smaller late trickles (`>= 16` quiet or `>= 128` burst, or post-cap waves) into compact secondary delta modules without overwriting primary TurboFan-hot table slots.

### Stage 3: Concrete SSA IR & Optimization Passes
**Core SSA IR Operations:**
- `Const16(val)`
- `GetLocal(slot)` / `SetLocal(slot, val)` (for entry/exit `A`, `D`, loop-carried phis)
- `AluOp(op, lhs, rhs)` where `op ∈ { Add, Sub, And, Or, Not, Neg, Inc, Dec, Shl }` (16-bit signed semantics preserved)
- `LoadRam(addr, regionTag, effect)` / `StoreRam(addr, val, regionTag, effect)`:
  - `regionTag ∈ { RAM_CONST, VRAM_CONST, KBD_CONST, DYNAMIC }`
  - `effect ∈ { PURE_RAM, VOLATILE_MMIO }` — **Keyboard (`24576`) and dynamic potentially-MMIO reads are strictly marked `VOLATILE_MMIO` so the optimizer never hoists or eliminates polling loops.**
- `AddCycles(n)` (folded per straight-line segment)
- `Safepoint(pc)` (emitted at loop back-edges and long straight-line bounds)
- `ExitRegion(nextPc, reason)`

**Exact Default Passes (M2):**
1. **SSA Register Promotion**: Promotes `A` and `D` to SSA values inside regions; `@123; D=A; @245` becomes `d1 = 123; a1 = 245` with zero writes to architectural `A` until block exit (and only if `A` is live-out).
2. **Constant Propagation, Associative Re-association & Algebraic Simplification**: Folds `@K`, `D=A`, re-associates `(x + c1) + c2 -> x + (c1 + c2)` (`+`, `&`, `|`), simplifies `A=A+1; A=A+1` -> `a2 = (a0 + 2) << 16 >> 16` and identity ops (`D+0`, `D&0`, `D-D`), and resolves constant-index addresses (`RAM_CONST` / `VRAM_CONST` / `KBD_CONST`).
3. **Doubling-to-Shift Folding**: Collapses `k` consecutive doubling steps (`AD=D+A` / `x + x` chains, common in both inline multiply-by-32/128 chains and dynamic `shl` ladder entries) into native bit-shifts `(d + a) << (k - 1)` while preserving exact `AddCycles(k)`.
4. **Dead Code & Dead Register Elimination**: Eliminates overwritten `A`/`D` assignments and unused computations while preserving side effects (`StoreRam`, `VOLATILE_MMIO` reads, bounds faults, and **exact `AddCycles` counts**).
5. **Inverted-If Unfolding**: Recognizes Hack's `@else; D;JEQ; @then; 0;JMP` / VM-emitted inverted branches and folds them into clean `If/Else` diamonds.

**Advanced Passes (M3):**
6. **Runtime-Guarded Memory / Stack SSA**: When consecutive VM-like `push`/`pop`/`add` patterns operate via `SP` (`RAM[0]`), emits a fast guarded region verifying `sp >= 256 && sp < 2048` (and non-aliasing against static/pointer writes). Inside the guard, temporary stack pushes/pops stay in scalar SSA locals and only commit net SP/memory updates; if the guard fails, it falls back cleanly to exact unoptimized memory accesses.
7. **Generic Value-Specialized Guarded Tracing (`if (ram[r] === entryPc)`)**: When a hot indirect jump computes `PC` from `RAM[r] + const` (covering threaded interpreters and VM return slots), the compiler emits an entry guard checking `ram[r] === entryPc` (with exact unguarded fallback if false). Inside the guarded region, `ram[r]` becomes a known constant—allowing constant propagation, store-to-load forwarding, and small-block inlining to automatically unthread entire sequences into flat loops with exact cycle accounting and **zero hard-coded ROM opcodes**.
8. **Small-Block Inlining & Multi-Entry Region Dispatch**: Inlines short direct jump targets to lengthen traces, and supports entry switches for irreducible/overlapping entry points.

**Opt-In Speculative / HLE Passes (M3+, Disabled by Default):**
- Unguarded threaded-code `NEXT` unthreading (skips runtime `ram[r]` guard checks for benchmark comparison).
- High-Level Emulation (HLE) overrides for known Jack OS routines (`Math.multiply`, `Memory.alloc`, `Screen.drawRectangle`). Clearly labeled as opt-in performance modes that trade cycle-exactness for speed.

### Stage 4: Control-Flow Structuring
- Reduces arbitrary CFGs (including multi-entry loops via Relooper/Stackifier) into a shared structured tree:
  - `Seq`, `Block(label, body)`, `Loop(label, body)`, `If(cond, thenBranch, elseBranch)`, `Br(depth)`, `BrIf(cond, depth)`, `BrTable(index, depths)`.
- Maps 1-to-1 to labeled JavaScript `loopLabel: while (true) { ... }` / `blockLabel: { ... }` blocks **and** WebAssembly `block` / `loop` / `if` / `br` / `br_if` / `br_table` opcodes.

### Stage 5: Thin Backends & Compile Profiles
- **Compile Profile Key**: `(illegalAccessMode, countVramWrites, hardwareAlu, isShared, speculativeGuards, allowHighBitJump, pluginsEnabled)`. Each profile maintains its own compiled cache so toggling settings (e.g., turning off `IGNORE` mode, enabling VRAM write telemetry, or toggling I/O plugins) swaps cleanly without throwing away previously compiled artifacts.
- **Active Paste Isolation**: Normal compiled code assumes no paste is active (zero check on `KBD` reads); while a clipboard paste is queued or streaming (`isPasteActive(views) === true`), execution falls back cleanly to exact single-step `HackInterpreter.runChecked()` so normal runs pay zero paste-queue overhead.
- **Unified `max` / `sync` Compilation**: Because pacing uses the counted in-place safepoint budget inside `serviceSafepoint()`, changing target MHz or toggling unrestricted `max` mode never requires recompiling blocks.
- **Step 1 JS Emitter (`src/compiler/js/`)**: Emits monomorphic `| 0` integer JS functions via `new Function`, orchestrated by a JS dispatcher loop inside the CPU Worker.
- **Step 2 WASM Emitter (`src/compiler/wasm/`, Default Engine):**
  - Zero-dependency internal binary WASM encoder (`wasmEncoder.ts`) emitting validated `.wasm` byte arrays directly in memory (`i32.load16_s`, `i32.store16`, `i32.extend16_s`, `br_table`, multi-value, function imports, direct `call`, and direct `return_call`).
  - Zero-dependency binary-to-WAT disassembler (`wasmDisassembler.ts`) powering the JIT Code Inspector (`ASM + WAT`, `WASM (WAT)`, `.wat` export) and CLI `dump-jit --stage=wat` with optional memory-offset and symbol-label comments.
  - Direct `StructuredRegion` lowering (`wasmEmitter.ts`) into batched multi-region modules using a register-passing `(pc, a, d, budget) -> (tagPc, a, d, remBudget)` ABI and `WASM_SCRATCH_*` shared scratch counters (`0x51000..0x5102F`).
  - `WasmJitRuntime` (`wasmRuntime.ts`) owns a `WebAssembly.Table(32768)` with feature-detected `return_call_indirect` tail-call chaining (automatic `loop { call_indirect }` fallback), guard/PIC specialization, adaptive outer safepoints, paste fallback, and exact-cycle Interpreter tail handoff.
  - Uses **two-tier hot-working-set consolidation** (bounded primary consolidation + non-destructive secondary delta batches) with two-pass **direct intra-module `return_call`** (excluding `PROFILING` targets and refreshing callers cleanly after guard recompilations) to eliminate cross-instance and indirect dispatch overhead without resetting already-TurboFan-hot primary code.
  - Full parity with JS-JIT across `Ignore`, `Warn` (deduplicated Warning Log via optional `env.onWarn` import), `Stop` (exact pre-fault `WasmExitTag.FAULT` with promoted-loop & VRAM flush), and active modular I/O plugins (optional `env.mmioRead`/`env.mmioWrite` imports) — keeping `Ignore` + plugins-off modules free of any imported functions (0% overhead). Falls back to `JS JIT (Wasm fallback)` only if WebAssembly is unavailable.

---

## 6. Video Rendering, Input & Hybrid Debugger/Profiler Architecture

### Off-Thread WebGL2 Display Pipeline
1. **Zero-Overhead VRAM Diffing**: On every `requestAnimationFrame` in the Display Worker (`OffscreenCanvas`), a tight loop compares the 4,096 `Uint32` words of shared VRAM (`0x09000..0x0CFFF`) against a worker-local shadow copy. If identical, GPU upload is skipped completely.
2. **WebGL2 Shader**: Uploads the 16 KB VRAM as a `64 × 256` `R8UI` (or `32 × 256` `R16UI`) integer texture via `texSubImage2D`. The fragment shader unpacks 1-bit LSB-first pixels and applies:
   - Hack default (`#000000` on `#FFFFFF`), Phosphor Green P1 preset (`#4AFF00` on `#202020`, brightness `85%`, contrast `90%`), custom foreground/background colors, **Swap fg/bg**, **Invert RGB**, brightness/contrast.
   - Integer pixel-accurate zoom (defaulting to highest integer scale fitting the viewport, with option to ignore `window.devicePixelRatio`), full-fit zoom, and **Nearest-Neighbor / Bilinear / Bicubic** interpolation.
   - Optional CRT effects (scanlines, subtle phosphor bloom/curvature) in M5.
3. **Three Distinct FPS Metrics + VRAM Telemetry**:
   - **Display Refreshes / s**: `requestAnimationFrame` cadence.
   - **VRAM Scans / s**: shared buffer inspections completed.
   - **Updated Frames / s**: frames where at least one VRAM word changed.
   - **Full Screens / s (`VRAM writes / 8192`)**: available whenever VRAM write telemetry (`TELEMETRY_FLAGS` bit 0) or Interpreter/Profiler mode is active.

### Hybrid Zero-Overhead Debugger, Draggable HUDs & Two-Tier Profiler
- **Pause / Resume / Live Register Monitor**: Uses in-place safepoints (`materializeState -> serviceSafepoint -> reloadState`) and Seqlock snapshots. Editing `A`, `D`, `PC`, or `RAM` while paused updates CPU state cleanly without stale locals overwriting edits on resume.
- **Draggable Translucent HUD Overlays**: Semi-transparent green-on-black floating **CPU State** (`PC`, opcode, disassembled ASM, `D`, `A`, side-effect-free `M`) and **Detailed Status/About** overlays (double-click to close).
- **Active PC Breakpoints**: Setting a breakpoint at `PC` redirects **only the enclosing compiled block** in the dispatch table to the Reference Interpreter; all unrelated blocks continue running at full JIT speed. Clearing the breakpoint restores the compiled table entry instantly.
- **`Run for X cycles` / `Run until cycle X`**: Executes compiled JIT blocks until `remaining <= SAFETY_MARGIN` (e.g., `256` cycles), then transitions cleanly to the Reference Interpreter for the exact final cycles.
- **Single-Step**: Executes in Reference Interpreter mode.
- **Two-Tier Profiler (M5)**:
  - **Tier 1 — Full Interpreter Call-Tree & Memory Profiler**: Planned views for `HOTSPOT`, `CALLS (->)`, `REVERSE (<-)`, and `TREE`; call-trampoline overhead separation (`+CallOvrh`/`-CallOvrh`); improved call/return detection combining stack-frame (`SP`/`LCL`/`ARG`) and return-address-push tracking alongside `.asm` symbol heuristics; `SP` peak + call path; heap allocation/deallocation/fragmentation tracking (`Memory.alloc`/`deAlloc`); uninitialized/out-of-heap access warnings; keyboard polling latency stats; exact halt-cycle capture; and full CSV heatmap export.
  - **Tier 2 — Optional JIT PC-Sampling**: Samples `PC` at safepoints (`TELEMETRY_FLAGS` bit 2) into the shared `Uint32Array(32768)` hit-counter table so heavy ROMs can also be hotspot-profiled at near-full real-time JIT speed.

---

## 7. Deployment (GitHub Pages), Security/CSP & Optional Standalone Path

### GitHub Pages & Cross-Origin Isolation
- GitHub Pages does not allow custom HTTP response headers, which browsers require (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`) to enable `SharedArrayBuffer`.
- **Solution**:
  - **Local dev (`vite.config.ts`)**: Serves native COOP/COEP headers directly.
  - **GitHub Pages (`public/coi-serviceworker.js`)**: Registers a minimal service worker on first load that injects COOP/COEP headers into navigation/worker responses and triggers a single automatic reload if `!window.crossOriginIsolated`.
  - **Fallback**: If the browser blocks service workers, TurboHack detects `!self.crossOriginIsolated` and boots cleanly in non-SAB `postMessage` mode with a subtle status indicator.

### Security & CSP Considerations
- Dynamic JS code generation (`new Function`) and dynamic WASM compilation (`WebAssembly.compile`) require `'unsafe-eval'` / `'wasm-unsafe-eval'` in CSP environments.
- **Input Safety**: All `.hack`, `.asm`, `.vm`, and symbol strings are rendered strictly via `textContent` (never `innerHTML`). ROM loaders enforce the `32,768`-instruction limit and validate syntax with bounded error reporting.

### Optional Standalone App Path
- Because `src/engine/`, `src/compiler/`, and `src/platforms/hack/` have **zero DOM or browser-window dependencies**, TurboHack can be packaged later with zero core refactoring as:
  1. An installable **PWA** (offline service worker cache + Web App Manifest), or
  2. A native desktop binary via **Tauri** (Rust shell serving local assets with native COOP/COEP headers).

---

## 8. Project Structure, Coding Standards & Verification Strategy

### Directory Layout

```text
TurboHack/
├── doc/                          # Public architecture & feature documentation
├── public/
│   ├── .nojekyll                 # Disable Jekyll processing on static hosts
│   ├── coi-serviceworker.js      # COOP/COEP shim for SharedArrayBuffer on static hosts
│   └── favicon.svg
├── src/
│   ├── engine/                   # Reusable runtime, memory layout, workers, pacing, plugins
│   │   ├── memory/               # SharedMemoryLayout, Seqlock, ControlProtocol, WarningLog
│   │   ├── plugins/              # MMIO bus, registry, built-in RTC & RNG plugins
│   │   ├── runtime/              # CPU worker, pacing, halt detector, host clock probe, stats
│   │   └── display/              # DisplayWorker, WebGL2 renderer, CRT shader, FPS metrics
│   ├── compiler/                 # Shared Structured SSA IR & dual backends
│   │   ├── analyzer/             # Whole-ROM CFG, dominators, loop finder, liveness
│   │   ├── ir/                   # SSA IR nodes, lifter, exact & guarded optimization passes
│   │   ├── structurer/           # CFG -> Block/Loop/If/Br tree, static halts, scalar promotion
│   │   ├── js/                   # JS emitter & dispatcher
│   │   └── wasm/                 # Zero-dependency WASM encoder, emitter, disassembler & runtime
│   ├── platforms/
│   │   └── hack/                 # Hack ISA, ALU, Assembler, Ref Interpreter, KBD, built-in demos
│   └── ui/                       # Vanilla TS DOM views, HUDs, Stats drawer, JIT Code Inspector
├── tests/                        # Mirrors src/ layout + 3-way differential fuzzer
│   ├── benchmarks/
│   ├── compiler/
│   ├── engine/
│   ├── platforms/hack/
│   └── ui/
├── benchmarks/                   # Headless CLI MHz benchmark runner (npm run bench)
├── tools/                        # CLI utilities (dumpJit.ts, diagnostic ROM generator)
├── index.html
├── package.json
├── tsconfig.json
└── vite.config.ts
```

### Coding & Repository Standards
- **Version Control**: Commit atomic, well-scoped changes cleanly on `main`.
- **Style & Linting**: Google TypeScript Style Guide enforced via ESLint + Prettier and strict `tsc --noEmit` (`strict: true`, `noUncheckedIndexedAccess: true`).
- **Documentation**: Every source file opens with a short header describing purpose, public API, and a one-line usage example; all public functions/classes carry idiomatic TSDoc comments.

### Verification & Benchmark Harness
1. **Unit Tests (Vitest)**: Mirrors `src/`, covering standard 28-op and hardware-compatible 64-pattern ALU semantics, simultaneous C-instruction `PC -> M -> A/D` ordering edge cases, assembler symbol resolution, Seqlock/epoch memory protocol, each IR optimization pass, control-flow structurer, modular I/O plugins, and binary WASM encoder validity.
2. **Automated Differential Verification**:
   - Curated edge-case ROMs (`A=A+1; JMP`, `AM=M+1; JGT`, invalid `A` with `D=A`, keyboard polling, tight loops, stack/RAM stress).
   - Randomized valid Hack program fuzzer executing across **Reference Interpreter**, **JS-JIT**, and **WASM-JIT** (including mid-loop safepoint pauses and register edits), asserting **bit-exact equality** on `A`, `D`, `PC`, `cycles`, `WARNING_COUNT`, and all `24,577` words of RAM/VRAM.
3. **Built-In Original `.asm` Demo & Benchmark Suite** (committed & selectable in public UI + CI):
   - *ALU Tight Loop* (pure register/jump throughput benchmark)
   - *Screen Wave* (VRAM write + WebGL2 display throughput)
   - *VM-Style Stack/Call Stress* (tests guarded Memory/Stack SSA & indirect returns)
   - *Interactive Keyboard Sketch* (verifies observable MMIO polling, rollover, dead keys & low-power pause/throttling)
   - *Plugin Demo (RTC + RNG)* (verifies modular MMIO plugin reads and 7-segment display rendering)
4. **Headless CLI Benchmarks (`npm run bench` / `npm run bench:isolated`)**: Measures sustained emulated MHz/GHz on Node/V8 across Interpreter, JS-JIT, and WASM-JIT under uniform workloads with optional per-ROM V8 subprocess isolation.

---

## 9. Roadmap

TurboHack's core platform and **M4 WASM Recompiler** are complete (`v0.4.6`): multi-threaded `SharedArrayBuffer` runtime with `postMessage` fallback, WebGL2 anti-moiré display and CRT presets, complete keyboard/paste suite, modular optional I/O plugins (`rtc`, `rng`), Statistics drawer and JIT Code Inspector (with live `.wat` disassembly & export), the optimizing SSA compiler with JS-JIT, and the default zero-dependency WASM-JIT backend (unified pure demand-driven compilation, two-tier hot-module consolidation, direct intra-module `return_call`, and full `Ignore`/`Warn`/`Stop` + I/O plugin parity).

Planned next steps:

- **Further SSA & Loop Optimizations:** Branchless if-conversion (`select`/`cmov`) in hot loops, branch-bias profiling and hot-trace splitting, and intra-region interval/induction analysis.
- **Hybrid Zero-Overhead Debugger:** PC breakpoints (redirecting only the enclosing block to the Interpreter), exact cycle targets (`Run for/until cycle X`), live `A`/`D`/`PC`/`RAM` editing while paused, and symbolic `.asm` disassembly view.
- **Two-Tier Profiler:** Full Interpreter Call-Tree, memory/heap/fragmentation, and KBD latency profiler with CSV heatmap export, plus low-overhead JIT PC-sampling at safepoints.
- **Display & Input Polish:** Optional CRT shader effects (scanlines, subtle phosphor persistence), custom UI keyboard remapping, and optional `.vm` loader/translator.
- **Optional Standalone Packaging:** Installable PWA or Tauri desktop wrapper reusing the DOM-free engine and compiler core.
