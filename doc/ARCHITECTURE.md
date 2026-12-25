# TurboHack — High-Performance Recompiling Hack Emulator Architecture

> **Status:** Authoritative Architecture Blueprint (Pre-Milestone 1 Review)  
> **Target Platform:** Nand2Tetris Hack Computer (`.hack`, `.asm`, optional `.vm` extension)  
> **Primary Runtime:** Browser Web App (GitHub Pages + local Vite dev server), core strictly decoupled for future PWA / Tauri standalone packaging

---

## 1. Overview & Agreed Design Decisions

**TurboHack** is a cycle-exact, high-throughput Nand2Tetris Hack emulator built around a multi-stage **static analysis + dynamic recompilation** pipeline. Instead of interpreting instructions in a loop at peak speed, TurboHack lifts Hack machine code into a **shared Structured SSA Intermediate Representation (IR)**, performs aggressive target-agnostic optimizations (register promotion, constant propagation, algebraic folding, dead-code elimination, loop structuring, and runtime-guarded memory/stack optimizations), and emits **native JavaScript functions (Step 1)** and **WebAssembly bytecode modules (Step 2)** running inside a zero-copy shared-memory multi-worker architecture.

### Locked Architectural Decisions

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
| 10 | **Testing, Fixtures & Roadmap** | Unit tests mirroring `src/`, 3-way differential fuzz/program tests, built-in original `.asm` demo/benchmark ROMs, and `npm run bench` CLI MHz benchmarks. `roms/` and `doc/java/` are `.gitignore`d (local-only fixtures automatically picked up by tests/benchmarks when present). 5 vertical-slice milestones (`M1 -> M2 -> M3 -> M4 -> M5`). |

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
        ANALYZER["Whole-ROM Analyzer & Background SSA Compiler"]
        JIT["JS JIT Dispatcher (M2) / WASM runtime.run() Dispatcher (M4)"]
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

TurboHack strictly follows the Nand2Tetris Hack specification (`CPU.hdl`, Nisan & Schocken):

- **Word & PC Width**: `A`, `D`, and `M` are 16-bit signed two's-complement values (`-32768..32767`). `PC` is 15-bit unsigned (`0..32767`, wrapping modulo `32768`).
- **Simultaneous Clock-Edge C-Instruction Semantics**:
  - **Reference Interpreter (Ordered Update — No `oldA` Needed)**: Evaluates `alu` first (reading `M = RAM[A]` only when `a-bit (bit 12) === 1`, so `D=A` with out-of-bounds `A` does **not** fault), then updates `PC` (using current `A & 0x7FFF`), then writes `M = alu` (`RAM[A]`), and **last** writes `A = alu` and `D = alu`. This natural execution order (matching `HackComputer.java`) matches `CPU.hdl` without needing an `oldA` temporary for `A=A+1; JMP`, `A=D;JMP`, `AD=1;JMP`, or `AM=M+1; JGT` (heavily used in `HacMan_shift3.asm`, `PongTiny1.asm`, `HackBasic10.hack`, and `Hackenstein3d_asmlib.hack`).
  - **SSA Lifter / Compiler**: Captures the pre-update SSA value of `A` for `StoreRam` and `Jump` targets before rebinding `A`'s SSA version.
- **Standard 28-Op ALU + Optional Hardware-Compatible 64-Pattern ALU**:
  - Fast-paths all 28 standard Hack ALU encodings by default; undocumented `c1..c6` bit patterns are controlled by the **Hardware-Compatible ALU** toggle (`CPU_FEATURE_FLAGS` bit 0):
    - **Step 1 (M1 — Interpreter)**: When enabled, undocumented `c1..c6` patterns evaluate the exact 6-bit `(zx, nx, zy, ny, f, no)` `ALU.hdl` truth table; when disabled, they follow `ILLEGAL_ACCESS_MODE` (`ignore`/`warn`/`stop`).
    - **Later Extension (M2+/M4 — Compiler)**: Extend the SSA lifter/compiler to lower all 64 `(zx, nx, zy, ny, f, no)` combinations when enabled (in M2, blocks encountering undocumented ALU opcodes with `HARDWARE_ALU` enabled either lower directly or fall back cleanly to the Reference Interpreter).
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
7. **Generic Value-Specialized Guarded Tracing (`if (ram[r] === entryPc)`)**: When a hot indirect jump computes `PC` from `RAM[r] + const` (covering `R15`-based threaded code like `PongTiny1.asm`, `HackBasic10.hack`, and `Hackenstein3d_asmlib.hack` as well as VM return slots), the compiler emits an entry guard checking `ram[r] === entryPc` (with exact unguarded fallback if false). Inside the guarded region, `ram[r]` becomes a known constant—allowing constant propagation, store-to-load forwarding, and small-block inlining to automatically unthread entire sequences into flat loops with exact cycle accounting and **zero hard-coded ROM opcodes**.
8. **Small-Block Inlining & Multi-Entry Region Dispatch**: Inlines short direct jump targets to lengthen traces, and supports entry switches for irreducible/overlapping entry points.

**Opt-In Speculative / HLE Passes (M3+, Disabled by Default):**
- Unguarded threaded-code `NEXT` unthreading (skips runtime `ram[r]` guard checks for benchmark comparison).
- High-Level Emulation (HLE) overrides for known Jack OS routines (`Math.multiply`, `Memory.alloc`, `Screen.drawRectangle`). Clearly labeled as opt-in performance modes that trade cycle-exactness for speed.

### Stage 4: Control-Flow Structuring
- Reduces arbitrary CFGs (including multi-entry loops via Relooper/Stackifier) into a shared structured tree:
  - `Seq`, `Block(label, body)`, `Loop(label, body)`, `If(cond, thenBranch, elseBranch)`, `Br(depth)`, `BrIf(cond, depth)`, `BrTable(index, depths)`.
- Maps 1-to-1 to labeled JavaScript `loopLabel: while (true) { ... }` / `blockLabel: { ... }` blocks **and** WebAssembly `block` / `loop` / `if` / `br` / `br_if` / `br_table` opcodes.

### Stage 5: Thin Backends & Compile Profiles
- **Compile Profile Key**: `(illegalAccessMode, countVramWrites, hardwareAlu, isShared, speculativeGuards, allowHighBitJump)`. Each profile maintains its own compiled cache so toggling settings (e.g., turning off `IGNORE` mode or enabling VRAM write telemetry) swaps cleanly without throwing away previously compiled artifacts.
- **Active Paste Isolation**: Normal compiled code assumes no paste is active (zero check on `KBD` reads); while a clipboard paste is queued or streaming (`isPasteActive(views) === true`), execution falls back cleanly to exact single-step `HackInterpreter.runChecked()` so normal runs pay zero paste-queue overhead.
- **Unified `max` / `sync` Compilation**: Because pacing uses the counted in-place safepoint budget inside `serviceSafepoint()`, changing target MHz or toggling unrestricted `max` mode never requires recompiling blocks.
- **Step 1 JS Emitter (M2)**: Emits monomorphic `| 0` integer JS functions via `new Function`, orchestrated by a JS dispatcher loop inside the CPU Worker.
- **Step 2 WASM Emitter (M4)**:
  - Zero-dependency internal binary WASM encoder (~400 LOC) emitting validated `.wasm` byte arrays directly in memory.
  - **WASM-Resident Dispatcher (`runtime.run()`)**: Keeps block-to-block dispatch (`WebAssembly.Table(32768)`), safepoint checks (`i32.atomic.load`), and pause/throttle sleeps (`memory.atomic.wait32`) **100% inside WASM** without crossing the JS/WASM boundary except on compilation misses (handled by a synchronous imported JS installer helper).
  - Feature-detects Wasm Tail Calls (`return_call_indirect`) at startup with automatic flat-loop `call_indirect` fallback.
  - Supports tiered batched WASM module compilation (avoiding per-block `WebAssembly.Instance` overhead) plus an optional whole-ROM linked module for benchmarking.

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
  - **Tier 1 — Full Interpreter Call-Tree & Memory Profiler**: Ports and upgrades all analytics from `doc/java/Profiler.java`: `HOTSPOT`, `CALLS (->)`, `REVERSE (<-)`, and `TREE` views; call-trampoline overhead separation (`+CallOvrh`/`-CallOvrh`); improved call/return detection combining stack-frame (`SP`/`LCL`/`ARG`) and return-address-push tracking alongside `.asm` symbol heuristics; `SP` peak + call path; heap allocation/deallocation/fragmentation tracking (`Memory.alloc`/`deAlloc`); uninitialized/out-of-heap access warnings; keyboard polling latency stats; and full CSV heatmap export (fixing the Java prototype's paste double-pop, `maxTopOfHeap` display, and 2-row RAM heatmap truncation bugs).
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

### Planned Directory Layout

```text
TurboHack/
├── doc/                          # Architecture, design notes, feature specs
├── public/
│   └── coi-serviceworker.js      # COOP/COEP shim for GitHub Pages
├── src/
│   ├── engine/                   # Reusable runtime, memory layout, workers, pacing, Seqlock
│   │   ├── memory/               # SharedMemoryLayout, Seqlock, ControlProtocol, Fallbacks
│   │   ├── runtime/              # Worker orchestration, pacing controller, safepoint host
│   │   └── display/              # DisplayWorker, WebGL2 renderer, CRT shader, FPS metrics
│   ├── compiler/                 # Shared Structured SSA IR & dual backends
│   │   ├── analyzer/             # Whole-ROM CFG, dominators, loop finder, liveness
│   │   ├── ir/                   # SSA IR nodes, lifter, exact & guarded optimization passes
│   │   ├── structurer/           # CFG -> Block/Loop/If/Br structured tree lowering
│   │   ├── js/                   # Step 1 JS emitter & dispatcher
│   │   └── wasm/                 # Step 2 binary WASM encoder, emitter & WASM dispatcher
│   ├── platforms/
│   │   └── hack/                 # Hack ISA, ALU, Assembler, Ref Interpreter, KBD, Demos, .vm
│   └── ui/                       # Vanilla TS DOM views, status overlay, debugger, profiler
├── tests/                        # Mirrors src/ layout + differential fuzzer
│   ├── engine/
│   ├── compiler/
│   └── platforms/hack/
├── benchmarks/                   # Headless CLI MHz benchmark runner (npm run bench)
├── index.html
├── package.json
├── tsconfig.json
└── vite.config.ts
```

### Repository Hygiene & Local Fixtures
- **Git & Licensing Boundary**: Before initializing Git at M1, `.gitignore` excludes `roms/` (contains third-party/copyrighted Nand2Tetris `Pong.asm` and local test ROMs) and `doc/java/` (contains Oracle GPLv2 copyright header in `ScreenPreviewPanel.java`). Only original TurboHack source code and original built-in `.asm` demo/benchmark ROMs are committed and bundled to GitHub Pages.

### Coding & Repository Standards
- **Version Control**: Initialize Git at Milestone 1 start; commit atomic, milestone-scoped changes cleanly.
- **Style & Linting**: Google TypeScript Style Guide enforced via ESLint + Prettier and strict `tsc --noEmit` (`strict: true`, `noUncheckedIndexedAccess: true`).
- **Documentation**: Every source file opens with a short header describing purpose, public API, and a one-line usage example; all public functions/classes carry idiomatic TSDoc comments.

### Verification & Benchmark Harness
1. **Unit Tests (Vitest)**: Mirrors `src/`, covering standard 28-op and hardware-compatible 64-pattern ALU semantics, simultaneous C-instruction `PC -> M -> A/D` ordering edge cases, assembler symbol resolution, Seqlock/epoch memory protocol, each IR optimization pass, control-flow structurer, and binary WASM encoder validity.
2. **Automated Differential Verification**:
   - Curated edge-case ROMs (`A=A+1; JMP`, `AM=M+1; JGT`, invalid `A` with `D=A`, keyboard polling, tight loops, stack/RAM stress).
   - Randomized valid Hack program fuzzer executing across **Reference Interpreter**, **JS-JIT**, and **WASM-JIT** (including mid-loop safepoint pauses and register edits), asserting **bit-exact equality** on `A`, `D`, `PC`, `cycles`, `WARNING_COUNT`, and all `24,577` words of RAM/VRAM.
3. **Built-In Original `.asm` Demo & Benchmark Suite** (committed & selectable in public UI + CI):
   - *ALU Tight Loop* (pure register/jump throughput benchmark)
   - *Screen Fill & Animation* (VRAM write + WebGL2 display throughput)
   - *VM-Style Stack/Call Stress* (tests guarded Memory/Stack SSA & indirect returns)
   - *Interactive Keyboard Sketch* (verifies observable MMIO polling, rollover, dead keys & low-power pause/throttling)
4. **Local Real-World ROM Fixture Suite (`roms/`, optional local auto-discovery)**: Whenever `roms/*.{asm,hack}` exist locally (`Pong.asm`, `PiEuler.asm`, `HacMan_shift3.asm`, `PongTiny1.asm`, `HackBasic10.hack`, `Hackenstein3d_asmlib.hack`), Vitest differential tests and `npm run bench` automatically include them to verify shift ladders, threaded `R15` dispatch, set-on-jump idioms, and real-world MHz throughput.
5. **Headless CLI Benchmarks (`npm run bench`)**: Measures sustained emulated MHz/GHz on Node/V8 across Interpreter, JS-JIT, and WASM-JIT under uniform workloads.

---

## 9. Step-by-Step Roadmap & Open Items

> **Current Status (`v0.3.46`):** **M1**, **M2/M2+**, **M3 Core (M3a/M3b/M3c)**, **P0** (compiler soundness & safety), **P1 (#4 runtime-guided intervals, #5 profile-guided indirect-jump specialization / PIC)**, **P2 (#7, #6, #8, #8b)** (`IGNORE` OOB write parity & `--isolated` benchmarks, loop-invariant guard hoisting, branch-implied constant propagation & cross-block join, and recursive multi-block nested `Loop` & post-dominator structuring eliminating all `DispatchLoop` fallbacks across `roms/*`), **`P3 #9 (#9a + #9b + #9c)`** (`v0.3.13` read-only/DSE-unblocking & 3-pointer guarding + live overlap validation; `v0.3.14` VRAM `[16384..24576)` pointer guarding up to 4 cursors without `Disjoint`, stack-vs-VRAM non-aliasing, & bulk VRAM write counting; `v0.3.22` target-agnostic compile-time static fast-halt for zero-exit constant-state `while(true){}` loops & 1-instruction `0;JMP` self-jumps), **`P3 #10 (#10a + #10b)`** (`v0.3.16` layout-agnostic `RegEq(A)` entry-register specialization + guarded-loop/DSE profitability gate; `v0.3.38`–`v0.3.39` static `entryConstD`, per-jump-cell `dominantIndirectExitDByRamAddr`, and runtime `liveD` `RegEq(D)` specialization in `M3b` & `M3c` with sticky per-PC demotion), **`P3 #11`** (`v0.3.40` targeted caller-side inlining: nested single-entry single-exit diamond merges, direct shared tiny indirect-exit stub re-inlining, bounded loop-region helper/post-loop epilogue inlining with loop-body pointer discovery, and `1 <= trips <= 8` constant-trip 1-block self-loop unrolling with return-tail continuation boundary), **`P4 #12`** (`v0.3.41` target-agnostic inter-block memory optimization: dominator-aware pure-RAM load forwarding & redundant-store elimination, backward inter-block DSE, cold-branch store sinking, and cross-block SSA hardening across `optimizer.ts`/`jsEmitter.ts`), **`P4 #13` (Proposal C)** (`v0.3.20` bit-exact loop store promotion & guarded repeated-load caching), `v0.3.5` peak-frequency UI telemetry, `v0.3.8` generic Halt Detection, `v0.3.9` Smart Keyboard-Idle Sleep, `v0.3.11` bounded multi-bucket `HaltDetector` backoff, `v0.3.15` 3-mode split Reset with preloaded RAM preservation, `v0.3.18`–`v0.3.19` unified color presets dropdown + refined Sirius 1 P39 + linear-light sRGB overdrive bloom math, `v0.3.21` unified dark-slate HUD chrome with `#4cc2ff` accent, `v0.3.29`–`v0.3.37` (Auto-Run, bounded 64-site Warning Log, direct 64-pattern Hardware ALU lowering, stabilized status bar, `Stretch (Fill)` + `UI Theme`, and canvas-composited palette-aware frequency overlay), and **`v0.3.42`** (taken high-bit `A > 32767` jump checking in `Warn`/`Stop` via `CheckJumpTarget`, opt-in `ALLOW_HIGH_BIT_JUMP`, and `TestDiagnostics.hack` key `6`) are shipped and verified.
> **Per-Step Regression Gate:** Every remaining step below is implemented and committed **one at a time**, requiring: (1) 100% pass on `npm test` (unit + bit-/cycle-exact differential suite across all built-in & local `roms/*`), `typecheck`, `lint`, and `format:check`; (2) apples-to-apples benchmark comparison (`npm run bench` + isolated targeted benchmarks) against the immediately preceding version with zero unaddressed regressions on real ROMs; and (3) version bump + doc update + post-commit `npm run build`.

| Milestone / Phase | Status | Scope & Deliverables | Exit Verification Criteria |
|---|---|---|---|
| **M1: Core, Web UI & Baseline** | Done (`v0.1.x`) | Git init (`.gitignore` for `roms/` & `doc/java/`), Vite/TS/Vitest/ESLint setup, `SharedMemoryLayout` (+ SPSC paste ring), `coi-serviceworker` + non-SAB fallback, Hack ISA/ALU, `.hack`/`.asm` parser & assembler, exact Reference Interpreter (ordered `PC -> M -> A/D` update, optional hardware-compatible 64-pattern ALU), CPU & Display Workers (WebGL2 16 KB VRAM), rollover-stack + dead-key KBD + SPSC paste, built-in original `.asm` demos, status bar + overlays + fullscreen + speed/color presets, CLI benchmark baseline. | Verified (`npm test`, `lint`, `typecheck`, `bench`). |
| **M2 / M2+: Shared SSA IR & Step 1 JS Recompiler** | Done (`v0.2.x`) | Whole-ROM static analyzer (CFG, loops, bit-level liveness), 32K direct PC dispatch table + dynamic entry compilation, incremental hotspot + background scheduler, Shared Structured SSA IR, exact optimizer passes (Phase A & B: copy/const/algebraic/CSE/doubling-to-shift/re-association/DCE/lazy flush/inverted-if/optional 64-pattern ALU IR lowering), control-flow structurer, Step 1 JS emitter, compile profiles, in-place safepoints, Web UI JIT Code Inspector & CLI `dump-jit`. | Verified (`JS-JIT === Interpreter` across built-ins, fuzzer, and all 15 local ROMs). |
| **M3 Core + P0 + P1 + P2 (#7, #6, #8, #8b) + Halt & KBD-Idle + P3 #9** | Done (`v0.3.0`–`v0.3.14`) | M3a unguarded indirect loop closing, M3b static `GuardEq` threaded tracing, M3c layout-agnostic guarded pointer SSA + symmetric `Disjoint` checks; **P0 (`v0.3.1`)**: atomic `runGuardedPointerSsaPass` staging, pairwise `Disjoint` for `>2` pointers, `JsJitRuntime` compile-error fallback; **P1 #4 (`v0.3.2`)**: runtime-guided per-pointer safe interval selection (`liveRam`) + adaptive `GUARD_FALLBACK` recompilation; **P1 #5 (`v0.3.3`)**: profile-guided indirect-jump specialization (generalized `GuardEq` + loop-closing 3-way `PicSwitch`/`SwitchPc`, direct miss-extension, rare-blip exponential backoff, phase-shift merging, megamorphic bailout); **P2 #7 (`v0.3.4`)**: `IGNORE` + `countVramWrites` OOB write parity (`interpreter.ts`), dynamic `computeExactSafetyMargin()`, and `bench:isolated` per-ROM V8 subprocess isolation; **`v0.3.5`**: peak-frequency telemetry & Settings UI guard-toggle cleanup; **P2 #6 (`v0.3.6`)**: `GetGuardBase` no-op store elimination (`ram[0] = __g0`) + constant-RAM redundant store pruning + optimistic back-edge dataflow (`areGuardsLoopInvariant()`) hoisting `Range`/`Disjoint`/`Eq` guards outside `L0: for (;;)` and `DispatchLoop`; **`v0.3.7`**: skip guarding non-pure-RAM pointers when `liveRam` is known OOB/KBD, re-emit with silent `return 0` once guard retries exhaust, and add `HackBasic.asm#print` active printing benchmark; **`v0.3.8`**: `HaltDetector` + side-effect-free `probeHaltLoop`, `ActualRunState.HALTED` 0% idle parking, Settings `opt-detect-halt` toggle (ON by default); **`v0.3.9`**: `probeLoopState` KBD-read counting (`kbdReads > 0` → `kbd_idle`), `ActualRunState.WAITING_KBD` (`6`) + `CpuFeatureFlag.SMART_KBD_IDLE` (ON by default, `#opt-smart-kbd-idle`), 0% CPU wait-for-press/release sleep (`clockMeter` paused, status `"waiting for key"`) with `< 0.1 ms` Dekker-guarded key/paste wakeup across `Chess.asm`, `HackBasic.asm`, `Hackenstein3d`, while preserving PRNG/VRAM loops (`Life-128`, `HacMan`); **P2 #8 (`v0.3.10`)**: `runCrossBlockConstPropPass()` + exact 16-bit two's-complement affine `deriveImpliedZeroFacts()` propagating branch-implied zero facts (`JEQ`/`JNE`) and intersecting identical constant `A`/`D` values across diamond merges (with ground-truth `exitA`/`exitD` fallback & immediately chained `runConstantAndAlgebraicPass`), collapsing indirect pointer guards across `Float316.gt`/`RT$IFN$RELATIVE` (+4.7% to +19.5% across real ROMs); **`v0.3.11`**: bounded `HALT_MAX_FAILED_BUCKETS` (`32`) `failedPcBuckets` backoff in `HaltDetector` preventing redundant near-PC re-probes when bouncing across multiple active PC buckets (`HacMan.asm` steady-state probes halved with ~0.0% overhead); **P2 #8b (`v0.3.12`)**: `tryStructureReducible()` (dominators, reducibility check, natural-loop nesting tree, per-scope super-DAG `ipdom` + zero-bypass early-exit merges, pure acyclic exit-tail absorption, & `loopTailLabel`-exact `jsEmitter` `continue`), eliminating all `42` `DispatchLoop` fallbacks → `0 / 59,335` across all 20 built-in & local ROMs (`PiEuler` `+9.0%`, `HacMan_shift3` `+7.4%`, `Raytracer_max` `+5.1%`); **P3 #9a (`v0.3.13`)**: `MAX_GUARDED_PURE_PTRS = 3`, `loadCount` & `unblocksDse` read-only pointer guarding in `discoverBasePointers()`, and compile-time `liveRam` Range + pairwise `Disjoint` conflict pruning via `findConflictingPointerAddr()` (`PongEndless` `+10.3%`, `HackBasic` peak `+9.4%`, `Raytracer_max` `+2.0%`); **P3 #9b (`v0.3.14`)**: `GuardedPointerKind = 'PURE_RAM' | 'VRAM'` guarding up to 4 VRAM `[16384..24576)` cursors via `vramGuardSafe` with zero pairwise `Disjoint` checks, preserving pure-RAM forwarding and dead constant-RAM store elimination across VRAM writes (`guardedPointerSsa.ts`, `optimizer.ts`), eliding `& 0xffff` and `WARN`/`STOP` checks, and coalescing bulk `state[4]` VRAM writes in `jsEmitter.ts` (`HackBasic.asm#print` `+18.1%` to `5176 MHz`, `Life-128` `1849 MHz`, `PongEndless` `5323 MHz`). | Verified (25 test files / 147 tests + full 21-target `bench:isolated` zero regression). |
| **M3+ / P3: Static Fast-Halt, Register Spec & Inlining** | **Done (`v0.3.40`)** | **P3 #9c (Done, `v0.3.22`) — Compile-Time Static Fast-Halt (JS-JIT & M4 WASM):** Target-agnostic `markStaticHalts()` pass (`src/compiler/structurer/staticHalt.ts`) annotates provable zero-exit constant-state `while(true){}` loops (`Loop.staticHalt`), fused `@HALT; (HALT) 0;JMP` exits (`Exit.staticHalt`), and standalone 1-instruction `0;JMP` self-jumps (`Exit.selfHaltPc`) on `StructuredRegion`, emitting a `StateIndex.FAST_HALT_ENABLED` (`state[8]`)-gated 1-pass `BlockExitCode.SUSPECT_HALT` (`6`) exit confirmed via `probeHaltLoop()` — capturing the exact 1st-pass halt cycle with zero instructions added to normal blocks and 100% parity in differential/exact-budget runs (dynamic halts like `while (flag == 0) {}` still fall back to `HaltDetector`).<br>**P3 #10a (Done, `v0.3.16`, Proposals A + B) — Layout-Agnostic `RegEq(A)` Entry-Register Specialization & Guarded-Loop/DSE Profitability Gate:** Computes unanimous static `entryConstA` and dominant constant-`A` indirect-exit values (`dominantIndirectExitA`), emits loop-hoistable `RegEq(A)` guards with back-edge preservation verification (`checkBackEdgePreservesRegConst()`) and safe fallback demotion on `GUARD_FALLBACK` (`allowRegEq: false`), unlocking Stack SSA & direct exit resolution on `A=0;JMP` / `AM=M-1` patterns (`Raytracer_max.asm`, `HacMan_shift3.asm`, `Hackenstein3d_asmlib.hack`, etc.); widens `isGuardedPointerSsaWorthwhile()` to accept guarded loops and `>= 15%` post-DSE reductions.<br>**P3 #10b (Done, `v0.3.38`–`v0.3.39`) — Entry Register `D` Specialization:** Computes unanimous signed-16 `entryConstD` and layout-agnostic per-jump-cell `dominantIndirectExitDByRamAddr` (`>= 80%` per jump-source RAM cell, eliminating cross-cell dilution on `Hackenstein3d`/`HackBasic10` and false positives on `StarHack`/`Calculator`) in `staticAnalyzer.ts`, classifies entry `D` usage (`classifyEntryDUse()`: `'none' | 'addr' | 'indirect' | 'branch' | 'data'`), specializes `RegEq(D)` in both `M3b` threaded `GuardEq` regions (matching `entryRamInfo.ramAddr`) and `M3c` regions (plus runtime `liveD` hints for `'indirect'` uses only), checks back-edge preservation for loop hoisting, and permanently demotes `RegEq(A)`/`RegEq(D)` independently via `disabledRegEqMask` on `GUARD_FALLBACK`.<br>**P3 #11 (Done, `v0.3.40`) — Targeted Caller-Side Inlining:** (1) `expandAcyclicPlan()` admits nested single-entry single-exit forward diamond merges (`isProperDiamondMerge()`) preserving `0` `DispatchLoop` fallbacks across all 26 local ROMs; (2) `isSmallIndirectHelperBlock()` re-inlines direct, shared (`>= 2` preds), tiny (`2..12`-instr) indirect-exit stubs inside acyclic callers without bloating `CALL`/`RETURN` trampolines; (3) bounded loop-region helper & post-loop exit epilogue inlining (`<= 2` hops / `<= 6` blocks / `<= 48` instrs) with loop-body-only pointer discovery (`guardedPointerSsa.ts`) and clean `allowLoopContinuations: false` fallback for non-hoisted guards or `DispatchLoop`s; and (4) `analyzeConstantTripSelfLoop()` unrolls tiny constant-trip 1-block self-loops (`1 <= trips <= 8`, e.g., `RT$$LOCALS$LOOP`) straight-line into callers, continuing past `fallthroughPc` only into tiny indirect-return tails to preserve `SP > LCL` disjointness in Jack function bodies. | Verified (`30/30` test files, `214/214` tests, `0` `DispatchLoop`s across all 26 local ROMs, full `bench:isolated` + A/B wins with zero regressions). |
| **M3+ / P4: Cross-Block DSE, Bit-Exact Loop Store Promotion & Advanced Profiling** | **In Progress (`#12` & `#13` Done)** | **P4 #12 (Done, `v0.3.41`) — Inter-Block Dead-Store Elimination, Store Sinking & Dominator-Tree Guarded Load Forwarding:** Target-agnostic alias-aware memory pass (`src/compiler/ir/interBlockMemory.ts`) with full cross-block SSA hardening in `optimizer.ts` (cross-block alias rewriting & live-use preservation) and `jsEmitter.ts` (`crossBlockVals` materialization + `DispatchLoop` hoisting): (1) dominator-aware forward pure-RAM (`ConstRam` `< 16384` & `pureRamGuardSafe` `GuardedPtr`) value forwarding and redundant-store elimination with lexical loop-scope safety; (2) backward CFG intersection DSE stopping at external exits, back-edge `Safepoint`s, `STOP`-mode faults, and unguarded dynamic loads; (3) cold-branch store sinking into single-predecessor live exit branches — strictly preserving `KBD` (`24576`), `VRAM` (`16384..24575`), and exact cycle/fault parity.<br>**P4 #13 (Done, `v0.3.20`, Proposal C) — Bit-Exact Loop Store Promotion & Guarded Repeated-Load Caching:** (1) Deduplicates repeated `pureRamGuardSafe`/`vramGuardSafe` loads and elides redundant `pureRamGuardSafe` stores within blocks in `runConstRamForwardingPass()` (never eliding `vramGuardSafe` stores or caching unguarded dynamic loads); (2) target-agnostic `promoteLoopScalars()` (`src/compiler/structurer/loopScalarPromotion.ts`) promotes non-aliasing loop-invariant pure-RAM slots (`ConstRam` `< 16384` and hoisted `GuardedOffset` `GetGuardBase(r) + off` `< 16384`, including read-only invariants in continuing branches of `while (cond) { body } else { exit }` loops) to loop-scoped `GetPromoted`/`SetPromoted` scalar locals with exact `activeLoopDepths`-scoped flushes on loop exits, `Break`, outer `Br`, `Safepoint` yields, and `STOP`-mode faults (100% bit- and cycle-exact RAM parity; accelerates both JS-JIT and M4 WASM-JIT).<br>**P4 #13b (Next) — Generic Branchless If-Conversion Inside Hot Loops:** Lower tiny, side-effect-free register-only `if/else` diamonds with constant cycle deltas inside promoted loops into branchless arithmetic / WASM `select` (`cmov`), eliminating bit-loop branch mispredictions across `mul`/`div`/`shl`/`Float`/`Screen` with 100% bit- and cycle-exactness.<br>**P4 #14 — Branch-Bias Profiling, Hot-Branch Medium Indirect-Exit Tail Duplication, Runtime Entry-`D` Profiling & Hot-Trace Splitting:** Sample branch taken/not-taken counts on hot multi-branch regions (`HacMan` `17452`, `Raytracer_max` `5669`); leave `< 1–5%` cold branches as out-of-line exits so the 256-instr inline budget concentrates on the hot trace. Benchmark-gated **hot-branch medium indirect-exit stub tail duplication** (`13..48` instrs, e.g., VM `CALL`/`RETURN` trampolines on hot branches only — avoiding cold bloat while letting `P4 #12` fuse caller pushes with `RETURN`). Also optionally add threshold-free **runtime entry-`D` profiling (Option 2)** on hot `M3b`/guarded regions (e.g., 64 live entry samples requiring `>= 90%` monomorphic `D`) so hot regions can specialize `D` even when static exit counts are mixed or `D` is computed dynamically.<br>**P4 #15 — Intra-Region e-SSA Interval/Induction Analysis & Invariant Global Guards:** Perform intra-region e-SSA `[lo..hi]` value-range propagation across `<`/`<=`/`>`/`>=` branch edges and affine induction-variable bounds (`i = lo..hi` step `k`) to prove `noWrap16` inside tight integer loops (high payoff for M4 WASM), fold redundant comparisons, and elide checks on statically bounded loop counters (keeping hoisted runtime guards for dynamic RAM pointers); also guard rarely-changed global flags/base pointers when pruning a hot branch or proving loop non-aliasing.<br>**P4 #16 — Optional Runtime Carry-Overs & Narrow Exact-Cycle Idiom Recognizers:** ~~Background compile throttling in `MAX` speed mode~~ (**Retired in `v0.4.2`**: both JS-JIT and WASM-JIT now compile purely on demand with zero background compilation); evaluate whether multi-entry region dispatch is still worthwhile; optional **Proposal D** (**narrow idiom-specific special case**, *not* a general compiler pass): 16-bit rotate-left ladder collapsing matching unrolled `asmlib`-style right-shift chains with exact SWAR popcount cycle accounting, plus optional exact-cycle closed-form iterative `mul`/`div` loop recognizers (with exact temp-RAM side-effect & cycle-formula synthesis) — kept optional unless later profiling justifies the special-case complexity. | Each sub-step verified & benchmarked individually; keep only measurable wins without hurting compile time or steady-state MHz. |
| **M4: Step 2 WASM Recompiler** | **Stage 1 Done (`v0.4.2`)** | **Stage 1 (Done, `v0.4.0`–`v0.4.2`):** Zero-dependency binary WASM encoder (`src/compiler/wasm/wasmEncoder.ts`), `StructuredRegion` → WASM emitter (`src/compiler/wasm/wasmEmitter.ts`), unified pure demand-driven compilation (shared with JS-JIT in `v0.4.2`) with two-tier hot-working-set consolidation (`relinkHotRegions()` bounded at 3 full primary links on `>= 50%` growth / `2M`-cycle quiet + non-destructive delta-batch modules for smaller late trickles and post-cap waves, preventing late V8 TurboFan wipes), `WebAssembly.Table(32768)` + `return_call_indirect` tail-call chaining (with automatic `loop { call_indirect }` fallback), zero-copy shared & unshared `WebAssembly.Memory`, `WASM_SCRATCH_*` counters, `Ignore`-mode parity (`Hardware ALU`, `countVramWrites`, static fast-halt, adaptive safepoints, paste fallback, guard/PIC specialization), `Wasm JIT (Experimental)` Settings selector with automatic `JS JIT (Wasm fallback)` on `Warn`/`Stop` or active I/O plugins, 3-way differential tests (`WASM-JIT === JS-JIT === Interpreter`), and side-by-side `Interp \| JS-JIT \| WASM-JIT \| WASM/JS` CLI benchmarks (`--engine=all\|js\|wasm`).<br>**Stage 2 (Open):** Full `Warn`/`Stop` parity, active MMIO plugin dispatch inside WASM, and JIT Inspector WAT/bytecode view. | Stage 1 verified (`wasmEncoder`, `wasmRuntime`, 3-way `differential.test.ts` across all built-in & local `roms/*`, `bench:isolated`). |
| **M5: Full Debugger, Two-Tier Profiler & GH Pages CI** | Open | **M5.1 Hybrid Zero-Overhead Debugger:** PC breakpoints (redirecting only the enclosing block to Interpreter), exact `Run for/until cycle X`, single-step UI controls, live `A`/`D`/`PC`/`RAM` editing while paused, symbolic `.asm` disassembler/code view with active PC highlight.<br>**M5.2 Two-Tier Profiler:** Tier 1 full Interpreter Profiler (Call-Tree / `HOTSPOT` / `CALLS` / `REVERSE` / `TREE`, trampoline overhead separation, `SP` peak + call path, heap alloc/deAlloc/fragmentation & OOB/uninit warnings, KBD latency, **100% exact halt-cycle capture across all static/indirect/dynamic halts via per-jump `(A, D, cycle)` tracking**, CSV export, paste support) + Tier 2 low-overhead JIT PC-Sampling at safepoints (`TELEMETRY_FLAGS` bit 2).<br>**M5.3 Display, Input & Format Enhancements:** Optional CRT shader effects (scanlines, subtle phosphor bloom/curvature, and **opt-in long-persistence P39 phosphor decay trail / frame blending**), custom UI keyboard remapping (`HackKeyboardController.setCustomMapping()`), optional `.vm` loader/translator & reserved plugin IRQ demo.<br>**M5.4 GitHub Pages CI & Optional Standalone Packaging:** `.github/workflows/` CI (lint, typecheck, test, build) + automated GitHub Pages deployment with `coi-serviceworker.js` verified live (plus optional privacy-friendly visitor counter / PWA or Tauri packaging).<br>**Optional Post-M5 Extension:** Whole-ROM interprocedural static value / pointer-range analysis if runtime profiling shows remaining hoisted guard checks worth eliminating statically. | Full test/lint/typecheck/differential suite passes; GitHub Pages build verified with COOP/COEP service worker active and all Debugger/Profiler features functional. |

### Optional Future Considerations (Evaluated from `pm100/hackem`)

> Non-binding, opt-in feature candidates evaluated against [`pm100/hackem`](https://github.com/pm100/hackem) (`3644d00`). All items must keep **zero runtime overhead** in default `MAX` speed mode and preserve strict Hack hardware parity unless explicitly enabled.

1. **`.hx` / `.hackem` Binary Format (ROM + Preloaded RAM Setup & Optional Halt Address):** Multi-section hex format (`hackem v1.0 <halt_addr_hex>`, `ROM@<hex>`, `RAM@<hex>`) allowing C/high-level Hack toolchains (e.g., `hack_cc`) to preload initialized `.data`/`.rodata` RAM tables (strings, font bitmaps, static globals) without bloating the 32K ROM. Core `InitialRamSegment` snapshot restoration is now built in (`v0.3.15`) so all 3 reset modes (`Clear`, `Keep`, `Random`) always re-apply preloaded RAM segments cleanly across free-RAM policies (and zero-clear unreferenced ROM/RAM words before loading to prevent stale state).
2. **Opt-In Virtual Console / Serial Output Port (`RAM[0x7FFF]` / `32767`):** Disabled by default to preserve strict `0..24576` Hack hardware bounds and `WARN`/`STOP` semantics. When enabled via a compile-profile MMIO hook, writes to `0x7FFF` push bytes into a lock-free SPSC ring buffer in shared memory, drained and line-buffered per frame in the UI without interrupting CPU execution — with zero overhead on `pureRamGuardSafe` (`< 16384`) or `vramGuardSafe` (`16384..24575`) accesses.
3. **Memory Watchpoints (Read / Write / Read-Write):** Extend M5's hybrid debugger beyond PC breakpoints to support address watchpoints (`r` / `w` / `rw`). Compiled regions with zero active watchpoints incur zero runtime overhead; when active, redirect only offending accesses (or the enclosing block) to the exact Interpreter check.
4. **External Debug Symbol & Source-Map Database (`.pdb.json`):** Optional JSON symbol table (`Func` / `Var` / `Label` metadata) plus ROM-address `source_map` (using binary-search floor lookup `whereAreWe(pc)`) to give `.hack`/`.hx` binaries symbolic disassembly, address resolution, and C/Jack/VM/ASM source-line mapping in M5.
5. **Interactive Debugger Console (REPL) & Address Expression Evaluator:** Optional M5 command console (`g`, `ni`/`si`, `b`/`lbp`/`dbp`, `w`/`lwp`/`dwp`, `dis`, `mem`, `p [-i|-s]`, `wm`, `reg`, `lsy [filter]`, `expr`) with unified address parsing (decimal, `0x`/`$` hex, symbol names) and `=expr` evaluation supporting register variables (`.pc`, `.a`, `.d`) and bounds-checked pointer dereferencing (`@(addr)`), plus `localStorage` command history and `Ctrl-R` reverse search.
6. **Dual RAM Hex Viewers (`Data 1` / `Data 2`) & Click-to-Toggle Disassembly Gutter:** Two independent hex memory panes (e.g., Stack + Heap simultaneously) with unsigned and signed 16-bit hover tooltips, PC-centered disassembly with click-to-toggle breakpoint gutter, and automatic suspension of heavy debugger DOM updates while running at `MAX` speed.
