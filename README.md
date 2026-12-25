# TurboHack

High-performance recompiling [Nand2Tetris](https://www.nand2tetris.org/) Hack emulator for the web, built with zero third-party runtime dependencies.

**[Launch TurboHack](https://axelkern.github.io/TurboHack/)** — runs directly in modern browsers with no installation.

- **Live App:** [https://axelkern.github.io/TurboHack/](https://axelkern.github.io/TurboHack/)
- **Features:** [doc/FEATURES.md](doc/FEATURES.md)
- **Architecture:** [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md)
- **License:** [MIT](LICENSE)

## Highlights

- **Dual-Backend SSA Recompiler (WASM-JIT Default + JS-JIT) & Reference Interpreter:** Pure demand-driven compilation with live runtime specialization, two-tier WASM hot-module consolidation, direct intra-module `return_call` chaining, layout-agnostic pointer guards, structured control flow, and loop scalar promotion — verified bit- and cycle-exact across `Ignore`, `Warn`, and `Stop` safety profiles.
- **Multi-Threaded `SharedArrayBuffer` Runtime:** Dedicated CPU and Display Web Workers over a zero-copy 448 KiB `WebAssembly.Memory` (`Atomics` + Seqlock telemetry), with automatic `postMessage` fallback when cross-origin isolation is unavailable.
- **WebGL2 Display & Scaling:** Pixel-accurate integer zoom (`Ignore OS display scaling`), `Fit Viewport (2:1)`, `Stretch (Fill)`, Nearest/Bilinear/Bicubic filters, CRT phosphor presets, linear-light sRGB tone controls, fullscreen (`Alt+Enter`), and canvas-composited frequency overlay (`Alt+Shift+F`).
- **Inspection & Diagnostics:** Draggable CPU State and Detailed Status HUDs, resizable Statistics drawer (`Last 1s`, `5s Trim`, `Since Change`, `Since Reset`, `ROM`, `Manual`, Host Clock probe, and 60 s charts), and a syntax-highlighted JIT Code Inspector drawer with live WebAssembly Text (`.wat`) disassembly and export.
- **Modular I/O Plugins (Optional, 0% Overhead When Off):** Declarative MMIO peripheral framework in `24577..32767` with built-in **Real-Time Clock (`rtc`)** and **Random Generator (`rng`)** plus an interactive demo ROM.

## Local Development

```bash
npm install
npm run dev            # Start Vite dev server (with native COOP/COEP headers)
npm test               # Run Vitest unit & differential suites
npm run typecheck      # Run TypeScript type checking
npm run lint           # Run ESLint
npm run format:check   # Verify Prettier formatting
npm run build          # Typecheck + build production bundle into dist/
npm run bench:isolated # Benchmark built-in workloads across Interp, JS-JIT, and WASM-JIT
```

## Browser Compatibility & `SharedArrayBuffer`

Static hosts cannot send custom HTTP response headers, so the hosted app registers `public/coi-serviceworker.js` on first visit to enable `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` for `SharedArrayBuffer` and `Atomics.wait`. Browsers that restrict service workers fall back automatically to `postMessage` mode with identical emulation semantics.
