# TurboHack

High-performance recompiling [Nand2Tetris](https://www.nand2tetris.org/) Hack emulator for the web, built with zero third-party runtime dependencies.

- **Live Demo (GitHub Pages):** `https://axelkern.github.io/TurboHack/`
- **Features:** [doc/FEATURES.md](doc/FEATURES.md)
- **Architecture:** [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md)
- **License:** [MIT](LICENSE)

## Highlights

- **Multi-threaded SAB Runtime:** Dedicated CPU and Display Web Workers communicating over `SharedArrayBuffer` + `Atomics` (with automatic `postMessage` fallback when cross-origin isolation is unavailable).
- **Recompiling JS-JIT & Reference Interpreter:** SSA IR lifting, optimization, layout-agnostic pointer guards, structured control flow, and loop scalar promotion verified bit- and cycle-exact against the Reference Interpreter across `Ignore`, `Warn`, and `Stop` safety profiles.
- **WebGL2 Display & Scaling:** Pixel-accurate integer zoom (`Ignore OS display scaling`), `Fit Viewport (2:1)`, `Stretch (Fill)`, Nearest/Bilinear/Bicubic filtering, CRT phosphor presets, linear-light sRGB tone controls, and canvas-composited frequency overlay (`Alt+Shift+F`).
- **Inspection & Diagnostics:** Draggable CPU State and Detailed Status HUDs, resizable Statistics drawer (`Last 1s`, `5s Trim`, `Since Change`, `Since Reset`, `ROM`, `Manual`, 2 Hz unified sliding live speed, Max-mode Host Clock probe, and 60 s charts), and a syntax-highlighted JIT Code Inspector drawer.
- **Modular I/O Plugins (Optional, 0% Overhead When Off):** Declarative MMIO peripheral framework in `24577..32767` with built-in **Real-Time Clock (`rtc`)** and **Random Generator (`rng`: OS CSPRNG + `xoshiro256**` PRNG)** plus an interactive demo ROM.

## Local Development

```bash
npm install
npm run dev            # Start Vite dev server (with native COOP/COEP headers)
npm test               # Run Vitest unit & differential suites
npm run typecheck      # Run TypeScript type checking
npm run lint           # Run ESLint
npm run format:check   # Verify Prettier formatting
npm run build          # Typecheck + build production bundle into dist/
npm run bench:isolated # Benchmark built-in (and optional local roms/*) workloads
```

## Publishing to GitHub Pages

TurboHack is configured as a standalone GitHub Pages **Project Site** (`base: './'` in `vite.config.ts`) so it works under `https://axelkern.github.io/TurboHack/` without copying files into a separate pages repository.

1. Create an empty **Public** repository named `TurboHack` on GitHub. *(Free GitHub plans require a public repository for Pages.)*
2. Open **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**.
3. Push `main`:
   ```bash
   git remote add origin https://github.com/axelkern/TurboHack.git
   git push -u origin main
   ```
   The **CI & Deploy GitHub Pages** workflow runs formatting, typecheck, lint, tests, and build (`fetch-depth: 0` preserves the full commit count), then deploys `dist/` automatically.

### `SharedArrayBuffer` on GitHub Pages

Static hosts like GitHub Pages cannot send custom HTTP response headers, so `public/coi-serviceworker.js` registers on first visit to inject `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` strictly within the `/TurboHack/` scope. Restricted browsers fall back cleanly to `postMessage` mode.

### Automated Releases

Push a version tag matching `package.json` (`v<version>`):

```bash
git tag v0.3.63
git push --tags
```

The **Release** workflow verifies the tag matches `package.json`, runs all checks/tests/build, packages `dist/` into `turbohack-<tag>-web.zip`, and publishes a GitHub Release with auto-generated release notes.

## Optional Local Test ROMs

Local third-party Hack ROM fixtures can be placed in `roms/` (gitignored) to run extended differential tests and benchmarks locally. All CI tests run cleanly without `roms/`.
