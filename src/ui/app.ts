/**
 * Purpose: Main UI controller connecting the DOM toolbar, native modal dialogs, keyboard capture
 * (with dead-key composition), drag-and-drop ROM loading, overlays, and RuntimeHost.
 * Public API: TurboHackApp.
 * Usage: const app = new TurboHackApp(); await app.mount();
 */

import {
  DEFAULT_DISPLAY_STYLE,
  HACK_SCREEN_HEIGHT,
  HACK_SCREEN_WIDTH,
  getDisplayPreset,
  matchDisplayPresetId,
  type DisplayStyleSettings,
  type InterpolationMode,
} from '../engine/display/screenRenderer.js';
import type { CpuSnapshot } from '../engine/memory/controlProtocol.js';
import { ensureCrossOriginIsolation } from '../engine/memory/coiBootstrap.js';
import {
  ActualRunState,
  ErrorCode,
  IllegalAccessMode,
  ResetRamMode,
  type ExecutionModeValue,
  type IllegalAccessModeValue,
  type ResetRamModeValue,
} from '../engine/memory/memoryLayout.js';
import { formatErrorCodeName, formatFaultMessage } from '../engine/memory/warningLog.js';
import {
  RuntimeHost,
  type DisplayMetrics,
  type PasteQueueStatus,
} from '../engine/runtime/runtimeHost.js';
import { StatsCollector } from '../engine/runtime/statsCollector.js';
import { assembleHackAsm } from '../platforms/hack/assembler.js';
import {
  formatHackKeyState,
  HackKeyboardController,
  parsePasteScript,
} from '../platforms/hack/keyboard.js';
import { parseHackBinary, type HackRomImage } from '../platforms/hack/loader.js';
import { buildRomSymbolTable, type RomSymbolTable } from '../platforms/hack/symbols.js';
import { BUILTIN_DEMOS, getBuiltinDemo } from '../platforms/hack/samples/index.js';
import {
  clampDisplayBackingSize,
  computeDisplayLayout,
  computeSubpixelSnapOffset,
  resolveEffectiveZoomMode,
  type DisplayLayoutResult,
  type ZoomMode,
} from './displayLayout.js';
import {
  cycleFrequencyOverlayState,
  formatFrequencyOverlayCornerLabel,
  isFrequencyOverlayToggleShortcut,
  resolveFrequencyOverlayColors,
  type FrequencyOverlayCorner,
} from './frequencyOverlay.js';
import {
  exitDocumentFullscreen,
  getFullscreenElement,
  getFullscreenExitHint,
  isFullscreenSupported,
  isFullscreenToggleShortcut,
  isKeyboardLockSupported,
  lockEscapeKey,
  requestElementFullscreen,
  unlockKeyboard,
  type FullscreenDocumentLike,
  type FullscreenElementLike,
  type NavigatorWithKeyboardLike,
} from './fullscreen.js';
import { JitInspectorController } from './jitInspector.js';
import { PluginsPanelController } from './pluginsPanel.js';
import { StatsPanelController } from './statsPanel.js';
import {
  classifyPacedSpeed,
  formatCycleCount,
  formatCycleCountTooltip,
  formatDisplayFps,
  formatDisplayFpsTooltip,
  formatExecutionMode,
  formatFrequencyWithUnit,
  formatPeakFrequencyTooltip,
  formatWarningBadge,
  formatWarningCount,
  frequencyUnitForHz,
  HudOverlayController,
  resolveStableFrequencyUnit,
  type DisplayVramTooltipInfo,
  type FrequencyUnit,
  type PacedSpeedStatus,
} from './overlays.js';
import {
  computeResetMenuCoords,
  getResetModeMeta,
  nextResetMenuIndex,
  parseResetModeAttr,
} from './resetControl.js';
import {
  DEFAULT_PERSISTED_SETTINGS,
  clearPersistedSettings,
  loadPersistedSettings,
  resolveEffectiveUiTheme,
  savePersistedSettings,
  type PersistedSettings,
  type UiTheme,
} from './settingsStore.js';
import {
  clampSpeedMhz,
  formatMhzInput,
  mhzToSliderPos,
  mhzToTargetHz,
  sliderPosToMhz,
  stepSpeedMhz,
} from './speedControl.js';
import {
  computePasteDialogViewState,
  DEFAULT_PASTE_CONFIG,
  type PasteConfig,
} from './pasteControl.js';
import { formatFullBuildVersion, getBuildInfo } from '../version.js';
import { requireElement } from './dom.js';

function enableDialogLightDismissFallback(dialog: HTMLDialogElement): void {
  if ('closedBy' in HTMLDialogElement.prototype) {
    return;
  }
  const outside = (e: PointerEvent): boolean => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  dialog.addEventListener('pointerdown', (e) => {
    pressedOutside = outside(e);
  });
  dialog.addEventListener('pointerup', (e) => {
    if (pressedOutside && outside(e)) {
      dialog.close();
    }
  });
}

/**
 * Orchestrates the TurboHack web UI and emulator host lifecycle.
 */
export class TurboHackApp {
  private readonly canvas = requireElement('hack-screen') as HTMLCanvasElement;
  private readonly screenFrame = requireElement('screen-frame');
  private readonly kbdCapture = requireElement('kbd-capture') as HTMLInputElement;
  private readonly dropZone = requireElement('drop-zone');
  private readonly announcer = requireElement('live-announcer');
  private readonly isolationBadge = requireElement('isolation-badge');

  private readonly demoSelect = requireElement('demo-select') as HTMLSelectElement;
  private readonly fileInput = requireElement('file-input') as HTMLInputElement;
  private readonly runPauseBtn = requireElement('btn-run-pause') as HTMLButtonElement;
  private readonly resetSplit = requireElement('reset-split');
  private readonly resetActionBtn = requireElement('btn-reset-action') as HTMLButtonElement;
  private readonly resetMenuBtn = requireElement('btn-reset-menu') as HTMLButtonElement;
  private readonly resetModeMenu = requireElement('reset-mode-menu');
  private readonly resetModeList = requireElement('reset-mode-list');
  private readonly resetModeItems: HTMLButtonElement[] = [];
  private readonly speedMaxBtn = requireElement('btn-speed-max') as HTMLButtonElement;
  private readonly speedSlider = requireElement('speed-slider') as HTMLInputElement;
  private readonly speedDownBtn = requireElement('btn-speed-down') as HTMLButtonElement;
  private readonly speedMhzInput = requireElement('speed-mhz') as HTMLInputElement;
  private readonly speedUpBtn = requireElement('btn-speed-up') as HTMLButtonElement;
  private readonly zoomSelect = requireElement('zoom-select') as HTMLSelectElement;
  private readonly fullscreenBtn = requireElement('btn-fullscreen') as HTMLButtonElement;
  private readonly fullscreenExitBar = requireElement('fs-exit-bar');
  private readonly fullscreenExitHint = requireElement('fs-exit-hint');
  private readonly exitFullscreenBtn = requireElement('btn-exit-fullscreen') as HTMLButtonElement;

  private readonly cpuHudBtn = requireElement('btn-toggle-cpu-hud') as HTMLButtonElement;
  private readonly statusHudBtn = requireElement('btn-toggle-status-hud') as HTMLButtonElement;

  private readonly pasteModalBtn = requireElement('btn-paste-modal') as HTMLButtonElement;
  private readonly pasteDialog = requireElement('paste-dialog') as HTMLDialogElement;
  private readonly pasteStatusEl = requireElement('paste-status');
  private readonly pasteTextarea = requireElement('paste-textarea') as HTMLTextAreaElement;
  private readonly pasteClearTextBtn = requireElement('btn-paste-clear-text') as HTMLButtonElement;
  private readonly pasteSendRelease = requireElement('paste-send-release') as HTMLInputElement;
  private readonly pastePersistent = requireElement('paste-persistent') as HTMLInputElement;
  private readonly pasteStopBtn = requireElement('btn-paste-stop') as HTMLButtonElement;
  private readonly pasteSaveBtn = requireElement('btn-paste-save') as HTMLButtonElement;
  private readonly pasteStartBtn = requireElement('btn-paste-start') as HTMLButtonElement;

  private readonly settingsDialog = requireElement('settings-dialog') as HTMLDialogElement;
  private readonly executionModeSelect = requireElement('opt-exec-mode') as HTMLSelectElement;
  private readonly autoRunCheckbox = requireElement('opt-auto-run') as HTMLInputElement;
  private readonly illegalAccessModeSelect = requireElement(
    'opt-illegal-mode',
  ) as HTMLSelectElement;
  private readonly hardwareAluCheckbox = requireElement('opt-hardware-alu') as HTMLInputElement;
  private readonly allowHighBitJumpCheckbox = requireElement(
    'opt-allow-high-bit-jump',
  ) as HTMLInputElement;
  private readonly haltDetectionCheckbox = requireElement('opt-detect-halt') as HTMLInputElement;
  private readonly smartKbdIdleCheckbox = requireElement('opt-smart-kbd-idle') as HTMLInputElement;
  private readonly countVramWritesCheckbox = requireElement(
    'opt-vram-telemetry',
  ) as HTMLInputElement;
  private readonly capsLockCheckbox = requireElement('opt-caps-lock') as HTMLInputElement;
  private readonly captureTabCheckbox = requireElement('opt-capture-tab') as HTMLInputElement;
  private readonly fullscreenLockEscCheckbox = requireElement(
    'opt-fs-lock-esc',
  ) as HTMLInputElement;
  private readonly fullscreenLockEscLabel = requireElement('opt-fs-lock-esc-label');
  private readonly isMac =
    typeof navigator !== 'undefined' && /Mac|iPhone|iPad|iPod/i.test(navigator.userAgent);
  private readonly uiThemeSelect = requireElement('opt-ui-theme') as HTMLSelectElement;
  private readonly displayPresetSelect = requireElement('opt-display-preset') as HTMLSelectElement;
  private readonly swapColorsBtn = requireElement('btn-swap-colors') as HTMLButtonElement;
  private readonly fgColorInput = requireElement('opt-fg-color') as HTMLInputElement;
  private readonly bgColorInput = requireElement('opt-bg-color') as HTMLInputElement;
  private readonly brightnessInput = requireElement('opt-brightness') as HTMLInputElement;
  private readonly brightnessValueEl = requireElement('val-brightness');
  private readonly contrastInput = requireElement('opt-contrast') as HTMLInputElement;
  private readonly contrastValueEl = requireElement('val-contrast');
  private readonly interpolationSelect = requireElement('opt-interp') as HTMLSelectElement;
  private readonly ignoreDprCheckbox = requireElement('opt-ignore-dpr') as HTMLInputElement;
  private readonly frequencyOverlayCheckbox = requireElement(
    'opt-freq-overlay',
  ) as HTMLInputElement;
  private readonly frequencyOverlayCornerSelect = requireElement(
    'opt-freq-overlay-corner',
  ) as HTMLSelectElement;
  private readonly rememberSettingsCheckbox = requireElement(
    'opt-remember-settings',
  ) as HTMLInputElement;
  private readonly settingsVersionEl = requireElement('settings-version');

  private readonly statusSpeedWrapEl = requireElement('stat-speed-wrap');
  private readonly statusSpeedEl = requireElement('stat-speed');
  private readonly statusSpeedTooltipEl = requireElement('stat-speed-tooltip');
  private readonly statusCyclesWrapEl = requireElement('stat-cycles-wrap');
  private readonly statusCyclesEl = requireElement('stat-cycles');
  private readonly statusCyclesTooltipEl = requireElement('stat-cycles-tooltip');
  private readonly statusFpsWrapEl = requireElement('stat-fps-wrap');
  private readonly statusFpsEl = requireElement('stat-fps');
  private readonly statusFpsTooltipEl = requireElement('stat-fps-tooltip');
  private readonly statusStateEl = requireElement('stat-state');
  private readonly statusModeEl = requireElement('stat-mode');
  private readonly statusWarningsBtn = requireElement('stat-warnings') as HTMLButtonElement;
  private readonly statusPasteBtn = requireElement('stat-paste') as HTMLButtonElement;
  private readonly statusKbdEl = requireElement('stat-kbd');
  private readonly statusKbdKeyEl = requireElement('stat-kbd-key');
  private readonly statusCapsBtn = requireElement('btn-stat-caps') as HTMLButtonElement;
  private readonly statusZoomEl = requireElement('stat-zoom');

  private readonly keyboard = new HackKeyboardController();
  private host: RuntimeHost | null = null;
  private huds: HudOverlayController | null = null;
  private jitInspector: JitInspectorController | null = null;
  private pluginsPanel: PluginsPanelController | null = null;
  private readonly statsCollector = new StatsCollector();
  private statsPanel: StatsPanelController | null = null;

  private currentRom: HackRomImage | null = null;
  private currentSymbols: RomSymbolTable | null = null;
  private romLoadGeneration = 0;
  private isRunning = false;
  private cpuHudVisible = false;
  private statusHudVisible = false;
  private countVramWritesEnabled = false;
  private ignoreOsDpr = true;
  private isSpeedMax = true;
  private lastNumericSpeedMhz = 2;
  private resetRamMode: ResetRamModeValue = DEFAULT_PERSISTED_SETTINGS.resetRamMode;
  private resetMenuOpen = false;
  private resetMenuOpenedByKeyboard = false;
  private backingWidth = HACK_SCREEN_WIDTH;
  private backingHeight = HACK_SCREEN_HEIGHT;
  private lastLayout: DisplayLayoutResult | null = null;
  private lastLayoutKey = '';
  private observedPhysWidth: number | null = null;
  private observedPhysHeight: number | null = null;
  private pixelNudgeApplied = false;
  private layoutRafId = 0;
  private isFullscreen = false;
  private fullscreenLockEscEnabled = false;
  private escapeKeyLocked = false;
  private fullscreenIdleTimerId: number | null = null;
  private fullscreenPointerOverExitBar = false;
  private rememberSettings = false;
  private applyingSettings = false;
  private lastLiveSpeedSeq = -1;
  private uiTheme: UiTheme = DEFAULT_PERSISTED_SETTINGS.uiTheme;
  private frequencyOverlayEnabled = DEFAULT_PERSISTED_SETTINGS.frequencyOverlay;
  private frequencyOverlayCorner: FrequencyOverlayCorner =
    DEFAULT_PERSISTED_SETTINGS.frequencyOverlayCorner;
  private currentFrequencyOverlayText = '0.00 MHz';
  private lastActiveFrequencyText: string | null = null;
  private displayStyle: DisplayStyleSettings = { ...DEFAULT_DISPLAY_STYLE };
  private displayMetrics: DisplayMetrics = {
    displayFps: 0,
    updatedFps: 0,
    backend: 'WebGL2',
  };
  private lastLiveVramSeq = -1;
  private lastPeakVramSinceReset = 0;
  private lastPeakVramForRom = 0;
  private speedTooltipActive = false;
  private cyclesTooltipActive = false;
  private fpsTooltipActive = false;
  private lastCycles = 0n;
  private lastSpeedUnit: FrequencyUnit | null = null;
  private lastPacedStatus: PacedSpeedStatus = 'max';
  private dragDepth = 0;
  private lastActualRunState: number = ActualRunState.PAUSED;
  private lastActualMode = -1;
  private lastPeakSinceResetHz = 0;
  private lastPeakForRomHz = 0;
  private lastHostClockSeq = 0;
  private lastAnnouncedFaultKey = '';
  private lastShownKeyCode = -1;
  private committedPasteConfig: PasteConfig = { ...DEFAULT_PASTE_CONFIG };
  private pasteStatus: PasteQueueStatus = { active: false, remaining: 0 };

  /** Initializes cross-origin isolation, workers, UI bindings, and loads the initial demo ROM. */
  async mount(): Promise<void> {
    const coi = await ensureCrossOriginIsolation();
    if (coi === 'reloading') {
      return;
    }

    this.host = new RuntimeHost(this.canvas, {
      onSnapshot: (snap) => {
        this.handleSnapshot(snap);
      },
      onDisplayMetrics: (metrics) => {
        this.displayMetrics = metrics;
        this.updateFpsPill();
        this.huds?.updateDisplayMetrics(metrics);
      },
      onPasteStatusChange: (status) => {
        this.pasteStatus = status;
        this.syncPasteUi();
      },
    });
    await this.host.init(true);

    const sharedActive = this.host.isSharedMemoryActive();
    this.isolationBadge.textContent = sharedActive ? 'SAB' : 'Fallback';
    this.isolationBadge.classList.toggle('is-fallback', !sharedActive);
    this.isolationBadge.title = sharedActive
      ? 'SharedArrayBuffer active (zero-copy multi-threaded memory)'
      : 'SharedArrayBuffer unavailable — running in postMessage fallback mode';

    this.huds = new HudOverlayController(
      () => {
        this.toggleCpuHud(false);
      },
      () => {
        this.toggleStatusHud(false);
      },
      () => {
        this.host?.refreshSnapshot();
      },
    );
    this.jitInspector = new JitInspectorController(
      this.host,
      (message) => {
        this.announce(message);
      },
      () => {
        this.scheduleZoomLayout();
      },
    );
    this.statsPanel = new StatsPanelController({
      collector: this.statsCollector,
      onVisibilityChange: (visible) => {
        this.syncHostClockMeasurement();
        if (visible) {
          this.host?.refreshSnapshot();
        }
      },
      onAutoHostProbeChange: () => {
        this.syncHostClockMeasurement();
      },
      onCalibrateHost: () => {
        this.host?.calibrateHostClock();
      },
      onLayoutChange: () => {
        this.scheduleZoomLayout();
      },
      onPrefsChange: () => {
        this.persistSettingsIfOptedIn();
      },
      onAnnounce: (message) => {
        this.announce(message);
      },
    });
    this.pluginsPanel = new PluginsPanelController({
      onChange: (config) => {
        this.host?.setPluginsConfig(config);
        this.rebuildCurrentSymbols();
        this.persistSettingsIfOptedIn();
      },
      onOpenSettings: () => {
        if (!this.settingsDialog.open) {
          this.settingsDialog.showModal();
        }
        document.getElementById('settings-plugins-section')?.scrollIntoView({
          block: 'nearest',
        });
      },
    });

    const fsDoc = document as FullscreenDocumentLike;
    const fsEl = this.screenFrame as FullscreenElementLike;
    if (!isFullscreenSupported(fsDoc, fsEl)) {
      this.fullscreenBtn.disabled = true;
      this.fullscreenBtn.title = 'Fullscreen is not supported in this browser';
    }
    const navWithKbd = navigator as NavigatorWithKeyboardLike;
    if (!isKeyboardLockSupported(navWithKbd)) {
      this.fullscreenLockEscCheckbox.disabled = true;
      this.fullscreenLockEscLabel.textContent =
        'Capture browser keys in fullscreen (Esc, F11, F6; Chromium Keyboard Lock — not supported in this browser)';
    }

    this.populateDemos();
    const fullVersion = formatFullBuildVersion(getBuildInfo());
    this.settingsVersionEl.textContent = fullVersion;
    this.settingsVersionEl.title = fullVersion;
    this.bindToolbarEvents();
    this.bindKeyboardEvents();
    this.bindFullscreenEvents();
    this.bindStatusTooltipEvents();
    this.bindDialogEvents();
    this.bindFileDropEvents();
    this.canvas.classList.toggle('is-pixelated', this.displayStyle.interpolation === 'nearest');
    const savedSettings = loadPersistedSettings();
    if (savedSettings) {
      this.rememberSettings = true;
      this.rememberSettingsCheckbox.checked = true;
      this.applyPersistedSettings(savedSettings);
    } else {
      this.applyUiTheme(this.uiTheme);
      this.displayPresetSelect.value = matchDisplayPresetId(this.displayStyle) ?? 'custom';
      this.swapColorsBtn.setAttribute('aria-pressed', String(this.displayStyle.swapColors));
      this.setFrequencyOverlayCorner(this.frequencyOverlayCorner);
      this.syncFrequencyOverlayVisibility();
      this.pushFrequencyOverlayToHost();
      this.syncResetControls();
      this.syncSpeedControls();
      this.applyZoomLayout();
    }
    this.bindResizeObservers();
    this.watchDevicePixelRatio();
    this.watchSystemColorScheme();

    window.addEventListener('resize', () => {
      this.scheduleZoomLayout();
    });
    document.addEventListener('visibilitychange', () => {
      this.host?.setDisplayVisible(!document.hidden);
      this.statsPanel?.setPageVisible(!document.hidden);
    });

    const initialDemo = getBuiltinDemo('screen-wave');
    this.demoSelect.value = initialDemo.id;
    await this.loadAsmSource(initialDemo.source, `${initialDemo.id}.asm`, false);
  }

  private populateDemos(): void {
    for (const demo of BUILTIN_DEMOS) {
      const opt = document.createElement('option');
      opt.value = demo.id;
      opt.textContent = demo.name;
      this.demoSelect.appendChild(opt);
    }
  }

  private bindToolbarEvents(): void {
    this.demoSelect.addEventListener('change', () => {
      const demo = getBuiltinDemo(this.demoSelect.value);
      void this.loadAsmSource(demo.source, `${demo.id}.asm`, this.autoRunCheckbox.checked).then(
        () => {
          this.focusScreenKeyboard();
        },
      );
    });

    requireElement('btn-load-file').addEventListener('click', () => {
      this.fileInput.click();
    });

    this.fileInput.addEventListener('change', () => {
      const file = this.fileInput.files?.[0];
      if (file) {
        void this.loadUploadedFile(file);
        this.fileInput.value = '';
      }
    });

    this.runPauseBtn.addEventListener('click', () => {
      if (this.isRunning) {
        this.host?.pause();
      } else {
        this.statsCollector.onResume();
        this.statsPanel?.clearFreqUnits(['sinceChange']);
        this.statsPanel?.render(false);
        this.host?.start();
      }
      this.focusScreenKeyboard();
    });

    requireElement('btn-step').addEventListener('click', () => {
      this.host?.step();
      this.focusScreenKeyboard();
    });

    this.bindResetSplitMenu();

    this.speedMaxBtn.addEventListener('click', () => {
      this.isSpeedMax = !this.isSpeedMax;
      this.applySpeedSetting();
    });

    this.speedSlider.addEventListener('input', () => {
      const pos = Number.parseFloat(this.speedSlider.value);
      this.lastNumericSpeedMhz = sliderPosToMhz(pos);
      this.isSpeedMax = false;
      this.applySpeedSetting();
    });

    const stepSpeed = (direction: 1 | -1): void => {
      this.lastNumericSpeedMhz = stepSpeedMhz(this.lastNumericSpeedMhz, direction);
      this.isSpeedMax = false;
      this.applySpeedSetting();
    };
    this.speedDownBtn.addEventListener('click', () => {
      stepSpeed(-1);
    });
    this.speedUpBtn.addEventListener('click', () => {
      stepSpeed(1);
    });

    const commitNumericSpeed = (): void => {
      const parsed = Number.parseFloat(this.speedMhzInput.value.trim());
      if (Number.isFinite(parsed) && parsed > 0) {
        this.lastNumericSpeedMhz = clampSpeedMhz(parsed);
        this.isSpeedMax = false;
        this.applySpeedSetting();
      } else {
        this.syncSpeedControls();
      }
    };
    this.speedMhzInput.addEventListener('change', commitNumericSpeed);
    this.speedMhzInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowUp') {
        ev.preventDefault();
        stepSpeed(1);
      } else if (ev.key === 'ArrowDown') {
        ev.preventDefault();
        stepSpeed(-1);
      } else if (ev.key === 'Enter') {
        commitNumericSpeed();
      }
    });

    this.zoomSelect.addEventListener('change', () => {
      this.applyZoomLayout();
      this.persistSettingsIfOptedIn();
    });

    this.fullscreenBtn.addEventListener('click', () => {
      void this.toggleFullscreen();
    });

    this.cpuHudBtn.addEventListener('click', () => {
      this.toggleCpuHud(!this.cpuHudVisible);
    });
    this.statusHudBtn.addEventListener('click', () => {
      this.toggleStatusHud(!this.statusHudVisible);
    });
    this.statusWarningsBtn.addEventListener('click', () => {
      this.toggleStatusHud(true);
    });
    this.statusCapsBtn.addEventListener('click', () => {
      this.setCapsLockEnabled(!this.keyboard.isCapsLockOverride());
      this.focusScreenKeyboard();
    });
  }

  private setLiveKeyboardCode(keycode: number): void {
    this.host?.setKeyboardKeyCode(keycode);
    this.updateKeyboardReadout(keycode);
  }

  private updateKeyboardReadout(keycode: number): void {
    const k = keycode & 0xffff;
    if (k === this.lastShownKeyCode) return;
    this.lastShownKeyCode = k;
    const label = formatHackKeyState(k);
    if (this.statusKbdKeyEl.textContent !== label) {
      this.statusKbdKeyEl.textContent = label;
    }
    this.statusKbdKeyEl.classList.toggle('is-active', k !== 0);
  }

  private bindKeyboardEvents(): void {
    const setKbdFocusUi = (focused: boolean): void => {
      this.statusKbdEl.classList.toggle('is-focused', focused);
      this.statusKbdEl.title = focused
        ? 'Keyboard focused — typing goes to Hack'
        : 'Keyboard unfocused — click to focus Hack screen';
    };

    this.statusKbdEl.addEventListener('click', () => {
      this.focusScreenKeyboard();
    });

    this.screenFrame.addEventListener('pointerdown', (ev) => {
      if ((ev.target as HTMLElement | null)?.closest('#fs-exit-bar')) return;
      ev.preventDefault();
      this.focusScreenKeyboard();
    });

    this.screenFrame.addEventListener('click', (ev) => {
      if ((ev.target as HTMLElement | null)?.closest('#fs-exit-bar')) return;
      this.focusScreenKeyboard();
    });

    this.kbdCapture.addEventListener('focus', () => {
      setKbdFocusUi(true);
    });

    this.kbdCapture.addEventListener('blur', () => {
      setKbdFocusUi(false);
      const cleared = this.keyboard.clear();
      this.setLiveKeyboardCode(cleared);
      if (this.isFullscreenActive() && document.hasFocus()) {
        window.requestAnimationFrame(() => {
          if (this.isFullscreenActive() && document.hasFocus()) {
            this.focusScreenKeyboard();
          }
        });
      }
    });

    this.kbdCapture.addEventListener('keydown', (ev) => {
      if (isFrequencyOverlayToggleShortcut(ev)) {
        return;
      }
      const altGraph = ev.getModifierState('AltGraph');
      if (ev.key === 'Alt' && !ev.ctrlKey && !ev.metaKey && !altGraph) {
        // Prevent bare Alt taps from stealing focus to the Windows browser menu bar.
        ev.preventDefault();
        return;
      }

      const evLike = {
        code: ev.code,
        key: ev.key,
        repeat: ev.repeat,
        ctrlKey: ev.ctrlKey,
        altKey: ev.altKey,
        metaKey: ev.metaKey,
        altGraph,
        isMac: this.isMac,
      };

      if (ev.key === 'Tab') {
        if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
        if (this.keyboard.isCaptureTab()) {
          ev.preventDefault();
          if (!ev.repeat) {
            const next = this.keyboard.handleKeyDown(evLike);
            if (next !== null) {
              this.setLiveKeyboardCode(next);
            }
          }
          return;
        }
        if (this.isFullscreenActive()) {
          ev.preventDefault();
        }
        return; // Allow standard Tab focus navigation outside fullscreen when opt-in is off
      }

      if (this.keyboard.isIgnoredModifierCombo(evLike)) return;
      ev.preventDefault();
      const next = this.keyboard.handleKeyDown(evLike);
      if (next !== null) {
        this.setLiveKeyboardCode(next);
      }
    });

    this.kbdCapture.addEventListener('keyup', (ev) => {
      const next = this.keyboard.handleKeyUp({ code: ev.code, key: ev.key });
      this.setLiveKeyboardCode(next);
    });

    this.kbdCapture.addEventListener('compositionend', (ev) => {
      const next = this.keyboard.handleCompositionEnd(ev.data);
      this.kbdCapture.value = '';
      if (next !== null) {
        this.setLiveKeyboardCode(next);
      }
    });

    this.kbdCapture.addEventListener('input', (ev) => {
      if (!(ev as InputEvent).isComposing) {
        this.kbdCapture.value = '';
      }
    });

    window.addEventListener('blur', () => {
      const cleared = this.keyboard.clear();
      this.setLiveKeyboardCode(cleared);
    });

    window.addEventListener('focus', () => {
      if (this.isFullscreenActive()) {
        this.focusScreenKeyboard();
      }
    });
  }

  private bindFullscreenEvents(): void {
    this.exitFullscreenBtn.addEventListener('click', () => {
      void exitDocumentFullscreen(document);
    });

    this.fullscreenExitBar.addEventListener('pointerenter', () => {
      this.fullscreenPointerOverExitBar = true;
      this.clearFullscreenIdleTimer();
      if (this.isFullscreenActive()) {
        this.fullscreenExitBar.classList.add('is-visible');
        this.screenFrame.classList.remove('is-fs-cursor-hidden');
      }
    });

    this.fullscreenExitBar.addEventListener('pointerleave', () => {
      this.fullscreenPointerOverExitBar = false;
      if (this.isFullscreenActive()) {
        this.scheduleFullscreenIdleHide(2000);
      }
    });

    this.screenFrame.addEventListener('pointermove', () => {
      if (this.isFullscreenActive()) {
        this.revealFullscreenControls(2000);
      }
    });

    window.addEventListener('keydown', (ev) => {
      const isFsToggle = isFullscreenToggleShortcut(ev);
      const isFreqToggle = isFrequencyOverlayToggleShortcut(ev);
      if (!isFsToggle && !isFreqToggle) {
        return;
      }
      if (this.pasteDialog.open || this.settingsDialog.open) {
        return;
      }
      const active = document.activeElement;
      if (
        active &&
        active !== this.kbdCapture &&
        (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.tagName === 'SELECT')
      ) {
        return;
      }
      ev.preventDefault();
      if (isFreqToggle) {
        const next = cycleFrequencyOverlayState(
          this.frequencyOverlayEnabled,
          this.frequencyOverlayCorner,
        );
        this.frequencyOverlayEnabled = next.enabled;
        this.frequencyOverlayCorner = next.corner;
        this.frequencyOverlayCornerSelect.value = next.corner;
        this.syncFrequencyOverlayVisibility();
        this.persistSettingsIfOptedIn();
        this.announce(
          next.enabled
            ? `Frequency overlay: ${formatFrequencyOverlayCornerLabel(next.corner)}.`
            : 'Frequency overlay: Off.',
        );
        return;
      }
      void this.toggleFullscreen();
    });

    const onFullscreenChange = (): void => {
      void this.handleFullscreenChange();
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    document.addEventListener('webkitfullscreenchange', onFullscreenChange);
  }

  private bindStatusTooltipEvents(): void {
    const bindPill = (
      wrap: HTMLElement,
      setActive: (active: boolean) => void,
      onActivate: () => void,
    ): void => {
      const activate = (): void => {
        setActive(true);
        wrap.classList.remove('is-tooltip-dismissed');
        onActivate();
      };
      wrap.addEventListener('pointerenter', activate);
      wrap.addEventListener('focusin', activate);

      wrap.addEventListener('pointerleave', () => {
        wrap.classList.remove('is-tooltip-dismissed');
        if (!wrap.matches(':focus-within')) {
          setActive(false);
        }
      });

      wrap.addEventListener('focusout', () => {
        wrap.classList.remove('is-tooltip-dismissed');
        if (!wrap.matches(':hover')) {
          setActive(false);
        }
      });
    };

    this.statusSpeedEl.addEventListener('click', () => {
      this.setFrequencyOverlayEnabled(!this.frequencyOverlayEnabled);
      this.focusScreenKeyboard();
    });

    bindPill(
      this.statusSpeedWrapEl,
      (active) => {
        this.speedTooltipActive = active;
      },
      () => {
        this.updateSpeedTooltip();
      },
    );
    bindPill(
      this.statusCyclesWrapEl,
      (active) => {
        this.cyclesTooltipActive = active;
      },
      () => {
        this.updateCyclesTooltip();
      },
    );
    bindPill(
      this.statusFpsWrapEl,
      (active) => {
        this.fpsTooltipActive = active;
      },
      () => {
        this.updateFpsPill();
      },
    );

    window.addEventListener('keydown', (ev) => {
      if (ev.key !== 'Escape') return;
      if (this.speedTooltipActive) {
        this.statusSpeedWrapEl.classList.add('is-tooltip-dismissed');
      }
      if (this.cyclesTooltipActive) {
        this.statusCyclesWrapEl.classList.add('is-tooltip-dismissed');
      }
      if (this.fpsTooltipActive) {
        this.statusFpsWrapEl.classList.add('is-tooltip-dismissed');
      }
    });
  }

  private isFullscreenActive(): boolean {
    return getFullscreenElement(document) === this.screenFrame;
  }

  private async toggleFullscreen(): Promise<void> {
    try {
      if (this.isFullscreenActive()) {
        await exitDocumentFullscreen(document);
      } else {
        await requestElementFullscreen(this.screenFrame);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to switch fullscreen mode';
      this.announce(message);
    }
  }

  private clearFullscreenIdleTimer(): void {
    if (this.fullscreenIdleTimerId !== null) {
      window.clearTimeout(this.fullscreenIdleTimerId);
      this.fullscreenIdleTimerId = null;
    }
  }

  private scheduleFullscreenIdleHide(delayMs: number): void {
    this.clearFullscreenIdleTimer();
    if (this.fullscreenPointerOverExitBar) {
      return;
    }
    this.fullscreenIdleTimerId = window.setTimeout(() => {
      this.fullscreenIdleTimerId = null;
      if (!this.isFullscreenActive() || this.fullscreenPointerOverExitBar) {
        return;
      }
      this.fullscreenExitBar.classList.remove('is-visible');
      this.screenFrame.classList.add('is-fs-cursor-hidden');
    }, delayMs);
  }

  private revealFullscreenControls(delayMs: number): void {
    this.fullscreenExitBar.classList.add('is-visible');
    this.screenFrame.classList.remove('is-fs-cursor-hidden');
    this.scheduleFullscreenIdleHide(delayMs);
  }

  private async handleFullscreenChange(): Promise<void> {
    const next = this.isFullscreenActive();
    if (next === this.isFullscreen) {
      return;
    }
    this.isFullscreen = next;
    this.fullscreenBtn.setAttribute('aria-pressed', String(next));

    const navWithKbd = navigator as NavigatorWithKeyboardLike;
    if (next) {
      this.fullscreenExitBar.hidden = false;
      this.escapeKeyLocked =
        this.fullscreenLockEscEnabled && isKeyboardLockSupported(navWithKbd)
          ? await lockEscapeKey(navWithKbd)
          : false;
      if (!this.isFullscreenActive()) {
        if (this.escapeKeyLocked) {
          unlockKeyboard(navWithKbd);
          this.escapeKeyLocked = false;
        }
        return;
      }
      const hint = getFullscreenExitHint(this.escapeKeyLocked);
      this.fullscreenExitHint.textContent = hint;
      this.revealFullscreenControls(2500);
      this.focusScreenKeyboard();
      window.requestAnimationFrame(() => {
        if (this.isFullscreenActive()) {
          this.focusScreenKeyboard();
        }
      });
      this.applyZoomLayout();
      this.scheduleZoomLayout();
      this.announce(`Entered fullscreen. ${hint}.`);
      return;
    }

    this.clearFullscreenIdleTimer();
    this.fullscreenPointerOverExitBar = false;
    this.fullscreenExitBar.classList.remove('is-visible');
    this.fullscreenExitBar.hidden = true;
    this.screenFrame.classList.remove('is-fs-cursor-hidden');
    if (this.escapeKeyLocked) {
      unlockKeyboard(navWithKbd);
      this.escapeKeyLocked = false;
    }
    const cleared = this.keyboard.clear();
    this.setLiveKeyboardCode(cleared);
    this.applyZoomLayout();
    this.scheduleZoomLayout();
    this.focusScreenKeyboard();
    this.announce('Exited fullscreen.');
  }

  private bindDialogEvents(): void {
    enableDialogLightDismissFallback(this.pasteDialog);
    enableDialogLightDismissFallback(this.settingsDialog);

    this.pasteModalBtn.addEventListener('click', () => {
      this.syncPasteInputsFromCommitted();
      this.syncPasteUi();
      this.pasteDialog.showModal();
    });
    requireElement('btn-settings-modal').addEventListener('click', () => {
      this.settingsDialog.showModal();
    });

    const handleStopPaste = (refocusScreen: boolean): void => {
      this.host?.clearPaste();
      this.syncPasteUi();
      this.announce('Keystroke paste stopped.');
      if (refocusScreen) {
        this.focusScreenKeyboard();
      }
    };

    this.pasteStopBtn.addEventListener('click', () => {
      handleStopPaste(false);
    });
    this.statusPasteBtn.addEventListener('click', () => {
      handleStopPaste(true);
    });

    this.pasteClearTextBtn.addEventListener('click', () => {
      this.pasteTextarea.value = '';
      this.syncPasteUi();
      this.pasteTextarea.focus();
    });

    this.pasteTextarea.addEventListener('input', () => {
      this.syncPasteUi();
    });
    this.pasteSendRelease.addEventListener('change', () => {
      this.syncPasteUi();
    });
    this.pastePersistent.addEventListener('change', () => {
      this.syncPasteUi();
    });

    this.pasteDialog.addEventListener('close', () => {
      const action = this.pasteDialog.returnValue;
      this.pasteDialog.returnValue = '';
      const draft = this.readPasteDraft();
      if (action === 'start') {
        const keys = parsePasteScript(draft.script, draft.sendRelease);
        if (keys.length > 0) {
          this.committedPasteConfig = draft;
          this.host?.startPaste(keys);
          this.announce(`Pasting ${keys.length} key events.`);
        }
      } else if (action === 'save') {
        const keys = parsePasteScript(draft.script, draft.sendRelease);
        if (!draft.persistentOnReset || keys.length > 0) {
          this.committedPasteConfig = draft;
          this.announce(
            draft.persistentOnReset
              ? `Auto-paste on Reset saved (${keys.length} key events).`
              : 'Auto-paste on Reset disabled.',
          );
        } else {
          this.syncPasteInputsFromCommitted();
        }
      } else {
        this.syncPasteInputsFromCommitted();
      }
      this.syncPasteUi();
      this.focusScreenKeyboard();
    });
    this.syncPasteUi();

    this.executionModeSelect.addEventListener('change', () => {
      const mode = Number.parseInt(this.executionModeSelect.value, 10) as ExecutionModeValue;
      this.statsCollector.onExecutionModeChange();
      this.statsPanel?.clearFreqUnits(['sinceChange']);
      if (!this.isRunning) {
        this.statsPanel?.render(false);
      }
      this.host?.setExecutionMode(mode);
      this.persistSettingsIfOptedIn();
    });

    this.autoRunCheckbox.addEventListener('change', () => {
      this.persistSettingsIfOptedIn();
    });

    this.illegalAccessModeSelect.addEventListener('change', () => {
      const mode = Number.parseInt(
        this.illegalAccessModeSelect.value,
        10,
      ) as IllegalAccessModeValue;
      this.host?.setIllegalAccessMode(mode);
      this.persistSettingsIfOptedIn();
    });

    this.hardwareAluCheckbox.addEventListener('change', () => {
      this.host?.setHardwareAluEnabled(this.hardwareAluCheckbox.checked);
      this.persistSettingsIfOptedIn();
    });

    this.allowHighBitJumpCheckbox.addEventListener('change', () => {
      this.host?.setAllowHighBitJumpEnabled(this.allowHighBitJumpCheckbox.checked);
      this.persistSettingsIfOptedIn();
    });

    this.haltDetectionCheckbox.addEventListener('change', () => {
      this.host?.setHaltDetectionEnabled(this.haltDetectionCheckbox.checked);
      this.persistSettingsIfOptedIn();
    });

    this.smartKbdIdleCheckbox.addEventListener('change', () => {
      this.host?.setSmartKbdIdleEnabled(this.smartKbdIdleCheckbox.checked);
      this.persistSettingsIfOptedIn();
    });

    this.countVramWritesCheckbox.addEventListener('change', () => {
      this.countVramWritesEnabled = this.countVramWritesCheckbox.checked;
      this.statsCollector.setVramCountingEnabled(this.countVramWritesEnabled);
      this.lastLiveVramSeq = -1;
      this.lastPeakVramSinceReset = 0;
      this.lastPeakVramForRom = 0;
      this.host?.setCountVramWrites(this.countVramWritesEnabled);
      this.updateFpsPill();
      this.huds?.updateVramTelemetry(this.statsCollector.getLiveVramHudState());
      this.statsPanel?.render(false);
      this.persistSettingsIfOptedIn();
    });

    this.capsLockCheckbox.addEventListener('change', () => {
      this.setCapsLockEnabled(this.capsLockCheckbox.checked);
    });

    this.captureTabCheckbox.addEventListener('change', () => {
      this.keyboard.setCaptureTab(this.captureTabCheckbox.checked);
      this.persistSettingsIfOptedIn();
    });

    this.fullscreenLockEscCheckbox.addEventListener('change', () => {
      this.fullscreenLockEscEnabled = this.fullscreenLockEscCheckbox.checked;
      this.persistSettingsIfOptedIn();
    });

    this.uiThemeSelect.addEventListener('change', () => {
      this.applyUiTheme(this.uiThemeSelect.value as UiTheme);
      this.persistSettingsIfOptedIn();
    });

    this.displayPresetSelect.addEventListener('change', () => {
      const preset = getDisplayPreset(this.displayPresetSelect.value);
      if (preset) {
        this.applyDisplayStyle({
          ...preset.style,
          interpolation: this.displayStyle.interpolation,
        });
      }
    });
    this.swapColorsBtn.addEventListener('click', () => {
      this.applyDisplayStyle({
        ...this.displayStyle,
        swapColors: !this.displayStyle.swapColors,
      });
    });

    this.fgColorInput.addEventListener('input', () => {
      this.applyDisplayStyle({ ...this.displayStyle, fgColor: this.fgColorInput.value });
    });
    this.bgColorInput.addEventListener('input', () => {
      this.applyDisplayStyle({ ...this.displayStyle, bgColor: this.bgColorInput.value });
    });
    this.brightnessInput.addEventListener('input', () => {
      const brightness = Number.parseInt(this.brightnessInput.value, 10);
      this.brightnessValueEl.textContent = String(brightness);
      this.applyDisplayStyle({ ...this.displayStyle, brightness });
    });
    this.contrastInput.addEventListener('input', () => {
      const contrast = Number.parseInt(this.contrastInput.value, 10);
      this.contrastValueEl.textContent = String(contrast);
      this.applyDisplayStyle({ ...this.displayStyle, contrast });
    });
    this.interpolationSelect.addEventListener('change', () => {
      this.applyDisplayStyle({
        ...this.displayStyle,
        interpolation: this.interpolationSelect.value as InterpolationMode,
      });
    });
    this.ignoreDprCheckbox.addEventListener('change', () => {
      this.ignoreOsDpr = this.ignoreDprCheckbox.checked;
      this.applyZoomLayout();
      this.persistSettingsIfOptedIn();
    });
    this.frequencyOverlayCheckbox.addEventListener('change', () => {
      this.setFrequencyOverlayEnabled(this.frequencyOverlayCheckbox.checked);
    });
    this.frequencyOverlayCornerSelect.addEventListener('change', () => {
      this.setFrequencyOverlayCorner(
        this.frequencyOverlayCornerSelect.value as FrequencyOverlayCorner,
      );
    });

    this.rememberSettingsCheckbox.addEventListener('change', () => {
      this.rememberSettings = this.rememberSettingsCheckbox.checked;
      if (this.rememberSettings) {
        this.persistSettingsIfOptedIn();
      } else {
        clearPersistedSettings();
      }
    });

    requireElement('btn-reset-settings').addEventListener('click', () => {
      this.rememberSettings = false;
      this.rememberSettingsCheckbox.checked = false;
      clearPersistedSettings();
      this.applyPersistedSettings(DEFAULT_PERSISTED_SETTINGS);
      this.announce('Settings reset to defaults.');
    });

    this.settingsDialog.addEventListener('close', () => {
      this.settingsDialog.returnValue = '';
    });
  }

  private bindFileDropEvents(): void {
    this.dropZone.addEventListener('dragenter', (ev) => {
      ev.preventDefault();
      this.dragDepth++;
      this.dropZone.classList.add('is-drag-over');
    });
    this.dropZone.addEventListener('dragover', (ev) => {
      ev.preventDefault();
    });
    this.dropZone.addEventListener('dragleave', () => {
      this.dragDepth = Math.max(0, this.dragDepth - 1);
      if (this.dragDepth === 0) {
        this.dropZone.classList.remove('is-drag-over');
      }
    });
    this.dropZone.addEventListener('drop', (ev) => {
      ev.preventDefault();
      this.dragDepth = 0;
      this.dropZone.classList.remove('is-drag-over');
      const file = ev.dataTransfer?.files[0];
      if (file) {
        void this.loadUploadedFile(file);
      }
    });
  }

  private syncResetControls(): void {
    const meta = getResetModeMeta(this.resetRamMode);
    this.resetActionBtn.textContent = meta.buttonLabel;
    this.resetActionBtn.title = meta.title;
    for (const item of this.resetModeItems) {
      const modeVal = parseResetModeAttr(item.dataset.resetMode);
      item.setAttribute('aria-checked', String(modeVal === this.resetRamMode));
    }
  }

  private executeReset(mode: ResetRamModeValue): void {
    this.resetRamMode = mode;
    this.syncResetControls();
    this.persistSettingsIfOptedIn();
    const willRunAfterReset = this.autoRunCheckbox.checked || this.isRunning;
    this.statsCollector.onReset(willRunAfterReset);
    this.resetPeakSinceReset();
    this.statsPanel?.render();
    this.host?.reset(mode, undefined, this.autoRunCheckbox.checked);
    this.maybeTriggerPersistentPaste();
    this.focusScreenKeyboard();
  }

  private bindResetSplitMenu(): void {
    const items = Array.from(
      this.resetModeList.querySelectorAll<HTMLButtonElement>('[data-reset-mode]'),
    );
    this.resetModeItems.length = 0;
    this.resetModeItems.push(...items);

    const supportsInvoker = 'commandForElement' in HTMLButtonElement.prototype;
    const supportsPopover = Object.hasOwn(HTMLElement.prototype, 'popover');
    const supportsFocusGroup = 'focusGroup' in HTMLElement.prototype;
    const supportsAnchor =
      typeof CSS !== 'undefined' &&
      typeof CSS.supports === 'function' &&
      CSS.supports('position-area: block-end');

    if (!supportsFocusGroup) {
      this.resetModeList.setAttribute('role', 'menu');
    }

    const positionMenuFallback = (): void => {
      if (supportsAnchor || !this.resetMenuOpen) {
        return;
      }
      const rect = this.resetSplit.getBoundingClientRect();
      const menuRect = this.resetModeMenu.getBoundingClientRect();
      const coords = computeResetMenuCoords(
        {
          left: rect.left,
          right: rect.right,
          top: rect.top,
          bottom: rect.bottom,
        },
        {
          width: menuRect.width || this.resetModeMenu.offsetWidth || 260,
          height: menuRect.height || this.resetModeMenu.offsetHeight || 160,
        },
        {
          width: window.innerWidth,
          height: window.innerHeight,
        },
      );
      this.resetModeMenu.style.left = `${coords.left}px`;
      this.resetModeMenu.style.top = `${coords.top}px`;
    };

    const focusInitialMenuItem = (): void => {
      const checked =
        this.resetModeItems.find((item) => item.getAttribute('aria-checked') === 'true') ??
        this.resetModeItems[0];
      checked?.focus({ preventScroll: true });
    };

    const onMenuStateChange = (open: boolean): void => {
      this.resetMenuOpen = open;
      this.resetMenuBtn.setAttribute('aria-expanded', String(open));
      if (open) {
        positionMenuFallback();
        if (this.resetMenuOpenedByKeyboard) {
          focusInitialMenuItem();
        }
        this.resetMenuOpenedByKeyboard = false;
      } else {
        this.resetMenuOpenedByKeyboard = false;
      }
    };

    const openMenu = (byKeyboard: boolean): void => {
      this.resetMenuOpenedByKeyboard = byKeyboard;
      if (supportsPopover) {
        if (!this.resetModeMenu.matches(':popover-open')) {
          this.resetModeMenu.showPopover();
        }
      } else {
        this.resetModeMenu.classList.add('is-open');
        onMenuStateChange(true);
      }
    };

    const closeMenu = (restoreFocus: boolean): void => {
      if (supportsPopover) {
        if (this.resetModeMenu.matches(':popover-open')) {
          this.resetModeMenu.hidePopover();
        }
      } else if (this.resetMenuOpen) {
        this.resetModeMenu.classList.remove('is-open');
        onMenuStateChange(false);
      }
      if (restoreFocus) {
        this.resetMenuBtn.focus({ preventScroll: true });
      }
    };

    this.resetActionBtn.addEventListener('click', () => {
      closeMenu(false);
      this.executeReset(this.resetRamMode);
    });

    this.resetMenuBtn.addEventListener('pointerdown', () => {
      this.resetMenuOpenedByKeyboard = false;
    });

    this.resetMenuBtn.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        this.resetMenuOpenedByKeyboard = true;
      } else if (ev.key === 'ArrowDown') {
        ev.preventDefault();
        openMenu(true);
      }
    });

    if (!supportsPopover || !supportsInvoker) {
      this.resetMenuBtn.addEventListener('click', () => {
        if (this.resetMenuOpen) {
          closeMenu(false);
        } else {
          openMenu(this.resetMenuOpenedByKeyboard);
        }
      });
    }

    if (supportsPopover) {
      this.resetModeMenu.addEventListener('toggle', (ev) => {
        const nextOpen = ev.newState === 'open';
        onMenuStateChange(nextOpen);
      });
    } else {
      document.addEventListener('pointerdown', (ev) => {
        if (this.resetMenuOpen && !this.resetSplit.contains(ev.target as Node)) {
          closeMenu(false);
        }
      });
    }

    for (const item of this.resetModeItems) {
      item.addEventListener('click', () => {
        const mode = parseResetModeAttr(item.dataset.resetMode) ?? ResetRamMode.CLEAR;
        closeMenu(false);
        this.executeReset(mode);
      });

      item.addEventListener('pointermove', () => {
        if (this.resetMenuOpen && document.activeElement !== item) {
          item.focus({ preventScroll: true });
        }
      });
    }

    this.resetModeMenu.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        ev.stopPropagation();
        closeMenu(true);
        return;
      }
      if (ev.key === 'Tab') {
        closeMenu(false);
        return;
      }
      if (!supportsFocusGroup) {
        const currentIdx = this.resetModeItems.indexOf(document.activeElement as HTMLButtonElement);
        const nextIdx = nextResetMenuIndex(currentIdx, ev.key, this.resetModeItems.length);
        if (nextIdx !== null) {
          ev.preventDefault();
          this.resetModeItems[nextIdx]?.focus({ preventScroll: true });
        }
      }
    });

    document.addEventListener('focusin', (ev) => {
      if (this.resetMenuOpen && !this.resetSplit.contains(ev.target as Node)) {
        closeMenu(false);
      }
    });

    if (!supportsAnchor) {
      window.addEventListener('resize', positionMenuFallback);
      window.addEventListener('scroll', positionMenuFallback, true);
    }

    this.syncResetControls();
  }

  private syncSpeedControls(): void {
    this.speedMaxBtn.setAttribute('aria-pressed', String(this.isSpeedMax));
    this.speedSlider.value = String(mhzToSliderPos(this.lastNumericSpeedMhz));
    this.speedMhzInput.value = formatMhzInput(this.lastNumericSpeedMhz);
  }

  private applySpeedSetting(): void {
    this.syncSpeedControls();
    const targetHz = this.isSpeedMax ? 0 : mhzToTargetHz(this.lastNumericSpeedMhz);
    this.lastSpeedUnit = null;
    this.lastPacedStatus = this.isSpeedMax ? 'max' : 'on-target';
    if (!this.applyingSettings) {
      this.statsCollector.onSpeedOrModeChange();
      this.statsPanel?.clearFreqUnits(['sinceChange']);
      this.statsPanel?.render(false);
    }
    this.host?.setTargetSpeedHz(targetHz);
    if (this.isRunning) {
      this.lastLiveSpeedSeq = -1;
    }
    this.updateSpeedTooltip();
    this.persistSettingsIfOptedIn();
  }

  private applyDisplayStyle(next: DisplayStyleSettings): void {
    this.displayStyle = next;
    this.displayPresetSelect.value = matchDisplayPresetId(next) ?? 'custom';
    this.swapColorsBtn.setAttribute('aria-pressed', String(next.swapColors));
    this.fgColorInput.value = next.fgColor;
    this.bgColorInput.value = next.bgColor;
    this.brightnessInput.value = String(next.brightness);
    this.brightnessValueEl.textContent = String(next.brightness);
    this.contrastInput.value = String(next.contrast);
    this.contrastValueEl.textContent = String(next.contrast);
    this.interpolationSelect.value = next.interpolation;
    this.canvas.classList.toggle('is-pixelated', next.interpolation === 'nearest');
    this.pushFrequencyOverlayToHost();
    this.host?.setDisplayStyle(next);
    this.persistSettingsIfOptedIn();
  }

  private pushFrequencyOverlayToHost(): void {
    const { color, outline } = resolveFrequencyOverlayColors(this.displayStyle);
    this.host?.setDisplayOverlay({
      enabled: this.frequencyOverlayEnabled,
      text: this.currentFrequencyOverlayText,
      corner: this.frequencyOverlayCorner,
      color,
      outline,
    });
  }

  private syncFrequencyOverlayVisibility(): void {
    this.frequencyOverlayCheckbox.checked = this.frequencyOverlayEnabled;
    this.statusSpeedEl.setAttribute('aria-pressed', String(this.frequencyOverlayEnabled));
    this.pushFrequencyOverlayToHost();
    this.updateSpeedTooltip();
  }

  private setFrequencyOverlayEnabled(enabled: boolean): void {
    this.frequencyOverlayEnabled = enabled;
    this.syncFrequencyOverlayVisibility();
    this.persistSettingsIfOptedIn();
  }

  private setFrequencyOverlayCorner(corner: FrequencyOverlayCorner): void {
    this.frequencyOverlayCorner = corner;
    this.frequencyOverlayCornerSelect.value = corner;
    this.pushFrequencyOverlayToHost();
    this.persistSettingsIfOptedIn();
  }

  private syncFrequencyOverlayText(text: string): void {
    if (this.currentFrequencyOverlayText !== text) {
      this.currentFrequencyOverlayText = text;
      this.pushFrequencyOverlayToHost();
    }
  }

  private resetFrequencyOverlayText(): void {
    this.lastActiveFrequencyText = null;
    const idleUnit = this.isSpeedMax
      ? 'MHz'
      : frequencyUnitForHz(mhzToTargetHz(this.lastNumericSpeedMhz));
    this.syncFrequencyOverlayText(formatFrequencyWithUnit(0, idleUnit));
  }

  private syncHostClockMeasurement(): void {
    const enabled = Boolean(
      this.statsPanel?.isVisible() && this.statsPanel.isAutoHostProbeEnabled(),
    );
    this.host?.setHostClockMeasurement(enabled);
  }

  private collectCurrentSettings(): PersistedSettings {
    const statsPrefs = this.statsPanel?.getLayoutPrefs() ?? {
      dock: DEFAULT_PERSISTED_SETTINGS.statsDock,
      bottomHeightPx: DEFAULT_PERSISTED_SETTINGS.statsBottomHeightPx,
      rightWidthPx: DEFAULT_PERSISTED_SETTINGS.statsRightWidthPx,
      autoHostProbe: DEFAULT_PERSISTED_SETTINGS.statsAutoHostProbe,
      vramUnit: DEFAULT_PERSISTED_SETTINGS.statsVramUnit,
    };
    return {
      executionMode: Number.parseInt(this.executionModeSelect.value, 10) as ExecutionModeValue,
      autoRun: this.autoRunCheckbox.checked,
      illegalAccessMode: Number.parseInt(
        this.illegalAccessModeSelect.value,
        10,
      ) as IllegalAccessModeValue,
      hardwareAlu: this.hardwareAluCheckbox.checked,
      allowHighBitJump: this.allowHighBitJumpCheckbox.checked,
      haltDetection: this.haltDetectionCheckbox.checked,
      smartKbdIdle: this.smartKbdIdleCheckbox.checked,
      countVramWrites: this.countVramWritesEnabled,
      capsLockOverride: this.capsLockCheckbox.checked,
      captureTab: this.captureTabCheckbox.checked,
      fullscreenLockEsc: this.fullscreenLockEscEnabled,
      uiTheme: this.uiTheme,
      zoomMode: this.zoomSelect.value as ZoomMode,
      ignoreOsDpr: this.ignoreOsDpr,
      frequencyOverlay: this.frequencyOverlayEnabled,
      frequencyOverlayCorner: this.frequencyOverlayCorner,
      speedMax: this.isSpeedMax,
      speedMhz: this.lastNumericSpeedMhz,
      resetRamMode: this.resetRamMode,
      statsDock: statsPrefs.dock,
      statsBottomHeightPx: statsPrefs.bottomHeightPx,
      statsRightWidthPx: statsPrefs.rightWidthPx,
      statsAutoHostProbe: statsPrefs.autoHostProbe,
      statsVramUnit: statsPrefs.vramUnit,
      plugins: this.pluginsPanel?.getConfig() ?? DEFAULT_PERSISTED_SETTINGS.plugins,
      displayStyle: { ...this.displayStyle },
    };
  }

  private persistSettingsIfOptedIn(): void {
    if (!this.rememberSettings || this.applyingSettings) {
      return;
    }
    savePersistedSettings(this.collectCurrentSettings());
  }

  private applyPersistedSettings(settings: PersistedSettings): void {
    this.applyingSettings = true;
    try {
      this.executionModeSelect.value = String(settings.executionMode);
      this.host?.setExecutionMode(settings.executionMode);

      this.autoRunCheckbox.checked = settings.autoRun;

      this.illegalAccessModeSelect.value = String(settings.illegalAccessMode);
      this.host?.setIllegalAccessMode(settings.illegalAccessMode);

      this.hardwareAluCheckbox.checked = settings.hardwareAlu;
      this.host?.setHardwareAluEnabled(settings.hardwareAlu);

      this.allowHighBitJumpCheckbox.checked = settings.allowHighBitJump;
      this.host?.setAllowHighBitJumpEnabled(settings.allowHighBitJump);

      this.haltDetectionCheckbox.checked = settings.haltDetection;
      this.host?.setHaltDetectionEnabled(settings.haltDetection);

      this.smartKbdIdleCheckbox.checked = settings.smartKbdIdle;
      this.host?.setSmartKbdIdleEnabled(settings.smartKbdIdle);

      this.countVramWritesEnabled = settings.countVramWrites;
      this.countVramWritesCheckbox.checked = settings.countVramWrites;
      this.statsCollector.setVramCountingEnabled(settings.countVramWrites);
      this.lastLiveVramSeq = -1;
      this.lastPeakVramSinceReset = 0;
      this.lastPeakVramForRom = 0;
      this.host?.setCountVramWrites(settings.countVramWrites);

      this.setCapsLockEnabled(settings.capsLockOverride);

      this.captureTabCheckbox.checked = settings.captureTab;
      this.keyboard.setCaptureTab(settings.captureTab);

      this.fullscreenLockEscEnabled = settings.fullscreenLockEsc;
      if (!this.fullscreenLockEscCheckbox.disabled) {
        this.fullscreenLockEscCheckbox.checked = settings.fullscreenLockEsc;
      }

      this.applyUiTheme(settings.uiTheme);
      this.zoomSelect.value = settings.zoomMode;
      this.ignoreOsDpr = settings.ignoreOsDpr;
      this.ignoreDprCheckbox.checked = settings.ignoreOsDpr;
      this.frequencyOverlayEnabled = settings.frequencyOverlay;
      this.setFrequencyOverlayCorner(settings.frequencyOverlayCorner);
      this.syncFrequencyOverlayVisibility();

      this.isSpeedMax = settings.speedMax;
      this.lastNumericSpeedMhz = settings.speedMhz;
      this.resetRamMode = settings.resetRamMode;
      this.statsPanel?.applyLayoutPrefs({
        dock: settings.statsDock,
        bottomHeightPx: settings.statsBottomHeightPx,
        rightWidthPx: settings.statsRightWidthPx,
        autoHostProbe: settings.statsAutoHostProbe,
        vramUnit: settings.statsVramUnit,
      });
      this.syncHostClockMeasurement();
      this.pluginsPanel?.applyConfig(settings.plugins);
      this.host?.setPluginsConfig(settings.plugins);
      this.rebuildCurrentSymbols();

      this.syncResetControls();
      this.applyDisplayStyle(settings.displayStyle);
      this.applySpeedSetting();
      this.applyZoomLayout();
      this.updateFpsPill();
    } finally {
      this.applyingSettings = false;
    }
  }

  private setCapsLockEnabled(enabled: boolean): void {
    this.capsLockCheckbox.checked = enabled;
    this.statusCapsBtn.setAttribute('aria-pressed', String(enabled));
    this.keyboard.setCapsLockOverride(enabled);
    this.persistSettingsIfOptedIn();
  }

  private scheduleZoomLayout(): void {
    if (this.layoutRafId !== 0) {
      return;
    }
    this.layoutRafId = window.requestAnimationFrame(() => {
      this.layoutRafId = 0;
      this.applyZoomLayout();
    });
  }

  private bindResizeObservers(): void {
    if (typeof ResizeObserver === 'undefined') {
      return;
    }

    const stageObserver = new ResizeObserver(() => {
      this.scheduleZoomLayout();
    });
    stageObserver.observe(this.dropZone);

    const canvasObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) {
        return;
      }
      const dpEntry: { readonly devicePixelContentBoxSize?: readonly ResizeObserverSize[] } = entry;
      const dpBox = dpEntry.devicePixelContentBoxSize?.[0];
      if (!dpBox) {
        return;
      }

      const boxW = Math.round(dpBox.inlineSize);
      const boxH = Math.round(dpBox.blockSize);
      this.observedPhysWidth = boxW;
      this.observedPhysHeight = boxH;

      if (this.ignoreOsDpr && this.lastLayout && this.lastLayout.integerFactor !== null) {
        const dw = this.lastLayout.backingWidth - boxW;
        const dh = this.lastLayout.backingHeight - boxH;
        if (
          !this.pixelNudgeApplied &&
          (dw !== 0 || dh !== 0) &&
          Math.abs(dw) <= 2 &&
          Math.abs(dh) <= 2
        ) {
          this.pixelNudgeApplied = true;
          const osDpr = window.devicePixelRatio || 1;
          if (dw !== 0) {
            this.canvas.style.width = `${this.lastLayout.cssWidth + (dw * 0.5) / osDpr}px`;
          }
          if (dh !== 0) {
            this.canvas.style.height = `${this.lastLayout.cssHeight + (dh * 0.5) / osDpr}px`;
          }
        }
      } else if (boxW > 0 && boxH > 0) {
        const clamped = clampDisplayBackingSize(boxW, boxH);
        if (clamped.width !== this.backingWidth || clamped.height !== this.backingHeight) {
          this.backingWidth = clamped.width;
          this.backingHeight = clamped.height;
          this.host?.resizeDisplay(clamped.width, clamped.height);
        }
      }
    });

    try {
      canvasObserver.observe(this.canvas, { box: 'device-pixel-content-box' });
    } catch {
      canvasObserver.observe(this.canvas);
    }
  }

  private applyUiTheme(theme: UiTheme): void {
    this.uiTheme = theme;
    this.uiThemeSelect.value = theme;
    const prefersLight =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-color-scheme: light)').matches;
    document.documentElement.dataset.theme = resolveEffectiveUiTheme(theme, prefersLight);
    this.statsPanel?.render();
  }

  private watchSystemColorScheme(): void {
    if (typeof window.matchMedia !== 'function') {
      return;
    }
    const mql = window.matchMedia('(prefers-color-scheme: light)');
    mql.addEventListener('change', () => {
      if (this.uiTheme === 'system') {
        this.applyUiTheme('system');
      }
    });
  }

  private watchDevicePixelRatio(): void {
    if (typeof window.matchMedia !== 'function') {
      return;
    }
    const dpr = window.devicePixelRatio || 1;
    const mql = window.matchMedia(`(resolution: ${dpr}dppx)`);
    mql.addEventListener(
      'change',
      () => {
        this.scheduleZoomLayout();
        this.watchDevicePixelRatio();
      },
      { once: true },
    );
  }

  private applyZoomLayout(): void {
    const mode = this.zoomSelect.value as ZoomMode;
    const fullscreen = this.isFullscreenActive();
    const effectiveMode = resolveEffectiveZoomMode(mode, fullscreen);
    const osDpr = window.devicePixelRatio || 1;

    this.dropZone.classList.toggle(
      'is-edge-to-edge',
      !fullscreen && (effectiveMode === 'stretch' || effectiveMode === 'fit'),
    );
    this.dropZone.classList.toggle('is-stretch-mode', !fullscreen && effectiveMode === 'stretch');
    this.screenFrame.classList.toggle('is-stretch', effectiveMode === 'stretch');

    let availW: number;
    let availH: number;
    if (fullscreen) {
      const fsRect = this.screenFrame.getBoundingClientRect();
      availW = fsRect.width > 0 ? fsRect.width : window.innerWidth;
      availH = fsRect.height > 0 ? fsRect.height : window.innerHeight;
    } else {
      const stageRect = this.dropZone.getBoundingClientRect();
      const stageStyle = window.getComputedStyle(this.dropZone);
      const frameStyle = window.getComputedStyle(this.screenFrame);

      const stagePadX =
        (Number.parseFloat(stageStyle.paddingLeft) || 0) +
        (Number.parseFloat(stageStyle.paddingRight) || 0);
      const stagePadY =
        (Number.parseFloat(stageStyle.paddingTop) || 0) +
        (Number.parseFloat(stageStyle.paddingBottom) || 0);
      const stageBorderX =
        (Number.parseFloat(stageStyle.borderLeftWidth) || 0) +
        (Number.parseFloat(stageStyle.borderRightWidth) || 0);
      const stageBorderY =
        (Number.parseFloat(stageStyle.borderTopWidth) || 0) +
        (Number.parseFloat(stageStyle.borderBottomWidth) || 0);
      const frameChromeX =
        (Number.parseFloat(frameStyle.paddingLeft) || 0) +
        (Number.parseFloat(frameStyle.paddingRight) || 0) +
        (Number.parseFloat(frameStyle.borderLeftWidth) || 0) +
        (Number.parseFloat(frameStyle.borderRightWidth) || 0);
      const frameChromeY =
        (Number.parseFloat(frameStyle.paddingTop) || 0) +
        (Number.parseFloat(frameStyle.paddingBottom) || 0) +
        (Number.parseFloat(frameStyle.borderTopWidth) || 0) +
        (Number.parseFloat(frameStyle.borderBottomWidth) || 0);

      availW =
        stageRect.width > 0
          ? Math.max(1, stageRect.width - stagePadX - stageBorderX - frameChromeX)
          : HACK_SCREEN_WIDTH;
      availH =
        stageRect.height > 0
          ? Math.max(1, stageRect.height - stagePadY - stageBorderY - frameChromeY)
          : HACK_SCREEN_HEIGHT;
    }

    const layoutKey = `${fullscreen ? '1' : '0'}|${effectiveMode}|${availW}|${availH}|${osDpr}|${this.ignoreOsDpr ? '1' : '0'}`;
    if (layoutKey === this.lastLayoutKey) {
      return;
    }
    this.lastLayoutKey = layoutKey;

    const layout = computeDisplayLayout({
      mode: effectiveMode,
      availCssW: availW,
      availCssH: availH,
      osDpr,
      ignoreOsDpr: this.ignoreOsDpr,
    });

    this.lastLayout = layout;
    this.pixelNudgeApplied = false;

    if (effectiveMode === 'stretch') {
      this.canvas.style.width = '100%';
      this.canvas.style.height = '100%';
    } else {
      this.canvas.style.width = `${layout.cssWidth}px`;
      this.canvas.style.height = `${layout.cssHeight}px`;
    }
    this.canvas.style.left = '0px';
    this.canvas.style.top = '0px';

    if (this.ignoreOsDpr && layout.integerFactor !== null) {
      const rect = this.canvas.getBoundingClientRect();
      this.canvas.style.left = `${computeSubpixelSnapOffset(rect.left, osDpr)}px`;
      this.canvas.style.top = `${computeSubpixelSnapOffset(rect.top, osDpr)}px`;
    }

    if (layout.backingWidth !== this.backingWidth || layout.backingHeight !== this.backingHeight) {
      this.backingWidth = layout.backingWidth;
      this.backingHeight = layout.backingHeight;
      this.host?.resizeDisplay(this.backingWidth, this.backingHeight);
    }
    this.statusZoomEl.textContent = layout.label;
  }

  private toggleCpuHud(visible: boolean): void {
    this.cpuHudVisible = visible;
    this.huds?.setCpuVisible(visible);
    this.cpuHudBtn.setAttribute('aria-pressed', String(visible));
    this.host?.setHighFrequencySnapshots(this.cpuHudVisible || this.statusHudVisible);
    if (visible) {
      this.host?.refreshSnapshot();
    }
  }

  private toggleStatusHud(visible: boolean): void {
    this.statusHudVisible = visible;
    this.huds?.setStatusVisible(visible);
    this.statusHudBtn.setAttribute('aria-pressed', String(visible));
    this.host?.setHighFrequencySnapshots(this.cpuHudVisible || this.statusHudVisible);
    if (visible) {
      this.host?.refreshSnapshot();
    }
  }

  private focusScreenKeyboard(): void {
    this.kbdCapture.focus({ preventScroll: true });
  }

  private readPasteDraft(): PasteConfig {
    return {
      script: this.pasteTextarea.value,
      sendRelease: this.pasteSendRelease.checked,
      persistentOnReset: this.pastePersistent.checked,
    };
  }

  private syncPasteInputsFromCommitted(): void {
    this.pasteTextarea.value = this.committedPasteConfig.script;
    this.pasteSendRelease.checked = this.committedPasteConfig.sendRelease;
    this.pastePersistent.checked = this.committedPasteConfig.persistentOnReset;
  }

  private syncPasteUi(): void {
    const view = computePasteDialogViewState(
      this.committedPasteConfig,
      this.readPasteDraft(),
      this.pasteStatus,
    );

    this.pasteStartBtn.disabled = !view.canStartPaste;
    this.pasteClearTextBtn.disabled = !view.canClearText;
    this.pasteSaveBtn.hidden = !view.showSaveButton;
    this.pasteSaveBtn.disabled = !view.canSave;
    this.pasteStopBtn.hidden = !view.showStopButton;

    this.pasteStatusEl.hidden = view.modalStatusKind === 'none';
    this.pasteStatusEl.textContent = view.modalStatusText;
    this.pasteStatusEl.classList.toggle('is-pasting', view.modalStatusKind === 'pasting');
    this.pasteStatusEl.classList.toggle('is-armed', view.modalStatusKind === 'armed');

    this.statusPasteBtn.hidden = !view.statusPillVisible;
    if (view.statusPillVisible && this.statusPasteBtn.textContent !== view.statusPillText) {
      this.statusPasteBtn.textContent = view.statusPillText;
    }

    this.pasteModalBtn.classList.toggle('is-pasting', view.toolbarBadge === 'pasting');
    this.pasteModalBtn.classList.toggle('is-armed', view.toolbarBadge === 'armed');
    this.pasteModalBtn.title =
      view.toolbarBadge === 'pasting'
        ? view.modalStatusText
        : view.toolbarBadge === 'armed'
          ? view.modalStatusText
          : 'Paste keystrokes or script into the Hack keyboard';
  }

  private maybeTriggerPersistentPaste(): void {
    if (
      this.committedPasteConfig.persistentOnReset &&
      this.committedPasteConfig.script.length > 0
    ) {
      const keys = parsePasteScript(
        this.committedPasteConfig.script,
        this.committedPasteConfig.sendRelease,
      );
      if (keys.length > 0) {
        this.host?.startPaste(keys);
      }
    }
  }

  private async loadUploadedFile(file: File): Promise<void> {
    const generation = ++this.romLoadGeneration;
    try {
      const text = await file.text();
      if (generation !== this.romLoadGeneration) {
        return;
      }
      if (file.name.toLowerCase().endsWith('.hack')) {
        const rom = parseHackBinary(text, file.name);
        await this.commitLoadedRom(rom, this.autoRunCheckbox.checked, generation);
      } else {
        await this.loadAsmSource(text, file.name, this.autoRunCheckbox.checked, generation);
      }
      if (generation === this.romLoadGeneration) {
        this.focusScreenKeyboard();
      }
    } catch (err) {
      if (generation !== this.romLoadGeneration) {
        return;
      }
      const message = err instanceof Error ? err.message : 'Failed to load ROM file';
      this.announce(message);
    }
  }

  private async loadAsmSource(
    source: string,
    name: string,
    autoStart: boolean,
    generation = ++this.romLoadGeneration,
  ): Promise<void> {
    try {
      const rom = assembleHackAsm(source, name);
      await this.commitLoadedRom(rom, autoStart, generation);
    } catch (err) {
      if (generation !== this.romLoadGeneration) {
        return;
      }
      const message = err instanceof Error ? err.message : 'Failed to assemble ROM';
      this.announce(message);
    }
  }

  private rebuildCurrentSymbols(): void {
    if (!this.currentRom) {
      this.currentSymbols = null;
      this.jitInspector?.setSymbols(null);
      return;
    }
    this.currentSymbols = buildRomSymbolTable(this.currentRom, this.pluginsPanel?.getConfig());
    this.jitInspector?.setSymbols(this.currentSymbols);
  }

  private async commitLoadedRom(
    rom: HackRomImage,
    autoStart: boolean,
    generation = ++this.romLoadGeneration,
  ): Promise<void> {
    if (generation !== this.romLoadGeneration) {
      return;
    }
    this.currentRom = rom;
    this.currentSymbols = buildRomSymbolTable(rom, this.pluginsPanel?.getConfig());
    this.lastHostClockSeq = 0;
    this.statsCollector.onRomLoaded();
    this.statsPanel?.setRomName(rom.name);
    this.lastSpeedUnit = null;
    this.lastLiveSpeedSeq = -1;
    this.lastPeakSinceResetHz = 0;
    this.lastPeakForRomHz = 0;
    this.lastLiveVramSeq = -1;
    this.lastPeakVramSinceReset = 0;
    this.lastPeakVramForRom = 0;
    this.resetFrequencyOverlayText();
    this.updateSpeedTooltip();
    this.updateFpsPill();
    this.statsPanel?.clearFreqUnits();
    this.statsPanel?.render();
    await this.host?.loadRom(rom.instructions, autoStart);
    if (generation !== this.romLoadGeneration) {
      return;
    }
    this.jitInspector?.onRomLoaded(rom, this.currentSymbols);
    if (this.committedPasteConfig.persistentOnReset) {
      this.committedPasteConfig = { ...this.committedPasteConfig, persistentOnReset: false };
      this.pastePersistent.checked = false;
    }
    this.syncPasteUi();
    this.announce(`Loaded ${rom.name} (${rom.instructions.length} words).`);
  }

  private handleSnapshot(snap: CpuSnapshot): void {
    if (this.statsCollector.isStaleEpoch(snap.statsEpoch)) {
      return;
    }
    this.isRunning =
      snap.actualRunState === ActualRunState.RUNNING ||
      snap.actualRunState === ActualRunState.SLEEPING_THROTTLED ||
      snap.actualRunState === ActualRunState.WAITING_KBD;

    const btnText = this.isRunning ? 'Pause' : 'Run';
    if (this.runPauseBtn.textContent !== btnText) this.runPauseBtn.textContent = btnText;

    const isPaced = !this.isSpeedMax;
    const targetHz = isPaced ? mhzToTargetHz(this.lastNumericSpeedMhz) : 0;
    const prevRunState = this.lastActualRunState;
    const prevActualMode = this.lastActualMode;
    this.lastActualMode = snap.actualMode;
    const modeChanged = prevActualMode !== -1 && snap.actualMode !== prevActualMode;
    if (modeChanged) {
      this.statsPanel?.clearFreqUnits(['sinceChange']);
    }
    const cyclesChangedWhileStopped = !this.isRunning && snap.cycles !== this.lastCycles;
    const hostClockUpdated = snap.hostClockSeq !== this.lastHostClockSeq;
    this.lastHostClockSeq = snap.hostClockSeq;
    const bucketDone = this.statsCollector.onSnapshot(snap, performance.now(), isPaced);
    const liveSpeed = this.statsCollector.getLiveSlidingSpeed();
    const liveSpeedActive =
      this.isRunning && snap.actualRunState !== ActualRunState.WAITING_KBD && liveSpeed.hz > 0;
    const liveSpeedChanged = liveSpeedActive && liveSpeed.seq !== this.lastLiveSpeedSeq;
    const peakState = this.statsCollector.getPeakFrequencyState();
    const peakChanged =
      peakState.peakSinceResetHz !== this.lastPeakSinceResetHz ||
      peakState.peakForRomHz !== this.lastPeakForRomHz;
    if (peakChanged) {
      this.lastPeakSinceResetHz = peakState.peakSinceResetHz;
      this.lastPeakForRomHz = peakState.peakForRomHz;
    }
    const vramHud = this.statsCollector.getLiveVramHudState();
    const vramLiveChanged = vramHud.enabled && vramHud.seq !== this.lastLiveVramSeq;
    const vramPeakChanged =
      vramHud.enabled &&
      (vramHud.peakSinceResetWordsPerSec !== this.lastPeakVramSinceReset ||
        vramHud.peakForRomWordsPerSec !== this.lastPeakVramForRom);
    if (vramLiveChanged) {
      this.lastLiveVramSeq = vramHud.seq;
    }
    if (vramPeakChanged) {
      this.lastPeakVramSinceReset = vramHud.peakSinceResetWordsPerSec;
      this.lastPeakVramForRom = vramHud.peakForRomWordsPerSec;
    }
    if ((bucketDone || liveSpeedChanged || peakChanged) && this.speedTooltipActive) {
      this.updateSpeedTooltip();
    }
    if ((vramLiveChanged || vramPeakChanged) && this.fpsTooltipActive) {
      this.updateFpsPill();
    }
    if (this.statsPanel?.isVisible()) {
      const needFullRender =
        bucketDone ||
        snap.actualRunState !== prevRunState ||
        hostClockUpdated ||
        cyclesChangedWhileStopped;
      if (needFullRender) {
        this.statsPanel.render(true);
      } else if (
        liveSpeedChanged ||
        peakChanged ||
        modeChanged ||
        vramLiveChanged ||
        vramPeakChanged
      ) {
        this.statsPanel.render(false);
      }
    }

    if (!this.isRunning || snap.actualRunState === ActualRunState.WAITING_KBD) {
      if (!this.isRunning && liveSpeed.hz > 0 && liveSpeed.seq !== this.lastLiveSpeedSeq) {
        this.lastLiveSpeedSeq = liveSpeed.seq;
        const unit = resolveStableFrequencyUnit(liveSpeed.hz, this.lastSpeedUnit, targetHz);
        this.lastSpeedUnit = unit;
        this.lastActiveFrequencyText = formatFrequencyWithUnit(liveSpeed.hz, unit);
      }
      const idleUnit = targetHz > 0 ? frequencyUnitForHz(targetHz) : 'MHz';
      const zeroSpeed = formatFrequencyWithUnit(0, idleUnit);
      if (this.statusSpeedEl.textContent !== zeroSpeed) this.statusSpeedEl.textContent = zeroSpeed;
      this.syncFrequencyOverlayText(this.lastActiveFrequencyText ?? zeroSpeed);
      this.statusSpeedEl.classList.remove('stat-speed-paced-ok', 'stat-speed-paced-behind');
      this.lastPacedStatus = isPaced ? 'on-target' : 'max';
      if (snap.actualRunState === ActualRunState.WAITING_KBD) {
        this.lastLiveSpeedSeq = -1;
      }
    } else if (liveSpeed.hz > 0) {
      if (liveSpeedChanged) {
        this.lastLiveSpeedSeq = liveSpeed.seq;
        const unit = resolveStableFrequencyUnit(liveSpeed.hz, this.lastSpeedUnit, targetHz);
        this.lastSpeedUnit = unit;
        const speedText = formatFrequencyWithUnit(liveSpeed.hz, unit);
        if (this.statusSpeedEl.textContent !== speedText)
          this.statusSpeedEl.textContent = speedText;
        this.lastActiveFrequencyText = speedText;
        this.syncFrequencyOverlayText(speedText);
        this.lastPacedStatus = classifyPacedSpeed(liveSpeed.hz, targetHz);
        this.statusSpeedEl.classList.toggle(
          'stat-speed-paced-ok',
          this.lastPacedStatus === 'on-target',
        );
        this.statusSpeedEl.classList.toggle(
          'stat-speed-paced-behind',
          this.lastPacedStatus === 'behind',
        );
        if (this.speedTooltipActive) {
          this.updateSpeedTooltip();
        }
      }
    } else {
      const idleUnit = targetHz > 0 ? frequencyUnitForHz(targetHz) : 'MHz';
      const zeroSpeed = formatFrequencyWithUnit(0, idleUnit);
      if (this.statusSpeedEl.textContent !== zeroSpeed) this.statusSpeedEl.textContent = zeroSpeed;
      this.syncFrequencyOverlayText(this.lastActiveFrequencyText ?? zeroSpeed);
      this.statusSpeedEl.classList.remove('stat-speed-paced-ok', 'stat-speed-paced-behind');
      this.lastPacedStatus = isPaced ? 'on-target' : 'max';
    }

    this.lastCycles = snap.cycles;
    const cyclesText = `${formatCycleCount(snap.cycles)} cycles`;
    if (this.statusCyclesEl.textContent !== cyclesText)
      this.statusCyclesEl.textContent = cyclesText;
    if (this.cyclesTooltipActive || snap.cycles === 0n) {
      this.updateCyclesTooltip();
    }

    let stateText = 'paused';
    const isActiveOrThrottled =
      snap.actualRunState === ActualRunState.RUNNING ||
      snap.actualRunState === ActualRunState.SLEEPING_THROTTLED;
    if (isActiveOrThrottled) stateText = 'running';
    else if (snap.actualRunState === ActualRunState.WAITING_KBD) {
      stateText = 'waiting for key';
    } else if (snap.actualRunState === ActualRunState.HALTED) {
      stateText = 'halted';
      if (this.lastActualRunState !== ActualRunState.HALTED) {
        this.announce(`Program halted at PC ${snap.regPc} (idle 0% CPU).`);
      }
    } else if (snap.actualRunState === ActualRunState.STOPPED_ERROR) {
      stateText = `fault: ${formatErrorCodeName(snap.errorCode)} @ PC ${snap.errorPc}`;
      if (snap.errorCode !== ErrorCode.NONE) {
        const faultKey = `${snap.errorCode}:${snap.errorPc}:${snap.errorAddr}`;
        if (this.lastAnnouncedFaultKey !== faultKey) {
          this.lastAnnouncedFaultKey = faultKey;
          this.announce(
            `CPU stopped: ${formatFaultMessage(snap.errorCode, snap.errorPc, snap.errorAddr)}`,
          );
        }
      }
    } else {
      this.lastAnnouncedFaultKey = '';
    }
    this.statusStateEl.classList.toggle('is-running', isActiveOrThrottled);
    this.statusStateEl.classList.toggle('is-paced', isActiveOrThrottled && isPaced);
    this.statusStateEl.classList.toggle('is-halted', snap.actualRunState === ActualRunState.HALTED);
    this.statusStateEl.classList.toggle(
      'is-waiting-kbd',
      snap.actualRunState === ActualRunState.WAITING_KBD,
    );
    this.statusStateEl.classList.toggle(
      'is-error',
      snap.actualRunState === ActualRunState.STOPPED_ERROR,
    );
    this.lastActualRunState = snap.actualRunState;
    if (this.statusStateEl.textContent !== stateText) this.statusStateEl.textContent = stateText;

    const modeText = formatExecutionMode(snap.actualMode);
    if (this.statusModeEl.textContent !== modeText) this.statusModeEl.textContent = modeText;

    const showWarnings = snap.warningCount > 0;
    if (this.statusWarningsBtn.hidden === showWarnings) {
      this.statusWarningsBtn.hidden = !showWarnings;
    }
    if (showWarnings) {
      const warnText = formatWarningBadge(snap.warningCount);
      if (this.statusWarningsBtn.textContent !== warnText) {
        this.statusWarningsBtn.textContent = warnText;
      }
      const warnTitle = `${formatWarningCount(snap.warningCount)} warnings — click to open Warning Log in Details`;
      if (this.statusWarningsBtn.title !== warnTitle) {
        this.statusWarningsBtn.title = warnTitle;
      }
    }

    this.huds?.update(
      snap,
      this.currentRom,
      this.displayMetrics,
      vramHud,
      this.backingWidth,
      this.backingHeight,
      this.observedPhysWidth,
      this.observedPhysHeight,
      this.statusHudVisible ? this.host?.getWarningLog() : undefined,
      this.currentSymbols,
    );
    this.jitInspector?.setCurrentPc(snap.regPc);
  }

  private resetPeakSinceReset(): void {
    this.lastSpeedUnit = null;
    this.lastLiveSpeedSeq = -1;
    this.lastPeakSinceResetHz = 0;
    this.lastLiveVramSeq = -1;
    this.lastPeakVramSinceReset = 0;
    this.statsPanel?.clearFreqUnits(['last1s', 'trim5s', 'sinceChange', 'sinceReset']);
    this.resetFrequencyOverlayText();
    this.updateSpeedTooltip();
    this.updateFpsPill();
  }

  private updateSpeedTooltip(): void {
    const targetHz = this.isSpeedMax ? 0 : mhzToTargetHz(this.lastNumericSpeedMhz);
    const baseTooltip = formatPeakFrequencyTooltip(
      this.statsCollector.getPeakFrequencyState(),
      targetHz,
      this.lastPacedStatus,
    );
    const tooltip = `${baseTooltip} · Click: toggle overlay · Alt+Shift+F: cycle`;
    if (this.statusSpeedTooltipEl.textContent !== tooltip) {
      this.statusSpeedTooltipEl.textContent = tooltip;
    }
  }

  private updateCyclesTooltip(): void {
    const tooltip = formatCycleCountTooltip(this.lastCycles);
    if (this.statusCyclesTooltipEl.textContent !== tooltip) {
      this.statusCyclesTooltipEl.textContent = tooltip;
    }
  }

  private updateFpsPill(): void {
    const fpsText = formatDisplayFps(this.displayMetrics.displayFps);
    if (this.statusFpsEl.textContent !== fpsText) {
      this.statusFpsEl.textContent = fpsText;
    }
    const vramHud = this.countVramWritesEnabled ? this.statsCollector.getLiveVramHudState() : null;
    const vramInfo: DisplayVramTooltipInfo | null = vramHud?.enabled
      ? {
          liveWordsPerSec: vramHud.liveWordsPerSec,
          peakSinceResetWordsPerSec: vramHud.peakSinceResetWordsPerSec,
          hasData: vramHud.hasData,
        }
      : null;
    const tooltip = formatDisplayFpsTooltip(
      this.displayMetrics.displayFps,
      this.displayMetrics.updatedFps,
      vramInfo,
    );
    if (this.statusFpsTooltipEl.textContent !== tooltip) {
      this.statusFpsTooltipEl.textContent = tooltip;
    }
  }

  private announce(message: string): void {
    this.announcer.textContent = message;
  }
}

// Keep IllegalAccessMode imported so bundle retains type checks cleanly.
export { IllegalAccessMode };
