/**
 * Purpose: Docked right-side JIT Code Inspector drawer controller managing resizable split width,
 * lock-free compiled region discovery, search/sort/filter, Jump-to-PC / Inspect-any-PC,
 * multi-stage views (ASM + WAT, WASM (WAT), ASM + JS, JS, Raw/Opt IR, Structured),
 * clickable exit links, and `.wat`/`.js` export.
 * Public API: JitInspectorController.
 * Usage: const inspector = new JitInspectorController(host, onAnnounce); inspector.onRomLoaded(rom);
 */

import {
  analyzeRom,
  planRegionAt,
  type RomStaticAnalysis,
} from '../compiler/analyzer/staticAnalyzer.js';
import {
  exportRegionsBundleJs,
  exportRegionsBundleWat,
  inspectRegion,
  type RegionInspection,
} from '../compiler/regionInspector.js';
import { makeCompileProfile, type CompileProfile } from '../compiler/profile.js';
import { IllegalAccessMode } from '../engine/memory/memoryLayout.js';
import type { RuntimeHost } from '../engine/runtime/runtimeHost.js';
import type { HackRomImage } from '../platforms/hack/loader.js';
import { buildRomSymbolTable, type RomSymbolTable } from '../platforms/hack/symbols.js';
import { requireElement } from './dom.js';
import { renderHighlightedCode, type HighlightLanguage } from './syntaxHighlight.js';

type InspectorViewMode = 'split-wat' | 'wat' | 'split' | 'js' | 'raw-ir' | 'opt-ir' | 'structured';
type SortMode = 'hot' | 'pc' | 'size';
type FilterMode = 'all' | 'loops' | 'dynamic';

interface RegionListEntry {
  readonly entryPc: number;
  readonly label: string | null;
  readonly isLoop: boolean;
  readonly isDynamic: boolean;
  readonly blockCount: number;
  readonly instrCount: number;
  readonly compiledOrder: number | null;
  readonly coveredPcs: readonly number[];
}

/**
 * Controls the collapsible, resizable right-side JIT Code Inspector drawer.
 */
export class JitInspectorController {
  private readonly host: RuntimeHost;
  private readonly onAnnounce: (msg: string) => void;
  private readonly onVisibilityChange: (visible: boolean) => void;

  private readonly drawerEl = requireElement('jit-drawer');
  private readonly splitterEl = requireElement('jit-splitter');
  private readonly toggleBtn = requireElement('btn-toggle-jit-drawer') as HTMLButtonElement;
  private readonly summaryEl = requireElement('jit-summary');

  private readonly searchInput = requireElement('jit-search') as HTMLInputElement;
  private readonly sortSelect = requireElement('jit-sort') as HTMLSelectElement;
  private readonly filterSelect = requireElement('jit-filter') as HTMLSelectElement;
  private readonly regionListEl = requireElement('jit-region-list');
  private readonly commentsCheckbox = requireElement('jit-opt-comments') as HTMLInputElement;

  private readonly statsTextEl = requireElement('jit-stats-text');
  private readonly exitLinksEl = requireElement('jit-exit-links');
  private readonly codeAreaEl = requireElement('jit-code-area');
  private readonly paneAsmEl = requireElement('jit-pane-asm');
  private readonly paneMainTitleEl = requireElement('jit-pane-main-title');
  private readonly codeAsmEl = requireElement('jit-code-asm');
  private readonly codeMainEl = requireElement('jit-code-main');
  private readonly tabButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-jit-view]'),
  );
  private readonly exportBtn = requireElement('btn-jit-export') as HTMLButtonElement;

  private currentRom: HackRomImage | null = null;
  private symbols: RomSymbolTable | null = null;
  private analysis: RomStaticAnalysis | null = null;
  private visible = false;
  private currentPc = 0;

  private viewMode: InspectorViewMode = 'split-wat';
  private compiledEntries: readonly number[] = [];
  private compiledOrderMap = new Map<number, number>();
  private activeProfile: CompileProfile = makeCompileProfile(
    IllegalAccessMode.IGNORE,
    false,
    false,
    false,
  );
  private customRequestedPcs = new Set<number>();
  private selectedEntryPc: number | null = 0;
  private currentInspection: RegionInspection | null = null;
  private catalog: RegionListEntry[] = [];

  constructor(
    host: RuntimeHost,
    onAnnounce: (msg: string) => void,
    onVisibilityChange: (visible: boolean) => void,
  ) {
    this.host = host;
    this.onAnnounce = onAnnounce;
    this.onVisibilityChange = onVisibilityChange;
    this.bindEvents();
  }

  /** Returns true when the docked JIT Inspector drawer is open. */
  isVisible(): boolean {
    return this.visible;
  }

  /** Updates the latest observed CPU PC for Jump-to-PC navigation. */
  setCurrentPc(pc: number): void {
    this.currentPc = pc & 0x7fff;
  }

  /** Re-runs static analysis on a newly loaded ROM and refreshes the inspector if visible. */
  onRomLoaded(rom: HackRomImage, symbols?: RomSymbolTable): void {
    this.currentRom = rom;
    this.symbols = symbols ?? buildRomSymbolTable(rom);
    this.analysis = analyzeRom(rom.instructions, rom.instructions.length);
    this.customRequestedPcs.clear();
    this.compiledEntries = [];
    this.compiledOrderMap.clear();
    this.selectedEntryPc = rom.instructions.length > 0 ? 0 : null;
    if (this.visible) {
      void this.refresh();
    }
  }

  /** Updates context-aware symbol tables (e.g. when MMIO plugin addresses change). */
  setSymbols(symbols: RomSymbolTable | null): void {
    this.symbols = symbols;
    if (this.visible && this.currentRom && this.analysis) {
      this.rebuildCatalog();
      this.renderRegionList();
      this.inspectSelectedRegion();
    }
  }

  /** Shows or hides the docked JIT Inspector drawer. */
  setVisible(visible: boolean): void {
    this.visible = visible;
    this.drawerEl.hidden = !visible;
    this.splitterEl.hidden = !visible;
    this.toggleBtn.setAttribute('aria-pressed', String(visible));
    this.onVisibilityChange(visible);
    if (visible) {
      void this.refresh();
    }
  }

  /** Fetches the latest compiled-entry log from the runtime and re-renders regions + active code. */
  async refresh(): Promise<void> {
    if (!this.currentRom || !this.analysis) {
      this.summaryEl.textContent = 'No ROM';
      return;
    }

    const { entries, profile } = await this.host.getCompiledEntries();
    this.compiledEntries = entries;
    this.activeProfile = profile;
    this.compiledOrderMap = new Map<number, number>();
    for (let i = 0; i < entries.length; i++) {
      const pc = entries[i];
      if (pc !== undefined && !this.compiledOrderMap.has(pc)) {
        this.compiledOrderMap.set(pc, i);
      }
    }

    this.rebuildCatalog();
    this.renderRegionList();
    this.updateSummaryBadge();
    this.inspectSelectedRegion();
  }

  /** Focuses and inspects the region covering `pc` (compiling on-demand in inspector if dynamic). */
  inspectPc(pc: number): void {
    if (!this.currentRom || !this.analysis) return;
    const clamped = pc & 0x7fff;
    if (clamped >= this.currentRom.instructions.length) {
      this.onAnnounce(
        `PC ${clamped} is outside loaded ROM (${this.currentRom.instructions.length} words).`,
      );
      return;
    }

    // Prefer an already-compiled/cataloged region whose coveredPcs contains `clamped`, else `clamped` directly.
    let targetEntry = clamped;
    const exactMatch = this.catalog.find((item) => item.entryPc === clamped);
    if (!exactMatch) {
      const covering = this.catalog.find(
        (item) => item.compiledOrder !== null && item.coveredPcs.includes(clamped),
      );
      if (covering) {
        targetEntry = covering.entryPc;
      } else {
        this.customRequestedPcs.add(clamped);
        this.rebuildCatalog();
      }
    }

    this.selectedEntryPc = targetEntry;
    this.renderRegionList();
    this.inspectSelectedRegion();
  }

  private bindEvents(): void {
    this.toggleBtn.addEventListener('click', () => {
      this.setVisible(!this.visible);
    });
    requireElement('btn-jit-close').addEventListener('click', () => {
      this.setVisible(false);
    });
    requireElement('btn-jit-refresh').addEventListener('click', () => {
      void this.refresh();
    });
    requireElement('btn-jit-current-pc').addEventListener('click', () => {
      void this.refresh().then(() => {
        this.inspectPc(this.currentPc);
      });
    });

    const inspectTypedPc = (): void => {
      const raw = this.searchInput.value.trim();
      if (!raw) return;
      const parsed =
        raw.startsWith('0x') || raw.startsWith('0X')
          ? Number.parseInt(raw.slice(2), 16)
          : Number.parseInt(raw, 10);
      if (Number.isFinite(parsed) && parsed >= 0 && parsed < 32768) {
        this.inspectPc(parsed);
      } else if (this.currentRom) {
        // Resolve symbol label if typed into search box.
        const upper = raw.toLowerCase();
        const labelMap = this.symbols?.labelByPc ?? this.currentRom.labelByPc;
        for (const [pc, lbl] of labelMap) {
          if (lbl.toLowerCase() === upper) {
            this.inspectPc(pc);
            return;
          }
        }
        this.onAnnounce(`No PC or exact label matching "${raw}".`);
      }
    };

    requireElement('btn-jit-inspect-pc').addEventListener('click', inspectTypedPc);
    this.searchInput.addEventListener('input', () => {
      this.renderRegionList();
    });
    this.searchInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        inspectTypedPc();
      }
    });
    this.sortSelect.addEventListener('change', () => {
      this.renderRegionList();
    });
    this.filterSelect.addEventListener('change', () => {
      this.renderRegionList();
    });

    const activateTab = (btn: HTMLButtonElement): void => {
      const mode = btn.dataset.jitView as InspectorViewMode | undefined;
      if (!mode) return;
      this.viewMode = mode;
      for (const b of this.tabButtons) {
        b.setAttribute('aria-selected', String(b === btn));
        b.tabIndex = b === btn ? 0 : -1;
      }
      this.renderCodePanes();
    };

    for (let i = 0; i < this.tabButtons.length; i++) {
      const btn = this.tabButtons[i];
      if (!btn) continue;
      btn.tabIndex = btn.getAttribute('aria-selected') === 'true' ? 0 : -1;
      btn.addEventListener('click', () => {
        activateTab(btn);
      });
      btn.addEventListener('keydown', (ev) => {
        if (
          ev.key !== 'ArrowLeft' &&
          ev.key !== 'ArrowRight' &&
          ev.key !== 'Home' &&
          ev.key !== 'End'
        ) {
          return;
        }
        ev.preventDefault();
        const count = this.tabButtons.length;
        const nextIdx =
          ev.key === 'Home'
            ? 0
            : ev.key === 'End'
              ? count - 1
              : ev.key === 'ArrowRight'
                ? (i + 1) % count
                : (i - 1 + count) % count;
        const target = this.tabButtons[nextIdx];
        if (target) {
          activateTab(target);
          target.focus();
        }
      });
    }

    this.commentsCheckbox.addEventListener('change', () => {
      this.inspectSelectedRegion();
    });

    requireElement('btn-jit-copy').addEventListener('click', () => {
      void this.copyActiveView();
    });
    requireElement('btn-jit-export').addEventListener('click', () => {
      this.exportBundle(false);
    });
    requireElement('btn-jit-export-all').addEventListener('click', () => {
      this.exportBundle(true);
    });

    this.bindSplitterResize();
  }

  private bindSplitterResize(): void {
    const appShell = document.getElementById('app');
    if (!appShell) return;

    let dragging = false;
    let startX = 0;
    let startWidth = 560;

    const applyWidth = (nextPx: number): void => {
      const maxW = Math.max(360, Math.floor(window.innerWidth * 0.75));
      const clamped = Math.max(320, Math.min(maxW, Math.round(nextPx)));
      appShell.style.setProperty('--jit-drawer-width', `${clamped}px`);
    };

    this.splitterEl.addEventListener('pointerdown', (ev) => {
      dragging = true;
      startX = ev.clientX;
      startWidth = this.drawerEl.getBoundingClientRect().width || 560;
      this.splitterEl.setPointerCapture(ev.pointerId);
      ev.preventDefault();
    });

    this.splitterEl.addEventListener('pointermove', (ev) => {
      if (!dragging) return;
      const dx = startX - ev.clientX;
      applyWidth(startWidth + dx);
    });

    const endDrag = (): void => {
      dragging = false;
    };
    this.splitterEl.addEventListener('pointerup', endDrag);
    this.splitterEl.addEventListener('pointercancel', endDrag);

    this.splitterEl.addEventListener('keydown', (ev) => {
      const cur = this.drawerEl.getBoundingClientRect().width || 560;
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        applyWidth(cur + 32);
      } else if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        applyWidth(cur - 32);
      }
    });
  }

  private rebuildCatalog(): void {
    if (!this.currentRom || !this.analysis) {
      this.catalog = [];
      return;
    }

    const rom = this.currentRom;
    const analysis = this.analysis;
    const seen = new Set<number>();
    const orderedPcs: number[] = [];

    for (const pc of this.compiledEntries) {
      if (!seen.has(pc)) {
        seen.add(pc);
        orderedPcs.push(pc);
      }
    }
    for (const pc of this.customRequestedPcs) {
      if (!seen.has(pc)) {
        seen.add(pc);
        orderedPcs.push(pc);
      }
    }
    for (const pc of analysis.priorityEntryPcs) {
      if (!seen.has(pc)) {
        seen.add(pc);
        orderedPcs.push(pc);
      }
    }

    const entries: RegionListEntry[] = [];
    for (const entryPc of orderedPcs) {
      if (entryPc >= rom.instructions.length) continue;
      const plan = planRegionAt(rom.instructions, analysis, entryPc);
      const instrCount = plan.blocks.reduce((sum, b) => sum + (b.endPc - b.startPc), 0);
      const coveredPcs: number[] = [];
      for (const b of plan.blocks) {
        for (let pc = b.startPc; pc < b.endPc; pc++) coveredPcs.push(pc);
      }
      const labelMap = this.symbols?.labelByPc ?? rom.labelByPc;
      entries.push({
        entryPc,
        label: labelMap.get(entryPc) ?? null,
        isLoop: plan.isLoopRegion,
        isDynamic: plan.blocks.some((b) => b.staticBlockId === null),
        blockCount: plan.blocks.length,
        instrCount,
        compiledOrder: this.compiledOrderMap.get(entryPc) ?? null,
        coveredPcs,
      });
    }

    this.catalog = entries;
  }

  private updateSummaryBadge(): void {
    const compiledCount = this.compiledEntries.length;
    const totalCount = this.catalog.length;
    this.summaryEl.textContent = `${compiledCount} hot / ${totalCount} total`;
  }

  private getFilteredSortedCatalog(): RegionListEntry[] {
    const q = this.searchInput.value.trim().toLowerCase();
    const filter = this.filterSelect.value as FilterMode;
    const sort = this.sortSelect.value as SortMode;

    const filtered = this.catalog.filter((item) => {
      if (filter === 'loops' && !item.isLoop) return false;
      if (filter === 'dynamic' && !item.isDynamic) return false;
      if (!q) return true;
      const pcStr = String(item.entryPc);
      const hexStr = `0x${item.entryPc.toString(16)}`;
      const lbl = item.label?.toLowerCase() ?? '';
      return pcStr.includes(q) || hexStr.includes(q) || lbl.includes(q);
    });

    filtered.sort((a, b) => {
      if (sort === 'pc') {
        return a.entryPc - b.entryPc;
      }
      if (sort === 'size') {
        if (b.instrCount !== a.instrCount) return b.instrCount - a.instrCount;
        return a.entryPc - b.entryPc;
      }
      // 'hot': compiled regions first by compile order, then remaining static regions.
      const aHot = a.compiledOrder ?? Number.MAX_SAFE_INTEGER;
      const bHot = b.compiledOrder ?? Number.MAX_SAFE_INTEGER;
      if (aHot !== bHot) return aHot - bHot;
      return a.entryPc - b.entryPc;
    });

    return filtered;
  }

  private renderRegionList(): void {
    const items = this.getFilteredSortedCatalog();
    const frag = document.createDocumentFragment();

    // Render up to 300 rows to keep DOM snappy even on large 32K ROMs.
    const cap = Math.min(items.length, 300);
    for (let i = 0; i < cap; i++) {
      const item = items[i];
      if (!item) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'jit-region-item';
      btn.setAttribute('role', 'option');
      const isSelected = item.entryPc === this.selectedEntryPc;
      btn.setAttribute('aria-selected', String(isSelected));
      if (isSelected) btn.classList.add('is-selected');

      const pcSpan = document.createElement('span');
      pcSpan.className = 'jit-region-pc';
      pcSpan.textContent = `PC ${item.entryPc}`;
      btn.appendChild(pcSpan);

      if (item.label) {
        const lblSpan = document.createElement('span');
        lblSpan.className = 'jit-region-label';
        lblSpan.textContent = item.label;
        btn.appendChild(lblSpan);
      }

      const tagsSpan = document.createElement('span');
      tagsSpan.className = 'jit-region-meta';
      const parts: string[] = [`${item.instrCount}i`];
      if (item.compiledOrder !== null) parts.push(`#${item.compiledOrder + 1}`);
      if (item.isLoop) parts.push('LOOP');
      if (item.isDynamic) parts.push('DYN');
      tagsSpan.textContent = parts.join(' ');
      btn.appendChild(tagsSpan);

      btn.addEventListener('click', () => {
        this.selectedEntryPc = item.entryPc;
        this.renderRegionList();
        this.inspectSelectedRegion();
      });

      frag.appendChild(btn);
    }

    if (items.length > cap) {
      const more = document.createElement('div');
      more.className = 'jit-list-more';
      more.textContent = `Showing ${cap} of ${items.length} regions — filter by PC or label to narrow.`;
      frag.appendChild(more);
    }

    this.regionListEl.replaceChildren(frag);
  }

  private inspectSelectedRegion(): void {
    if (!this.currentRom || !this.analysis || this.selectedEntryPc === null) {
      this.currentInspection = null;
      this.statsTextEl.textContent = 'No region selected.';
      this.exitLinksEl.replaceChildren();
      this.codeAsmEl.textContent = '';
      this.codeMainEl.textContent = '';
      return;
    }

    this.currentInspection = inspectRegion(
      this.currentRom.instructions,
      this.currentRom.instructions.length,
      this.analysis,
      this.selectedEntryPc,
      this.activeProfile,
      {
        includeComments: this.commentsCheckbox.checked,
        labelByPc: this.symbols?.labelByPc ?? this.currentRom.labelByPc,
        aSymbolByPc: this.symbols?.aSymbolByPc,
        ramCommentByAddr: this.symbols?.ramCommentByAddr,
      },
    );

    this.renderMetaBar(this.currentInspection);
    this.renderCodePanes();
  }

  private renderMetaBar(info: RegionInspection): void {
    const lblText = info.label ? ` (${info.label})` : '';
    const dynTag = info.isDynamicMidBlock ? ' • dynamic mid-block' : '';
    const loopTag = info.isLoop ? ' • loop' : '';
    this.statsTextEl.textContent = `PC ${info.entryPc}${lblText} • ${info.blockCount} blk • ${info.instrCount} instr • IR ${info.rawOpCount}→${info.optimizedOpCount} ops • ${info.wasmByteLength} B wasm${loopTag}${dynTag}`;

    const frag = document.createDocumentFragment();
    if (info.exitTargets.length > 0) {
      const prefix = document.createElement('span');
      prefix.className = 'jit-exits-prefix';
      prefix.textContent = 'Exits:';
      frag.appendChild(prefix);

      for (const target of info.exitTargets) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'jit-exit-chip';
        chip.textContent = target.label ? `PC ${target.pc} (${target.label})` : `PC ${target.pc}`;
        chip.addEventListener('click', () => {
          this.inspectPc(target.pc);
        });
        frag.appendChild(chip);
      }
    }
    this.exitLinksEl.replaceChildren(frag);
  }

  private isWatView(): boolean {
    return this.viewMode === 'split-wat' || this.viewMode === 'wat';
  }

  private getMainPaneData(): {
    readonly title: string;
    readonly code: string;
    readonly lang: HighlightLanguage;
  } {
    const info = this.currentInspection;
    if (!info) {
      return this.isWatView()
        ? { title: 'WebAssembly (WAT)', code: '', lang: 'wat' }
        : { title: 'Generated JS', code: '', lang: 'js' };
    }
    switch (this.viewMode) {
      case 'split-wat':
      case 'wat':
        return { title: 'WebAssembly (WAT)', code: info.watSource, lang: 'wat' };
      case 'split':
      case 'js':
        return { title: 'Generated JS', code: info.jsSource, lang: 'js' };
      case 'raw-ir':
        return { title: 'Raw SSA IR', code: info.rawIr, lang: 'ir' };
      case 'opt-ir':
        return { title: 'Optimized SSA IR', code: info.optimizedIr, lang: 'ir' };
      case 'structured':
        return { title: 'Structured Control IR', code: info.structuredIr, lang: 'ir' };
    }
  }

  private renderCodePanes(): void {
    const isSplit = this.viewMode === 'split' || this.viewMode === 'split-wat';
    this.codeAreaEl.classList.toggle('is-split', isSplit);
    this.paneAsmEl.hidden = !isSplit;
    this.exportBtn.textContent = this.isWatView() ? 'Export .wat' : 'Export .js';

    const mainData = this.getMainPaneData();
    this.paneMainTitleEl.textContent = mainData.title;

    if (isSplit && this.currentInspection) {
      renderHighlightedCode(this.codeAsmEl, this.currentInspection.hackAsm, 'asm');
    } else {
      this.codeAsmEl.textContent = '';
    }
    renderHighlightedCode(this.codeMainEl, mainData.code, mainData.lang);
  }

  private async copyActiveView(): Promise<void> {
    const mainData = this.getMainPaneData();
    if (!mainData.code) return;
    try {
      await navigator.clipboard.writeText(mainData.code);
      this.onAnnounce(`Copied ${mainData.title} to clipboard.`);
    } catch {
      this.onAnnounce('Clipboard write unavailable in this browser context.');
    }
  }

  private exportBundle(allRegions: boolean): void {
    if (!this.currentRom || !this.analysis) return;

    const opts = {
      includeComments: this.commentsCheckbox.checked,
      labelByPc: this.symbols?.labelByPc ?? this.currentRom.labelByPc,
      aSymbolByPc: this.symbols?.aSymbolByPc,
      ramCommentByAddr: this.symbols?.ramCommentByAddr,
    };

    const inspections: RegionInspection[] = [];
    if (allRegions) {
      const targets =
        this.compiledEntries.length > 0 ? this.compiledEntries : this.analysis.priorityEntryPcs;
      const seen = new Set<number>();
      for (const pc of targets) {
        if (seen.has(pc) || pc >= this.currentRom.instructions.length) continue;
        seen.add(pc);
        inspections.push(
          inspectRegion(
            this.currentRom.instructions,
            this.currentRom.instructions.length,
            this.analysis,
            pc,
            this.activeProfile,
            opts,
          ),
        );
      }
    } else if (this.currentInspection) {
      inspections.push(this.currentInspection);
    }

    if (inspections.length === 0) return;

    const isWat = this.isWatView();
    const baseName = this.currentRom.name.replace(/\.[^.]+$/, '');
    const ext = isWat ? 'wat' : 'js';
    const bundle = isWat
      ? exportRegionsBundleWat(this.currentRom.name, this.activeProfile, inspections, opts)
      : exportRegionsBundleJs(this.currentRom.name, this.activeProfile, inspections);
    const mime = isWat ? 'text/plain;charset=utf-8' : 'text/javascript;charset=utf-8';
    const blob = new Blob([bundle], { type: mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = allRegions
      ? `${baseName}.jit.all.${ext}`
      : `${baseName}.pc${inspections[0]?.entryPc ?? 0}.${ext}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    this.onAnnounce(`Exported ${inspections.length} region(s) as ${link.download}.`);
  }
}
