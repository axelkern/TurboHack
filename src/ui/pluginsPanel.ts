/**
 * Purpose: Declarative Settings UI controller for TurboHack's MMIO I/O plugin framework.
 * Renders plugin cards automatically from `BUILTIN_PLUGINS`, validates base-address bounds
 * and overlaps live, commits valid configurations immediately, and keeps the status-bar I/O
 * pill synchronized.
 * Public API: PluginsPanelOptions, PluginsPanelController.
 * Usage: const panel = new PluginsPanelController({ onChange, onOpenSettings });
 */

import { validatePluginsConfig } from '../engine/plugins/mmioBus.js';
import {
  BUILTIN_PLUGINS,
  getDefaultPluginOptions,
  getDefaultPluginsConfig,
  isPluginConfigAtDefault,
} from '../engine/plugins/registry.js';
import {
  MMIO_PLUGIN_MAX_ADDR,
  MMIO_PLUGIN_MIN_ADDR,
  type PluginDescriptor,
  type PluginInstanceConfig,
  type PluginOptionSpec,
  type PluginOptionValue,
  type PluginsConfig,
} from '../engine/plugins/types.js';
import { requireElement } from './dom.js';

/** Callbacks connecting `PluginsPanelController` to the emulator host and settings store. */
export interface PluginsPanelOptions {
  readonly onChange: (config: PluginsConfig) => void;
  readonly onOpenSettings: () => void;
}

interface PluginCardRefs {
  readonly desc: PluginDescriptor;
  readonly cardEl: HTMLElement;
  readonly enableInput: HTMLInputElement;
  readonly addrInput: HTMLInputElement;
  readonly rangeBadge: HTMLElement;
  readonly resetBtn: HTMLButtonElement;
  readonly errorEl: HTMLElement;
  readonly optionControls: Map<string, HTMLInputElement | HTMLSelectElement>;
}

/**
 * Manages the Settings dialog's I/O Plugins section and the status-bar `I/O` pill.
 */
export class PluginsPanelController {
  private readonly opts: PluginsPanelOptions;
  private readonly masterCheckbox = requireElement('opt-plugins-enabled') as HTMLInputElement;
  private readonly listEl = requireElement('plugins-list');
  private readonly statusBtn = requireElement('stat-plugins') as HTMLButtonElement;
  private readonly cards = new Map<string, PluginCardRefs>();

  private committedConfig: PluginsConfig = getDefaultPluginsConfig(BUILTIN_PLUGINS);
  private draftConfig: PluginsConfig = getDefaultPluginsConfig(BUILTIN_PLUGINS);

  constructor(opts: PluginsPanelOptions) {
    this.opts = opts;
    this.buildCards();
    this.bindEvents();
    this.renderState();
  }

  /** Returns the latest validated plugin configuration. */
  getConfig(): PluginsConfig {
    return this.committedConfig;
  }

  /** Applies an external configuration (e.g. startup defaults or persisted settings). */
  applyConfig(config: PluginsConfig): void {
    this.committedConfig = config;
    this.draftConfig = config;
    this.renderState();
  }

  private buildCards(): void {
    this.listEl.textContent = '';
    for (const desc of BUILTIN_PLUGINS) {
      const cardEl = document.createElement('div');
      cardEl.className = 'plugin-card';
      cardEl.dataset.pluginId = desc.id;

      const head = document.createElement('div');
      head.className = 'plugin-card-head';

      const enableLabel = document.createElement('label');
      enableLabel.className = 'checkbox-row plugin-enable-row';
      const enableInput = document.createElement('input');
      enableInput.type = 'checkbox';
      enableInput.id = `opt-plugin-${desc.id}-enabled`;
      const nameSpan = document.createElement('span');
      nameSpan.className = 'plugin-name';
      nameSpan.textContent = desc.name;
      enableLabel.append(enableInput, nameSpan);

      const rangeBadge = document.createElement('span');
      rangeBadge.className = 'plugin-addr-badge';
      const resetBtn = document.createElement('button');
      resetBtn.type = 'button';
      resetBtn.className = 'hud-mini-btn plugin-reset-btn';
      resetBtn.textContent = '↺';
      resetBtn.setAttribute('aria-label', `Reset ${desc.name} to defaults`);
      const headRight = document.createElement('div');
      headRight.className = 'plugin-card-head-right';
      headRight.append(rangeBadge, resetBtn);
      head.append(enableLabel, headRight);

      const descEl = document.createElement('p');
      descEl.className = 'plugin-desc';
      descEl.textContent = desc.description;

      const addrRow = document.createElement('label');
      addrRow.className = 'field-row plugin-addr-row';
      addrRow.htmlFor = `opt-plugin-${desc.id}-addr`;
      const addrLabel = document.createElement('span');
      addrLabel.textContent = `Base Address (${MMIO_PLUGIN_MIN_ADDR}–${MMIO_PLUGIN_MAX_ADDR - desc.wordCount + 1})`;
      const addrInput = document.createElement('input');
      addrInput.type = 'number';
      addrInput.id = `opt-plugin-${desc.id}-addr`;
      addrInput.className = 'number-input plugin-addr-input';
      addrInput.min = String(MMIO_PLUGIN_MIN_ADDR);
      addrInput.max = String(MMIO_PLUGIN_MAX_ADDR - desc.wordCount + 1);
      addrInput.step = '1';
      addrRow.append(addrLabel, addrInput);

      const errorEl = document.createElement('p');
      errorEl.className = 'plugin-error';
      errorEl.role = 'alert';
      errorEl.hidden = true;

      const optionsWrap = document.createElement('div');
      optionsWrap.className = 'plugin-options';
      const optionControls = new Map<string, HTMLInputElement | HTMLSelectElement>();

      for (const spec of desc.options) {
        const { rowEl, control } = this.buildOptionControl(desc.id, spec);
        optionControls.set(spec.key, control);
        optionsWrap.append(rowEl);
      }

      cardEl.append(head, descEl, addrRow, errorEl);
      if (desc.options.length > 0) {
        cardEl.append(optionsWrap);
      }
      this.listEl.append(cardEl);

      this.cards.set(desc.id, {
        desc,
        cardEl,
        enableInput,
        addrInput,
        rangeBadge,
        resetBtn,
        errorEl,
        optionControls,
      });
    }
  }

  private buildOptionControl(
    pluginId: string,
    spec: PluginOptionSpec,
  ): { rowEl: HTMLElement; control: HTMLInputElement | HTMLSelectElement } {
    const id = `opt-plugin-${pluginId}-${spec.key}`;
    if (spec.kind === 'boolean') {
      const label = document.createElement('label');
      label.className = 'checkbox-row';
      if (spec.description) label.title = spec.description;
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.id = id;
      const span = document.createElement('span');
      span.textContent = spec.label;
      label.append(input, span);
      return { rowEl: label, control: input };
    }

    const row = document.createElement('label');
    row.className = 'field-row';
    row.htmlFor = id;
    if (spec.description) row.title = spec.description;
    const span = document.createElement('span');
    span.textContent = spec.label;

    if (spec.kind === 'select') {
      const select = document.createElement('select');
      select.id = id;
      select.className = 'select-input';
      for (const choice of spec.choices) {
        const opt = document.createElement('option');
        opt.value = choice.value;
        opt.textContent = choice.label;
        select.append(opt);
      }
      row.append(span, select);
      return { rowEl: row, control: select };
    }

    const num = document.createElement('input');
    num.type = 'number';
    num.id = id;
    num.className = 'number-input';
    num.min = String(spec.min);
    num.max = String(spec.max);
    num.step = String(spec.step ?? 1);
    row.append(span, num);
    return { rowEl: row, control: num };
  }

  private bindEvents(): void {
    this.masterCheckbox.addEventListener('change', () => {
      this.draftConfig = {
        ...this.draftConfig,
        masterEnabled: this.masterCheckbox.checked,
      };
      this.validateAndMaybeCommit();
    });

    this.statusBtn.addEventListener('click', () => {
      this.opts.onOpenSettings();
    });

    for (const refs of this.cards.values()) {
      const { desc, enableInput, addrInput, resetBtn, optionControls } = refs;
      enableInput.addEventListener('change', () => {
        this.updatePluginDraft(desc.id, (prev) => ({ ...prev, enabled: enableInput.checked }));
      });
      addrInput.addEventListener('input', () => {
        const parsed = Number(addrInput.value);
        this.updatePluginDraft(desc.id, (prev) => ({ ...prev, baseAddr: parsed }));
      });
      resetBtn.addEventListener('click', () => {
        addrInput.value = String(desc.defaultBaseAddr);
        this.updatePluginDraft(desc.id, (prev) => ({
          ...prev,
          baseAddr: desc.defaultBaseAddr,
          options: getDefaultPluginOptions(desc),
        }));
      });
      for (const spec of desc.options) {
        const ctrl = optionControls.get(spec.key);
        if (!ctrl) continue;
        ctrl.addEventListener('change', () => {
          let val: PluginOptionValue;
          if (spec.kind === 'boolean') {
            val = (ctrl as HTMLInputElement).checked;
          } else if (spec.kind === 'number') {
            const parsed = Number((ctrl as HTMLInputElement).value);
            val = Number.isFinite(parsed)
              ? Math.max(spec.min, Math.min(spec.max, parsed))
              : spec.defaultValue;
          } else {
            val = (ctrl as HTMLSelectElement).value;
          }
          this.updatePluginDraft(desc.id, (prev) => ({
            ...prev,
            options: { ...prev.options, [spec.key]: val },
          }));
        });
      }
    }
  }

  private updatePluginDraft(
    pluginId: string,
    updater: (prev: PluginInstanceConfig) => PluginInstanceConfig,
  ): void {
    const prev = this.draftConfig.plugins[pluginId];
    if (!prev) return;
    this.draftConfig = {
      ...this.draftConfig,
      plugins: {
        ...this.draftConfig.plugins,
        [pluginId]: updater(prev),
      },
    };
    this.validateAndMaybeCommit();
  }

  private validateAndMaybeCommit(): void {
    const errors = validatePluginsConfig(this.draftConfig, BUILTIN_PLUGINS);
    const errorsByPlugin = new Map<string, string>();
    for (const err of errors) {
      if (!errorsByPlugin.has(err.pluginId)) {
        errorsByPlugin.set(err.pluginId, err.message);
      }
    }

    for (const refs of this.cards.values()) {
      const msg = errorsByPlugin.get(refs.desc.id) ?? '';
      refs.errorEl.textContent = msg;
      refs.errorEl.hidden = msg.length === 0;
      refs.addrInput.setAttribute('aria-invalid', String(msg.length > 0));
    }

    this.renderState(errorsByPlugin);
    if (errors.length === 0) {
      this.committedConfig = this.draftConfig;
      this.opts.onChange(this.committedConfig);
    }
  }

  private renderState(errorsByPlugin?: ReadonlyMap<string, string>): void {
    const cfg = this.draftConfig;
    this.masterCheckbox.checked = cfg.masterEnabled;
    this.listEl.classList.toggle('is-master-disabled', !cfg.masterEnabled);

    const activeLabels: string[] = [];
    for (const refs of this.cards.values()) {
      const entry = cfg.plugins[refs.desc.id];
      if (!entry) continue;
      refs.enableInput.checked = entry.enabled;
      const addrStr = Number.isFinite(entry.baseAddr) ? String(entry.baseAddr) : '';
      if (document.activeElement !== refs.addrInput && refs.addrInput.value !== addrStr) {
        refs.addrInput.value = addrStr;
      }
      const endAddr = Number.isInteger(entry.baseAddr)
        ? entry.baseAddr + refs.desc.wordCount - 1
        : NaN;
      refs.rangeBadge.textContent = Number.isFinite(endAddr)
        ? `${entry.baseAddr}–${endAddr}`
        : 'invalid';
      const atDefault = isPluginConfigAtDefault(refs.desc, entry);
      refs.resetBtn.disabled = atDefault;
      refs.resetBtn.title = atDefault
        ? `Already at default settings (base ${refs.desc.defaultBaseAddr})`
        : `Reset to defaults (base ${refs.desc.defaultBaseAddr})`;
      refs.cardEl.classList.toggle('is-plugin-active', cfg.masterEnabled && entry.enabled);

      const err = errorsByPlugin?.get(refs.desc.id) ?? '';
      refs.errorEl.textContent = err;
      refs.errorEl.hidden = err.length === 0;
      refs.addrInput.setAttribute('aria-invalid', String(err.length > 0));

      for (const spec of refs.desc.options) {
        const ctrl = refs.optionControls.get(spec.key);
        const val = entry.options[spec.key] ?? spec.defaultValue;
        if (!ctrl) continue;
        if (spec.kind === 'boolean') {
          (ctrl as HTMLInputElement).checked = Boolean(val);
        } else {
          ctrl.value = String(val);
        }
      }

      if (cfg.masterEnabled && entry.enabled && Number.isFinite(endAddr)) {
        activeLabels.push(`${refs.desc.name} (${entry.baseAddr}–${endAddr})`);
      }
    }

    const activeCount = activeLabels.length;
    this.statusBtn.hidden = activeCount === 0;
    if (activeCount > 0) {
      this.statusBtn.textContent = `I/O: ${activeCount}`;
      this.statusBtn.title = `Active I/O plugins: ${activeLabels.join(', ')} — click to configure`;
    }
  }
}
