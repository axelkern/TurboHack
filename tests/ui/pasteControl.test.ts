/**
 * Purpose: Unit tests for `src/ui/pasteControl.ts` covering modal button states, dirty/Save
 * detection, armed auto-paste status, active paste status pill, and toolbar badge transitions.
 * Public API: Vitest suite covering pasteControl.ts.
 * Usage: `npm test -- tests/ui/pasteControl.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import {
  computePasteDialogViewState,
  DEFAULT_PASTE_CONFIG,
  type PasteConfig,
} from '../../src/ui/pasteControl.js';

describe('pasteControl', () => {
  it('disables Start, Clear Text, Save, and hides Stop when empty and idle', () => {
    const view = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, DEFAULT_PASTE_CONFIG, {
      active: false,
      remaining: 0,
    });
    expect(view.parsedKeyCount).toBe(0);
    expect(view.isDirty).toBe(false);
    expect(view.canStartPaste).toBe(false);
    expect(view.canClearText).toBe(false);
    expect(view.showSaveButton).toBe(false);
    expect(view.canSave).toBe(false);
    expect(view.showStopButton).toBe(false);
    expect(view.modalStatusKind).toBe('none');
    expect(view.statusPillVisible).toBe(false);
    expect(view.toolbarBadge).toBe('none');
  });

  it('enables Start Paste and Clear Text for non-empty script without requiring Save when auto-paste is off', () => {
    const draft: PasteConfig = { script: 'AB', sendRelease: true, persistentOnReset: false };
    const view = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, draft, {
      active: false,
      remaining: 0,
    });
    expect(view.parsedKeyCount).toBe(4);
    expect(view.canStartPaste).toBe(true);
    expect(view.canClearText).toBe(true);
    expect(view.isDirty).toBe(false);
    expect(view.showSaveButton).toBe(false);
    expect(view.toolbarBadge).toBe('none');
  });

  it('shows Save when toggling auto-paste ON/OFF and blocks saving empty auto-paste scripts', () => {
    const armedEmptyDraft: PasteConfig = {
      script: '',
      sendRelease: true,
      persistentOnReset: true,
    };
    const emptyView = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, armedEmptyDraft, {
      active: false,
      remaining: 0,
    });
    expect(emptyView.showSaveButton).toBe(true);
    expect(emptyView.canSave).toBe(false);

    const armedDraft: PasteConfig = {
      script: '10 RUN\n',
      sendRelease: true,
      persistentOnReset: true,
    };
    const armedView = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, armedDraft, {
      active: false,
      remaining: 0,
    });
    expect(armedView.showSaveButton).toBe(true);
    expect(armedView.canSave).toBe(true);
    expect(armedView.toolbarBadge).toBe('none');

    // Once committed, modal & toolbar reflect armed state and unchecking shows Save to disarm.
    const committedView = computePasteDialogViewState(armedDraft, armedDraft, {
      active: false,
      remaining: 0,
    });
    expect(committedView.showSaveButton).toBe(false);
    expect(committedView.modalStatusKind).toBe('armed');
    expect(committedView.modalStatusText).toContain('Auto-paste on Reset armed');
    expect(committedView.toolbarBadge).toBe('armed');

    const disarmDraft: PasteConfig = { ...armedDraft, persistentOnReset: false };
    const disarmView = computePasteDialogViewState(armedDraft, disarmDraft, {
      active: false,
      remaining: 0,
    });
    expect(disarmView.showSaveButton).toBe(true);
    expect(disarmView.canSave).toBe(true);
  });

  it('surfaces active paste status pill, Stop button, and toolbar pasting badge', () => {
    const view = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, DEFAULT_PASTE_CONFIG, {
      active: true,
      remaining: 124,
    });
    expect(view.showStopButton).toBe(true);
    expect(view.modalStatusKind).toBe('pasting');
    expect(view.modalStatusText).toBe('Pasting in progress — 124 key events remaining');
    expect(view.statusPillVisible).toBe(true);
    expect(view.statusPillText).toBe('Pasting 124 ×');
    expect(view.toolbarBadge).toBe('pasting');

    const singular = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, DEFAULT_PASTE_CONFIG, {
      active: true,
      remaining: 1,
    });
    expect(singular.modalStatusText).toBe('Pasting in progress — 1 key event remaining');

    const unknownCount = computePasteDialogViewState(DEFAULT_PASTE_CONFIG, DEFAULT_PASTE_CONFIG, {
      active: true,
      remaining: 0,
    });
    expect(unknownCount.modalStatusText).toBe('Pasting in progress…');
    expect(unknownCount.statusPillText).toBe('Pasting… ×');
  });
});
