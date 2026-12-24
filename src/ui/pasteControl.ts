/**
 * Purpose: Pure state-derivation helpers for the Paste Keystrokes modal, status-bar live paste
 * pill, and toolbar Paste button active/armed indicators.
 * Public API: PasteConfig, DEFAULT_PASTE_CONFIG, PasteToolbarBadge, PasteDialogViewState,
 * computePasteDialogViewState().
 * Usage: const view = computePasteDialogViewState(committed, draft, pasteStatus);
 */

import type { PasteQueueStatus } from '../engine/runtime/runtimeHost.js';
import { parsePasteScript } from '../platforms/hack/keyboard.js';

/** Committed or draft configuration edited inside the Paste Keystrokes modal. */
export interface PasteConfig {
  readonly script: string;
  readonly sendRelease: boolean;
  readonly persistentOnReset: boolean;
}

/** Initial factory state for the Paste Keystrokes modal. */
export const DEFAULT_PASTE_CONFIG: PasteConfig = {
  script: '',
  sendRelease: true,
  persistentOnReset: false,
};

/** Visual badge state displayed on the toolbar Paste button. */
export type PasteToolbarBadge = 'none' | 'armed' | 'pasting';

/** Derived button enablement, visibility, and status text for all paste UI controls. */
export interface PasteDialogViewState {
  readonly parsedKeyCount: number;
  readonly isDirty: boolean;
  readonly canStartPaste: boolean;
  readonly canClearText: boolean;
  readonly showSaveButton: boolean;
  readonly canSave: boolean;
  readonly showStopButton: boolean;
  readonly modalStatusKind: 'none' | 'pasting' | 'armed';
  readonly modalStatusText: string;
  readonly statusPillVisible: boolean;
  readonly statusPillText: string;
  readonly toolbarBadge: PasteToolbarBadge;
}

function formatKeyEventLabel(count: number): string {
  return count === 1 ? '1 key event' : `${count} key events`;
}

/**
 * Computes all derived UI state for the Paste modal, status-bar pill, and toolbar indicator
 * from the committed config, live modal draft, and active queue status.
 */
export function computePasteDialogViewState(
  committed: PasteConfig,
  draft: PasteConfig,
  queue: PasteQueueStatus,
): PasteDialogViewState {
  const parsedKeyCount = parsePasteScript(draft.script, draft.sendRelease).length;
  const committedKeyCount = parsePasteScript(committed.script, committed.sendRelease).length;

  const isDirty =
    draft.persistentOnReset !== committed.persistentOnReset ||
    (draft.persistentOnReset &&
      (draft.script !== committed.script || draft.sendRelease !== committed.sendRelease));

  const canStartPaste = parsedKeyCount > 0;
  const canClearText = draft.script.length > 0;
  const showSaveButton = isDirty;
  const canSave = isDirty && (!draft.persistentOnReset || parsedKeyCount > 0);
  const showStopButton = queue.active;

  let modalStatusKind: 'none' | 'pasting' | 'armed' = 'none';
  let modalStatusText = '';
  if (queue.active) {
    modalStatusKind = 'pasting';
    modalStatusText =
      queue.remaining > 0
        ? `Pasting in progress — ${formatKeyEventLabel(queue.remaining)} remaining`
        : 'Pasting in progress…';
  } else if (committed.persistentOnReset && committedKeyCount > 0) {
    modalStatusKind = 'armed';
    modalStatusText = `Auto-paste on Reset armed (${formatKeyEventLabel(committedKeyCount)})`;
  }

  const statusPillVisible = queue.active;
  const statusPillText = queue.remaining > 0 ? `Pasting ${queue.remaining} ×` : 'Pasting… ×';

  const toolbarBadge: PasteToolbarBadge = queue.active
    ? 'pasting'
    : committed.persistentOnReset && committedKeyCount > 0
      ? 'armed'
      : 'none';

  return {
    parsedKeyCount,
    isDirty,
    canStartPaste,
    canClearText,
    showSaveButton,
    canSave,
    showStopButton,
    modalStatusKind,
    modalStatusText,
    statusPillVisible,
    statusPillText,
    toolbarBadge,
  };
}
