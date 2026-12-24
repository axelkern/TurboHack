/**
 * Purpose: Shared DOM element lookup helper throwing explicit diagnostic errors on missing IDs.
 * Public API: requireElement().
 * Usage: const btn = requireElement('btn-run-pause') as HTMLButtonElement;
 */

/**
 * Looks up a DOM element by `id` and throws if it is missing from the document.
 */
export function requireElement(id: string): HTMLElement {
  const element = document.getElementById(id);
  if (!element) {
    throw new Error(`Missing required DOM element: #${id}`);
  }
  return element;
}
