/**
 * Purpose: Registers the COOP/COEP service worker on static hosts (such as GitHub Pages)
 * to enable crossOriginIsolated SharedArrayBuffer execution, with a single-reload guard.
 * Public API: ensureCrossOriginIsolation() -> Promise<CoiStatus>.
 * Usage: const status = await ensureCrossOriginIsolation();
 */

/** Result of cross-origin isolation bootstrap. */
export type CoiStatus = 'isolated' | 'reloading' | 'fallback';

const COI_RELOAD_GUARD_KEY = 'turbohack.coiReloadAttempted';

/**
 * Ensures the COOP/COEP service worker is registered when crossOriginIsolated is false.
 * Reloads at most once per session so restricted browsers (e.g. private browsing) fall back cleanly.
 */
export async function ensureCrossOriginIsolation(): Promise<CoiStatus> {
  if (typeof window === 'undefined') {
    return 'fallback';
  }
  if (window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined') {
    try {
      window.sessionStorage.removeItem(COI_RELOAD_GUARD_KEY);
    } catch {
      // Ignore storage restrictions.
    }
    return 'isolated';
  }

  if (!('serviceWorker' in navigator)) {
    return 'fallback';
  }

  let alreadyReloaded = false;
  try {
    alreadyReloaded = window.sessionStorage.getItem(COI_RELOAD_GUARD_KEY) === '1';
  } catch {
    alreadyReloaded = true;
  }

  try {
    const swUrl = new URL('./coi-serviceworker.js', window.location.href);
    const registration = await navigator.serviceWorker.register(swUrl.href);
    await navigator.serviceWorker.ready;

    if (!window.crossOriginIsolated && !alreadyReloaded && registration.active) {
      try {
        window.sessionStorage.setItem(COI_RELOAD_GUARD_KEY, '1');
      } catch {
        // Ignore storage errors.
      }
      window.location.reload();
      return 'reloading';
    }
  } catch {
    return 'fallback';
  }

  return window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
    ? 'isolated'
    : 'fallback';
}
