/**
 * Purpose: Verifies repository-level static hosting, licensing, and GitHub Actions deployment
 * invariants (MIT LICENSE, README docs links, Vite relative base, COI opaque guard, favicon,
 * `.nojekyll`, full-history checkout, CI gates, and safe tag-matched release workflow).
 * Public API: Vitest suite covering deployment & packaging configuration.
 * Usage: `npm test -- tests/deployment.test.ts`.
 */

import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(import.meta.dirname, '..');

function readRepoFile(relPath: string): string {
  return readFileSync(resolve(ROOT, relPath), 'utf8');
}

describe('GitHub Pages & Release configuration', () => {
  it('ships MIT LICENSE and README referencing live app and primary documentation', () => {
    const license = readRepoFile('LICENSE');
    expect(license).toContain('MIT License');
    expect(license).toContain('Copyright (c) 2026 Axel Kern');

    const readme = readRepoFile('README.md');
    expect(readme).toContain('(https://axelkern.github.io/TurboHack/)');
    expect(readme).toContain('doc/FEATURES.md');
    expect(readme).toContain('doc/ARCHITECTURE.md');
    expect(readme).not.toContain('doc/INTERNAL.md');
  });

  it('keeps internal notes gitignored and absent from public documentation', () => {
    const gitignore = readRepoFile('.gitignore');
    expect(gitignore).toContain('doc/INTERNAL.md');

    const forbiddenTerms = [
      'pm100',
      'hackem',
      'doc/java/',
      'HackComputer.java',
      'Profiler.java',
      'ScreenPreviewPanel',
      'Nisan',
      'Schocken',
      'HacMan',
      'HackBasic',
      'SpaceInvaders',
      'Raytracer_max',
      'PongEndless',
      'Hackenstein3d',
      'TestDiagnostics.hack',
      'doc/INTERNAL.md',
    ];
    for (const relPath of ['README.md', 'doc/FEATURES.md', 'doc/ARCHITECTURE.md']) {
      const content = readRepoFile(relPath);
      for (const term of forbiddenTerms) {
        expect(content, `${relPath} should not contain "${term}"`).not.toContain(term);
      }
    }
  });

  it('includes static-hosting assets and relative Vite base for subpath deployments', () => {
    expect(existsSync(resolve(ROOT, 'public/.nojekyll'))).toBe(true);
    expect(existsSync(resolve(ROOT, 'public/favicon.svg'))).toBe(true);

    const html = readRepoFile('index.html');
    expect(html).toContain('href="./favicon.svg"');

    const viteConfig = readRepoFile('vite.config.ts');
    expect(viteConfig).toContain("base: './'");

    const coiSw = readRepoFile('public/coi-serviceworker.js');
    expect(coiSw).toContain("response.type === 'opaque'");
  });

  it('configures CI-gated Pages deploy and env-safe tag-matched Release workflows', () => {
    const deployWf = readRepoFile('.github/workflows/deploy-pages.yml');
    expect(deployWf).toContain('actions/checkout@v7');
    expect(deployWf).toContain('GIT_DEFAULT_HASH: sha256');
    expect(deployWf).toContain('fetch-depth: 0');
    expect(deployWf).toContain('npm run format:check');
    expect(deployWf).toContain('npm run typecheck');
    expect(deployWf).toContain('npm run lint');
    expect(deployWf).toContain('npm test');
    expect(deployWf).toContain('npm run build');
    expect(deployWf).toContain('actions/upload-pages-artifact@v5');
    expect(deployWf).toContain('actions/deploy-pages@v5');

    const releaseWf = readRepoFile('.github/workflows/release.yml');
    expect(releaseWf).toContain('actions/checkout@v7');
    expect(releaseWf).toContain('GIT_DEFAULT_HASH: sha256');
    expect(releaseWf).toContain('fetch-depth: 0');
    expect(releaseWf).toContain('TAG_NAME: ${{ github.ref_name }}');
    expect(releaseWf).toContain('process.env.TAG_NAME !== expected');
    expect(releaseWf).toContain('npm run format:check');
    expect(releaseWf).toContain('npm run typecheck');
    expect(releaseWf).toContain('npm run lint');
    expect(releaseWf).toContain('npm test');
    expect(releaseWf).toContain('npm run build');
    expect(releaseWf).toContain('gh release create "$TAG_NAME"');
    // Ensure github.ref_name is passed strictly through env, never interpolated into a run: line.
    const refNameLines = releaseWf.split('\n').filter((line) => line.includes('github.ref_name'));
    expect(refNameLines.length).toBeGreaterThanOrEqual(3);
    for (const line of refNameLines) {
      expect(line.trim()).toBe('TAG_NAME: ${{ github.ref_name }}');
    }
  });
});
