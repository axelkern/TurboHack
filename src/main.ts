/**
 * Purpose: Browser entry point that mounts TurboHackApp once the DOM is ready.
 * Public API: None (side-effect entry module).
 * Usage: Referenced by `<script type="module" src="/src/main.ts"></script>`.
 */

import './ui/styles.css';
import { TurboHackApp } from './ui/app.js';

const app = new TurboHackApp();
void app.mount();
