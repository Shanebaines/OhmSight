/**
 * Start Vitest from its real path (npm run test and npm run test:watch).
 *
 * On Windows, a terminal that opens in d:\ rather than D:\ (VS Code's often
 * does) puts d:\...\node_modules\.bin on the PATH, so Node loads Vitest's
 * runner as file:///d:/... while Vite resolves the tests' `import 'vitest'`
 * to its real path, file:///D:/... Those are two modules, and every test file
 * then fails with "Vitest failed to find the current suite". Loading the CLI
 * from its real path gives one copy. Elsewhere this changes nothing.
 */
import { realpathSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const cli = fileURLToPath(
  new URL('../node_modules/vitest/vitest.mjs', import.meta.url),
);
// Vitest reads its arguments (run, a file filter, ...) from process.argv.
await import(pathToFileURL(realpathSync.native(cli)).href);
