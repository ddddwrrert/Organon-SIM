import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    include: ['tests/**/*.spec.ts'],
    testTimeout: 30_000,
    hookTimeout: 30_000,
    // The original specs check the search without SIM; tests/sim.spec.ts turns it on with a temporary SIM home.
    env: { EVOLVE_SIM: '0' },
  },
})
