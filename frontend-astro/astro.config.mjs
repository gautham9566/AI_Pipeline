import { defineConfig } from 'astro/config';

export default defineConfig({
  output: 'static',
  compressHTML: true,
  build: {
    format: 'file',
  },
  vite: {
    server: {
      proxy: {
        '^/health$': { target: 'http://127.0.0.1:8791' },
        '^/voice(?:\\?|$)': { target: 'ws://127.0.0.1:8791', ws: true },
      },
    },
    build: {
      minify: 'esbuild',
    },
  },
});
