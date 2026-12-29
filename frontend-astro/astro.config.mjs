import { defineConfig } from 'astro/config';

export default defineConfig({
  output: 'static',
  compressHTML: true,
  build: {
    format: 'file',
  },
  vite: {
    build: {
      minify: 'esbuild',
    },
  },
});
