import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

export default defineConfig({
  base: process.env.VITE_STATIC_DEMO === 'true' ? './' : '/',
  root: path.resolve(__dirname),
  plugins: [react()],
  define: {
    __BUILD_ID__: JSON.stringify(Date.now().toString(36)),
  },
  resolve: {
    alias: {
      '@shared': path.resolve(__dirname, '../shared'),
    },
  },
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': {
        target: 'http://localhost:3001',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://localhost:3001',
        ws: true,
      },
    },
  },
  build: {
    outDir: process.env.VITE_OUT_DIR
      ? path.resolve(process.env.VITE_OUT_DIR)
      : path.resolve(__dirname, '../dist/client'),
    emptyOutDir: true,
  },
});
