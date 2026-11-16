import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url))
    }
  },
  server: {
    port: 5174,
    proxy: {
      // 后端演示服务：python -m huicha.cli demo --port 8000
      '/api': { target: 'http://localhost:8000', changeOrigin: true, secure: false },
      '/ws': { target: 'ws://localhost:8000', ws: true }
    }
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          // ★ 不要往这里塞没装的包。
          //   历史 bug：manualChunks 里写了 'pinia'，但 package.json 从来没装过，
          //   打包直接报 "Could not resolve entry module 'pinia'"，
          //   dist/ 永远产不出来，后端也就没法托管前端。
          'vendor-vue': ['vue', 'vue-router'],
          'vendor-element': ['element-plus'],
          'vendor-utils': ['axios', 'echarts']
        }
      }
    },
    chunkSizeWarningLimit: 1000
  }
})
