
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

export default defineConfig({
  server: { port: 5174, strictPort: true },
  preview: { port: 5174, strictPort: true },
  devtools: {
    apply: 'serve',
  },
  plugins: [
    react(),
    tailwindcss(),
  ],
})
