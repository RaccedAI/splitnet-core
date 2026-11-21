import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The dev server proxies the API to the Go server so the UI stays same-origin (no CORS). VITE_API names that server
// (default http://localhost:8080). Production: `server -ui web/dist`.
const api = process.env.VITE_API || 'http://localhost:8080'

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/v1': api, '/health': api } },
})
