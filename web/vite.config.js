import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The dev server proxies the API to the Go server so the UI stays same-origin (no CORS). VITE_API names that server
// (default http://localhost:8080). Production: `server -ui web/dist`. ws: /v1/tokens is a WebSocket, which the server
// takes from its own origin only, and the proxy keeps the page's Host.
const api = process.env.VITE_API || 'http://localhost:8080'

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/v1': { target: api, ws: true }, '/health': api } },
})
