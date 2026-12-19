# VisionForge Frontend

React 19 + Vite 8 single-page app for VisionForge AI. See the root [README.md](../README.md) for full setup and deployment instructions.

## Development

```bash
npm ci
npm run dev -- --host
```

The Vite dev server runs on `http://localhost:5173` and proxies `/api` and `/static` to the backend on `http://localhost:8000`.

## Checks

```bash
npm run lint
npm run build
```

## Scripts

- `npm run dev` — start the Vite dev server
- `npm run build` — production build to `dist/`
- `npm run lint` — run Oxlint
- `npm run tunnel` — start the optional dev Cloudflare tunnel (`scripts/tunnel.mjs`)
