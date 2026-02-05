# IoT Agent

An IoT agent with Telegram bot interface and LLM integration for sensor monitoring.

## Run

```bash
PYTHONPATH=src python -m iot_agent.main
```

## Video rendering (Remotion)

The `render_video` tool talks to a local Remotion Render API (default `http://localhost:3456`).

- Manual start:
  - `cd src/iot_agent/remotion && npm run build && node dist/render-api.js`
  - (Alternative) `cd src/iot_agent/remotion && npm run render`
- Auto-start: set `REMOTION_AUTO_START=true` (default is enabled).
- Change port: set `REMOTION_PORT=3456` (or any free port).
