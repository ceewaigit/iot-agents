# Claude Desktop MCP Configuration

## Finding the Config File

| Platform | Path |
|----------|------|
| Mac | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |

## Adding the IoT Sensors MCP Server

Add the following to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "iot-sensors": {
      "command": "python",
      "args": ["-m", "iot_agent.mcp_server"],
      "cwd": "/path/to/iot-agent",
      "env": {
        "PYTHONPATH": "src"
      }
    }
  }
}
```

**Important:** Replace `/path/to/iot-agent` with the actual path to this project.

## Example Conversations

Once configured, you can ask Claude about your IoT sensors directly:

- **"What sensors are available?"** - Lists all connected sensors and their current readings
- **"Is this a good spot for cheese storage?"** - Analyzes temperature/humidity for food storage
- **"What hardware do I need for humidity sensing?"** - Get recommendations for sensor hardware

## Multiple Interfaces

This MCP server works **alongside** the Telegram bot. You can use both interfaces simultaneously:

| Interface | Use Case |
|-----------|----------|
| Claude Desktop | Rich conversations, complex analysis, desktop workflow |
| Telegram Bot | Quick checks, mobile access, notifications |

Both interfaces connect to the same sensor data and knowledge base.

## Troubleshooting

1. **Restart Claude Desktop** after editing the config file
2. **Check the path** - ensure `cwd` points to the project root
3. **Verify Python** - the `python` command must be available in your PATH
