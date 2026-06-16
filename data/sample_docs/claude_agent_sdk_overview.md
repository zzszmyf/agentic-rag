# Claude Agent SDK Overview

The Claude Agent SDK for Python is an official library for building agents on top of Claude Code.

## Installation

Install from PyPI with:

```bash
pip install claude-agent-sdk
```

Python 3.10 or newer is required.

## Core APIs

- `query()`: a simple async iterator for one-shot prompts.
- `ClaudeSDKClient`: a stateful client for interactive conversations, custom tools, and hooks.
- `AgentDefinition`: define sub-agents with their own prompts, tools, and models.

## Custom Tools

You can define in-process MCP tools with the `@tool` decorator and expose them via `create_sdk_mcp_server`. These tools run in the same Python process, avoiding subprocess overhead.

## Permissions

`allowed_tools` is an allowlist. Listed tools are auto-approved; unlisted tools fall back to the configured `permission_mode`. Use `permission_mode='acceptEdits'` to auto-accept file edits.

## Working Directory

Set `cwd` on `ClaudeAgentOptions` to control which directory the agent sees.
