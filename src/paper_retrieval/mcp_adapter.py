"""paper-retrieval-mcp: thin MCP stdio adapter (one process per agent session) that forwards tool calls to
paper-retrieval-server on 127.0.0.1. The agent starts it on the server machine, directly or as
`ssh <server> <venv>/bin/paper-retrieval-mcp`.

It holds no index and loads no model, so it starts in about a second. Tool definitions come from tools.tools_for(),
filled in with the venues and size the server reports on /health at startup (generic text if the server is not up).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
import uuid

import anyio

INSTRUCTIONS = (
    "Paper search over {corpus}. "
    "Start with find_papers, passing the user's question verbatim as both query and original_query. For follow-ups keep "
    "original_query = the verbatim question and put the sub-question in query. Cite papers by their url."
)


def _post(base: str, path: str, body: dict, session: str, timeout: float = 600) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-PR-Session": session})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _health(base: str, timeout: float = 5) -> dict | None:
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    from .config import corpus_description, repo_root

    load_dotenv(repo_root() / ".env")
    p = argparse.ArgumentParser(prog="paper-retrieval-mcp")
    p.add_argument("--port", type=int, default=int(os.environ.get("PR_SERVER_PORT", "8790")))
    p.add_argument("--session", help="session label for the server's call log (default: a fresh id)")
    p.add_argument("--toolset", default="retrieval", help="tool set to serve (default: retrieval; others come from the deployment extension)")
    a = p.parse_args(argv)
    base = f"http://127.0.0.1:{a.port}"
    session = a.session or f"mcp-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"

    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    from .extensions import hook
    from .tools import tools_for

    info = _health(base)
    RETRIEVAL_TOOLS = tools_for(info)

    extra = hook("toolsets")
    toolsets = {"retrieval": RETRIEVAL_TOOLS} | (extra() if extra is not None else {})
    if a.toolset not in toolsets:
        p.error(f"unknown toolset {a.toolset!r}; available: {sorted(toolsets)}")
    TOOLS = toolsets[a.toolset]

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name=t["name"], description=t["description"], inputSchema=t["input_schema"])
                                            for t in TOOLS])

    async def on_call_tool(ctx, params):
        args = params.arguments or {}
        try:
            out = await anyio.to_thread.run_sync(lambda: _post(base, f"/tool/{params.name}", args, session))
        except urllib.error.URLError as e:
            out = {"error": f"paper-retrieval-server not reachable on 127.0.0.1:{a.port} ({e}); start it on the server machine"}
        is_err = "error" in out
        return types.CallToolResult(content=[types.TextContent(text=json.dumps(out, ensure_ascii=False))], isError=is_err)

    server = Server("paper-retrieval", version="0.3", instructions=INSTRUCTIONS.format(corpus=corpus_description(info)), on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    async def run():
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
