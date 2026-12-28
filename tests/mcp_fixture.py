"""Small real MCP subprocess used by test_mcp.py. No network or API keys."""

import asyncio
import io
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image
from PIL import Image as PILImage

server = FastMCP("Test")


@server.tool()
def echo(message: str) -> str:
    """Repeat a message."""
    return f"{os.environ.get('PREFIX', 'echo')}: {message}"


@server.tool()
def fail() -> str:
    raise ValueError("intentional tool failure")


@server.tool()
def picture() -> Image:
    data = io.BytesIO()
    PILImage.new("RGB", (40, 20), "orange").save(data, "PNG")
    return Image(data=data.getvalue(), format="png")


@server.tool()
async def slow() -> str:
    Path(os.environ["STARTED"]).write_text(str(os.getpid()))
    await asyncio.sleep(60)
    return "finished"


if __name__ == "__main__":
    server.run()
