"""FastMCP stdio server entrypoint for PrepOps."""

import inspect
import os

# Prevent third-party banners/progress bars from polluting stdio JSON-RPC transport.
os.environ.setdefault("FASTMCP_SHOW_SERVER_BANNER", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from app.db.database import init_db
from app.mcp.tools import mcp


def main() -> None:
    """Initialize SQLite and run the PrepOps MCP server over stdio."""
    init_db()
    run_kwargs: dict[str, object] = {"transport": "stdio"}
    if "show_banner" in inspect.signature(mcp.run).parameters:
        run_kwargs["show_banner"] = False
    mcp.run(**run_kwargs)


if __name__ == "__main__":
    main()
