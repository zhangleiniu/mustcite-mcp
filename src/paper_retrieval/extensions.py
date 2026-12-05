"""Optional deployment extension.

A deployment may add a module `paper_retrieval.lab` with any of these attributes; core calls them when present:

- `register_commands(sub)`: add CLI subcommands to the `paper-retrieval` argument parser;
- `extend_parser(name, parser)`: add arguments to a core subcommand (called for every core subcommand);
- `after_testsets(args, settings, run_id)`: run after `testsets` (extra test sets);
- `train_intent(settings, run_id, build, force)`: train a citation-intent model when a build has none
  (see intent.py; without it, the `intent` build step needs `PR_INTENT_MODEL`);
- `after_full_build(settings, run_id)`: run in `rebuild` after the full build, before the server reload;
- `prune_paths(settings, keep_run_id)`: extra paths for `prune` to remove (prune.py);
- `toolsets()`: extra MCP tool sets for `paper-retrieval-mcp --toolset <name>`, as {name: tool definitions}.

The public distribution has no such module; nothing in core depends on one.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType


def lab() -> ModuleType | None:
    if importlib.util.find_spec("paper_retrieval.lab") is None:
        return None
    return importlib.import_module("paper_retrieval.lab")


def hook(name: str):
    """The extension's attribute `name`, or None."""
    m = lab()
    return getattr(m, name, None) if m is not None else None
