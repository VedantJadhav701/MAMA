"""
MAMA Builtin Tools

Provides standard tools for MAMA agent evaluation:
  1. CalculatorTool: For arithmetic evaluation.
  2. WikiLookupTool: Simulates knowledge base queries.
  3. FileTool: Simple reading and writing of text files.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mama.tools.base import BaseTool, ToolParameter


class CalculatorTool(BaseTool):
    """Evaluate basic arithmetic expressions."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Evaluates an arithmetic expression and returns the result (e.g. '1024 * 8')."

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="expression",
                type="string",
                description="Arithmetic expression to evaluate",
            )
        ]

    async def execute(self, **kwargs: Any) -> str:
        expr = kwargs.get("expression", "")
        allowed = set("0123456789+-*/.() ")
        if not expr or not all(c in allowed for c in str(expr)):
            return f"Error: unsafe or empty expression '{expr}'"
        try:
            return str(eval(str(expr)))  # noqa: S307 — safe due to character filter
        except Exception as e:
            return f"Error: {e}"


class WikiLookupTool(BaseTool):
    """Simulated knowledge lookup for benchmarking."""

    @property
    def name(self) -> str:
        return "wiki_lookup"

    @property
    def description(self) -> str:
        return "Looks up a topic and returns a brief factual summary."

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="topic",
                type="string",
                description="The topic to look up",
            )
        ]

    _KB: dict[str, str] = {
        "python": "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "guido van rossum": "Guido van Rossum (born 31 January 1956) is a Dutch programmer best known as the creator of Python.",
        "netherlands": "The Netherlands is a country in northwestern Europe. Its capital is Amsterdam.",
        "amsterdam": "Amsterdam is the capital and most populous city of the Netherlands.",
        "mamba": "Mamba is a state-space model architecture for linear-time sequence modelling, introduced by Gu & Dao in 2023.",
        "titans": "Titans introduces learnable memory modules with surprise-based gating for selective memorisation.",
        "faiss": "FAISS is a library by Meta AI for efficient similarity search and clustering of dense vectors.",
        "transformer": "The Transformer architecture uses self-attention and was introduced by Vaswani et al. in 2017.",
    }

    async def execute(self, **kwargs: Any) -> str:
        topic = str(kwargs.get("topic", "")).lower().strip()
        for key, val in self._KB.items():
            if key in topic:
                return val
        return f"No entry for '{topic}'. Known topics: {', '.join(self._KB.keys())}"


class FileTool(BaseTool):
    """Simple file reading and writing tool."""

    @property
    def name(self) -> str:
        return "file_ops"

    @property
    def description(self) -> str:
        return "Reads or writes text to a local file. Mode must be 'read' or 'write'."

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="filename",
                type="string",
                description="The name of the file to interact with",
            ),
            ToolParameter(
                name="mode",
                type="string",
                description="Interaction mode: 'read' or 'write'",
            ),
            ToolParameter(
                name="content",
                type="string",
                description="The text content to write (required only for write mode)",
                required=False,
            ),
        ]

    async def execute(self, **kwargs: Any) -> str:
        filename = kwargs.get("filename", "")
        mode = kwargs.get("mode", "read")
        content = kwargs.get("content", "")

        if not filename:
            return "Error: filename is required."

        # Keep everything in a safe temp / project data folder
        safe_path = Path("./data/scratch") / Path(filename).name
        safe_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            if mode == "write":
                safe_path.write_text(content, encoding="utf-8")
                return f"Successfully wrote to {filename}"
            elif mode == "read":
                if not safe_path.exists():
                    return f"Error: file '{filename}' does not exist."
                return safe_path.read_text(encoding="utf-8")
            else:
                return f"Error: unknown mode '{mode}'."
        except Exception as e:
            return f"Error: {e}"
