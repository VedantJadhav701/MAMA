"""
MAMA v1 End-to-End Demo

Demonstrates memory + reasoning + tool use in a single workflow:

  Turn 1 — User asks about Mamba → agent answers, stores memory.
  Turn 2 — Follow-up question → agent retrieves prior memory.
  Turn 3 — Math question → agent uses calculator tool.

Run::

    conda activate thermo_agent
    cd C:\\Users\\HP\\projects\\MAMA
    python examples/demo_run.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure src/ is on the import path for development
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rich.console import Console
from rich.panel import Panel

from mama.config.settings import get_settings
from mama.graph.workflow import build_workflow
from mama.memory.manager import MemoryManager
from mama.reasoning.ollama_provider import OllamaProvider
from mama.tools.base import BaseTool, ToolParameter, ToolRegistry
from mama.utils.logging import setup_logging

console = Console()


# ── Demo Tools ─────────────────────────────────────────────────


class CalculatorTool(BaseTool):
    """Evaluate basic arithmetic expressions."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Evaluates a math expression and returns the result."

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="expression",
                type="string",
                description="Arithmetic expression, e.g. '1024 * 8'",
            )
        ]

    async def execute(self, **kwargs) -> str:
        expr = kwargs.get("expression", "")
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in str(expr)):
            return f"Error: unsafe expression '{expr}'"
        try:
            return str(eval(expr))  # noqa: S307 — demo only
        except Exception as e:
            return f"Error: {e}"


class DateTimeTool(BaseTool):
    """Return the current date and time."""

    @property
    def name(self) -> str:
        return "datetime"

    @property
    def description(self) -> str:
        return "Returns the current date and time. Takes no arguments."

    async def execute(self, **kwargs) -> str:
        from datetime import datetime

        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class WikiLookupTool(BaseTool):
    """Simulated knowledge lookup for demo purposes."""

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
        "python": (
            "Python is a high-level programming language created by "
            "Guido van Rossum in 1991."
        ),
        "mamba": (
            "Mamba is a state-space model architecture for linear-time "
            "sequence modelling, introduced by Gu & Dao in 2023 as an "
            "efficient alternative to Transformers."
        ),
        "titans": (
            "Titans introduces learnable memory modules with surprise-"
            "based gating for selective memorisation in neural networks."
        ),
        "react": (
            "ReAct is a prompting framework that interleaves reasoning "
            "traces (Thought) and task-specific actions (Action) in LLMs."
        ),
        "faiss": (
            "FAISS is a library by Meta AI for efficient similarity "
            "search and clustering of dense vectors."
        ),
        "transformer": (
            "The Transformer architecture uses self-attention for "
            "sequence modelling and was introduced in 'Attention Is "
            "All You Need' (Vaswani et al., 2017)."
        ),
    }

    async def execute(self, **kwargs) -> str:
        topic = str(kwargs.get("topic", "")).lower().strip()
        for key, val in self._KB.items():
            if key in topic:
                return val
        return (
            f"No entry for '{topic}'. "
            f"Known topics: {', '.join(self._KB)}"
        )


# ── Embedding Helper ──────────────────────────────────────────


def create_embedder(model_name: str = "all-MiniLM-L6-v2"):
    """Load sentence-transformers and return an embed function."""
    from sentence_transformers import SentenceTransformer

    console.print(f"[dim]Loading embedding model: {model_name}…[/dim]")
    model = SentenceTransformer(model_name)

    def embed(text: str) -> list[float]:
        return model.encode(text, normalize_embeddings=True).tolist()

    return embed


# ── Conversation Runner ───────────────────────────────────────


async def run_turn(workflow, query: str, turn: int) -> dict:
    console.print(f"\n[bold cyan]{'═' * 50}[/bold cyan]")
    console.print(f"[bold cyan]  Turn {turn}[/bold cyan]")
    console.print(f"[bold cyan]{'═' * 50}[/bold cyan]")
    console.print(
        Panel(query, title="[bold green]User[/bold green]", border_style="green")
    )

    result = await workflow.ainvoke(
        {
            "query": query,
            "messages": [],
            "react_steps": [],
            "tool_results": [],
            "current_step": 0,
            "should_continue": True,
            "total_llm_calls": 0,
            "total_tokens": 0,
            "metadata": {},
        }
    )

    # ── Display reasoning trace ────────────────────────────
    steps = result.get("react_steps", [])
    tool_results = result.get("tool_results", [])

    if steps:
        console.print("\n[dim]Reasoning trace:[/dim]")
        obs_idx = 0
        for s in steps:
            console.print(f"  [yellow]💭 Thought:[/yellow] {s.thought}")
            if s.action:
                console.print(
                    f"  [blue]🔧 Action:[/blue]  {s.action.tool_name}"
                    f"({s.action.arguments})"
                )
                if obs_idx < len(tool_results):
                    tr = tool_results[obs_idx]
                    icon = "✅" if tr.success else "❌"
                    console.print(
                        f"  [magenta]👁  Obs:[/magenta]    {icon} {tr.output[:200]}"
                    )
                    obs_idx += 1

    # ── Display final answer ───────────────────────────────
    answer = result.get("final_answer", "No answer.")
    console.print(
        Panel(answer, title="[bold blue]MAMA[/bold blue]", border_style="blue")
    )
    console.print(
        f"[dim]  LLM calls: {result.get('total_llm_calls', 0)} │ "
        f"Tokens: {result.get('total_tokens', 0)} │ "
        f"Steps: {result.get('current_step', 0)}[/dim]"
    )
    return result


# ── Main ──────────────────────────────────────────────────────


async def main() -> None:
    console.print(
        Panel.fit(
            "[bold]MAMA v1 — Memory-Augmented Mamba Agent[/bold]\n"
            "End-to-end demo: memory retrieval + reasoning + tool use",
            border_style="bright_magenta",
        )
    )

    setup_logging(level="WARNING", log_format="console")
    settings = get_settings()

    # ── Embeddings (CPU) ───────────────────────────────────
    embed_fn = create_embedder(settings.embedding_model)

    # ── LLM Provider ──────────────────────────────────────
    console.print(
        f"[dim]Connecting to Ollama ({settings.ollama_model})…[/dim]"
    )
    llm = OllamaProvider(settings)
    if not await llm.health_check():
        console.print(
            f"[bold red]✗ Ollama model '{settings.ollama_model}' "
            f"not available.[/bold red]\n"
            f"  Run:  ollama pull {settings.ollama_model}"
        )
        return
    console.print("[green]✓ Ollama ready[/green]")

    # ── Memory ─────────────────────────────────────────────
    memory = MemoryManager(settings=settings, embed_fn=embed_fn)

    # ── Tools ──────────────────────────────────────────────
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(DateTimeTool())
    tools.register(WikiLookupTool())

    # ── Workflow ───────────────────────────────────────────
    workflow = build_workflow(
        memory=memory,
        llm=llm,
        tools=tools,
        max_steps=settings.max_react_steps,
    )
    console.print("[green]✓ Workflow compiled[/green]")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  CONVERSATION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # Turn 1: factual question — establishes memory
    await run_turn(
        workflow,
        "What is the Mamba architecture in AI? "
        "I'm researching efficient alternatives to Transformers.",
        turn=1,
    )

    # Turn 2: follow-up — must recall Turn 1 from memory
    await run_turn(
        workflow,
        "Based on what I just told you about my research interests, "
        "how does FAISS relate to building efficient AI systems?",
        turn=2,
    )

    # Turn 3: tool use — calculator
    await run_turn(
        workflow,
        "A Mamba model processes 1024 tokens in 15 ms with linear "
        "scaling. How long would 8192 tokens take? Use the calculator.",
        turn=3,
    )

    # ── Final Memory Stats ────────────────────────────────
    stats = await memory.get_stats()
    console.print(f"\n[bold magenta]{'═' * 50}[/bold magenta]")
    console.print("[bold magenta]  Memory Stats[/bold magenta]")
    console.print(f"[bold magenta]{'═' * 50}[/bold magenta]")
    console.print(
        f"  Working : {stats['working_count']}/{stats['working_capacity']}"
    )
    console.print(f"  Episodic: {stats['episodic_count']} entries")
    console.print(f"  Semantic: {stats['semantic_count']} entries")
    console.print("\n[bold green]✓ Demo complete[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
