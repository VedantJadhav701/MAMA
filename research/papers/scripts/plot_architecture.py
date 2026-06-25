"""
Figure 1 — MAMA System Architecture Plotter
Generates a clean vector architecture diagram for the paper using Matplotlib only.
"""
from __future__ import annotations

import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# IEEE/ACM Paper Style Defaults
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 10
plt.rcParams["text.usetex"] = False


def draw_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # Muted Professional Colors (Grayscale/Blue-Gray IEEE style)
    box_face = "#f5f6f8"
    box_edge = "#2c3e50"
    text_color = "#2c3e50"
    arrow_color = "#34495e"
    accent_face = "#e8f0fe"
    accent_edge = "#1a73e8"

    # Helper function for drawing component boxes
    def draw_box(x: float, y: float, w: float, h: float, text: str, is_accent: bool = False) -> patches.FancyBboxPatch:
        fc = accent_face if is_accent else box_face
        ec = accent_edge if is_accent else box_edge
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2",
            fc=fc, ec=ec, lw=1.5,
            mutation_scale=0.4
        )
        ax.add_patch(box)
        # Center the text inside the box
        ax.text(
            x + w/2, y + h/2, text,
            ha="center", va="center",
            color=text_color, fontsize=10,
            weight="bold" if is_accent else "normal",
            wrap=True
        )
        return box

    # Draw Nodes
    # Left Column: Interface
    draw_box(0.5, 5.0, 1.8, 0.8, "User\n(Input/Output)", is_accent=True)
    draw_box(0.5, 3.2, 1.8, 0.8, "Input Interface\n(Text / Doc / API)")
    draw_box(0.5, 1.2, 1.8, 0.8, "Response Generator")

    # Center Column: Controller, LLM Engine, ReAct Planner
    draw_box(3.8, 4.4, 2.4, 0.8, "LangGraph Controller\n(Orchestrator)", is_accent=True)
    draw_box(3.8, 2.6, 2.4, 0.8, "LLM Reasoning Engine")
    draw_box(3.8, 0.8, 2.4, 0.8, "ReAct Planner\n(Planning Strategy)")

    # Right Column: Titans-inspired Memory & Tools
    draw_box(7.5, 5.0, 2.0, 0.8, "Titans-inspired\nMemory Manager")
    draw_box(7.5, 3.8, 2.0, 0.6, "Memory Update\n(Consolidation)")
    draw_box(7.5, 2.2, 2.0, 0.8, "Tool Dispatcher")
    draw_box(7.5, 0.8, 2.0, 0.8, "Tool Library\n(Calc / Wiki / File)")

    # Helper function for drawing clean arrows
    def draw_arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", label_offset: tuple[float, float] = (0, 0), connectionstyle: str = None) -> None:
        props = dict(boxstyle="round", fc="none", ec="none")
        arrowprops = dict(arrowstyle="-|>", color=arrow_color, lw=1.5, mutation_scale=12)
        if connectionstyle:
            arrowprops["connectionstyle"] = connectionstyle
        
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=arrowprops
        )
        if label:
            # Place label at the midpoint
            lx = (x1 + x2) / 2 + label_offset[0]
            ly = (y1 + y2) / 2 + label_offset[1]
            ax.text(lx, ly, label, ha="center", va="center", fontsize=8, color="#555555", bbox=props)

    # 1. User -> Input Interface -> Controller
    draw_arrow(1.4, 5.0, 1.4, 4.0, "Input")
    draw_arrow(2.3, 3.6, 3.8, 4.8, "Parse")

    # 2. Controller <-> LLM Reasoning Engine
    draw_arrow(4.6, 4.4, 4.6, 3.4, "State Update", label_offset=(-0.5, 0))
    draw_arrow(5.4, 3.4, 5.4, 4.4, "Next Step", label_offset=(0.4, 0))

    # 3. LLM Reasoning Engine <-> ReAct Planner
    draw_arrow(4.6, 2.6, 4.6, 1.6, "Tokens", label_offset=(-0.3, 0))
    draw_arrow(5.4, 1.6, 5.4, 2.6, "Actions", label_offset=(0.3, 0))

    # 4. Controller <-> Titans-inspired Memory Manager (Retrieval & Save)
    draw_arrow(6.2, 4.9, 7.5, 5.4, "Query", label_offset=(-0.2, 0.1))
    draw_arrow(8.5, 5.0, 8.5, 4.4, "Promote")
    draw_arrow(7.5, 4.1, 6.2, 4.7, "Update", label_offset=(-0.2, -0.1))

    # 5. Controller <-> Tool Dispatcher
    draw_arrow(6.2, 4.5, 7.5, 2.7, "Call Tool", label_offset=(0.2, 0.2))
    draw_arrow(8.5, 2.2, 8.5, 1.6, "Dispatch")
    
    # Tool Library back to Controller
    draw_arrow(7.5, 1.2, 6.2, 4.4, "Obs", label_offset=(0.2, -0.2))

    # 6. Controller -> Response Generator -> User
    draw_arrow(3.8, 4.6, 2.3, 1.8, "Final Ans", label_offset=(-0.2, 0.2))
    draw_arrow(1.4, 2.0, 1.4, 5.0, "Response")

    # Set Output path
    output_dir = Path("research/papers/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_dir / "figure_architecture.png", dpi=300, bbox_inches="tight")
    plt.savefig(output_dir / "figure_architecture.svg", bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 1 (Architecture) to {output_dir}")


if __name__ == "__main__":
    draw_architecture()
