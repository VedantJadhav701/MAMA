                                    MAMA
            (Memory-Augmented Mamba Agent Architecture)

                                   USER
                                     │
                                     ▼
                        ┌─────────────────────────┐
                        │    Input Interface       │
                        │ Text │ Document │ API    │
                        └─────────────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │    LangGraph Controller       │
                     │   (Workflow Orchestrator)      │
                     └──────────────────────────────┘
                                 │
     ┌───────────────────────────┼───────────────────────────┐
     │                           │                           │
     ▼                           ▼                           ▼
┌──────────┐          ┌──────────────────┐         ┌──────────────────┐
│  Memory  │          │     Mamba        │         │   Benchmark &    │
│  Manager │          │ Reasoning Core   │         │   Evaluation     │
│          │          │                  │         │                  │
└──────────┘          └──────────────────┘         └──────────────────┘
                                │
                                ▼
                       ┌────────────────┐
                       │  ReAct Planner  │
                       └────────────────┘
                                │
                                ▼
     ┌──────────────────────────┼──────────────────┐
     │                                              │
     ▼                                              ▼
┌─────────────────┐                    ┌─────────────────────┐
│ Working Memory  │                    │  Tool Dispatcher    │
│ Episodic Memory │                    │                     │
│ Semantic Memory │                    └─────────────────────┘
└─────────────────┘                             │
                                                ▼
                        ┌──────────────────────────────────┐
                        │     Skill & Tool Library          │
                        │  ● Calculator                     │
                        │  ● Wiki Search                    │
                        │  ● File Operations                │
                        │  ● Future Web Search              │
                        └──────────────────────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │                     │
                        │ Memory Consolidation│
                        │ & Response Generator│
                        │                     │
                        └─────────────────────┘
                                   │
                                   ▼
                                 USER
