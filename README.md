# Multi-node research agent

A **LangGraph**-based CLI that runs structured, multi-angle web research with **tool use** (Tavily), a **critique gate** that can loop for more research, and **automatic Markdown exports** under `reports/`. Built as a teaching artifact that doubles as a portfolio piece: clear architecture, observable runtime behavior, and traceable sources.

## What it does

1. **Strategist model** (`model` node) — Claude with bound tools reads your topic and plans searches (`search_web`), optional arithmetic/geodata tools, and drafts a report following `system_prompt.txt` (three analytical angles, synthesis, confidence labels).

2. **Tools** (`tools` node) — Executes tool calls; web search goes through Tavily, then a lightweight **summarizer** pass so the strategist sees dense bullets instead of raw HTML noise.

3. **Critique** (`critique` node) — A **second LLM call** (no tools) reads the draft plus the list of URLs returned from searches. It returns JSON: approve, or request another research round with concrete gaps and suggested queries. After **three** revision rounds, the critique step **forces approval** so the graph always terminates.

4. **Persistence** — Messages are checkpointed with **SQLite** (`conversations.db`) keyed by thread ID so you can resume long investigations.

5. **Artifacts** — Each completed turn writes `reports/report_YYYYMMDD_HHMMSS.md` with YAML frontmatter (UTC time, thread, duration, query), optional HTML comments listing URLs seen in tools, and the final assistant report body—including the required **Sources** section when the model follows the prompt.

## Architecture

```mermaid
flowchart LR
  subgraph loop["Research loop"]
    M[model]
    T[tools]
    M -->|"tool_calls"| T
    T --> M
  end
  M -->|"no tools"| C[critique]
  C -->|"revise"| M
  C -->|"approve"| END([END])
```

- **Observable CLI**: progress lines show elapsed seconds, node names (model / tools / critique), Tavily latency per query, tool arguments, and critique outcomes.
- **Traceability**: `search_web` returns structured `sources` `{url, title}`; the system prompt requires inline `[n]` citations and a numbered **Sources** list so claims map back to URLs.

## Setup

**Requirements:** Python 3.10+, Anthropic + Tavily keys; optional OpenWeather + RestCountries for the extra demo tools.

Install dependencies (from your environment):

```bash
pip install python-dotenv langchain-anthropic langchain-core langgraph requests tavily-python
```

Create a `.env` in the project root (or next to this README) with:

```env
ANTHROPIC_API_KEY=...
TAVILY_API_KEY=...
OPEN_WEATHER_API_KEY=...   # optional, for city coordinates
```

Run:

```bash
python main.py
```

Use a **research question** as input (the prompt is tuned for analytical reports). Type `exit` to quit, `new` to switch checkpoint threads.

## Project layout

| Path | Role |
|------|------|
| `main.py` | Graph definition, tools, streaming CLI, Markdown export |
| `system_prompt.txt` | Strategist instructions (angles, report schema, **Sources** rules) |
| `critique_prompt.txt` | Reviewer JSON rubric |
| `reports/` | Auto-written `report_*.md` files (intended to be committed as portfolio samples) |
| `conversations.db` | LangGraph SQLite checkpoints (created at runtime) |

## Why this is portfolio-friendly

- **Multi-node design** separates reasoning, execution, and quality control.
- **Self-improving loop**: critique can send structured feedback back into the strategist instead of a single pass.
- **Operational clarity**: streaming updates explain what the agent is doing and how long it takes.
- **Professional outputs**: timestamped Markdown reports you can share or link from a portfolio README.

## License

Use and adapt freely for learning and demos; ensure you comply with Anthropic, Tavily, and other API terms of service.
