"""LangGraph multi-node research CLI.

Flow: **model** (Claude + tools) ⇄ **tools** (Tavily, REST helpers) until the model
emits a text-only reply, then **critique** (second LLM pass) approves or sends
revision feedback back to **model**. Checkpoints persist in SQLite; each turn can
write a timestamped Markdown file under ``reports/``.

Environment variables: ``ANTHROPIC_API_KEY``, ``TAVILY_API_KEY``; optional
``OPEN_WEATHER_API_KEY`` for geocoding tool.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from tavily import TavilyClient

load_dotenv()

# Tavily client for ``search_web`` (initialized after env load).
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Paths and prompts loaded once at import time.
ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
CRITIQUE_PROMPT = (ROOT / "critique_prompt.txt").read_text(encoding="utf-8")
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8")
system = SystemMessage(content=SYSTEM_PROMPT)

# Cap how many times critique may inject a revision ``HumanMessage`` before forcing approval.
MAX_CRITIQUE_PASSES = 3


class ResearchState(MessagesState):
    """Graph state: conversation plus critique coordination.

    Extends LangGraph :class:`MessagesState` with fields the critique node writes so
    routers can loop back to ``model`` or finish.

    Attributes:
        messages: Reducer-backed chat history (``add_messages``).
        critique_passes: Count of revision feedback messages already sent this user turn.
        last_critique_verdict: ``"revise"`` or ``"approve"`` after the latest critique step.
    """

    critique_passes: int
    last_critique_verdict: str


def message_text(msg: BaseMessage) -> str:
    """Normalize ``msg.content`` to a plain string.

    Handles string content and Anthropic-style list blocks (e.g. ``{\"type\": \"text\"}``).

    Args:
        msg: Any LangChain message.

    Returns:
        Extracted text, or ``str(content)`` as a fallback.
    """
    c = msg.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for block in c:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(c)


def last_ai_draft(messages: list[BaseMessage]) -> str | None:
    """Return the most recent assistant message that is not a tool-call turn.

    Skips ``AIMessage`` rows that still have ``tool_calls`` (intermediate turns).

    Args:
        messages: Full message list from checkpoint state.

    Returns:
        Draft text, or ``None`` if no suitable assistant message exists.
    """
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            tc = getattr(m, "tool_calls", None) or []
            if tc:
                continue
            t = message_text(m).strip()
            if t:
                return t
    return None


def parse_tool_json(raw: str) -> dict[str, Any]:
    """Parse tool result JSON from a ``ToolMessage`` body.

    Args:
        raw: Serialized tool output (expected JSON object string).

    Returns:
        Parsed dict, or empty dict if parsing fails.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def collect_search_urls(messages: list[BaseMessage]) -> list[str]:
    """Collect unique ``http(s)`` URLs from ``search_web`` tool results in order.

    Expects each relevant ``ToolMessage`` to deserialize to a dict containing a
    ``sources`` list of strings or ``{\"url\": ...}`` objects.

    Args:
        messages: Conversation messages including ``ToolMessage`` entries.

    Returns:
        De-duplicated URLs in first-seen order.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        data = parse_tool_json(m.content) if m.content else {}
        if not isinstance(data, dict):
            continue
        src = data.get("sources")
        if isinstance(src, list):
            for item in src:
                url: str | None = None
                if isinstance(item, str):
                    url = item
                elif isinstance(item, dict) and "url" in item:
                    url = str(item["url"])
                if url and url not in seen:
                    seen.add(url)
                    ordered.append(url)
    return ordered


# --- Tools (bound on strategist model; docstrings inform tool choice) ---
@tool
def calculate(operation: str, a: float, b: float) -> dict:
    """Perform arithmetic. operation must be one of: add, subtract, multiply, divide.

    Returns:
        ``{\"result\": <number or error string>}``.
    """
    ops = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b if b != 0 else "error: division by zero",
    }
    return {"result": ops.get(operation, "unknown operation")}


@tool
def get_country_population(country: str) -> dict:
    """Get the population of a country via RestCountries API.

    Returns:
        ``country``, ``population``, and optionally ``error`` on failure.
    """
    try:
        endpoint = f"https://restcountries.com/v3.1/name/{country}"
        response = requests.get(endpoint, timeout=30)
        return {"country": country, "population": response.json()[0]["population"]}
    except Exception as e:
        return {"country": country, "population": "unknown", "error": str(e)}


@tool
def get_latitude_longitude(city: str) -> dict:
    """Get latitude and longitude for a city using OpenWeather geocoding.

    Requires ``OPEN_WEATHER_API_KEY``. Returns ``city``, coordinates, or ``error``.
    """
    try:
        endpoint = (
            f"http://api.openweathermap.org/geo/1.0/direct?q={city}&limit=1"
            f"&appid={os.getenv('OPEN_WEATHER_API_KEY')}"
        )
        response = requests.get(endpoint, timeout=30)
        return {
            "city": city,
            "latitude": response.json()[0]["lat"],
            "longitude": response.json()[0]["lon"],
        }
    except Exception as e:
        return {"city": city, "latitude": "unknown", "longitude": "unknown", "error": str(e)}


summarizer_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


def summarize_results(query: str, raw_results: list) -> str:
    """Compress raw Tavily hits into short bullets for the strategist model.

    Args:
        query: User-facing search string.
        raw_results: Tavily ``results`` entries with ``url`` and ``content``.

    Returns:
        Plain-text summary (3–5 bullets).
    """
    content = "\n\n".join([f"Source: {r['url']}\n{r['content']}" for r in raw_results])
    response = summarizer_model.invoke(
        [
            SystemMessage(
                content="""You are a research summarizer.
        Given a query and raw search results, extract only the most relevant facts.
        Be concise. Preserve specific numbers, dates, and names.
        Output 3-5 bullet points maximum."""
            ),
            HumanMessage(content=f"Query: {query}\n\nRaw results:\n{content}"),
        ]
    )
    return str(response.content)


@tool
def search_web(query: str) -> dict:
    """Search the web for current information. Use for recent events, facts, or anything requiring up-to-date data.

    Runs Tavily, then ``summarize_results`` for dense context. Prints timing to the console.
    Returns ``query``, ``summary``, ``sources`` (list of ``url``/``title`` dicts),
    or ``error`` on failure.
    """
    t0 = time.perf_counter()
    print(f"      [tavily] searching: {query[:100]}{'…' if len(query) > 100 else ''}", flush=True)
    try:
        results = tavily.search(query=query, max_results=5)
        raw = results.get("results") or []
        summary = summarize_results(query, raw)
        sources = []
        for r in raw:
            sources.append(
                {
                    "url": r.get("url", ""),
                    "title": r.get("title") or "",
                }
            )
        elapsed = time.perf_counter() - t0
        print(f"      [tavily] done in {elapsed:.2f}s ({len(sources)} results)", flush=True)
        return {
            "query": query,
            "summary": summary,
            "sources": sources,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"      [tavily] failed after {elapsed:.2f}s: {e}", flush=True)
        return {"query": query, "error": str(e), "sources": []}


tools = [calculate, get_country_population, get_latitude_longitude, search_web]

# Strategist: system prompt + user/tool messages; may emit tool_calls or final text.
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools(tools)

# Critique pass: no tools; must output JSON per ``critique_prompt.txt``.
critique_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


def call_model(state: ResearchState):
    """Invoke the researcher LLM with the fixed system prompt and current messages.

    Args:
        state: Graph state including ``messages``.

    Returns:
        Update dict appending one ``AIMessage`` (with or without ``tool_calls``).
    """
    messages = [system] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)


def route_after_model(state: ResearchState) -> str:
    """Route after strategist: run tools if the last message requests tools, else critique.

    Args:
        state: Graph state whose last message is an ``AIMessage``.

    Returns:
        ``\"tools\"`` or ``\"critique\"``.
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "critique"


def parse_critique_json(text: str) -> dict[str, Any]:
    """Extract JSON from critique model output, stripping optional markdown fences.

    Args:
        text: Raw LLM output.

    Returns:
        Parsed object dict, or empty dict if parsing fails.
    """
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        out = json.loads(t)
        return out if isinstance(out, dict) else {}
    except json.JSONDecodeError:
        return {}


def critique_node(state: ResearchState):
    """Quality gate: review draft + URLs; approve or append revision instructions.

    Updates ``last_critique_verdict`` and optionally ``critique_passes``.
    After ``MAX_CRITIQUE_PASSES`` revision injections, forces approval.

    Args:
        state: Graph state with full message history.

    Returns:
        Partial state update (messages and/or verdict fields).
    """
    draft = last_ai_draft(state["messages"]) or ""
    passes = int(state.get("critique_passes", 0) or 0)
    urls = collect_search_urls(state["messages"])
    url_block = "\n".join(f"- {u}" for u in urls) if urls else "(no URLs parsed from tools)"

    human = HumanMessage(
        content=f"{CRITIQUE_PROMPT}\n\n---\nURLs from search_web this session:\n{url_block}\n\n---\nDRAFT REPORT:\n{draft}"
    )

    t0 = time.perf_counter()
    resp = critique_model.invoke(
        [SystemMessage(content="You output only valid JSON."), human]
    )
    elapsed = time.perf_counter() - t0
    print(f"      [critique] LLM review in {elapsed:.2f}s", flush=True)

    parsed = parse_critique_json(message_text(resp))
    verdict = parsed.get("verdict", "approve")
    if verdict not in ("approve", "needs_research"):
        verdict = "approve"

    reasoning = str(parsed.get("reasoning", "")).strip() or "No reasoning provided."
    gaps = parsed.get("gaps") if isinstance(parsed.get("gaps"), list) else []
    suggested = (
        parsed.get("suggested_searches")
        if isinstance(parsed.get("suggested_searches"), list)
        else []
    )
    gaps = [str(g) for g in gaps][:8]
    suggested = [str(s) for s in suggested][:4]

    # At most MAX_CRITIQUE_PASSES revision rounds (critique_passes counts completed revise injections).
    if verdict == "needs_research" and passes >= MAX_CRITIQUE_PASSES:
        print(
            "      [critique] max revision rounds reached — approving current draft",
            flush=True,
        )
        verdict = "approve"

    if verdict == "needs_research":
        gap_lines = "\n".join(f"{i + 1}. {g}" for i, g in enumerate(gaps)) or "(none listed)"
        search_lines = (
            "\n".join(f"- {s}" for s in suggested)
            or "- Run targeted search_web queries to fill the gaps above."
        )
        feedback = (
            f"## Editorial critique — revision requested (round {passes + 1} of {MAX_CRITIQUE_PASSES})\n\n"
            f"**Reviewer summary:** {reasoning}\n\n"
            f"**Gaps to address:**\n{gap_lines}\n\n"
            "**Suggested searches (use search_web):**\n"
            f"{search_lines}\n\n"
            "Produce a complete updated report in the same structure. "
            "Keep the ## Sources section with numbered URLs and inline [n] citations for web-derived facts."
        )
        print(
            f"      [critique] verdict: NEEDS_RESEARCH → sending revision note to model",
            flush=True,
        )
        return {
            "messages": [HumanMessage(content=feedback)],
            "critique_passes": passes + 1,
            "last_critique_verdict": "revise",
        }

    print("      [critique] verdict: APPROVED", flush=True)
    return {"last_critique_verdict": "approve", "critique_passes": passes}


def route_after_critique(state: ResearchState) -> str:
    """Route after critique: loop to model for revision, else end the run.

    Returns:
        ``\"model\"`` or :data:`langgraph.graph.END`.
    """
    if state.get("last_critique_verdict") == "revise":
        return "model"
    return END


def build_graph():
    """Construct the uncompiled state graph (model ⇄ tools → critique → model | END).

    Returns:
        :class:`langgraph.graph.StateGraph` instance.
    """
    g = StateGraph(ResearchState)
    g.add_node("model", call_model)
    g.add_node("tools", tool_node)
    g.add_node("critique", critique_node)
    g.set_entry_point("model")
    g.add_conditional_edges(
        "model",
        route_after_model,
        {"tools": "tools", "critique": "critique"},
    )
    g.add_edge("tools", "model")
    g.add_conditional_edges(
        "critique",
        route_after_critique,
        {"model": "model", END: END},
    )
    return g


DB_PATH = ROOT / "conversations.db"


def format_report_markdown(
    body: str,
    *,
    thread_id: str,
    user_query: str,
    sources_found: list[str],
    elapsed_s: float,
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = "\n".join(
        [
            "---",
            f"generated_utc: {ts}",
            f"thread_id: {thread_id}",
            f"session_seconds: {elapsed_s:.2f}",
            f"user_query: {json.dumps(user_query)}",
            f"urls_from_tools: {len(sources_found)}",
            "---",
            "",
        ]
    )
    if sources_found:
        meta += "\n".join(
            ["<!-- Traceability: URLs seen in tool outputs -->"]
            + [f"<!-- {u} -->" for u in sources_found]
            + ["", ""]
        )
    return meta + body.strip() + "\n"


def save_session_report(
    messages: list[BaseMessage],
    *,
    thread_id: str,
    user_query: str,
    elapsed_s: float,
) -> Path | None:
    """Write ``reports/report_YYYYMMDD_HHMMSS.md`` if a final assistant draft exists.

    Args:
        messages: Post-run checkpoint messages.
        thread_id: Thread label for metadata.
        user_query: User input for this turn.
        elapsed_s: Duration to record in frontmatter.

    Returns:
        Path to the written file, or ``None`` if there is no draft text.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    body = last_ai_draft(messages)
    if not body:
        return None
    sources_found = collect_search_urls(messages)
    md = format_report_markdown(
        body,
        thread_id=thread_id,
        user_query=user_query,
        sources_found=sources_found,
        elapsed_s=elapsed_s,
    )
    fname = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    path = REPORTS_DIR / fname
    path.write_text(md, encoding="utf-8")
    return path


def describe_updates(node: str, data: dict[str, Any]) -> None:
    """Print detail lines for a streamed graph update (tool names, args, previews).

    Args:
        node: Node name from streamed updates (e.g. ``"model"``, ``"tools"``).
        data: Partial state update for that node (often includes ``messages``).
    """
    if node == "model" and "messages" in data:
        for m in data["messages"]:
            if isinstance(m, AIMessage):
                if m.tool_calls:
                    for tc in m.tool_calls:
                        name = tc.get("name", "?")
                        args = tc.get("args") or {}
                        q = args.get("query") or args.get("country") or args.get("city") or args
                        print(f"      → tool request: {name}({q!r})", flush=True)
                else:
                    preview = message_text(m)[:120].replace("\n", " ")
                    print(f"      → draft / reply ({len(message_text(m))} chars): {preview}…", flush=True)
    elif node == "tools" and "messages" in data:
        for m in data["messages"]:
            if isinstance(m, ToolMessage):
                preview = (m.content or "")[:100].replace("\n", " ")
                print(f"      ← tool returned ({len(m.content or '')} chars): {preview}…", flush=True)


def run_agent_stream(
    agent,
    payload: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[BaseMessage], float]:
    """Execute the compiled agent with streaming logs; return final messages and duration.

    Uses ``stream_mode="updates"`` for progress, then ``get_state`` for the
    full message list.

    Args:
        agent: Compiled LangGraph runnable (with checkpointer).
        payload: Initial state update (e.g. user message + critique counters).
        config: Runnable config including ``thread_id`` and ``recursion_limit``.

    Returns:
        Tuple of (final messages list, elapsed seconds for the graph run).
    """
    t0 = time.perf_counter()
    tool_round = 0
    for update in agent.stream(
        payload,
        config,
        stream_mode="updates",
        version="v1",
    ):
        for node, data in update.items():
            elapsed = time.perf_counter() - t0
            if node == "tools":
                tool_round += 1
                print(
                    f"   · [{elapsed:6.1f}s] tools  (search / tool round {tool_round})",
                    flush=True,
                )
            elif node == "model":
                print(f"   · [{elapsed:6.1f}s] model  (strategist + tools)", flush=True)
            elif node == "critique":
                print(f"   · [{elapsed:6.1f}s] critique (quality gate)", flush=True)
            if isinstance(data, dict):
                describe_updates(node, data)
    elapsed_total = time.perf_counter() - t0
    snap = agent.get_state(config)
    messages = list(snap.values.get("messages") or [])
    return messages, elapsed_total


def main() -> None:
    """Interactive CLI: checkpointed threads, streaming progress, optional report export."""
    print(
        "\n══ Multi-node research agent ══\n"
        "  Model → Tools ↔ Model → Critique → (revise loop or finish)\n"
        "  Reports: "
        + str(REPORTS_DIR)
        + "\n"
    )
    print("Commands: exit | new thread\n")

    thread_id = input("Thread ID (Enter = 'default'): ").strip() or "default"
    print(f"Using thread: {thread_id}\n")

    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 80,
    }

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        agent = build_graph().compile(checkpointer=checkpointer)

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "exit":
                print("Goodbye. Conversation saved.")
                break
            if user_input.lower() == "new":
                thread_id = input("New thread ID: ").strip() or "default"
                config["configurable"]["thread_id"] = thread_id
                print(f"Switched to thread: {thread_id}\n")
                continue

            payload: ResearchState = {
                "messages": [HumanMessage(content=user_input)],
                "critique_passes": 0,
                "last_critique_verdict": "",
            }

            print(f"\n── Run started · thread={thread_id} ──", flush=True)
            t_session = time.perf_counter()
            try:
                messages, elapsed_graph = run_agent_stream(agent, payload, config)
            except Exception as e:
                print(f"\nError during run: {e}\n", file=sys.stderr)
                continue

            final = last_ai_draft(messages)
            print(f"\n── Run finished in {elapsed_graph:.1f}s ──\n", flush=True)
            if final:
                print(f"Agent:\n{final}\n")
                report_path = save_session_report(
                    messages,
                    thread_id=thread_id,
                    user_query=user_input,
                    elapsed_s=elapsed_graph,
                )
                if report_path:
                    print(f"Saved report: {report_path}\n")
            else:
                print("(No assistant text captured — check logs.)\n")

            wall = time.perf_counter() - t_session
            print(f"(Wall time including I/O: {wall:.1f}s)\n", flush=True)


if __name__ == "__main__":
    main()
