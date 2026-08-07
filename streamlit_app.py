 """ 
Web Extraction AI Agent — Live UI
==================================
A small Streamlit front-end for agent.py. Two modes:

  - Single page: streams each LangGraph node's start/end events live, so you
    can watch fetch -> clean -> extract -> format happen in real time.
  - Crawl mode: runs crawl_site() across same-domain pages and shows a
    summary table plus per-page results, including how many pages skipped
    the browser entirely thanks to the fast HTTP path.

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import asyncio
import json

import streamlit as st

from agent import crawl_site, stream_agent_events

st.set_page_config(page_title="Web Extraction Agent", page_icon="🕸️", layout="wide")

st.title("🕸️ Web Extraction AI Agent")
st.caption("LangGraph + LangChain + local Ollama — live run viewer")

NODE_LABELS = {
    "fetch_webpage": "🌐 Fetch page (fast HTTP, falls back to browser)",
    "clean_content": "🧹 Clean content → Markdown + extract links",
    "extract_structured_data": "🧠 Extract structured data (LLM)",
    "format_output": "📦 Format output",
}
NODE_ORDER = ["fetch_webpage", "clean_content", "extract_structured_data", "format_output"]

with st.sidebar:
    st.header("Settings")
    url = st.text_input("URL", value="https://example.com")
    crawl_mode = st.checkbox("Crawl mode (follow same-domain links)", value=False)
    max_depth = st.slider("Max crawl depth", 0, 3, 1, disabled=not crawl_mode)
    max_pages = st.slider("Max pages", 1, 30, 10, disabled=not crawl_mode)
    concurrency = st.slider("Concurrency", 1, 8, 3, disabled=not crawl_mode)
    run_clicked = st.button("▶ Run Agent", type="primary", use_container_width=True)


async def _run_single_streaming(url: str, placeholders: dict) -> dict | None:
    final_output = None
    async for name, phase, payload in stream_agent_events(url, max_depth=0):
        if phase == "start":
            placeholders[name].markdown(f"🔄 **{NODE_LABELS[name]}** — running...")
        elif phase == "end":
            placeholders[name].markdown(f"✅ **{NODE_LABELS[name]}** — done")
            if name == "format_output" and payload:
                final_output = payload.get("extracted_data") if isinstance(payload, dict) else None
    return final_output


def _render_page_result(result: dict, container=st) -> None:
    if not result:
        container.error("No result returned.")
        return

    cols = container.columns(4)
    cols[0].metric("Status", result.get("status", "?"))
    cols[1].metric("Fetch method", result.get("fetch_method", "?"))
    timings = result.get("timings", {})
    total = sum(timings.values()) if timings else 0
    cols[2].metric("Total time", f"{total:.2f}s")
    cols[3].metric("Links found", len(result.get("discovered_links", [])))

    if result.get("errors"):
        container.warning("Errors: " + "; ".join(result["errors"]))

    data = result.get("data")
    if data:
        container.subheader(data.get("title") or "(no title)")
        container.write(data.get("summary", ""))
        if data.get("key_points"):
            container.markdown("**Key points:**")
            for kp in data["key_points"]:
                container.markdown(f"- {kp}")
        if data.get("tables"):
            container.markdown("**Tables:**")
            for t in data["tables"]:
                if t.get("headers") and t.get("rows"):
                    container.table([dict(zip(t["headers"], row)) for row in t["rows"]])

    with container.expander("Raw JSON"):
        container.json(result)


if run_clicked and url:
    if not crawl_mode:
        st.subheader("Live graph execution")
        placeholders = {name: st.empty() for name in NODE_ORDER}
        for name in NODE_ORDER:
            placeholders[name].markdown(f"⏳ **{NODE_LABELS[name]}** — waiting")

        with st.spinner("Running agent..."):
            result = asyncio.run(_run_single_streaming(url, placeholders))

        st.divider()
        st.subheader("Result")
        _render_page_result(result)

    else:
        with st.spinner(f"Crawling up to {max_pages} page(s), depth {max_depth}..."):
            results = asyncio.run(
                crawl_site(url, max_depth=max_depth, max_pages=max_pages, concurrency=concurrency)
            )

        fast_count = sum(1 for r in results if r.get("fetch_method") == "fast_http")
        browser_count = len(results) - fast_count

        st.subheader("Crawl summary")
        cols = st.columns(4)
        cols[0].metric("Pages visited", len(results))
        cols[1].metric("Fast path (no browser)", fast_count)
        cols[2].metric("Browser render needed", browser_count)
        succeeded = sum(1 for r in results if r.get("status") == "success")
        cols[3].metric("Succeeded", f"{succeeded}/{len(results)}")

        st.divider()
        for i, result in enumerate(results, start=1):
            with st.expander(f"{i}. {result.get('url')} — {result.get('status')}"):
                _render_page_result(result, container=st)
else:
    st.info("Enter a URL in the sidebar and click **Run Agent** to start.")
