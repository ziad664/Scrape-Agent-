from __future__ annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from typing import Dict, List, Optional, TypedDict
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("web_extraction_agent")

MAX_RETRIES = 3
PAGE_LOAD_TIMEOUT_MS = 30_000
MAX_MARKDOWN_CHARS_FOR_LLM = 15_000

FAST_FETCH_TIMEOUT_S = 8.0
MIN_STATIC_TEXT_CHARS = 200
MAX_DISCOVERED_LINKS = 50


class TableData(BaseModel):
    caption: Optional[str] = Field(
        default=None, description="Title/caption of the table, if any"
    )
    headers: List[str] = Field(default_factory=list, description="Column headers")
    rows: List[List[str]] = Field(
        default_factory=list, description="Table rows, each a list of cell values"
    )


class PageExtraction(BaseModel):
    title: str = Field(description="The page's main title/headline, as plain text (no markdown syntax)")
    metadata: Dict[str, str] = Field(
        default_factory=dict,
        description="Key metadata such as author, date_published, description, og:tags",
    )
    summary: str = Field(description="A concise 3-5 sentence summary of the main content")
    key_points: List[str] = Field(
        default_factory=list, description="Bulleted list of key facts/points from the content"
    )
    tables: List[TableData] = Field(
        default_factory=list, description="Any tabular data found on the page"
    )
    internal_links: List[str] = Field(
        default_factory=list,
        description="Relevant internal links mentioned in the content, as plain text labels",
    )


class State(TypedDict):
    url: str
    depth: int
    max_depth: int
    raw_html: Optional[str]
    cleaned_markdown: Optional[str]
    extracted_data: Optional[dict]
    errors: List[str]
    retry_count: int
    status: str
    fetch_method: Optional[str]
    discovered_links: List[str]
    native_metadata: Dict[str, str]
    timings: Dict[str, float]


async def _try_fast_fetch(url: str) -> Optional[str]:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=FAST_FETCH_TIMEOUT_S) as client:
            resp = await client.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; WebExtractionAgent/1.0)"},
            )
            resp.raise_for_status()
            html = resp.text
    except Exception:
        return None

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    visible_text = soup.get_text(strip=True)

    if len(visible_text) >= MIN_STATIC_TEXT_CHARS:
        return html
    return None


async def _playwright_fetch(url: str) -> str:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            )
        )
        page = await context.new_page()
        await page.goto(url, wait_until="networkidle", timeout=PAGE_LOAD_TIMEOUT_MS)
        await page.wait_for_timeout(1500)
        html = await page.content()
        await browser.close()
    return html


async def fetch_webpage(state: State) -> State:
    url = state["url"]
    attempt = state.get("retry_count", 0) + 1
    logger.info("[fetch_webpage] Attempt %d/%d for %s", attempt, MAX_RETRIES, url)
    start = time.perf_counter()

    html = await _try_fast_fetch(url)
    if html:
        elapsed = time.perf_counter() - start
        logger.info("[fetch_webpage] Fast path (no browser) succeeded for %s in %.2fs", url, elapsed)
        return {
            **state,
            "raw_html": html,
            "retry_count": attempt,
            "status": "success",
            "fetch_method": "fast_http",
            "timings": {**state.get("timings", {}), "fetch": elapsed},
        }

    try:
        html = await _playwright_fetch(url)
        elapsed = time.perf_counter() - start
        logger.info("[fetch_webpage] Playwright render used for %s in %.2fs", url, elapsed)
        return {
            **state,
            "raw_html": html,
            "retry_count": attempt,
            "status": "success",
            "fetch_method": "playwright_render",
            "timings": {**state.get("timings", {}), "fetch": elapsed},
        }

    except PlaywrightTimeoutError as e:
        msg = f"Timeout loading {url}: {e}"
        logger.warning(msg)
        return {**state, "retry_count": attempt, "status": "pending", "errors": [*state["errors"], msg]}

    except Exception as e:
        msg = f"Error fetching {url}: {e}"
        logger.error(msg)
        return {**state, "retry_count": attempt, "status": "pending", "errors": [*state["errors"], msg]}


def route_after_fetch(state: State) -> str:
    if state["status"] == "success":
        return "clean_content"
    if state["retry_count"] < MAX_RETRIES:
        return "fetch_webpage"
    return "format_output"


def _extract_same_domain_links(html: str, base_url: str, limit: int = MAX_DISCOVERED_LINKS) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    domain = urlparse(base_url).netloc
    seen: List[str] = []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        absolute = urljoin(base_url, href)
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https") or parsed.netloc != domain:
            continue
        normalized = parsed._replace(fragment="").geturl()
        if normalized not in seen:
            seen.append(normalized)
        if len(seen) >= limit:
            break

    return seen


def _extract_native_metadata(html: str, base_url: str) -> Dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    meta: Dict[str, str] = {}

    if soup.title and soup.title.string:
        meta["title"] = soup.title.string.strip()

    def _meta_content(**attrs) -> Optional[str]:
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return tag["content"].strip()
        return None

    for key, value in {
        "description": _meta_content(name="description") or _meta_content(property="og:description"),
        "author": _meta_content(name="author"),
        "site_name": _meta_content(property="og:site_name"),
        "og_title": _meta_content(property="og:title"),
    }.items():
        if value:
            meta[key] = value

    return meta


def clean_content(state: State) -> State:
    html = state.get("raw_html") or ""
    if not html:
        return {**state, "errors": [*state["errors"], "No HTML available to clean"]}

    start = time.perf_counter()
    try:
        discovered_links = _extract_same_domain_links(html, state["url"])
        native_metadata = _extract_native_metadata(html, state["url"])

        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(
            ["script", "style", "noscript", "svg", "iframe", "nav", "footer", "header", "aside", "form"]
        ):
            tag.decompose()

        boilerplate_hints = ["nav", "footer", "sidebar", "advert", "cookie", "menu", "breadcrumb", "banner"]
        for hint in boilerplate_hints:
            for tag in soup.find_all(attrs={"class": lambda c: c and hint in " ".join(c).lower()}):
                tag.decompose()
            for tag in soup.find_all(attrs={"id": lambda i: i and hint in i.lower()}):
                tag.decompose()

        main = soup.find("main") or soup.find("article") or soup.body or soup

        markdown = md(str(main), heading_style="ATX")
        lines = markdown.splitlines()
        collapsed: List[str] = []
        blank_run = 0
        for line in lines:
            if line.strip() == "":
                blank_run += 1
                if blank_run > 1:
                    continue
            else:
                blank_run = 0
            collapsed.append(line)

        elapsed = time.perf_counter() - start
        return {
            **state,
            "cleaned_markdown": "\n".join(collapsed).strip(),
            "discovered_links": discovered_links,
            "native_metadata": native_metadata,
            "timings": {**state.get("timings", {}), "clean": elapsed},
        }

    except Exception as e:
        msg = f"Error cleaning content: {e}"
        logger.error(msg)
        return {**state, "errors": [*state["errors"], msg]}


def get_llm() -> ChatOllama:
    model_name = os.getenv("LLM_MODEL", "llama3.1")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model_name, base_url=base_url, temperature=0)


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise information-extraction engine. Given the Markdown content of "
            "a web page, extract a structured summary. Do not invent facts that are not "
            "present in the content. If a field has no data, return an empty value for it. "
            "Return all text fields as plain text — never include markdown syntax such as "
            "'#', '*', or '_' in the title, summary, or key_points.",
        ),
        (
            "human",
            "Source URL: {url}\n\nPage content (Markdown):\n\n{markdown}\n\n"
            "Extract the structured page data now.",
        ),
    ]
)


async def extract_structured_data(state: State) -> State:
    markdown = state.get("cleaned_markdown")
    if not markdown:
        return {**state, "errors": [*state["errors"], "No cleaned markdown available for extraction"]}

    start = time.perf_counter()
    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(PageExtraction)
        chain = EXTRACTION_PROMPT | structured_llm

        truncated_markdown = markdown[:MAX_MARKDOWN_CHARS_FOR_LLM]

        result: PageExtraction = await chain.ainvoke(
            {"url": state["url"], "markdown": truncated_markdown}
        )
        elapsed = time.perf_counter() - start

        data = result.model_dump()
        native = state.get("native_metadata", {})
        if native.get("title"):
            data["title"] = native["title"]
        merged_metadata = {**data.get("metadata", {})}
        for key in ("description", "author", "site_name"):
            if native.get(key):
                merged_metadata[key] = native[key]
        data["metadata"] = merged_metadata

        return {
            **state,
            "extracted_data": data,
            "timings": {**state.get("timings", {}), "extract": elapsed},
        }

    except Exception as e:
        msg = f"Error during structured extraction: {e}"
        logger.error(msg)
        return {**state, "errors": [*state["errors"], msg]}


def format_output(state: State) -> State:
    output = {
        "url": state["url"],
        "depth": state["depth"],
        "status": "success" if state.get("extracted_data") else "failed",
        "fetch_method": state.get("fetch_method"),
        "timings": state.get("timings", {}),
        "data": state.get("extracted_data"),
        "discovered_links": state.get("discovered_links", []),
        "errors": state["errors"],
    }
    logger.info(
        "[format_output] Completed for %s — status=%s, fetch_method=%s",
        state["url"], output["status"], output["fetch_method"],
    )
    return {**state, "extracted_data": output}


def build_graph():
    graph = StateGraph(State)

    graph.add_node("fetch_webpage", fetch_webpage)
    graph.add_node("clean_content", clean_content)
    graph.add_node("extract_structured_data", extract_structured_data)
    graph.add_node("format_output", format_output)

    graph.set_entry_point("fetch_webpage")

    graph.add_conditional_edges(
        "fetch_webpage",
        route_after_fetch,
        {
            "fetch_webpage": "fetch_webpage",
            "clean_content": "clean_content",
            "format_output": "format_output",
        },
    )

    graph.add_edge("clean_content", "extract_structured_data")
    graph.add_edge("extract_structured_data", "format_output")
    graph.add_edge("format_output", END)

    return graph.compile()


def _initial_state(url: str, max_depth: int, depth: int = 0) -> State:
    return {
        "url": url,
        "depth": depth,
        "max_depth": max_depth,
        "raw_html": None,
        "cleaned_markdown": None,
        "extracted_data": None,
        "errors": [],
        "retry_count": 0,
        "status": "pending",
        "fetch_method": None,
        "discovered_links": [],
        "native_metadata": {},
        "timings": {},
    }


async def run_agent(url: str, max_depth: int = 1, depth: int = 0) -> dict:
    app = build_graph()
    final_state = await app.ainvoke(_initial_state(url, max_depth, depth))
    return final_state["extracted_data"]


NODE_ORDER = ["fetch_webpage", "clean_content", "extract_structured_data", "format_output"]


async def stream_agent_events(url: str, max_depth: int = 1, depth: int = 0):
    app = build_graph()
    async for event in app.astream_events(_initial_state(url, max_depth, depth), version="v2"):
        name = event.get("name")
        kind = event.get("event")
        if name not in NODE_ORDER:
            continue
        if kind == "on_chain_start":
            yield (name, "start", None)
        elif kind == "on_chain_end":
            output = event.get("data", {}).get("output")
            yield (name, "end", output)


async def crawl_site(
    start_url: str,
    max_depth: int = 1,
    max_pages: int = 15,
    concurrency: int = 3,
) -> List[dict]:
    domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(start_url, 0)])
    results: List[dict] = []
    sem = asyncio.Semaphore(concurrency)

    async def _process(url: str, depth: int) -> dict:
        async with sem:
            return await run_agent(url, max_depth=max_depth, depth=depth)

    while queue and len(visited) < max_pages:
        batch: List[tuple[str, int]] = []
        while queue and len(batch) < concurrency and len(visited) + len(batch) < max_pages:
            url, depth = queue.popleft()
            if url in visited or depth > max_depth:
                continue
            visited.add(url)
            batch.append((url, depth))

        if not batch:
            break

        logger.info("[crawl_site] Processing batch of %d page(s) (visited=%d)", len(batch), len(visited))
        batch_results = await asyncio.gather(*(_process(u, d) for u, d in batch))

        for (url, depth), result in zip(batch, batch_results):
            results.append(result)
            if depth < max_depth:
                for link in result.get("discovered_links", []):
                    if urlparse(link).netloc == domain and link not in visited:
                        queue.append((link, depth + 1))

    return results


async def main() -> None:
    parser = argparse.ArgumentParser(description="Web Extraction AI Agent")
    parser.add_argument("url", help="URL to extract")
    parser.add_argument("--crawl", action="store_true", help="Recursively crawl same-domain links")
    parser.add_argument("--max-depth", type=int, default=1, help="Max crawl depth (default: 1)")
    parser.add_argument("--max-pages", type=int, default=15, help="Max pages to visit when crawling (default: 15)")
    parser.add_argument("--concurrency", type=int, default=3, help="Concurrent page fetches when crawling (default: 3)")
    args = parser.parse_args()

    if args.crawl:
        results = await crawl_site(
            args.url, max_depth=args.max_depth, max_pages=args.max_pages, concurrency=args.concurrency
        )
        fast_count = sum(1 for r in results if r.get("fetch_method") == "fast_http")
        print(json.dumps(results, indent=2, ensure_ascii=False))
        print(
            f"\n--- Crawl summary: {len(results)} page(s) visited, "
            f"{fast_count} used the fast no-browser path, "
            f"{len(results) - fast_count} needed a full browser render. ---"
        )
    else:
        result = await run_agent(args.url)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
