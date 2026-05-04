#!/usr/bin/env python3
"""Neural Graph MCP Server — Wrench read-only + propose access to the graph on MSI."""

import json
import httpx
from mcp.server.fastmcp import FastMCP

# Remote agents connect to Flask API on MSI via Tailscale
NEURAL_GRAPH_URL = "http://localhost:3201"
TIMEOUT = 30.0

mcp = FastMCP("neural_graph_mcp")


async def _api_request(method: str, path: str, data: dict = None) -> dict:
    """Make a request to the Flask Vector API on MSI."""
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        url = f"{NEURAL_GRAPH_URL}{path}"
        if method == "GET":
            resp = await client.get(url)
        else:
            resp = await client.post(url, json=data)
        resp.raise_for_status()
        return resp.json()


@mcp.tool(
    name="neural_graph_search",
    description="Search the Neural Graph (Qdrant vector store on MSI) for semantically similar memories, decisions, scar tissue, or agent observations. Use this BEFORE making decisions to check if the fleet has encountered this situation before.",
    annotations={"readOnlyHint": True, "openWorldHint": True},
)
async def neural_graph_search(query: str, agent: str = "", limit: int = 10) -> str:
    """Semantic search across the Qdrant vector store."""
    try:
        result = await _api_request("POST", "/search", {
            "query": query,
            "agent": agent,
            "limit": limit,
        })
        if not result.get("results"):
            return json.dumps({"status": "no_results", "query": query})
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "hint": "Flask Vector API on MSI may be down. Check http://localhost:3201/health"})


@mcp.tool(
    name="neural_graph_propose",
    description="Propose a new entry for the Genesis knowledge graph. This does NOT write directly — it submits a candidate that JARVIS/Vic/Tyler must review and /commit before it becomes active. Use this for diagnostic findings, verified facts, scar tissue, and case data.",
    annotations={"readOnlyHint": False, "openWorldHint": True},
)
async def neural_graph_propose(
    claim: str,
    entity: str,
    domain: str = "automotive",
    source_type: str = "file",
    source_path: str = "",
    confidence: float = 0.85,
    risk_level: str = "low",
    sensitive: bool = False,
) -> str:
    """Submit a candidate entry to the graph via /propose. Requires review before activation."""
    from datetime import datetime
    try:
        payload = {
            "schema_version": "graph_fact_v1",
            "status": "candidate",
            "claim": claim,
            "entity": entity,
            "domain": domain,
            "source_type": source_type,
            "agent_proposed_by": "wrench",
            "confidence": confidence,
            "risk_level": risk_level,
            "sensitive": sensitive,
            "retrieval_allowed": False,
            "created_at": datetime.now().isoformat(),
        }
        if source_path:
            payload["source_path"] = source_path

        result = await _api_request("POST", "/propose", payload)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({
            "error": str(e),
            "hint": "GraphOps API on MSI may be down. Check http://localhost:3201/health",
            "fallback": "Write entry to ~/wrench/outbox/proposed-graph-entries.md instead — JARVIS will pick it up."
        })


@mcp.tool(
    name="neural_graph_health",
    description="Check the health of the Neural Graph infrastructure on MSI: Flask Vector API and Qdrant connectivity.",
    annotations={"readOnlyHint": True, "openWorldHint": False},
)
async def neural_graph_health() -> str:
    """Check Flask API and Qdrant health status."""
    status = {}
    try:
        result = await _api_request("GET", "/health")
        status["flask_api"] = "online"
        status["details"] = result
    except Exception as e:
        status["flask_api"] = "offline"
        status["error"] = str(e)

    try:
        qdrant = await _api_request("GET", "/qdrant-status")
        status["qdrant"] = qdrant
    except Exception:
        status["qdrant"] = "unreachable or endpoint not available"

    return json.dumps(status, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
