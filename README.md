# AI Tools

Collection of production AI-powered tools for automation, data processing, and infrastructure.

## Tools

### photosort.py — AI Vision Photo Classifier
Uses Claude Sonnet Vision API to classify, deduplicate, and organize large photo collections. Extracts EXIF/GPS metadata, generates perceptual hashes for dedup, and sorts into categories.

### photosort_groq.py — Groq/Llama Photo Classifier  
Same pipeline using Groq's Llama 4 Scout model for faster/cheaper classification.

### mcp_vector_server.py — MCP Vector Search Server
Model Context Protocol server that gives AI agents semantic search access to a Qdrant vector database. Supports search, store, and health check operations.

## Setup

```bash
pip install anthropic pillow imagehash httpx fastmcp
```

Set environment variables:
```bash
export ANTHROPIC_API_KEY=your_key
export QDRANT_URL=http://localhost:6333
```

## Tech Stack
- Python 3
- Anthropic Claude API (Vision)
- Groq API (Llama 4 Scout)
- Qdrant Vector Database
- FastMCP (Model Context Protocol)
- Pillow + imagehash for image processing
