# Assignment 2: AI Governance Research Assistant

## Overview
A three-service conversational AI assistant for exploring AI governance, policy frameworks, and technology insights. Built with LangChain, ChromaDB, and Gradio.

## Features

### Service 1: Weather API
- Fetches real-time weather data using the Open-Meteo API (free, no authentication required)
- Returns temperature, wind speed, and conditions for any location
- Data transformation: Converts API response into conversational format

### Service 2: Semantic Search
- Searches uploaded documents using ChromaDB vector store
- Uses OpenAI embeddings for semantic similarity
- Retrieves top-3 relevant documents and generates contextual responses

### Service 3: Function Calling (Intelligent Router)
- Uses LangChain's `langchain_core.tools` for function calling
- Analyzes user queries to route to appropriate service:
  - Weather queries → Service 1
  - AI governance/policy questions → Service 2
  - General knowledge → LLM with system prompt
- Fallback routing to Service 2 if tool selection fails

## Setup

## ChromaDB Setup

The ChromaDB vector database has been pre-populated with documents:
- [List documents used]

**Embedding Process (already completed):**
- Documents were embedded using `text-embedding-3-small`
- Embeddings are persisted in `./chroma_db/`
- No embedding generation required to run this app


### Prerequisites
```bash

### Environment Setup

1. Create a `.env` file in the project root:
```bash
"OPENAI_API_KEY"

pip install openai langchain langchain-openai langchain-community python-dotenv requests gradio chromadb
