# AI-Powered Question Generator POC

This project is a command-line application that leverages a powerful AI agent to generate educational questions from various sources, such as documents and web pages. The questions are tailored to the Indonesian National Curriculum (Kurikulum Merdeka) and are generated in Bahasa Indonesia.

## Overview

The application uses a multi-step process orchestrated by a LangChain agent:

1.  **Content Ingestion:** It can process local documents (PDFs, images, etc.) using Mistral's OCR or perform a web search using Tavily to gather relevant information.
2.  **Information Processing:** The extracted text or search results are chunked and stored in a Chroma vector database for efficient retrieval.
3.  **Content Summarization:** An AI agent (using `x-ai/grok-4.1-fast` via OpenRouter) analyzes the retrieved information and creates a concise summary.
4.  **Structured Question Generation:** Based on the summary, a separate, specialized LLM call generates a set of questions in a structured JSON format, adhering to strict formatting rules (e.g., multiple-choice questions must have exactly four options).

## Features

- **Dual Source Input:** Generate questions from either a local document file (`--source document`) or a web search query (`--source web`).
- **Curriculum-Aligned:** Questions are generated within the context of the Indonesian "Kurikulum Merdeka".
- **Structured Output:** Produces well-defined JSON output using Pydantic models for questions, answers, difficulty, and topics.
- **Robust Generation:** Implements strong prompting rules to ensure multiple-choice questions always have 4 options (a, b, c, d) with a single correct answer.
- **Extensible Agent:** Built with LangChain's agent framework, making it easy to add new tools and capabilities.
- **Local Vector Storage:** Uses Chroma DB to persist and retrieve document embeddings locally.

## How It Works

```
User Input (CLI)
      |
      v
+---------------------+
|   Research Agent    |
| (grok-4.1-fast)     |
+---------------------+
      |
      |-----> [Tool: Parse Document (Mistral OCR)]
      |-----> [Tool: Search Web (Tavily)]
      |-----> [Tool: Store in Vector DB (Chroma)]
      |-----> [Tool: Retrieve from Vector DB]
      |
      v
+---------------------+
|  Agent's Summary    |
+---------------------+
      |
      v
+---------------------+
| Question Generation |
| (grok-4.1-fast)     |
+---------------------+
      |
      v
  Structured JSON
 (Questions & Answers)
```

## Technologies Used

- **Orchestration:** LangChain
- **LLM:** `x-ai/grok-4.1-fast` via OpenRouter
- **Embeddings:** `text-embedding-3-small` via OpenRouter
- **Vector Database:** Chroma
- **Document Parsing (OCR):** Mistral AI
- **Web Search:** Tavily
- **CLI:** `argparse`
- **Data Validation:** Pydantic
- **Environment Management:** `python-dotenv`

## Setup and Installation

1.  **Prerequisites:**
    - Python 3.8+
    - [uv](https://github.com/astral-sh/uv) (An extremely fast Python package installer and resolver)

2.  **Clone the Repository:**

    ```bash
    git clone <your-repository-url>
    cd <repository-folder>
    ```

3.  **Create a Virtual Environment and Install Dependencies:**
    This project uses `uv` for environment and dependency management.

    ```bash
    # Create a virtual environment
    uv venv

    # Activate the environment
    # On macOS/Linux:
    source .venv/bin/activate
    # On Windows (PowerShell):
    # .\.venv\Scripts\Activate.ps1

    # Sync dependencies from the lock file
    uv sync
    ```

4.  **Set Up Environment Variables:**
    Create a file named `.env` in the root of the project and add the following API keys:
    ```env
    OPENROUTER_API_KEY="your-openrouter-api-key"
    MISTRAL_API_KEY="your-mistral-api-key"
    TAVILY_API_KEY="your-tavily-api-key"
    ```

## Usage

The script is run from the command line with several arguments.

### Example 1: Generate questions from a document

```bash
python main.py --source document --path /path/to/your/document.pdf --num-questions 5
```

### Example 2: Generate questions from a web search

```bash
python main.py --source web --query "Sejarah Kemerdekaan Indonesia" --num-questions 10
```

### Command-Line Arguments

- `--source`: (Required) The content source. Choices: `document`, `web`.
- `--path`: The file path to the document. (Required if `--source` is `document`).
- `--query`: The search query for the web. (Required if `--source` is `web`).
- `--num-questions`: The number of questions to generate. (Default: 5).
