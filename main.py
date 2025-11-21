import argparse
import base64
import json
import mimetypes
import os
from typing import List, Optional

# --- UPDATED: Import load_dotenv ---
from dotenv import load_dotenv

# --- LangChain & LangGraph Core Imports ---
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Other Tool Imports ---
from mistralai import Mistral
from mistralai.models.documenturlchunk import DocumentURLChunkTypedDict
from pydantic import BaseModel, Field, SecretStr
from tavily import TavilyClient

# --- UPDATED: Load environment variables from .env file ---
load_dotenv()


# --- 1. Define Structured Output Models ---
class Answer(BaseModel):
    """Represents a single answer option."""

    option: str = Field(description="Option label: a, b, c, or d")
    text: str = Field(description="The text of the answer option in Bahasa Indonesia")
    is_correct: bool = Field(description="Whether this is the correct answer")


class Question(BaseModel):
    """Represents a single generated question in Bahasa Indonesia."""

    id: int = Field(description="Unique identifier for the question")
    question_text: str = Field(
        description="The text of the question in Bahasa Indonesia"
    )
    difficulty: str = Field(description="Difficulty level: Mudah, Sedang, or Sulit")
    question_type: str = Field(
        description="Type of question in Bahasa Indonesia: e.g., Pilihan Ganda, Isian Singkat, Benar/Salah"
    )
    topic: str = Field(description="The main topic of the question in Bahasa Indonesia")
    answers: List[Answer] = Field(
        description="List of answer options. For 'Pilihan Ganda' (Multiple Choice), this MUST be a list of 4 options (a, b, c, d), with exactly one marked as correct."
    )
    rationale: Optional[str] = Field(
        description="A brief explanation in Bahasa Indonesia of why this question is relevant and why the correct answer is correct."
    )


class QuestionSet(BaseModel):
    """A set of generated questions."""

    questions: List[Question] = Field(description="A list of questions")


# --- 2. Setup and Initialization ---
# Initialize Mistral OCR client
mistral_client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

# Initialize Embeddings (using OpenAI)
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url="https://openrouter.ai/api/v1",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
)

# Initialize the vector store
vector_store = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

# Initialize the Main Agent LLM using OpenRouter
llm = ChatOpenAI(
    model="x-ai/grok-4.1-fast",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    streaming=True,
)

# Indonesian curriculum context
INDONESIAN_CURRICULUM_CONTEXT = """
Indonesian National Curriculum (Kurikulum Merdeka):
- Focuses on developing student competencies in knowledge, skills, and attitudes.
- Emphasizes project-based learning and character development.
- Includes subjects: Bahasa Indonesia, Mathematics, Science, Social Studies, English.
- Assessment focuses on formative and summative evaluations.
- Encourages critical thinking, creativity, collaboration, and communication (4C skills).
"""


# --- 3. Define Tools for the Agent ---
@tool
def parse_document(file_path: str) -> str:
    """Parse a document using Mistral OCR and return the extracted text."""
    try:
        mime, _ = mimetypes.guess_type(file_path)
        with open(file_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")

            document: DocumentURLChunkTypedDict = {
                "type": "document_url",
                "document_url": f"data:{mime};base64,{encoded}",
            }

        ocr_response = mistral_client.ocr.process(
            model="mistral-ocr-latest",
            document=document,
            include_image_base64=False,
        )

        pages = getattr(ocr_response, "pages", []) or []
        if pages and hasattr(pages[0], "markdown"):
            return "\n\n".join([p.markdown for p in pages])

        if isinstance(ocr_response, dict):
            raw_pages = ocr_response.get("pages", [])
            return "\n\n".join([p.get("markdown", "") for p in raw_pages])

        return str(ocr_response)
    except Exception as e:
        return f"Error parsing document: {str(e)}"


@tool
def store_in_vector_store(text: str, source_name: str) -> str:
    """Store text in the vector database for retrieval."""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        texts = text_splitter.split_text(text)
        metadatas = [{"source": source_name} for _ in texts]
        vector_store.add_texts(texts=texts, metadatas=metadatas)
        return f"Successfully stored {len(texts)} text chunks from {source_name}."
    except Exception as e:
        return f"Error storing in vector store: {str(e)}"


@tool
def search_web(query: str) -> str:
    """Search the web for information using the Tavily API."""
    try:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query, search_depth="advanced")
        results = []
        for result in response.get("results", []):
            title = result.get("title", "No Title")
            content = result.get("content", "No Content Available")
            results.append(f"Title: {title}\nContent: {content}\n")
        return "\n".join(results) if results else "No results found from Tavily."
    except Exception as e:
        return f"Error searching web with Tavily: {str(e)}"


@tool
def retrieve_from_vector_store(query: str) -> str:
    """Retrieve relevant documents from the vector store based on the query."""
    try:
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(query)
        results = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            results.append(f"Source: {source}\nContent: {doc.page_content}\n")
        return "\n".join(results) if results else "No relevant documents found."
    except Exception as e:
        return f"Error retrieving from vector store: {str(e)}"


tools = [parse_document, store_in_vector_store, search_web, retrieve_from_vector_store]


# --- 4. Agent Creation ---
def generate_structured_questions_with_llm(content: str, num_questions: int) -> str:
    """Generates structured questions in Bahasa Indonesia using a dedicated LLM call for reliability."""
    parser = PydanticOutputParser(pydantic_object=QuestionSet)
    format_instructions = parser.get_format_instructions()

    prompt = PromptTemplate(
        template="""Berdasarkan konten berikut, buatlah {num_questions} soal dalam Bahasa Indonesia.

Konteks Kurikulum:
{context}

Konten: {content}

INSTRUKSI PENTING:
- SEMUA soal, jawaban, topik, dan penjelasan HARUS ditulis dalam Bahasa Indonesia yang baik dan benar.
- Jenis soal yang dapat dibuat: "Pilihan Ganda", "Isian Singkat", "Benar/Salah", "Esai Pendek".
- **UNTUK SOAL "Pilihan Ganda", WAJIB MEMBUAT TEPAT 4 (EMPAT) PILIHAN JAWABAN (a, b, c, d).**
- **DARI 4 PILIHAN JAWABAN TERSEBUT, HANYA ADA TEPAT 1 (SATU) JAWABAN YANG BENAR (is_correct: true).**
- Untuk soal Benar/Salah: buat 2 pilihan (a. Benar, b. Salah) dan tandai jawaban yang benar.
- Untuk soal Isian Singkat atau Esai: berikan 1-2 contoh jawaban yang benar dengan is_correct: true.
- Tingkat kesulitan harus salah satu dari: "Mudah", "Sedang", atau "Sulit".
- Setiap soal harus memiliki field "answers" yang berisi array pilihan jawaban.
- Berikan penjelasan (rationale) dalam Bahasa Indonesia mengapa soal ini relevan dan mengapa jawaban yang benar adalah benar.
- Sesuaikan soal dengan Kurikulum Merdeka Indonesia.

Contoh format jawaban untuk Pilihan Ganda:
"answers": [
    {{"option": "a", "text": "Jawaban A", "is_correct": false}},
    {{"option": "b", "text": "Jawaban B", "is_correct": true}},
    {{"option": "c", "text": "Jawaban C", "is_correct": false}},
    {{"option": "d", "text": "Jawaban D", "is_correct": false}}
]

{format_instructions}""",
        input_variables=["content", "num_questions", "context"],
        partial_variables={
            "format_instructions": format_instructions,
            "context": INDONESIAN_CURRICULUM_CONTEXT,
        },
    )

    chain = prompt | llm | parser
    return chain.invoke({"content": content, "num_questions": num_questions}).json()


agent_prompt = (
    "You are a helpful research assistant. Your task is to process the user's request "
    "by using the available tools to gather information. For document sources, parse the document, "
    "store its content, and then retrieve relevant information. For web sources, search the web and store the results. "
    "After gathering the information, provide a summary of the content you found."
)
agent = create_agent(model=llm, tools=tools, system_prompt=agent_prompt)


# --- 5. Main Execution Logic (CLI) ---
def main():
    """Main function to run the CLI application."""
    parser = argparse.ArgumentParser(
        description="Generate questions from a document or web search based on the Indonesian curriculum."
    )
    parser.add_argument(
        "--source",
        choices=["document", "web"],
        required=True,
        help="The source of the content: 'document' or 'web'.",
    )
    parser.add_argument(
        "--path", help="Path to the document file (required if source is 'document')."
    )
    parser.add_argument(
        "--query", help="Web search query (required if source is 'web')."
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=5,
        help="Number of questions to generate (default: 5).",
    )

    args = parser.parse_args()

    if args.source == "document" and not args.path:
        parser.error("--path is required when --source is 'document'.")
    if args.source == "web" and not args.query:
        parser.error("--query is required when --source is 'web'.")

    if args.source == "document":
        human_message = HumanMessage(
            content=f"Process the document at '{args.path}'. Parse it, store its content, and retrieve relevant information."
        )
    else:  # source == "web"
        human_message = HumanMessage(
            content=f"Search the web for '{args.query}'. Store the results and retrieve relevant information."
        )

    print("=" * 80)
    print("🤖 Agent is processing your request...")
    print("=" * 80)

    agent_summary_parts = []

    # Stream with 'values' mode to get complete state updates
    for event in agent.stream(
        {"messages": [human_message]},
        stream_mode="values",
    ):
        messages = event.get("messages", [])
        if not messages:
            continue

        last_message = messages[-1]

        # Handle AI messages (thinking and tool calls)
        if isinstance(last_message, AIMessage):
            # Check if there's text content (reasoning)
            if last_message.content and isinstance(last_message.content, str):
                print(f"\n💭 Agent Thinking:\n{last_message.content}")
                agent_summary_parts.append(last_message.content)

            # Check for tool calls
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                for tool_call in last_message.tool_calls:
                    tool_name = tool_call.get("name", "unknown")
                    tool_args = tool_call.get("args", {})
                    print(f"\n🔧 Calling Tool: {tool_name}")
                    print(f"   Arguments: {json.dumps(tool_args, indent=2)}")

        # Handle tool responses
        elif isinstance(last_message, ToolMessage):
            tool_name = getattr(last_message, "name", "unknown")
            content = last_message.content
            print(f"\n✅ Tool Result from {tool_name}:")
            # Truncate long results for readability
            if len(content) > 500:
                print(f"   {content[:500]}... (truncated)")
            else:
                print(f"   {content}")

    print("\n" + "=" * 80)

    # Get final summary
    if agent_summary_parts:
        agent_summary = " ".join(agent_summary_parts)
    else:
        response = agent.invoke({"messages": [human_message]})
        agent_summary = response["messages"][-1].content

    print("\n📋 Agent Summary of Gathered Content:")
    print("-" * 80)
    print(agent_summary)
    print("-" * 80)

    print("\n⚙️  Generating structured questions...")
    structured_output_json = generate_structured_questions_with_llm(
        agent_summary, args.num_questions
    )

    print("\n📝 Soal yang Dihasilkan:")
    print("=" * 80)
    try:
        parsed_json = json.loads(structured_output_json)

        # Pretty print in a more readable format
        for question in parsed_json.get("questions", []):
            print(f"\nSoal #{question['id']}")
            print(f"Jenis: {question['question_type']}")
            print(f"Topik: {question['topic']}")
            print(f"Tingkat Kesulitan: {question['difficulty']}")
            print(f"\nPertanyaan: {question['question_text']}")

            # Display answers based on question type
            answers = question.get("answers", [])
            if answers:
                print("\nJawaban:")
                correct_answers = []
                for answer in answers:
                    marker = "✓" if answer["is_correct"] else " "
                    print(f"  [{marker}] {answer['option']}. {answer['text']}")
                    if answer["is_correct"]:
                        correct_answers.append(answer["option"])

                if correct_answers:
                    print(f"\nJawaban Benar: {', '.join(correct_answers)}")

            if question.get("rationale"):
                print(f"Penjelasan: {question['rationale']}")
            print("-" * 80)

        # Also save the raw JSON
        print("\n📄 Raw JSON Output:")
        print(json.dumps(parsed_json, indent=2, ensure_ascii=False))

    except json.JSONDecodeError:
        print("Could not parse output as JSON. Raw output:")
        print(structured_output_json)
    print("=" * 80)


if __name__ == "__main__":
    main()
