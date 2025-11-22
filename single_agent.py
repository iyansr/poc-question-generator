import argparse
import base64
import json
import mimetypes
import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mistralai import Mistral
from mistralai.models.documenturlchunk import DocumentURLChunkTypedDict
from pydantic import BaseModel, Field, SecretStr
from tavily import TavilyClient

load_dotenv()

# --- 1. Define Structured Models ---


class Answer(BaseModel):
    option: str = Field(description="Option label: a, b, c, or d")
    text: str = Field(description="The text of the answer option in Bahasa Indonesia")
    is_correct: bool = Field(description="Whether this is the correct answer")


class Question(BaseModel):
    id: int = Field(description="Unique identifier for the question")
    question_text: str = Field(
        description="The text of the question in Bahasa Indonesia"
    )
    difficulty: str = Field(description="Difficulty: Mudah, Sedang, or Sulit")
    question_type: str = Field(
        description="Type: Pilihan Ganda, Isian Singkat, Benar/Salah, or Esai Pendek"
    )
    topic: str = Field(description="The main topic in Bahasa Indonesia")
    answers: List[Answer] = Field(
        description="List of answer options (4 for Pilihan Ganda)"
    )
    rationale: Optional[str] = Field(description="Explanation in Bahasa Indonesia")


class QuestionSet(BaseModel):
    questions: List[Question] = Field(description="List of generated questions")


# --- 2. Setup ---

mistral_client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url="https://openrouter.ai/api/v1",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
)

# Initialize vector store for document storage and retrieval
vector_store = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

llm = ChatOpenAI(
    model="x-ai/grok-4.1-fast",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    streaming=True,
)

INDONESIAN_CURRICULUM_CONTEXT = """
Indonesian National Curriculum (Kurikulum Merdeka):
- Focuses on developing student competencies in knowledge, skills, and attitudes.
- Critical thinking, creativity, collaboration, and communication (4C skills).
- Subjects: Bahasa Indonesia, Mathematics, Science, Social Studies, English.
"""

# --- 3. Define Tools ---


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
            model="mistral-ocr-latest", document=document, include_image_base64=False
        )
        if hasattr(ocr_response, "pages"):
            return "\n\n".join([p.markdown for p in ocr_response.pages])
        if isinstance(ocr_response, dict):
            return "\n\n".join(
                [p.get("markdown", "") for p in ocr_response.get("pages", [])]
            )
        return str(ocr_response)
    except Exception as e:
        return f"Error parsing document: {str(e)}"


@tool
def store_in_vector_store(text: str, source_name: str) -> str:
    """
    Store text in the vector database for future retrieval.
    This allows reusing documents without re-uploading them.
    """
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        texts = text_splitter.split_text(text)
        metadatas = [{"source": source_name} for _ in texts]
        vector_store.add_texts(texts=texts, metadatas=metadatas)
        return f"Successfully stored {len(texts)} text chunks from '{source_name}' in vector store."
    except Exception as e:
        return f"Error storing in vector store: {str(e)}"


@tool
def retrieve_from_vector_store(query: str, k: int = 5) -> str:
    """
    Retrieve relevant documents from the vector store based on a query.
    Use this to find previously stored information without re-uploading.
    """
    try:
        retriever = vector_store.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(query)

        if not docs:
            return "No relevant documents found in vector store."

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            results.append(f"[Chunk {i}] Source: {source}\n{doc.page_content}\n")

        return "\n".join(results)
    except Exception as e:
        return f"Error retrieving from vector store: {str(e)}"


@tool
def search_web(query: str) -> str:
    """Search the web for current information using Tavily API."""
    try:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query, search_depth="advanced")
        results = []
        for r in response.get("results", []):
            results.append(f"Title: {r['title']}\nContent: {r['content']}\n")
        return "\n".join(results) if results else "No results found."
    except Exception as e:
        return f"Error searching web: {str(e)}"


# --- 4. Schema as Tool Strategy ---


def submit_exam_func(questions: List[Question]) -> str:
    """
    Final Tool: Submit the generated exam questions.
    THIS IS A TERMINAL ACTION - after calling this, the task is complete.
    """
    return f"✓ Task complete. Successfully submitted {len(questions)} questions. Conversation ended."


submit_exam_tool = StructuredTool.from_function(
    func=submit_exam_func,
    name="SubmitExam",
    description="[FINAL ACTION] Submit the exam and END the conversation. Only call this once you have all questions ready.",
    args_schema=QuestionSet,
)


# All 5 tools: 4 research tools + 1 submission tool
tools = [
    parse_document,
    store_in_vector_store,
    retrieve_from_vector_store,
    search_web,
    submit_exam_tool,
]

# --- 5. Main Execution ---


def main():
    parser = argparse.ArgumentParser(
        description="Generate Indonesian curriculum questions from documents or web search."
    )
    parser.add_argument(
        "--source",
        choices=["document", "web", "vector"],
        required=True,
        help="Source type: document (parse new), web (search), or vector (use stored docs)",
    )
    parser.add_argument(
        "--path", help="Path to document file (required if source is document)"
    )
    parser.add_argument(
        "--query",
        help="Search query for web or vector retrieval (required for web/vector)",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=5,
        help="Number of questions to generate (default: 5)",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.source == "document" and not args.path:
        parser.error("--path is required when --source is 'document'")
    if args.source in ["web", "vector"] and not args.query:
        parser.error("--query is required when --source is 'web' or 'vector'")

    # Create dynamic system prompt with num_questions
    system_prompt = f"""
    You are an expert Indonesian Exam Creator for the Kurikulum Merdeka.

    YOUR TASK: Generate EXACTLY {args.num_questions} high-quality exam questions.

    PROCESS:
    1. **RESEARCH FIRST**: You MUST gather real content using the appropriate tools.

       FOR DOCUMENTS (new uploads):
       a) Use 'parse_document' to extract text from the file
       b) Use 'store_in_vector_store' to save it (so it can be reused later)
       c) Use 'retrieve_from_vector_store' to get relevant chunks for question generation

       FOR WEB SEARCH:
       a) Use 'search_web' to find current information
       b) Optionally use 'store_in_vector_store' to save useful content

       FOR STORED DOCUMENTS (reuse):
       a) Use 'retrieve_from_vector_store' with the query to find relevant stored content

       DO NOT skip research or make up facts.

    2. **GENERATE**: Create {args.num_questions} questions based ONLY on research.
       - All content must be in Bahasa Indonesia
       - For "Pilihan Ganda": provide exactly 4 options (a,b,c,d), mark only 1 as correct
       - For "Benar/Salah": provide 2 options (a. Benar, b. Salah)
       - Difficulty levels: Mudah, Sedang, or Sulit
       - Question types: Pilihan Ganda, Isian Singkat, Benar/Salah, Esai Pendek

    3. **SUBMIT & EXIT**: Call 'SubmitExam' tool ONCE with all {args.num_questions} questions.
       ⚠️ IMPORTANT: After calling SubmitExam, do NOT call any other tools. The task is complete.

    CURRICULUM CONTEXT:
    {INDONESIAN_CURRICULUM_CONTEXT}

    CRITICAL RULES:
    - Generate EXACTLY {args.num_questions} questions, no more, no less.
    - Call SubmitExam ONLY ONCE.
    - After SubmitExam, the conversation ends automatically.
    """

    # Create agent with dynamic prompt
    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)

    # Build user message based on source
    if args.source == "document":
        user_message = f"Parse the document at '{args.path}', store it in the vector database, then retrieve relevant content and generate {args.num_questions} exam questions."
    elif args.source == "web":
        user_message = f"Search the web for '{args.query}', then generate {args.num_questions} exam questions based on the results."
    else:  # vector
        user_message = f"Retrieve stored documents about '{args.query}' from the vector database and generate {args.num_questions} exam questions."

    print("=" * 80)
    print("🚀 Agent Starting...")
    print(f"   Source: {args.source}")
    print(f"   Target: {args.num_questions} questions")
    print("=" * 80)

    final_questions_data = None

    # STREAMING LOOP
    for event in agent.stream(
        {"messages": [HumanMessage(content=user_message)]}, stream_mode="values"
    ):
        messages = event.get("messages", [])
        if not messages:
            continue

        last_msg = messages[-1]

        # Detect Tool Calls
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                tool_name = tc["name"]
                print(f"\n🛠️  AGENT CALLING TOOL: {tool_name}")

                if tool_name == "SubmitExam":
                    final_questions_data = tc["args"]
                    print(
                        f"    📦 Captured {len(tc['args'].get('questions', []))} questions"
                    )
                else:
                    print(f"    Args: {json.dumps(tc['args'], indent=2)}")

        # Detect Tool Results
        elif isinstance(last_msg, ToolMessage):
            tool_name = last_msg.name
            content = str(last_msg.content)
            print(f"\n✅ TOOL RESULT ({tool_name}):")

            # Show preview for long content
            if len(content) > 300:
                print(f"    {content[:300]}...")
            else:
                print(f"    {content}")

    # --- Final Output ---
    print("\n" + "=" * 80)
    if final_questions_data:
        print(
            f"📝 GENERATED {len(final_questions_data.get('questions', []))} QUESTIONS"
        )
        print("=" * 80)

        try:
            question_set = QuestionSet(**final_questions_data)

            for q in question_set.questions:
                print(f"\n{'=' * 60}")
                print(f"Soal #{q.id} | {q.question_type} | {q.difficulty}")
                print(f"Topik: {q.topic}")
                print(f"\nPertanyaan: {q.question_text}")
                print("\nJawaban:")
                for ans in q.answers:
                    icon = "✅" if ans.is_correct else "⭕"
                    print(f"   {icon} {ans.option}. {ans.text}")
                if q.rationale:
                    print(f"\n💡 Penjelasan: {q.rationale}")

            print("\n" + "=" * 80)
            print("📄 RAW JSON OUTPUT:")
            print("=" * 80)
            print(question_set.model_dump_json(indent=2, ensure_ascii=False))

        except Exception as e:
            print(f"❌ Error parsing final data: {e}")
            print(json.dumps(final_questions_data, indent=2))
    else:
        print("❌ Agent finished without calling 'SubmitExam'.")
        print("The agent may need more explicit instructions or a more capable model.")


if __name__ == "__main__":
    main()
