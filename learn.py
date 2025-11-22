import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from tavily import TavilyClient

from prompt import SYSTEM_PROMPT

load_dotenv()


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


llm = ChatOpenAI(
    model="google/gemini-2.5-flash-lite",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    streaming=True,
)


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


agent = create_agent(
    model=llm,
    tools=[search_web],
    response_format=ToolStrategy(QuestionSet),
    system_prompt=SYSTEM_PROMPT,
)


if __name__ == "__main__":
    topic = "Sistem Pencernaan Manusia Kelas 8 SMP"

    user_instruction = f"""
    Please generate a question set for the topic: '{topic}'.
    Use the search tool to find the specific organs and enzymes taught at this grade level in Indonesia.
    Create 5 questions: 2 Easy, 2 Medium, 1 Hard.
    """

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": user_instruction}]},
        stream_mode="updates",
    ):
        for step, data in chunk.items():
            print(f"step: {step}")
            print(
                f"data keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}"
            )

            if "structured_response" in data:
                # This is your final Pydantic object
                print(
                    f"Final QuestionSet: {data['structured_response'].model_dump_json(indent=2)}"
                )
            elif "tool_calls" in data:
                print("🔍 Tool called - searching web...")
                for tool_call in data["tool_calls"]:
                    tool_name = tool_call.get("tool", "Unknown Tool")
                    tool_args = tool_call.get("args", {})
                    print(f"Tool: {tool_name}")
                    print(f"Arguments: {tool_args}")
            elif "tool_results" in data:
                print("📋 Tool results received:")
                for tool_result in data["tool_results"]:
                    tool_name = tool_result.get("tool", "Unknown Tool")
                    result = tool_result.get("result", "No result")
                    print(f"🔍 Tool: {tool_name}")
                    print("📄 Result:")
                    print(result)
                    print("-" * 50)
            elif "agent" in data:
                print("🤖 Agent data received")
                if "messages" in data["agent"]:
                    for message in data["agent"]["messages"]:
                        print(f"Message type: {type(message)}")
                        if hasattr(message, "content"):
                            print(f"Message content type: {type(message.content)}")
                            if isinstance(message.content, list):
                                for i, content_item in enumerate(message.content):
                                    print(f"Content item {i}: {content_item}")
                                    if content_item.get("type") == "tool":
                                        tool_name = content_item.get(
                                            "tool", "Unknown Tool"
                                        )
                                        tool_result = content_item.get("content", "")
                                        print(f"\n🛠️  Tool Result from {tool_name}:")
                                        print(f"📄 Result: {tool_result}")
                                        print("=" * 60)
                        else:
                            print(f"Raw message: {message}")
            else:
                print(f"Other data: {data}")
