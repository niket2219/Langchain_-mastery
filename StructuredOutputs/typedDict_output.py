from typing import TypedDict, Annotated, Literal
from langchain_groq import ChatGroq
import os

os.environ["GROQ_API_KEY"] = ""

llm = ChatGroq(model="openai/gpt-oss-120b")


class Response(TypedDict):
    summary: str
    key_points: Annotated[list[str],
                          "A list of key points summarizing the main ideas."]
    use_cases: Annotated[list[str],
                         "A list of potential use cases for the topic discussed."]


structured_model = llm.with_structured_output(Response)

response = structured_model.invoke(
    """
    LangChain is an open-source framework that helps developers build applications using large language models (LLMs) more effectively. It provides modular components for tasks like prompt management, memory, chaining multiple steps, and integrating external data through Retrieval-Augmented Generation (RAG). With LangChain, developers can connect LLMs to databases, APIs, or custom knowledge bases, making them context-aware and capable of reasoning over structured or unstructured data. Its flexibility and ecosystem support make it a popular choice for creating chatbots, question-answering systems, agents, and other AI-driven applications.
    """
)

print(type(response))
print(response['summary'])
print(response['key_points'])
print(response['use_cases'])
