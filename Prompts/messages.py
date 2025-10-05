from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
import os

os.environ["GROQ_API_KEY"] = ""

llm = ChatGroq(model="openai/gpt-oss-120b")

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me a joke.")
]

result = llm.invoke(messages)
messages.append(AIMessage(content=result.content))

print(messages)
