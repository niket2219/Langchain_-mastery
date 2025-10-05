from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

os.environ["GROQ_API_KEY"] = ""

llm = ChatGroq(model="openai/gpt-oss-120b")

chat_history = [
    SystemMessage(content="You are a helpful assistant.")
]

while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input.lower() in ['exit', 'quit']:
        print("Exiting the chatbot. Goodbye!")
        break
    result = llm.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("Bot:", result.content)
