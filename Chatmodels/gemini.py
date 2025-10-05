from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.

chatModel = ChatGoogleGenerativeAI(model="gemini-1.5-pro")

result = chatModel.invoke("Tell me a joke")

print(result)
