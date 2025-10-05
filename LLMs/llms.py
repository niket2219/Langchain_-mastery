import os
from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.

llm = OpenAI(model='gpt-3.5-turbo-instruct',
             api_key=os.getenv("OPENAI_KEY")
             )

result = llm.invoke("Tell me a joke")

print(result)
