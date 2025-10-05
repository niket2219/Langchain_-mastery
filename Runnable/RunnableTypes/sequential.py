from langchain.schema.runnable import RunnableSequence
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os

os.environ["GROQ_API_KEY"] = ""

model = ChatGroq(model="openai/gpt-oss-120b")

prompt1 = PromptTemplate(
    template="Give me a joke on \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = RunnableSequence(prompt1, model, parser)

print(chain.invoke({"text": "technology"}))
