from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
)

os.environ["GROQ_API_KEY"] = ""

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()

chain = prompt | model | parser

topic = input("Enter a topic: ")

result = chain.invoke({"topic": topic})
# print(result)
chain.get_graph().print_ascii()
