from langchain.schema.runnable import RunnableParallel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os

os.environ["GROQ_API_KEY"] = ""

prompt1 = PromptTemplate(
    template="Generate a tweet post on \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate a LinkedIn post on \n {text}",
    input_variables=["text"]
)

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()

chain = RunnableParallel({
    'tweet': prompt1 | model | parser,
    'linkedin': prompt2 | model | parser
})
response = chain.invoke({"text": "AI in modern technology"})
print(response['linkedin'])
