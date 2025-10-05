from langchain.schema.runnable import RunnableLambda, RunnableSequence
# A runnable that takes a function (lambda) as input and applies it to the input data.
# It can be used to create custom transformations or computations within a runnable chain.
# Example usage:
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = ""

model = ChatGroq(model="openai/gpt-oss-120b")

prompt = PromptTemplate(
    template="Give me a joke on \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()


def count_words(text: str):
    return len(text.split())


runnable_count_words = RunnableLambda(count_words)

chain = RunnableSequence(prompt, model, parser, runnable_count_words)

print(chain.invoke({"text": "cricket"}))
