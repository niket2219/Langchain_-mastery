from langchain.schema.runnable import RunnablePassthrough, RunnableBranch, RunnableSequence
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
import os

os.environ["GROQ_API_KEY"] = ""

model = ChatGroq(model="openai/gpt-oss-120b")

prompt = PromptTemplate(
    template="Generate a report in 200-400 words on \n {text}",
    input_variables=["text"]
)

prompt1 = PromptTemplate(
    template="Give me a summary of this report \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

# Creating report chain
report_chain = prompt | model | parser

# Creating a branch chain
chain = RunnableBranch(
    (lambda x: len(x.split()) > 350, RunnableSequence(prompt1, model, parser)),
    (RunnablePassthrough())
)

final_chain = RunnableSequence(report_chain, chain)

print(final_chain.invoke({'text': 'cricket in india'}))
