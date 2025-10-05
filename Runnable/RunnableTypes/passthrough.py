# It will give same output as input was given
# Can be used to get intermediately outputs

# Suppose input -> llm -> joke -> llm -> explanation of joke
# But we want print of joke also so using a parallel chain with passthrough

from langchain.schema.runnable import RunnablePassthrough, RunnableParallel, RunnableSequence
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

prompt2 = PromptTemplate(
    template="Give an explanation of this joke \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

joke_chain = RunnableSequence(prompt1, model, parser)

chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'joke_explanation': RunnableSequence(joke_chain, prompt2, model, parser)
})

finalChain = RunnableSequence(joke_chain, chain)

response = finalChain.invoke({"text": "technology"})
print(response['joke'])
print(response['joke_explanation'])
