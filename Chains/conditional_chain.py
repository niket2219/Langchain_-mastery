from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

os.environ["GROQ_API_KEY"] = ""

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()


class Feedback(BaseModel):
    sentiment: Literal["Positive", "Negative"] = Field(
        description="Give the sentiment of the feedback")


parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following text as Positive or Negative \n {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template="Generate a response to the following Positive feedback \n {feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template="Generate a response to the following Negative feedback \n {feedback}",
    input_variables=["feedback"]
)

classifier_chain = prompt1 | model | parser2

conditional_chain = RunnableBranch(
    (lambda x: x.sentiment == 'Positive', prompt2 | model | parser),
    (lambda x: x.sentiment == 'Negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "No valid sentiment detected.")
)

chain = classifier_chain | conditional_chain

result = chain.invoke({
    "feedback": "The product quality is excellent and I am very satisfied with my purchase."
})
print(result)
