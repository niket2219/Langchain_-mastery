from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel

os.environ["GROQ_API_KEY"] = ""

prompt1 = PromptTemplate(
    template="Generate a short note from following text \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate a 5-6 questions quiz from the following text \n {text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="merge the provided notes and quiz into a single document \n Notes : {notes} \n Quiz : {quiz}",
    input_variables=["notes", "quiz"],
)

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

result = chain.invoke({
    "text": "LangChain is a framework for developing applications powered by language models. It"
            " can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more. "
            "LangChain is designed to help developers build applications that are robust, scalable, and "
            "maintainable. The core idea of LangChain is that we can chain together different components "
            "to create more complex applications. These components can be things like prompt templates, "
            "language models, memory modules, and more. By chaining these components together, we can create "
            "applications that are greater than the sum of their parts."
})
print(result)

chain.get_graph().print_ascii()
