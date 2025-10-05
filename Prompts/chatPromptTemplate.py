from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} expert.'),
    ('human', '{question}'),
]
)

prompt = template.invoke({
    'domain': 'math',
    'question': 'What is the Riemann Hypothesis?'
})

print(prompt)
