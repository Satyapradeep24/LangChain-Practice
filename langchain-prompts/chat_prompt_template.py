from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

chat_template=ChatPromptTemplate([
    ('system', "You are a helpful {domain_name} expert"),
    ('human', "Explain me about {topic} in 2 lines")
])
prompt=chat_template.invoke({
    'domain_name':"Cricket",
    'topic':"Self out"
})
print(prompt)