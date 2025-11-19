from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite") 

messages=[
    SystemMessage(content="You are a helpfu; assistant in 2 lines"),
    HumanMessage(content="Tell me about the lang chain!!")
]
result=model.invoke(messages)
print(result.content)
aimsg=AIMessage(result.content)
messages.append(aimsg)
print(messages)
