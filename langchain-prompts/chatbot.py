from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite") 


chat_history=[
    SystemMessage("You are ahelpful AI assistant")
]


while True:
    user_input=input("You:  ")
    chat_history.append(HumanMessage(user_input))
    if(user_input=='exit'):
        print(chat_history)
        print("exit")
        break
    else:
        result=model.invoke(chat_history)
        chat_history.append(AIMessage(result.content))
        print("Ai",result.content)
print(chat_history)