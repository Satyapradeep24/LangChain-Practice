from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
prompt_template=PromptTemplate(
    template="Give me the 5 point about {person} this person",
    input_variables=['person']
)

chain=prompt_template | model | StrOutputParser()
result=chain.invoke({'person':"Modi"})
print(result)


chain.get_graph().print_ascii()