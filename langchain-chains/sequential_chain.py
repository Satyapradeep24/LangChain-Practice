from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
prompt1=PromptTemplate(
    template="Generate a detailed repoprt on {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="generate 5 line pointer summary on the text \n {text}",
    input_variables=['text']
)

parser=StrOutputParser()

chain=prompt1 | model | parser  | prompt2 | model | parser
result=chain.invoke({'topic':'Narendra modi in Railway locopilots'})
print(result)

chain.get_graph().print_ascii()