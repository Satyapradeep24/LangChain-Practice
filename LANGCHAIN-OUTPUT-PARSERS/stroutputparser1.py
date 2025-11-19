from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

# llm=HuggingFaceEndpoint(
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     task="text-generation"
# )
# model=ChatHuggingFace(llm=llm)
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")



#1st prompt -> detailed report
promt_template1=PromptTemplate(
    template="Write a detiled report on {topic}",
    input_variables=["topic"]
)


#2d -> summary

promt_template2=PromptTemplate(
    template="Write a 5 line summary on the following text /n {text}",
    input_variables=["text"]
)

parser=StrOutputParser()
chain=promt_template1 | model | parser | promt_template2 | model | parser

result=chain.invoke({'topic':"Narendra modi"})
print(result)
