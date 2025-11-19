from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

# llm=HuggingFaceEndpoint(
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     task="text-generation"
# )
# model=ChatHuggingFace(llm=llm)
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

class Student(BaseModel):
    name:str=Field(default=None, description="Name of the person")
    age:int=Field(default=0, ge=18, description="Age of the person")
    city:str=Field(description="City name of the city the person belongs to")

parser=PydanticOutputParser(pydantic_object=Student)
tempalate=PromptTemplate(
    template="generate the name, age, city of a fictional guy. \n {output_type}",
    input_variables=[],
    partial_variables={'output_type':parser.get_format_instructions()}
)
prompt=tempalate.invoke({})
# result=model.invoke(prompt)
# final_result=parser.parse(result.content)
# print(final_result)
pipe=tempalate|model|parser
result=pipe.invoke({})
print(result)
print('\n\n', prompt)