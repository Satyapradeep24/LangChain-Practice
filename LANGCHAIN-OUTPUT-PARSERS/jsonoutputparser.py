from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
load_dotenv()

# llm=HuggingFaceEndpoint(
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     task="text-generation"
# )
# model=ChatHuggingFace(llm=llm)
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
parser=JsonOutputParser()

template1=PromptTemplate(
    template="Give me the 5 facts on a {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# prompt=template1.format()

# result=model.invoke(prompt)
# print(result)

# final_result=parser.parse(result.content)
# print(final_result)

chain=template1|model|parser
result=chain.invoke({'topic':"Naredra Modi"})
print(result)