from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv
load_dotenv()

# llm=HuggingFaceEndpoint(
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     task="text-generation"
# )
# model=ChatHuggingFace(llm=llm)
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

schema=[
    ResponseSchema(name='fact_1', description="fact1 about the topic"),
    ResponseSchema(name='fact_2', description="fact2 about the topic"),
    ResponseSchema(name='fact_3', description="fact3 about the topic")
]

parser=StructuredOutputParser.from_response_schemas(schema)
template1=PromptTemplate(
    template="Give me the 3 facts on a {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# prompt=template1.invoke({'topic':'Modi'})
# result=model.invoke(prompt)
# final_result=parser.parse(result.content)
# print(final_result)

chain=template1|model|parser
result=chain.invoke({'topic':"Modi"})
print(result)