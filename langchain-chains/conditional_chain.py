from typing import Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import Field, BaseModel

from dotenv import load_dotenv

load_dotenv()

model1=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")



parser=StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template="Classify the sentiment of the following feedback  into positive or negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)
classifier_chain=prompt1|model1|parser2

# result=classifier_chain.invoke({"feedback":"this is a wonderful smart phone"}).sentiment
# print(result)

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

branch_chain=RunnableBranch(
    (lambda x: x.sentiment=='positive', prompt2|model1|parser),
    (lambda x: x.sentiment=='negative', prompt3|model1|parser),
    RunnableLambda(lambda x: "could not find any sentiment")
)

final_chain=classifier_chain|branch_chain
result=final_chain.invoke({'feedback':"this is a wonderful smart phone"})
print(result)

final_chain.get_graph().print_ascii()