from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
from dotenv import load_dotenv
load_dotenv()


model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


prompt_template1=PromptTemplate(
    template="write a joke on this topic {topic}",
    input_variables=['topic']
)

prompt_template2=PromptTemplate(
    template="Explain the following joke. {text}",
    input_variables=['text']
)

parser=StrOutputParser()

chain=RunnableSequence(prompt_template1, model, parser, prompt_template2, model, parser)
result=chain.invoke({'topic':"AI"})
print(result)
