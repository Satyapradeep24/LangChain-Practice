from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
ptompt=PromptTemplate(
    template="Write a summary the follwoing text in 1 paragraph {text}",
    input_variables=['text']
)


loader=TextLoader("cricket.txt", encoding='utf8')
docs=loader.load()

parser=StrOutputParser()

chain=ptompt|model|parser

result=chain.invoke({'text':docs[0].page_content})
print(result)