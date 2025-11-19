from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableSequence
from dotenv import load_dotenv
load_dotenv()


model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
parser=StrOutputParser()
prompt1=PromptTemplate(
    template="generate a tweet on this topic {topic}",
    input_variables=['topic']
)
prompt2=PromptTemplate(
    template="generate a linkedin post on this topic {topic}",
    input_variables=['topic']
)

parallel_chain=RunnableParallel({
    'tweet':RunnableSequence(prompt1, model, parser),
    'linkedin_post':RunnableSequence(prompt2, model, parser)
})

result=parallel_chain.invoke({'topic':"AI"})
print(result['linkedin_post'])