from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableBranch, RunnablePassthrough
from dotenv import load_dotenv
load_dotenv()


model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
parser=StrOutputParser()


prompt1=PromptTemplate(
    template='Write a detailed report on topic {topic}',
    input_variables=['topic']
)
prompt2=PromptTemplate(
    template="Summarize the following text {text}",
    input_variables=['text']
)

report_gen_chain=prompt1|model|parser
branch_chain=RunnableBranch(
    (lambda x: len(x.split())>=100, prompt2|model|parser),
    RunnablePassthrough()
    
)
final_chain=RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke("Russia vs Ukriene"))


# final_chain.get_graph().print_ascii()