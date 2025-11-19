from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableSequence, RunnablePassthrough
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

joke_gen_chain=RunnableSequence(prompt_template1, model, parser)
parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'explanation':RunnableSequence(prompt_template2, model, parser)
})


final_chain=RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({'topic':"Cricket"}))