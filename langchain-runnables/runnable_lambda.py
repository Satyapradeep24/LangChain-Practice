from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableLambda, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv
load_dotenv()

def word_count(text):
    return len(text.split())


model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
parser=StrOutputParser()

prompt=PromptTemplate(
    template="write a joke on this topic {topic}",
    input_variables=['topic']
)

joke_gen_chain=RunnableSequence(prompt, model, parser)
parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'word_count':RunnableLambda(word_count)
})

final_chain=RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({'topic':"Cricket"}))