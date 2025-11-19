from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
ptompt=PromptTemplate(
    template="Answer the following question {question} from the text \n {text}",
    input_variables=['question','text']
)
parser=StrOutputParser()

url='https://www.myntra.com/men-formal-shirts?f=Brand%3AAllen%20Solly%2CArrow%2CCelio%2CFlying%20Machine%2CIndian%20Terrain%2CJack%20%26%20Jones%2CJohn%20Philips%2CLOUIS%20STITCH%2CLouis%20Philippe%2CMetronaut%2CPRAKASAM%20COTTON%2CPark%20Avenue%2CPeter%20England%2CPeter%20England%20Casuals%2CPeter%20England%20Elite%2CRamraj%2CRaymond%2CRoadster%2CSnitch%2CThe%20Indian%20Garage%20Co.%20X%20Luxe%2CU.S.%20Polo%20Assn.%2CVan%20Heusen%3A%3Asize_facet%3A36%2C37%2C38&rf=Price%3A200.0_1300.0_200.0%20TO%201300.0'
loader=WebBaseLoader(url)
docs=loader.load()

chain=ptompt|model|parser

result=chain.invoke({
    'question':"Are there any allen solly shirts in the given page",
    'text':docs[0].page_content
})
print(result)

result=chain.invoke({
    'question':"Mention the prices of all allensolly sirts",
    'text':docs[0].page_content
})
print(result)