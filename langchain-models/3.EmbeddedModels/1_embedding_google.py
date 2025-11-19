from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
# or: embedding = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

result = embedding.embed_query("Delhi is the capital of India!!")
print(len(result), "dimensions")
print(result[:10])  # first 10 numbers of the embedding
