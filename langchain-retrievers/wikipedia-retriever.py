from langchain_community.retrievers import WikipediaRetriever
from langchain_google_genai import ChatGoogleGenerativeAI


retriever=WikipediaRetriever(top_k_results=2, lang="en")
query="Prokabaddi 2025"

docs=retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"\n--- Result {i+1} ---")
    print(f"Content:\n{doc.page_content}...") 
