from langchain_huggingface import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

document=[
    "My name is Pradeep",
    "My friend name is Suvvvaaa",
    "I live in Vijayawada",
    "I recently got a Internship in EPAM",
    "Currently I am taking training from EPAM",
    "This LangChain course is also part of my EPAM training"
]

vector=embeddings.embed_documents(document)
print(str(vector))