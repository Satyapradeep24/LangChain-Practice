from langchain_community.document_loaders import PyMuPDFLoader

loader=PyMuPDFLoader("Predictive_Education.pdf")

docs=loader.load()

print(docs[0].page_content)
print(docs[0].metadata)
print(len(docs))