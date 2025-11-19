from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text="""
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


loader=PyPDFLoader(file_path='Predictive_Education.pdf')
docs=loader.load()

splitter=CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)
# result=splitter.split_text(text=text)
result=splitter.split_documents(documents=docs)
print(result[0].page_content)
"""

splitter=RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0
)
chunks=splitter.split_text(text=text)
print(len(chunks))
for chunk in chunks:
    print(chunk)