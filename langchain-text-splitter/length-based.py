from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


loader=PyPDFLoader(file_path='Predictive_Education.pdf')
docs=loader.load()
text="""
An ODI (One Day International) series is a set of limited-overs cricket matches played between two international teams, usually consisting of three or five games, though the number can vary depending on the tour schedule and agreements between cricket boards. Each match lasts one day, with both teams batting for a maximum of 50 overs. The team that wins the majority of matches in the series is declared the series winner. If the teams win an equal number of matches or if some games end with no result due to weather, the series may be drawn. ODI series are often part of larger international tours that include Tests and T20 matches, and they play a key role in determining ICC rankings, player performance awards, and preparation for major tournaments like the Cricket World Cup.
"""
splitter=CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)
# result=splitter.split_text(text=text)
result=splitter.split_documents(documents=docs)
print(result[0].page_content)