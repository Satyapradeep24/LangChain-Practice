from langchain_community.document_loaders import DirectoryLoader, CSVLoader

loader=CSVLoader(file_path='Social_Network_Ads.csv')
docs=loader.load()


print(docs[0])
print(len(docs))
    