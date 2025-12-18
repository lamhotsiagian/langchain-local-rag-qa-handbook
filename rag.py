from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# 1) Load document
docs = PyPDFLoader("docs/handbook.pdf").load()

# 2) Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)
chunks = splitter.split_documents(docs)

# 3) Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4) Vector store
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 5) Local LLM (Metal accelerated on M4)
llm = Ollama(
    model="llama3.1",
    temperature=0
)

# 6) QA Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# 7) Ask a question
question = "What is Compliance & Security?"
result = qa.invoke({"query": question})

print(result["result"])