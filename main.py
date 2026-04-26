from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ---- 1. Ingest
docs = TextLoader("https://weaviate.io/blog/introduction-to-rag").load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50
)
chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vs = FAISS.from_documents(chunks, embeddings)
vs.save_local("faiss_index")

# ---- 2. Chain (Retrieve + Generate)
retriever = vs.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(                        # ✅ Fix 1: use keyword arg `model=`
    model="llama3.2:latest",
    base_url="http://localhost:11434",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([  # ✅ Fix 2: from_messages (plural)
    (
        "system",
        "You are a helpful assistant.",
    ),                                        # ✅ Fix 3: comma added here
    (
        "human",
        "context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
    ),
])


def format_docs(docs):
    return "\n\n".join(d.page_content.strip() for d in docs)


rag = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

query = input("enter your prompt:")
print(rag.invoke(query))