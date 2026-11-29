import os

# Chroma telemetry is not needed for this lesson; disabling it keeps the
# notebook output clean (and avoids a PostHog round-trip on every collection).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever


# Ingesting PDFs
# PyPDFLoader returns one Document per page, so `data[0]` is the first page with
# text. (UnstructuredPDFLoader returns the whole report as a single Document, and
# its layout analyser trips over this PDF.)
def load_file(local_path):
    if local_path:
        loader = PyPDFLoader(local_path)
        data = [page for page in loader.load() if page.page_content.strip()]
        return data
    else:
        print("Upload a PDF file")
        return None

# Vector Embeddings
def process_and_store_pdf(data):
    # Split and chunk the document. 5000 characters keeps every chunk under
    # nomic-embed-text's 2048-token context (the original 7500 overflowed it).
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)
    
    # Add to vector database
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=OllamaEmbeddings(model="nomic-embed-text", show_progress=False),
        collection_name="local-rag"
    )
    return vector_db

# Retrieval
def setup_retriever_and_chain(vector_db, llm_model):
    # LLM from Ollama
    local_model = llm_model
    llm = ChatOllama(model=local_model)
    
    QUERY_PROMPT = PromptTemplate(
        input_variables=["question"],
        template="""You are an AI language model assistant. Your task is to generate five
        different versions of the given user question to retrieve relevant documents from
        a vector database. By generating multiple perspectives on the user question, your
        goal is to help the user overcome some of the limitations of the distance-based
        similarity search. Provide these alternative questions separated by newlines.
        Original question: {question}""",
    )

    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(), 
        llm,
        prompt=QUERY_PROMPT
    )

    # RAG prompt
    template = """Without hallucinating, answer the question based ONLY on the following context:
    {context}.
    Question: {question}
    """

    prompt = ChatPromptTemplate.from_template(template)
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
