import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# --- Configuration ---
# Directory where your source documents are located (relative to this rag.py file)
DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "data") # This means the 'rag' directory itself
VECTOR_DB_PATH = os.path.join(os.path.dirname(__file__), "faiss_index") # Path to save/load FAISS index

def get_gemini_llm():
    """Initializes and returns the Gemini 1.5 Flash LLM."""
    if "GOOGLE_API_KEY" not in os.environ:
        raise ValueError("GOOGLE_API_KEY environment variable not set. Please set it in your .env file.")
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.2) # Lower temperature for factual Q&A

def get_gemini_embeddings():
    """Initializes and returns the Gemini embedding model."""
    if "GOOGLE_API_KEY" not in os.environ:
        raise ValueError("GOOGLE_API_KEY environment variable not set. Please set it in your .env file.")
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def create_or_load_vector_db():
    """
    Loads an existing FAISS vector database or creates a new one from documents.
    """
    embeddings = get_gemini_embeddings()

    if os.path.exists(VECTOR_DB_PATH):
        print(f"Loading existing vector DB from '{VECTOR_DB_PATH}'...")
        # Ensure allow_dangerous_deserialization is True for loading local FAISS indexes
        vector_store = FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)
        print("Vector DB loaded successfully.")
    else:
        print("Vector DB not found. Creating a new one from documents...")
        documents = []
        for root, _, files in os.walk(DOCUMENTS_DIR):
            for file in files:
                file_path = os.path.join(root, file)
                # Skip the faiss_index directory and itself if accidentally in the loop
                if os.path.isdir(file_path) and os.path.basename(file_path) == "faiss_index":
                    continue
                if file.endswith(".txt"):
                    print(f"Loading text file: {file_path}")
                    loader = TextLoader(file_path, encoding='utf-8')
                    documents.extend(loader.load())
                elif file.endswith(".pdf"):
                    print(f"Loading PDF file: {file_path}")
                    loader = PyPDFLoader(file_path)
                    documents.extend(loader.load())
                elif file.endswith(".ipynb"): # Example for ipynb
                    print(f"Loading IPython Notebook (as text): {file_path}")
                    # UnstructuredFileLoader can handle various file types, including ipynb as text
                    # You might need to install 'unstructured' and its dependencies: pip install unstructured
                    # For a notebook, you might get a lot of code, so be mindful of chunks.
                    loader = UnstructuredFileLoader(file_path)
                    documents.extend(loader.load())
                else:
                    print(f"Skipping unsupported file type: {file_path}")

        if not documents:
            print(f"No supported documents found in '{DOCUMENTS_DIR}'. Please add .txt, .pdf, or .ipynb files.")
            return None

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

        print("Creating embeddings for document chunks...")
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(VECTOR_DB_PATH)
        print(f"Vector DB created and saved to '{VECTOR_DB_PATH}'.")

    return vector_store

def get_rag_chain():
    """
    Sets up and returns the RetrievalQA chain.
    """
    llm = get_gemini_llm()
    vector_store = create_or_load_vector_db()

    if vector_store is None:
        raise ValueError("Vector database could not be created or loaded.")

    # Define a custom prompt template for better control over the LLM's response
    # It instructs Gemini to use the provided context and answer concisely.
    custom_prompt_template = """You are an AI assistant for answering questions about provided documents.
    Use ONLY the following pieces of retrieved context to answer the question.
    If you don't know the answer based on the context, politely state that you don't have enough information.
    Answer concisely and directly based on the context. Do not make up information.

    Context:
    {context}

    Question: {question}

    Answer:
    """
    QA_CHAIN_PROMPT = PromptTemplate.from_template(custom_prompt_template)

    # Create a retriever from the vector store
    retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # k=3 means retrieve top 3 most relevant chunks

    # Create the RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff", # 'stuff' puts all retrieved documents into the prompt
        retriever=retriever,
        return_source_documents=True, # Optional: To see which documents were used
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    print("RAG chain initialized.")
    return qa_chain

if __name__ == "__main__":
    # This block is for testing this module independently
    from dotenv import load_dotenv
    load_dotenv() # Load env vars for independent testing

    print("--- Testing RAG Chain Setup ---")
    try:
        rag_chain = get_rag_chain()
        print("\n--- RAG Chain Ready for Queries ---")
        while True:
            query = input("Enter your question (type 'exit' to quit): ")
            if query.lower() == 'exit':
                break
            if query.strip() == "":
                continue

            print(f"\nProcessing query: '{query}'...")
            result = rag_chain.invoke({"query": query})
            print("\n--- Answer ---")
            print(result["result"])
            # if result.get("source_documents"):
            #     print("\n--- Source Documents ---")
            #     for doc in result["source_documents"]:
            #         print(f"Source: {doc.metadata.get('source', 'Unknown')}, Page: {doc.metadata.get('page', 'N/A')}")
            #         print(f"Content: {doc.page_content[:200]}...") # Print first 200 chars of content

    except Exception as e:
        print(f"An error occurred during RAG chain testing: {e}")