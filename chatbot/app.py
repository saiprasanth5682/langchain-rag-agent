import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI # Keep this for the optional initial test if you want

# Import the get_rag_chain function from your rag_core module
from rag.rag_core import get_rag_chain # This is the crucial line for RAG

# Load environment variables from .env file
load_dotenv()

def main():
    # --- Initial Gemini API Key Check ---
    if "GOOGLE_API_KEY" not in os.environ:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        print("Please ensure you have a .env file in your project root with GOOGLE_API_KEY='YOUR_API_KEY'")
        return # Exit if key is not set

    print("\n--- Initializing LangChain RAG System ---")
    try:
        # Optional: You can keep a quick LLM connection test here if you like
        # llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.7)
        # test_response = llm.invoke([HumanMessage(content="Hello Gemini!")])
        # print(f"Gemini connection test: {test_response.content[:50]}...")

        # Get the RAG chain (this will create/load the vector DB from rag/data)
        qa_chain = get_rag_chain()
        print("\nLangChain RAG System Ready!")

        # --- Interactive Q&A Loop ---
        print("\nYou can now ask questions about your documents.")
        print("Type 'exit' to quit.")

        while True:
            query = input("\nYour Question: ")
            if query.lower() == 'exit':
                print("Exiting RAG Q&A.")
                break
            if not query.strip():
                print("Please enter a question.")
                continue

            print("Searching for answer...")
            try:
                # Invoke the RAG chain with the user's query
                result = qa_chain.invoke({"query": query})
                print("\n--- Answer ---")
                print(result["result"])

                if result.get("source_documents"):
                    print("\n--- Sources ---")
                    # Display source documents for transparency
                    for i, doc in enumerate(result["source_documents"]):
                        source_info = doc.metadata.get('source', 'Unknown Source')
                        page_info = doc.metadata.get('page', 'N/A')
                        print(f"  Source {i+1}: {os.path.basename(source_info)} (Page: {page_info})")
                        # print(f"    Content snippet: {doc.page_content[:150]}...") # Optional: show snippet

            except Exception as e:
                print(f"An error occurred while processing your query: {e}")

    except Exception as e:
        print(f"Failed to initialize RAG system: {e}")
        print("Please check your .env, document paths, and dependencies.")


if __name__ == "__main__":
    main()