import os
from dotenv import load_dotenv
import logging

# Import the agent function from your agent_core module
from agents.agent_core import get_agent_with_tools

# --- Configure Logging (for app_agent.py) ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)
    logger.propagate = False

# Load environment variables from .env file
load_dotenv()

def main():
    logger.info("\n--- Initializing LangChain Agent System ---")
    # --- Initial Gemini API Key Check ---
    if "GOOGLE_API_KEY" not in os.environ:
        logger.error("Error: GOOGLE_API_KEY environment variable not set.")
        print("Error: GOOGLE_API_KEY environment variable not set.") # Also print to console
        print("Please ensure you have a .env file in your project root with GOOGLE_API_KEY='YOUR_API_KEY'")
        return # Exit if key is not set

    try:
        # Get the agent executor
        agent_executor = get_agent_with_tools()
        logger.info("\nLangChain Agent System Ready!")
        print("\n--- LangChain Agent System Ready! ---") # Print to main console

        # --- Interactive Agent Loop ---
        print("\nYou can now ask questions for the AI Agent to answer (it can use web search!).")
        print("Type 'exit' to quit.")

        while True:
            query = input("\nYour Agent Question: ")
            if query.lower() == 'exit':
                logger.info("Exiting Agent Q&A.")
                print("Exiting Agent Q&A.")
                break
            if not query.strip():
                logger.warning("No query entered. Please type a question.")
                print("Please enter a question.")
                continue

            logger.info(f"Processing query with Agent: '{query}'...")
            print(f"\n--- Agent Processing: '{query}' ---")
            try:
                # Invoke the agent with the user's query
                response = agent_executor.invoke({"input": query})
                print("\n--- Agent's Final Answer ---")
                print(response["output"])
            except Exception as e:
                logger.exception(f"An error occurred during agent execution for query '{query}':")
                print(f"An error occurred: {e}")
            print("=" * 70) # Major separator for clarity

    except Exception as e:
        logger.exception("Failed to initialize Agent system:")
        print(f"Failed to initialize Agent system: {e}")
        print("Please check your .env and dependencies.")


if __name__ == "__main__":
    main()