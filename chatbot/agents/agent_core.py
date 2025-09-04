import os
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate # Ensure PromptTemplate is imported

# --- Configure Logging ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)
    logger.propagate = False

# --- Configuration ---
GEMINI_LLM_MODEL = "gemini-1.5-flash-latest"
LLM_TEMPERATURE = 0.2 # Lower for factual/tool-use consistency

def get_gemini_llm():
    """
    Initializes and returns the Gemini 1.5 Flash LLM.

    Raises:
        ValueError: If GOOGLE_API_KEY environment variable is not set.

    Returns:
        ChatGoogleGenerativeAI: Configured Gemini LLM instance.
    """
    if "GOOGLE_API_KEY" not in os.environ:
        logger.error("GOOGLE_API_KEY environment variable not set. Please set it in your .env file.")
        raise ValueError("GOOGLE_API_KEY environment variable not set. Please set it in your .env file.")
    logger.info(f"Initializing Gemini LLM for agent: {GEMINI_LLM_MODEL} with temperature={LLM_TEMPERATURE}")
    return ChatGoogleGenerativeAI(model=GEMINI_LLM_MODEL, temperature=LLM_TEMPERATURE)

def get_agent_with_tools():
    """
    Configures and returns a LangChain agent with a set of tools.

    Returns:
        AgentExecutor: The configured LangChain agent.
    """
    llm = get_gemini_llm()

    # Define the tools the agent can use
    tools = [
        DuckDuckGoSearchRun(name="DuckDuckGo Search"), # Tool for performing web searches
    ]
    logger.info(f"Agent initialized with tools: {[tool.name for tool in tools]}")

    # Agent Prompt: Use a prompt from LangChain Hub for better agentic behavior
    # This is a good starting point for ReAct agents
    # You can customize this prompt if needed.
    prompt = hub.pull("hwchase17/react")
    logger.info("Pulled ReAct prompt from LangChain Hub.")

    # Create the ReAct agent
    # 'create_react_agent' is a convenient way to create an agent following the ReAct pattern
    # It requires an LLM, tools, and a prompt.
    agent = create_react_agent(llm, tools, prompt)
    logger.info("ReAct agent created.")

    # Create the AgentExecutor
    # The AgentExecutor is the runtime for the agent. It takes the agent and tools.
    # 'handle_parsing_errors=True' can help if the LLM sometimes struggles with output formatting.
    # 'verbose=True' is crucial for seeing the agent's thought process in the terminal.
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True, # Set to True to see agent's thought process
        handle_parsing_errors=True,
    )
    logger.info("AgentExecutor initialized.")
    return agent_executor

if __name__ == "__main__":
    # This block allows for independent testing of this agent module.
    from dotenv import load_dotenv
    load_dotenv() # Load env vars for independent testing

    logger.info("--- Testing Agent Setup (agent_core.py standalone) ---")
    try:
        agent_executor = get_agent_with_tools()
        logger.info("\n--- Agent Ready for Queries (agent_core.py standalone) ---")
        while True:
            query = input("Enter your question for the agent (type 'exit' to quit): ")
            if query.lower() == 'exit':
                logger.info("Exiting standalone agent testing.")
                break
            if query.strip() == "":
                logger.info("No query entered. Please type a question.")
                continue

            logger.info(f"Agent processing query: '{query}'...")
            try:
                response = agent_executor.invoke({"input": query})
                print("\n--- Agent's Final Answer ---")
                print(response["output"])
            except Exception as e:
                logger.exception(f"An error occurred during agent execution for query '{query}':")
            print("-" * 50) # Separator for clarity

    except Exception as e:
        logger.exception("An error occurred during agent setup in agent_core.py standalone mode:")