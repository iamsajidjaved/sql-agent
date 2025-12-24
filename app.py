"""
SQL Agent Application

This application creates an AI agent that can interact with a SQL database
and answer questions using natural language queries.
"""

import os
import pathlib
import requests
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI


# Configuration
DATABASE_URL = "https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"
DATABASE_PATH = "Chinook.db"
MODEL_NAME = "gemini-2.5-flash-lite"
TOP_K_RESULTS = 5


def setup_environment():
    """Configure environment variables."""
    os.environ["GOOGLE_API_KEY"] = "AIzaSyAjpvQogqEYR6exkZJY8SPdNFXgYxHrHqA"


def download_database(url, local_path):
    """
    Download the database file if it doesn't exist locally.
    
    Args:
        url (str): URL to download the database from
        local_path (pathlib.Path): Local path to save the database
    """
    if local_path.exists():
        print(f"Database already exists at {local_path}")
        return
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        local_path.write_bytes(response.content)
        print(f"Database downloaded successfully to {local_path}")
    except requests.RequestException as e:
        print(f"Failed to download database: {e}")
        raise


def initialize_database(db_path):
    """
    Initialize and return a SQLDatabase connection.
    
    Args:
        db_path (str): Path to the SQLite database
        
    Returns:
        SQLDatabase: Database connection object
    """
    return SQLDatabase.from_uri(f"sqlite:///{db_path}")


def create_sql_agent(db, model):
    """
    Create and configure the SQL agent with appropriate tools and prompt.
    
    Args:
        db (SQLDatabase): Database connection
        model: Language model instance
        
    Returns:
        Agent: Configured SQL agent
    """
    system_prompt = """
You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct {dialect} query to run,
then look at the results of the query and return the answer. Unless the user
specifies a specific number of examples they wish to obtain, always limit your
query to at most {top_k} results.

You can order the results by a relevant column to return the most interesting
examples in the database. Never query for all the columns from a specific table,
only ask for the relevant columns given the question.

You MUST double check your query before executing it. If you get an error while
executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the
database.

To start you should ALWAYS look at the tables in the database to see what you
can query. Do NOT skip this step.

Then you should query the schema of the most relevant tables.
""".format(
        dialect=db.dialect,
        top_k=TOP_K_RESULTS,
    )
    
    toolkit = SQLDatabaseToolkit(db=db, llm=model)
    tools = toolkit.get_tools()
    
    return create_agent(model, tools, system_prompt=system_prompt)


def run_query(agent, question):
    """
    Execute a question against the SQL agent and stream the results.
    
    Args:
        agent: SQL agent instance
        question (str): User's question to process
    """
    print(f"\nProcessing question: {question}\n")
    
    for step in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        step["messages"][-1].pretty_print()


def main():
    """Main application entry point."""
    # Setup
    setup_environment()
    
    # Initialize model
    model = ChatGoogleGenerativeAI(model=MODEL_NAME)
    
    # Download and setup database
    db_path = pathlib.Path(DATABASE_PATH)
    download_database(DATABASE_URL, db_path)
    
    # Initialize database connection
    db = initialize_database(DATABASE_PATH)
    
    # Create agent
    agent = create_sql_agent(db, model)
    
    # Get user input from terminal
    print("\n" + "="*60)
    print("SQL Agent - Ask questions about the database")
    print("="*60)
    
    question = input("\nEnter your question: ").strip()
    
    if not question:
        print("No question provided. Exiting.")
        return
    
    # Run query
    run_query(agent, question)


if __name__ == "__main__":
    main()