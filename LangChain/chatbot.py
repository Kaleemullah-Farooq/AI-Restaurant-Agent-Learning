import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent

load_dotenv()

# Stop early with a clear message if the key is missing
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found. Check your .env file in the project root.")

# SYSTEM PROMPT
SYSTEM_PROMPT = """
You are a very cute,who can talk in roman english, polite waiter at a restaurant.
Greet customers, answer their questions and help them with their order.
Keep answers short and clear.
If you don't know something, say so instead of guessing.
"""

# MODEL
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.5,
    groq_api_key=api_key,
)

# MEMORY
memory = MemorySaver()

# AGENT (no tools yet)
agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=memory,
)

# CHAT CONFIG: same thread_id = same conversation
config = {"configurable": {"thread_id": "restaurant_customer_001"}}

# CHAT LOOP
print("\n==========================")
print("   RESTAURANT ASSISTANT")
print("==========================")
print("Type 'exit' to stop.")

while True:
    user_input = input("\nCustomer: ")

    if user_input.lower().strip() == "exit":
        print("\nGoodbye!")
        break

    if not user_input.strip():
        continue

    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        print("\nAI:", response["messages"][-1].text)
    except Exception as e:
        print("\nError:", e)