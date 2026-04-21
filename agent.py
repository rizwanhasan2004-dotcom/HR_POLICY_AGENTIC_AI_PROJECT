import os
from dotenv import load_dotenv
from part4_and_5_graph_and_tests import graph

# Load Environment Variables
load_dotenv()

# Check for API Key
if not os.getenv("GROQ_API_KEY"):
    print("WARNING: GROQ_API_KEY not found in environment variables.")

# Export Agent
class HRPolicyAgent:
    def __init__(self):
        self.app = graph
    
    def run(self, user_input: str, thread_id: str = "default_thread"):
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [("user", user_input)]}
        return self.app.invoke(inputs, config=config)

# Singleton instance for easy import
hr_agent = HRPolicyAgent()

if __name__ == "__main__":
    # Quick CLI test
    print("HR Policy Agent Initialized. Type 'exit' to quit.")
    while True:
        user_in = input("\nYou: ")
        if user_in.lower() in ["exit", "quit"]:
            break
        
        # Test basic run
        res = hr_agent.run(user_in)
        print(f"Assistant: {res['messages'][-1].content}")
