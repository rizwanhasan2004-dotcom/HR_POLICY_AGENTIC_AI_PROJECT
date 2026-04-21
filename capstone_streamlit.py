import streamlit as st
from part4_and_5_graph_and_tests import graph
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# --- Streamlit Config ---
st.set_page_config(page_title="HR Policy Assistant", layout="wide")

st.title("🤖 HR Policy Assistant (Agentic AI)")
st.markdown("---")

# --- Sidebar ---
with st.sidebar:
    st.header("Project Topics")
    st.info("""
    - Leave Policy
    - Salary & Payroll
    - Work From Home
    - Holidays
    - Notice Period
    - Employee Benefits
    - Attendance Rules
    - Promotion Policy
    - Code of Conduct
    - IT Usage Policy
    """)
    
    if st.button("New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# --- Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

@st.cache_resource
def get_agent():
    return graph

agent = get_agent()

# --- Chat Interface ---
# Display existing messages
for message in st.session_state.messages:
    with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
        st.markdown(message.content)

# Input
if prompt := st.chat_input("How can I help you with HR policies?"):
    # Add user message
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run Agent
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    
    with st.spinner("Analyzing policy..."):
        # We pass the full history to the graph
        inputs = {"messages": st.session_state.messages}
        result = agent.invoke(inputs, config=config)
        
        # Get latest message from result
        final_msg = result["messages"][-1]
        
        # Update session state with the actual final message from agent
        # (The agent adds the AIMessage to the list internally if using add_messages, 
        # but here we manage st.session_state manually to reflect UI)
        st.session_state.messages.append(final_msg)
        
        with st.chat_message("assistant"):
            st.markdown(final_msg.content)
            
            if "sources" in result and result["sources"]:
                with st.expander("View Sources"):
                    st.write(", ".join(result["sources"]))

# --- Footer ---
st.markdown("---")
st.caption("Final Capstone Project - Agentic AI System")
