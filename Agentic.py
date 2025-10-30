import os
from dotenv import load_dotenv
import streamlit as st 
from langchain_groq import ChatGroq
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# Load environment variables
load_dotenv()

# =====================================================
# 🔹 Environment Setup
# =====================================================
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')
groq_api_key = os.environ['GROQ_API_KEY']  # Fixed typo: was 'qroq_api_key'
os.environ["LANGCHAIN_API_KEY"] = os.getenv('LANGCHAIN_API_KEY')
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "CourseLanggraph"

# =====================================================
# 🔹 Streamlit Configuration
# =====================================================
st.set_page_config(
    page_title="LangGraph ChatBot", 
    page_icon="🤖",
    layout="wide"
)
st.title("🤖 LangGraph ChatBot with Streamlit")

# =====================================================
# 🔹 API Key Input
# =====================================================
if not groq_api_key:
    groq_api_key = st.sidebar.text_input(
        "Enter your Groq API Key:", 
        type="password",
        help="Get your API key from https://console.groq.com/"
    )
    if not groq_api_key:
        st.warning("Please enter your Groq API key to continue")
        st.stop()

# =====================================================
# 🔹 Initialize LLM
# =====================================================
try:
    llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)  # Fixed typo: was 'qroq_api_key'
    st.success("✅ LLM initialized successfully!")
except Exception as e:
    st.error(f"❌ Error initializing LLM: {e}")
    st.stop()

# =====================================================
# 🔹 LangGraph Setup
# =====================================================
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Create the graph
graph_builder = StateGraph(State)  # Fixed typo: was 'grap_builder'

def chatbot(state: State):
    """Chatbot node that processes messages"""
    try:
        response = llm.invoke(state['messages'])
        return {"messages": [response]}
    except Exception as e:
        st.error(f"Error in chatbot node: {e}")
        return {"messages": [AIMessage(content="Sorry, I encountered an error. Please try again.")]}

# Add nodes and edges
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph
try:
    graph = graph_builder.compile()  # Fixed: was missing assignment
    st.success("✅ LangGraph compiled successfully!")
except Exception as e:
    st.error(f"❌ Error compiling graph: {e}")
    st.stop()

# =====================================================
# 🔹 Session Management
# =====================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

# =====================================================
# 🔹 Sidebar Controls
# =====================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### Chat Controls")

# Session ID display
st.sidebar.write(f"**Session ID:** `{st.session_state.session_id}`")

# Clear chat button
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.messages = []
    st.rerun()

# New session button
if st.sidebar.button("🆕 New Session"):
    st.session_state.session_id = str(uuid.uuid4())[:8]
    st.session_state.messages = []
    st.rerun()

# =====================================================
# 🔹 Display Chat History
# =====================================================
st.markdown("### 💬 Chat History")

# Display previous messages
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

# =====================================================
# 🔹 Chat Input
# =====================================================
user_input = st.chat_input("Type your message here...")

if user_input:
    # Add user message to session state
    st.session_state.messages.append(HumanMessage(content=user_input))
    
    # Display user message
    with st.chat_message("user"):
        st.write(user_input)
    
    # Process with LangGraph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Create state for LangGraph
                state = {"messages": st.session_state.messages}
                
                # Run the graph
                result = graph.invoke(state)
                
                # Get the last message (AI response)
                ai_response = result["messages"][-1]
                
                # Add AI response to session state
                st.session_state.messages.append(ai_response)
                
                # Display AI response
                st.write(ai_response.content)
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                
                # Add error message to session state
                st.session_state.messages.append(AIMessage(content=error_msg))

# =====================================================
# 🔹 Graph Visualization (Optional)
# =====================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### Graph Info")
st.sidebar.write(f"**Model:** Gemma2-9b-It")
st.sidebar.write(f"**Messages in session:** {len(st.session_state.messages)}")

# Show graph structure
if st.sidebar.button("📊 Show Graph Structure"):
    try:
        # This will show the graph structure in the sidebar
        st.sidebar.write("**Graph Structure:**")
        st.sidebar.write("START → chatbot → END")
        st.sidebar.write("**Nodes:** chatbot")
        st.sidebar.write("**Edges:** 2")
    except Exception as e:
        st.sidebar.error(f"Error displaying graph: {e}")

# =====================================================
# 🔹 Usage Instructions
# =====================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### How to Use")
st.sidebar.write("1. Type your message in the chat input")
st.sidebar.write("2. Press Enter or click Send")
st.sidebar.write("3. The LangGraph will process your message")
st.sidebar.write("4. View the response in the chat")

# =====================================================
# 🔹 Debug Information
# =====================================================
if st.sidebar.checkbox("🔧 Show Debug Info"):
    st.sidebar.markdown("### Debug Information")
    st.sidebar.write(f"**Groq API Key:** {'✅ Set' if groq_api_key else '❌ Missing'}")
    st.sidebar.write(f"**LangChain API Key:** {'✅ Set' if os.getenv('LANGCHAIN_API_KEY') else '❌ Missing'}")
    st.sidebar.write(f"**Total Messages:** {len(st.session_state.messages)}")
    
    if st.session_state.messages:
        st.sidebar.write("**Last Message:**")
        last_msg = st.session_state.messages[-1]
        st.sidebar.write(f"Type: {type(last_msg).__name__}")
        st.sidebar.write(f"Content: {last_msg.content[:50]}...")