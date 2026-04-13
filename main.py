import streamlit as st
from dotenv import load_dotenv
from Core.transcript_loader import load_youtube_transcript
from Core.vector_store import create_memory
from Core.chat_engine import ask_ai

# Load environment variables (API Keys)
load_dotenv()

# Page configuration
st.set_page_config(page_title="YouTube AI Bot", page_icon="🎥")
st.title("🎥 YouTube AI Chatbot")

# Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for Video Input
with st.sidebar:
    st.header("Video Settings")
    url = st.text_input("Enter YouTube URL:", placeholder="https://www.youtube.com/watch?v=...")
    
    if st.button("Train AI", use_container_width=True):
        if url:
            with st.spinner("Analyzing video transcript..."):
                try:
                    docs = load_youtube_transcript(url)
                    st.session_state.db = create_memory(docs)
                    st.success("AI Training Complete!")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Please enter a valid URL.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if "db" in st.session_state:
    if query := st.chat_input("Ask something about the video..."):
        # 1. Add user message to state and display
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. Generate and display AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_ai(st.session_state.db, query)
                st.markdown(response)
        
        # 3. Save assistant message to state
        st.session_state.messages.append({"role": "assistant", "content": response})
else:
    st.info("👋 Paste a YouTube link in the sidebar and click 'Train AI' to start chatting!")