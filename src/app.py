import streamlit as st
from preprocess import FAQPreprocessor
from retriever import FAQRetriever
from chatbot import HybridChatbot

# --------------------------
# Load CSV and initialize chatbot
# --------------------------
preprocessor = FAQPreprocessor("data/faq_dataset.csv")
df, vectorizer, X = preprocessor.get_data()

retriever = FAQRetriever(df, vectorizer, X)
chatbot = HybridChatbot(df, threshold=0.4)

# --------------------------
# Streamlit UI setup
# --------------------------
st.set_page_config(page_title="Public Grievances FAQ Chatbot", layout="wide")
st.title("📢 Public Grievances FAQ Chatbot")

# --------------------------
# Initialize chat history
# --------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of tuples (user_msg, bot_msg)

MAX_HISTORY = 50  # max messages to keep

# --------------------------
# Chat input (clears after Enter)
# --------------------------
user_input = st.chat_input("Type your question here:")

if user_input:
    # Add user message instantly
    st.session_state.history.append((user_input, None))

# --------------------------
# Display chat messages
# --------------------------
for i, (user_msg, bot_msg) in enumerate(st.session_state.history):
    # Show user message instantly
    st.chat_message("user").write(user_msg)

    if bot_msg is None:
        # Generate bot answer (after user message is displayed)
        bot_reply = chatbot.generate_response(user_msg)
        st.session_state.history[i] = (user_msg, bot_reply)
        st.chat_message("assistant").write(bot_reply)
    else:
        st.chat_message("assistant").write(bot_msg)

# --------------------------
# Limit chat history
# --------------------------
if len(st.session_state.history) > MAX_HISTORY:
    st.session_state.history = st.session_state.history[-MAX_HISTORY:]
