import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --------------------------------------------------
# PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# --------------------------------------------------
st.set_page_config(
    page_title="LangChain Chatbot with Groq",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Paste your Groq API Key here"
    )

    model_name = st.selectbox(
        "Choose Model",
        [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "llama3-8b-8192",
            "llama3-70b-8192"
        ]
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------
st.title("🤖 LangChain Chatbot with Groq")
st.markdown("Ask anything and get responses powered by Groq + LangChain")

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# LLM CHAIN
# --------------------------------------------------
@st.cache_resource
def get_chain(api_key, model_name):

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.7,
        streaming=True
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant. "
                "Provide clear, accurate, and concise answers."
            ),
            ("user", "{question}")
        ]
    )

    chain = prompt | llm | StrOutputParser()

    return chain


# --------------------------------------------------
# API KEY CHECK
# --------------------------------------------------
if not api_key:
    st.info("👈 Enter your Groq API Key in the sidebar to begin.")
    st.stop()

try:
    chain = get_chain(api_key, model_name)

except Exception as e:
    st.error(f"Failed to initialize model: {e}")
    st.stop()

# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------
question = st.chat_input("Ask me anything...")

if question:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Assistant response
    with st.chat_message("assistant"):

        response_placeholder = st.empty()
        full_response = ""

        try:

            for chunk in chain.stream(
                {"question": question}
            ):
                full_response += chunk
                response_placeholder.markdown(
                    full_response + "▌"
                )

            response_placeholder.markdown(
                full_response
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response
                }
            )

        except Exception as e:
            st.error(f"Error: {e}")