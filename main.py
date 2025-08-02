
import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv


# Load environment variables (e.g., Hugging Face API key)
load_dotenv()

# Initialize the HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="zai-org/GLM-4.5",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# Streamlit UI
st.set_page_config(page_title="AI Chat App", layout="centered")
st.title("🤖 AI Agent Chat")
st.write("Enter a prompt below and get a response from the `GLM-4.5` model.")

# Input field
user_input = st.text_area("📝 Your Prompt", height=150, placeholder="Ask anything about AI Agents...")

# Button to submit
if st.button("Generate Response"):
    if user_input.strip():  # check whether sth written or not as the prompt
        with st.spinner("Generating response..."):
            result = model.invoke(user_input)
            st.success("✅ Response:")
            st.write(result.content)
    else:
        st.warning("Please enter a prompt.")

