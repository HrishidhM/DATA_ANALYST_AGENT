import streamlit as st
import pandas as pd
from agent import create_agent
from tools import clean_data

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")

st.title("🔥 AI Data Analyst Agent (Groq Powered)")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])


# 🔧 Fix column types
def fix_dataframe_types(df):
    for col in df.columns:
        try:
            df[col] = pd.to_datetime(df[col], errors="ignore")
        except:
            pass
    return df


if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # ✅ Fix datatypes
    df = fix_dataframe_types(df)

    st.subheader("📊 Raw Data Preview")
    st.dataframe(df.head())

    st.subheader("⚡ Quick Info")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Shape:", df.shape)
        st.write("Columns:", list(df.columns))

    with col2:
        st.write("Missing Values")
        st.write(df.isnull().sum())

    # 🧹 Clean Data
    if st.button("🧹 Clean Data"):
        df = clean_data(df)
        df = fix_dataframe_types(df)
        st.success("Data cleaned successfully!")
        st.dataframe(df.head())

    # 🤖 Create agent
    agent = create_agent(df)

    st.subheader("🤖 Chat with Your AI Data Analyst")

    # 💬 Chat memory
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show chat history
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    # 💬 Chat input
    user_query = st.chat_input("Ask anything about your data...")

    if user_query:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        with st.spinner("Analyzing..."):
            try:
                response = agent.invoke({
                    "messages": st.session_state.messages
                })

                final_output = response["messages"][-1].content

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_output
                })

                # Display response
                st.chat_message("assistant").write(final_output)

            except Exception as e:
                st.error(str(e))

    # 📊 Insight Generator
    if st.button("📊 Generate Insights"):
        with st.spinner("Generating insights..."):
            try:
                insights_prompt = """
                Analyze this dataset and provide:
                - Key trends
                - Important insights
                - Any anomalies
                - Business recommendations
                """

                response = agent.invoke({
                    "messages": [{"role": "user", "content": insights_prompt}]
                })

                st.success(response["messages"][-1].content)

            except Exception as e:
                st.error(str(e))