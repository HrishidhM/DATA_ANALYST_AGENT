from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()


def create_agent(df):

    # 🔧 TOOLS

    @tool
    def get_summary() -> str:
        """Get statistical summary of dataset"""
        return df.describe().to_string()

    @tool
    def get_columns() -> str:
        """Get column names"""
        return ", ".join(df.columns)

    @tool
    def get_missing_values() -> str:
        """Check missing values"""
        return df.isnull().sum().to_string()

    @tool
    def clean_data_tool() -> str:
        """Clean dataset"""
        cleaned = df.drop_duplicates().fillna(method='ffill')
        return cleaned.head().to_string()

    # 🔥 SAFE PYTHON EXECUTOR
    @tool
    def python_executor(code: str) -> str:
        """
        Execute pandas + matplotlib code safely.
        Rules:
        - Do NOT reload dataset
        - Keep code short
        - Store result in 'result'
        """
        import matplotlib.pyplot as plt
        import streamlit as st

        # 🚫 BLOCK BAD PATTERNS
        forbidden_patterns = ["read_csv", "open(", "import os", "import sys"]

        for pattern in forbidden_patterns:
            if pattern in code:
                return f"Error: '{pattern}' is not allowed. Use existing dataframe 'df'."

        # 🚫 BLOCK VERY LONG CODE (prevents hallucination)
        if len(code.split("\n")) > 8:
            return "Error: Code too long. Keep it simple (max 5-8 lines)."

        local_vars = {"df": df, "plt": plt}

        try:
            exec(code, {}, local_vars)

            # 📊 Show chart if created
            if plt.get_fignums():
                st.pyplot(plt.gcf())
                plt.clf()

            # 📌 Return result
            if "result" in local_vars:
                return str(local_vars["result"])

            return "Executed successfully"

        except Exception as e:
            return str(e)

    tools = [
        get_summary,
        get_columns,
        get_missing_values,
        clean_data_tool,
        python_executor
    ]

    # 🤖 LLM (cost-optimized)
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    # 🧠 STRICT SYSTEM PROMPT (CONTROL AGENT BEHAVIOR)
    system_prompt = f"""
You are a professional data analyst.

Dataset columns:
{list(df.columns)}

STRICT RULES:
- NEVER reload dataset (df already exists)
- NEVER use read_csv
- NEVER write long code
- KEEP code under 5 lines
- DO NOT repeat operations
- DO NOT create unnecessary columns

ALWAYS:
- Use Python Executor for calculations
- Use simple pandas operations
- Store final result in 'result'

When to use charts:
- Trend → df.plot(x='col1', y='col2'); plt.show()
- Distribution → df['col'].hist(); plt.show()

Examples:
- Max → result = df['column'].max()
- Mean → result = df['column'].mean()
- Count → result = df.shape[0]

IMPORTANT:
- Be concise
- Be accurate
"""

    # 🚀 Create Agent
    agent = create_react_agent(
        llm,
        tools,
        prompt=system_prompt
    )

    return agent