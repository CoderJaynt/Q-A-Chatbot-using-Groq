from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import streamlit as st
import os 

from dotenv import load_dotenv
load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Simple Q&A ChatBot with Ollama"


## Prompt Template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please respnd to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,api_key,engine,temperature,max_tokens):
    

    llm = ChatGroq(
        model=engine,
        api_key=api_key,   
        temperature=temperature,
        max_tokens=max_tokens
    )
    output_parser=StrOutputParser()
    chain=prompt|llm|output_parser
    answer=chain.invoke({'question':question})
    return answer

## Title of the App
st.title("Enhanced Q&A ChatBot with Groq 🤖")

## Sidebar for settings
st.sidebar.title("Settings ⚙️")
api_key=st.sidebar.text_input("Enter your Groq API Key:",type="password")

## Select the Groq Model
engine=st.sidebar.selectbox("Select Groq Model",["llama-3.1-8b-instant","llama-3.3-70b-versatile","meta-llama/llama-guard-4-12b"])

## Adjust response parameter
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens=st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

## Main interface for user input
st.write("Go ahead and ask any question")
user_input=st.text_input("You:")

if not api_key:
    st.warning("Please enter the Groq API Key in the sidebar")
elif user_input:
    response = generate_response(user_input, api_key, engine, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please provide the user input")