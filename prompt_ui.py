from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate,load_prompt
load_dotenv()

llm_module=ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

st.header("Research Tool")
paper_input=st.selectbox("Select Research paper name",["Attention is all you need","BERT:Pre training of deep Bidirectional Transformer","GPT3:Language model are few shot learners","Diffusion models beat GANs on image synthesis"])
style_input=st.selectbox("Select Explanation type",["Beginner-friendly","Technical","code-oriented","Mathematical"])
length_input=st.selectbox("Select Explanation length",["Short(1-2para)","medium(2-4para)","long(4-8para)"])
# user_input=st.text_input('Enter your input')
template = load_prompt('template.json')
if st.button('summarize'):
        chain = template | llm_module
        result = chain.invoke({
            'paper_input':paper_input,
            'style_input':style_input,
            'length_input':length_input
        })
        st.write(result.content)
    
    
