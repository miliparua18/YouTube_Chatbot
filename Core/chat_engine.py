import os
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def ask_ai(vector_db, question):
    # 1. Setup the Remote Endpoint
    # We use a smaller, faster model like Mistral or Llama-3 for quick responses
    llm = HuggingFaceEndpoint(
        repo_id="openai/gpt-oss-20b", 
        task="text-generation",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        timeout=300
    )
    
    # 2. Wrap it for Chat Functionality
    llm = ChatHuggingFace(llm=llm)
    
    # 3. Define the Prompt Template
    template = """Answer the question based ONLY on the following YouTube transcript context:
    {context}
    
    Question: {question}
    
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    # 4. Build the LCEL Chain
    # .as_retriever(search_kwargs={"k": 3}) limits the data so you don't hit token limits
    chain = (
        {"context": vector_db.as_retriever(search_kwargs={"k": 3}), "question": RunnablePassthrough()} 
        | prompt 
        | llm 
        | StrOutputParser()
    )
    
    # 5. Run and return
    return chain.invoke(question)