import os
import re

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_classic import hub
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from ollama import embeddings
from openai import vector_stores
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

def format_docs(docs) -> str:
    """Format documents into a single string."""
    formatted = "\n\n".join(doc.page_content for doc in docs)
    return formatted

def main():
    print("Hello from intro-to-vector-dbs!")

    embeddings = GoogleGenerativeAIEmbeddings(
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        model="text-embedding-004",
        type="embedding",
    )
    llm = ChatGoogleGenerativeAI(
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        model="gemini-2.5-flash",
        temperature=0,
    )
    query = "What is Pinecone in machine learning?"
    chain = PromptTemplate.from_template(template=query) | llm
    # result = chain.invoke({})
    # print("LLM Response:", result.content)

    vectorstore = PineconeVectorStore(
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        index_name=os.getenv("PINECONE_INDEX_NAME"),
        embedding=embeddings,
    )
    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm=llm, prompt=retrieval_qa_chat_prompt)
    retrieval_chain = create_retrieval_chain(
        retriever=vectorstore.as_retriever(),
        combine_docs_chain=combine_docs_chain,
    )

    #retrieval_result = retrieval_chain.invoke({"input": query})
    #print("Retrieval-Augmented Response:", retrieval_result)

    template = """
    Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say that you don't know, don't try to make
    up an answer.
    Use three sentences maximum and keep the answer as concise as possible.
    Always say "Thanks for asking" at the end of the answer.

    {context}

    Question: {question}

    Helpful Answer:
    """

    custom_rag_prompt = PromptTemplate.from_template(template)

    rag_chain = (
        {"context": vectorstore.as_retriever() | format_docs, "question": RunnablePassthrough()}
        | custom_rag_prompt
        | llm
    )

    res = rag_chain.invoke(query)
    print("Custom RAG Response:", res)


if __name__ == "__main__":
    main()
