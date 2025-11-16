import os
from pydoc import text

from regex import P
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from ollama import embeddings

load_dotenv()


if __name__ == "__main__":
	print("Starting ingestion script...")
	google_api_key = os.getenv("GOOGLE_API_KEY")
	pinecone_api_key = os.getenv("PINECONE_API_KEY")
	pinecone_index_name = os.getenv("PINECONE_INDEX_NAME")
	loader = TextLoader("./data/mediumblogspot1.txt")
	document = loader.load()
	
	print("Splitting document into chunks...")
	text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
	texts = text_splitter.split_documents(document)
	print(f"Number of chunks created: {len(texts)}")
	
	embeddings = GoogleGenerativeAIEmbeddings(google_api_key=google_api_key, model="text-embedding-004", type="embedding")
	
	print("Ingesting.....")
	PineconeVectorStore.from_documents(
		texts,
		embeddings,
		pinecone_api_key=pinecone_api_key,
		index_name=pinecone_index_name,
	)
	print("Ingestion complete.")