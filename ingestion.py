import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
        UNSTRUCTURED_DISABLE_NOTICE=1,
    )

    document = loader.load()
    print(f"Loaded {len(document)} documents")

    print("splitting...")
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separator="\n\n",
        length_function=len,
        is_separator_regex=False,
    )

    texts = text_splitter.split_documents(document)
    print(f"Created {len(texts)} documents")

    print("Ingesting...")
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL"),
        base_url=os.getenv("BASE_URL"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        check_embedding_ctx_length=False,
        chunk_size=10,
    )

    PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=os.getenv("INDEX_NAME"),
    )

    print("Done")
