import os

from dotenv import load_dotenv
from langchain_core import documents
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()
## init llm
llm = ChatOpenAI(
    model="qwen3.7-max",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("BASE_URL"),
    temperature=0,
    timeout=3000,
)

## init embeddings
embeddings = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDING_MODEL"),
    base_url=os.getenv("BASE_URL"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    dimensions=1024,
    check_embedding_ctx_length=False,
    chunk_size=10,
)

## init vector store
vector_store = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"),
    embedding=embeddings,
)

## build retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

## build prompt templete
template = ChatPromptTemplate.from_template("""
    依据下列上下文回答用户问题：
    {context}
    用户问题：
    {query}
    给出你的回答： 
    """)


def format_context(docs: documents):
    return "\n\n".join([doc.page_content for doc in docs])


def retrieval_documents_without_lcel(query):
    ## retrieving
    documents = retriever.invoke(query)
    ## formate retrieved docs
    context = format_context(documents)
    ## formate template
    message = template.format_messages(context=context, query=query)
    ## invoke llm
    response = llm.invoke(message)
    ## return
    return response.content


if __name__ == "__main__":

    print(f"{'='*70}")
    print("retrieving...")
    print(f"{'='*70}")

    query = "what is pinecone in machine learning"
    result = retrieval_documents_without_lcel(query)

    print(result)
