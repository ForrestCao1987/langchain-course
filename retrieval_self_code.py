import os

from dotenv import load_dotenv
from langchain_core import documents
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":

    print(f"{'='*60}")
    print("retrival start")

    print("creating query vectors")
    query = "what the cosine working in RAG"
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL"),
        base_url=os.getenv("BASE_URL"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        dimensions=1024,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )
    vectors = embeddings.embed_query(query)

    print(f"created query vector")
    print(f"retrieving")

    vector_store = PineconeVectorStore(
        index_name=os.getenv("INDEX_NAME"),
        embedding=embeddings,
    )

    documents = vector_store.similarity_search_by_vector(vectors, 4)

    retrieval_list = []
    for item in documents:
        retrieval_list.append(item.page_content)
    retrieval_list.append("")

    retrieval = "\n\n".join(retrieval_list)

    print(f"retrive {len(retrieval_list) } chunks")

    # llm
    llm = ChatOpenAI(
        model="qwen3.7-max",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        temperature=0,
        timeout=3000,
    )

    prompt = f"根据用户的查询，和查到的知识如下：\n {retrieval}"

    messages = [SystemMessage(content=prompt), HumanMessage(content=query)]

    ai_message = llm.invoke(messages)
    messages.append(ai_message)
    print(ai_message.content)
