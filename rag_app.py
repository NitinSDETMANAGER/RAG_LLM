import os
from langchain.document_loaders import TextLoader
from langchain.indexes import VectorstoreIndexCreator
from langchain.llms import OpenAI
from langchain.embeddings import OpenAIEmbeddings

# Mock set env vars for demo purposes - usually set in system
os.environ["OPENAI_API_KEY"] = "sk-..."

def create_rag_pipeline(file_path):
    loader = TextLoader(file_path)
    index = VectorstoreIndexCreator(embedding=OpenAIEmbeddings()).from_loaders([loader])
    return index

def query_rag(index, question):
    response = index.query(question)
    return response

if __name__ == "__main__":
    # create dummy data
    with open("data.txt", "w") as f:
        f.write("Ragas is a library for evaluating RAG pipelines. It provides metrics like faithfulness.")
    
    index = create_rag_pipeline("data.txt")
    print(query_rag(index, "What is Ragas?"))
