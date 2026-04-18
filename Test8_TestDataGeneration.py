import os
import dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredWordDocumentLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
import nltk


def test_data_generation():
    #nltk.data.path.append("C:/Users/dheer/OneDrive/Desktop/Learning/AITesting/nltk_data/")
    dotenv.load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    langchain_llm = LangchainLLMWrapper(llm)
    embed = OpenAIEmbeddings()

    loader = DirectoryLoader(
        path="C:/Users/dheer/OneDrive/Desktop/Learning/AITesting/TestDataDoc/",
        glob="**/*.docx",
        loader_cls=UnstructuredWordDocumentLoader
    )
    docs = loader.load()
    generate_embeddings = LangchainEmbeddingsWrapper(embed)
    generator = TestsetGenerator(llm=langchain_llm, embedding_model=generate_embeddings)
    dataset = generator.generate_with_langchain_docs(docs, testset_size=10)
    print(f"Document generated : {dataset.to_list()}")