import os
import dotenv
import pytest
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from ragas.llms import llm_factory
from openai import AsyncOpenAI

@pytest.fixture
def llm_wrapper():
    dotenv.load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )
    langchain_llm = LangchainLLMWrapper(llm)
    return langchain_llm

@pytest.fixture
def llm_fact():
    dotenv.load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    # do NOT hardcode the key here
    # set it in your terminal / .env instead
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])

    llm = llm_factory(
        "gpt-4o-mini",   # start with this; it's the example Ragas itself shows
        client=client
    )
    return llm