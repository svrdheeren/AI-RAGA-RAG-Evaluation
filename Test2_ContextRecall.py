import os

import pytest
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics._context_recall import LLMContextRecall

@pytest.mark.asyncio
async def test_context_recall(llm_wrapper):
    context_recall = LLMContextRecall(llm=llm_wrapper)
    user_input = "How many articles are there in the selenium webdriver python course?"
    responseDict = requests.post(str(os.getenv("URL")),
                                 json={"question": user_input,
                                       "chat_history": []
                                       }
                                 ).json()
    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=[
            responseDict["retrieved_docs"][0]["page_content"],
            responseDict["retrieved_docs"][1]["page_content"],
            responseDict["retrieved_docs"][2]["page_content"],
            responseDict["retrieved_docs"][3]["page_content"]
        ],
        reference="23"
    )
    score = await context_recall.single_turn_ascore(sample)
    print(score)
    assert score >= 0.7