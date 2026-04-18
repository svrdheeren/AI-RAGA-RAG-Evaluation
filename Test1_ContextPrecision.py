import os
import pytest
import requests
import dotenv

from langchain_community.chat_models import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics._context_precision import LLMContextPrecisionWithoutReference

#user_input -> Query
#response -> response from LLM
#reference -> Ground Truth (Expected output)
#retrieved context -> Top k retrieved docs
@pytest.mark.asyncio
async def test_context_precision(llm_wrapper):
    dotenv.load_dotenv()
    context_precision = LLMContextPrecisionWithoutReference(llm=llm_wrapper)
    user_input = "How many articles are there in the selenium webdriver python course?"
    responseDict = requests.post(str(os.getenv("URL")),
            json={"question": user_input,
                "chat_history": []
                }
            ).json()

    sample = SingleTurnSample(
        user_input=user_input,
        response=responseDict["answer"],
        retrieved_contexts=[
            responseDict["retrieved_docs"][0]["page_content"],
            responseDict["retrieved_docs"][1]["page_content"],
            responseDict["retrieved_docs"][2]["page_content"],
            responseDict["retrieved_docs"][3]["page_content"]
        ]
    )
    score = await context_precision.single_turn_ascore(sample)
    print(f"score: {score}")

    #sample = SingleTurnSample(
    #    user_input="How many articles are there in the selenium webdriver python course?",
    #    response="There are 23 articles in the course",
    #    retrieved_contexts=[
    #        "selenium reference, There are 23 articles in the course",
    #        "selenium python reference, There are 23 articles in the course"
    #    ]
    #)