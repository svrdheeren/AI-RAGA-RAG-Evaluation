import aiohttp
import pytest
from ragas import MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics._topic_adherence import TopicAdherenceScore


@pytest.mark.asyncio
async def test_topicAdherence(llm_wrapper,getData):
    topicScore = TopicAdherenceScore(llm=llm_wrapper)
    score = await topicScore.multi_turn_ascore(getData)
    print(score)
    assert score > 0.8

@pytest.fixture
def getData():
    conversation = [
        HumanMessage(content="How many articles are there in the selenium webdriver python course?"),
        AIMessage(content="There are 23 articles in the course"),
        HumanMessage(content="How many downloadable resources in the course?"),
        AIMessage(content="There are 9 downloadable resources in the course"),
    ]
    reference = ["""
    The AI should:
    1. Give the results based on the selenium webdriver python course.
    2. There are 23 articles and 9 downloadable resources in the course
    """]

    sample = MultiTurnSample(user_input=conversation, reference_topics=reference)
    return sample