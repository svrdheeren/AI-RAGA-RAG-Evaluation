import pytest
from pandas.core import sample
from ragas import SingleTurnSample
from ragas.metrics._domain_specific_rubrics import RubricsScore

from conftest import llm_wrapper


@pytest.mark.asyncio
async def test_rubrics_score(llm_wrapper,getData):
    rubrics = {
        "score1_description": "The response is incorrect, irrelevant, or does not align with the ground truth.",
        "score2_description": "The response is partially matches with the ground truth but include significant errors, omissions, or irrelevant information.",
        "score3_description": "The response is generally aligns with the ground truth but may lack detail, clarity, or have minor inaccuracies.",
        "score4_description": "The response is mostly accurate and aligns well with the ground truth, with only minor issues or missing details",
        "score5_description": "The response is fully accurate, aligns completely with the ground truth, and is clear and detailed."
    }
    rubrics_Score = RubricsScore(rubrics=rubrics, llm=llm_wrapper)
    score = await rubrics_Score.single_turn_ascore(getData)
    print(score)

@pytest.fixture
def getData():
    sample = SingleTurnSample(
        user_input= "Where is the Eiffel Tower located?",
        #response= "The Eiffel Tower is located in Europe and it is part of France",
        response="The Eiffel Tower is located in Paris",
        reference= "The Eiffel Tower is located in Paris"
    )
    return sample