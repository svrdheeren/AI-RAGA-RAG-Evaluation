import pytest
from ragas import SingleTurnSample
from ragas.metrics.collections import Faithfulness
from utils import load_test_data, get_llm_response


#@pytest.mark.parametrize("getData",
#                         load_test_data(
#                             "C:\\Users\\dheer\\OneDrive\\Desktop\\Learning\\AITesting\\LLMEvaluation\\testdata\\Test4_Faithfulness.json")
#                        , indirect=True)
@pytest.mark.asyncio
async def test_faithfulness(llm_fact):
    test_data = load_test_data("Test4_Faithfulness.json")
    responseDict = get_llm_response(test_data[0])
    faithful = Faithfulness(llm=llm_fact,name="faithfulness")
    score = await faithful.ascore(
        user_input=test_data[0]["question"],
        response=responseDict["answer"],
        retrieved_contexts=[ doc["page_content"] for doc in responseDict.get("retrieved_docs")
        ])
    print(score)
    assert score > 0.8


@pytest.fixture
def getData(request):
    test_data = request.param
    responseDict=get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response=responseDict["answer"],
        retrieved_contexts=[
            responseDict["retrieved_docs"][0]["page_content"]
        ]
    )
    return sample
