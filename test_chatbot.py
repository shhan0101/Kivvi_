import unittest
from types import SimpleNamespace
from chatbot import assess,retrieval

class Metrics(unittest.TestCase):
    def test_missing(self):
        rows=[dict(id="a",gold=["A","B"]),dict(id="b",gold=["C"])]
        scores=retrieval(rows,{"a":[("X",0),("A",1)],"b":[]})
        self.assertAlmostEqual(scores["Recall@5"],1/3)
        self.assertEqual(scores["MRR@5"],0.25)

    def test_inputs(self):
        class Stub:
            async def ascore(self, **kwargs):
                return SimpleNamespace(value=float(len(kwargs)))
        item=dict(id="x",user_input="q",response="a",retrieved_contexts=["c"],gold=["never"])
        task=assess({"faithfulness":Stub(),"answer_relevancy":Stub()},item)
        with self.assertRaises(StopIteration) as result:
            task.send(None)
        self.assertEqual(result.exception.value,{"faithfulness":3,"answer_relevancy":2})
