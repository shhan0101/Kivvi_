"""Run the standalone chatbot or evaluate frozen retrieval without the production DB."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_DATA = BASE.parent / "regulation-chatbot-eval"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dataset(root, split):
    rows = [json.loads(line) for line in (root / "data" / (split+".jsonl")).read_text(encoding="utf-8-sig").splitlines() if line]
    orders = read(root / "rankings" / (split+".json"))
    contexts = read(root / "contexts.json")
    if len(rows) != len(orders) or {r["id"] for r in rows} != set(orders):
        raise ValueError("Question IDs and rankings disagree")
    for row in rows:
        ranking = orders[row["id"]]
        if len(ranking) != 30 or len({n for n,c in ranking}) != 30 or not row["gold"]:
            raise ValueError(row["id"])
        if not all(contexts[c]["body"] for n,c in ranking):
            raise ValueError("Empty source")
    return rows, orders, contexts


def retrieval(rows, orders):
    total = sum(len(set(r["gold"])) for r in rows)
    result = dict(questions=len(rows), gold=total)
    for k in (1,3,5,10,20,30):
        ranks = [[j for j,(node,_) in enumerate(orders[r["id"]][:k],1) if node in r["gold"]] for r in rows]
        result[f"Recall@{k}"] = sum(map(len,ranks))/total
        result[f"MRR@{k}"] = sum(1/a[0] for a in ranks if a)/len(rows)
    return result


def evaluators(model):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    from ragas.embeddings.base import embedding_factory
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy
    client = AsyncOpenAI(timeout=120, max_retries=2)
    judge = llm_factory(model, client=client)
    embed = embedding_factory("openai", model="text-embedding-3-small", client=client)
    return {"faithfulness": Faithfulness(llm=judge),
            "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embed)}


async def assess(metrics, item):
    scores = {}
    for name, metric in metrics.items():
        kwargs = dict(user_input=item["user_input"], response=item["response"])
        if name == "faithfulness":
            kwargs["retrieved_contexts"] = item["retrieved_contexts"]
        value = float((await metric.ascore(**kwargs)).value)
        if not math.isfinite(value):
            raise ValueError(f"Undefined {name} for {item['id']}")
        scores[name] = value
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["retrieval","generate","ragas","ask"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=["validation","test"], default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL","gpt-4o-mini"))
    parser.add_argument("--judge", default="gpt-4o-mini")
    parser.add_argument("--top", type=int, choices=range(1,31), default=5)
    parser.add_argument("--run", default="default")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.action == "ask":
        if not args.question:
            parser.error("--question is required")
        os.environ["OPENAI_MODEL"] = args.model
        from src.answer.pipeline import Assistant
        bot = Assistant()
        try:
            print(bot.ask(args.question,k=args.top)["answer"])
        finally:
            bot.close()
        return
    rows, orders, docs = dataset(args.data,args.split)
    rows = rows[:args.limit]
    if args.action == "retrieval":
        print(json.dumps(retrieval(rows,orders),indent=2))
        return
    from src.answer.generate import Generator,format_context
    sig = hashlib.sha256(json.dumps([args.split,args.model,args.top,args.run,orders,docs],sort_keys=True).encode()).hexdigest()[:16]
    dest = BASE/"outputs"/args.split/sig
    dest.mkdir(parents=True,exist_ok=True)
    print(dest)
    generator = Generator(args.model) if args.action=="generate" else None
    loop = asyncio.new_event_loop() if not generator else None
    metrics = None
    report = []
    for row in rows:
        qid = row["id"]
        if not qid.isalnum():
            raise ValueError("Invalid question ID")
        path = dest/(qid+".json")
        entries = [docs[c] for n,c in orders[qid][:args.top]]
        if generator and not path.exists():
            answer = generator.answer(row["question"],entries)
            text = answer["answer"].strip()
            if not text:
                raise ValueError(qid)
            contexts = [format_context([e]).replace("[1]",f"[{i}]",1) for i,e in enumerate(entries,1)]
            item = dict(id=qid,user_input=row["question"],response=text,retrieved_contexts=contexts,
                        model=args.model,warnings=answer["warnings"],cited=answer["cited"])
            path.write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding="utf8")
        if not path.exists():
            raise SystemExit(f"Run generate first for {qid} with the same settings")
        item = read(path)
        if item["user_input"] != row["question"] or not item["response"]:
            raise ValueError("Stale answer. Change --run")
        if not generator:
            key = hashlib.sha256((args.judge+path.read_text(encoding="utf8")).encode()).hexdigest()[:16]
            f = dest/(qid+"."+key+".scores.json")
            if not f.exists():
                metrics = metrics or evaluators(args.judge)
                scores = loop.run_until_complete(assess(metrics,item))
                f.write_text(json.dumps(scores),encoding="utf8")
            report.append(dict(id=qid,**read(f)))
        print(qid,flush=True)
    if report:
        result = dict(judge=args.judge, count=len(report), scores=report,
                      mean={m:sum(x[m] for x in report)/len(report) for m in ("faithfulness","answer_relevancy")})
        print(result["mean"])
        (dest/f"summary-{key}-{len(report)}.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()

