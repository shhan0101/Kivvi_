"""개정 대상 검색에 필요한 규정 관계표를 만든다."""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regcheck import runinfo  # noqa: E402
from regcheck.relations import from_edges, save  # noqa: E402

OUT = ROOT / "out" / "relations"


def main() -> None:
    regs = {r["reg_id"]: r for r in (json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "out" / "parsed").glob("[0-9]*.json"))}
    edges = [json.loads(l) for l in (ROOT / "out" / "edges" / "edges_all.jsonl").read_text(encoding="utf-8").splitlines()]
    run = runinfo.start("relations", [ROOT / "out/edges/edges_all.jsonl", ROOT / "out/parsed"])
    rels = from_edges(edges, regs)
    for r in rels:
        r.run = run["run_id"]
    save(rels, OUT)
    c = collections.Counter((r.kind, r.confidence, r.verification) for r in rels)
    for k, v in sorted(c.items()):
        print("\t".join(k), v, sep="\t")
    runinfo.finish(run, [OUT / "relations.jsonl"], {"관계": len(rels)})
    print(f"관계 {len(rels)}개 → {OUT / 'relations.jsonl'}  (실행 {run['run_id']})")


if __name__ == "__main__":
    main()
