# 규정 RAG 챗봇

한국벤처투자 내부 규정에 관한 질문을 받으면 관련 조문을 검색하고, 답변의 근거가 되는 조항을 함께 제시합니다. 예를 들어 “육아휴직 기간이 근속연수에 포함되나요?”라고 물으면 휴직과 근속기간 산정에 관한 규정을 찾아 적용 조건과 예외를 확인합니다.

[팀 프로젝트 Kivvi](https://github.com/9abin/rag-project/tree/4138189)에서 챗봇 모듈을 분리했습니다. 개정 영향 탐지와 그래프 평가는 이 저장소의 범위에서 제외했습니다.

## 최신 검색 설정과 답변 흐름

**0.9는 두 검색 순위를 합칠 때 벡터 검색에 주는 가중치입니다.** 표현이 달라도 뜻이 비슷한 조항을 우선 찾고, 규정명이나 조문 번호처럼 정확한 단어가 중요한 경우에는 BM25 검색 결과를 함께 반영합니다.

1. **항 단위 검색** — Qwen3-Embedding-4B로 질문과 의미가 가까운 항을 찾고, Kiwi로 형태소를 분석한 BM25 검색으로 질문의 단어와 일치하는 항을 찾습니다.
2. **순위 결합** — 가중 RRF로 두 순위를 합칩니다. 각 항의 점수는 `0.9 / (60 + 벡터 순위) + 0.1 / (60 + BM25 순위)`입니다. 순위는 1부터 시작하며 한쪽 결과에만 나온 항은 해당 검색의 점수만 받습니다.
3. **조별 후보 선정과 재정렬** — 같은 조의 여러 항이 후보 자리를 차지하지 않도록 조마다 결합 순위가 가장 높은 항 하나를 고릅니다. Qwen3-Reranker-4B가 최대 30개 대표 항을 질문과 대조해 다시 정렬합니다.
4. **근거 확장과 답변** — 상위 15개 후보에서 출발해 해당 조의 전체 내용과 필요한 인용 조항·별표를 모읍니다. 중복을 제거한 근거로 답변을 작성하고 인용과 모순 여부를 확인합니다. 따라서 최종 근거 수는 15개와 다를 수 있습니다.

> 위 내용은 최신 로컬 실험 구성입니다. GitHub의 [config.py](config.py) 기본값은 벡터 0.7, BM25 0.3, BGE 재정렬이며 조별 대표 항 선정을 기본으로 사용하지 않습니다. 아래 명령의 `--top 15`는 후보 수만 지정합니다. 가중치나 재정렬 모델은 바뀌지 않습니다.

## 실험 결과

### 검색 품질

검증 데이터에서 벡터와 BM25의 가중치를 0.1 간격으로 바꿔 11개 조합을 비교했습니다. Qwen 재정렬 후 상위 10개에서 찾은 정답 조문은 0.7/0.3에서 115개, **0.9/0.1에서 118개**, 벡터 단독에서 117개였습니다.

아래는 **0.9/0.1**로 고정한 뒤 재정렬 전후를 비교한 결과입니다. Recall@10은 전체 정답 조문 중 상위 10개에서 찾은 비율입니다. 한 질문에 정답 조문이 여러 개일 수 있습니다.

| 평가셋 | 문항 수 | 가중 RRF | Qwen 재정렬 후 |
|---|---:|---:|---:|
| 검증 | 93 | 108/130 (83.1%) | 118/130 (90.8%) |
| 테스트 | 52 | 73/82 (89.0%) | 76/82 (92.7%) |

### 답변 품질

답변에 사용할 후보 수는 검증 세트의 Answer Correctness로 선택했습니다. 상위 5개에서 0.837, 10개에서 0.842, **15개에서 0.877**이었습니다. 테스트에서는 10개가 0.842로 가장 높았지만 검증 단계에서 선택한 15개를 유지했습니다.

| 후보 15개 기준 | 답변 정확성 | 질문 관련성 | 근거 충실도 | Context Recall |
|---|---:|---:|---:|---:|
| 검증 | 0.877 | 0.778 | 0.926 | 0.932 |
| 테스트 | 0.829 | 0.776 | 0.918 | 0.965 |

GPT-6 Luna로 답변을 생성하고 Claude Haiku 5.5로 답변 정확성과 질문 관련성을 채점했습니다. 한국어 RAGAS로 답변의 주장이 검색 근거로 뒷받침되는 정도(Faithfulness)와 참조 답변에 필요한 정보가 근거에 포함된 정도(Context Recall)를 평가했습니다. 세부 결과와 비용은 로컬 `outputs/latest/README.md`에 기록하며 `outputs/`는 Git에서 제외합니다.

## 저장된 검색 순위 평가

Python 3.12에서 이 저장소의 루트로 이동한 뒤 실행합니다. [평가 데이터 저장소](https://github.com/shhan0101/regulation-chatbot-eval)에 접근 권한이 필요합니다. 이미 복제했다면 첫 명령을 건너뛰세요. 다른 위치에 저장했다면 `--data`로 경로를 지정합니다.

```powershell
git clone https://github.com/shhan0101/regulation-chatbot-eval.git ../regulation-chatbot-eval
python chatbot.py retrieval --split validation
python chatbot.py retrieval --split test
```

`retrieval`은 Python 표준 라이브러리로 저장된 상위 30개 순위를 다시 채점합니다. MRR은 각 문항에서 처음 찾은 정답 순위의 역수를 평균한 값입니다. 이 명령은 DB 검색을 새로 실행하지 않으므로 검색 가중치를 바꿔도 저장된 순위는 그대로입니다.

## 저장된 근거로 답변 생성과 RAGAS 평가

`OPENAI_API_KEY`를 환경 변수로 설정합니다. `generate`와 `ragas`는 질문, 근거 또는 답변을 OpenAI API로 전송하며 비용이 발생합니다. 먼저 검증 문항 2개로 확인할 수 있습니다.

```powershell
python -m pip install -r requirements.txt
python chatbot.py generate --split validation --limit 2 --top 15
python chatbot.py ragas --split validation --limit 2 --top 15
python chatbot.py generate --split test --top 15
python chatbot.py ragas --split test --top 15
```

`generate`는 질문과 저장된 상위 근거만 답변 모델에 전달합니다. 정답과 참조 답변은 전달하지 않습니다. `ragas`는 생성된 답변의 Faithfulness와 Answer Relevancy를 평가합니다. 이 두 명령은 위 실험의 실시간 인용 확장과 네 가지 지표 평가를 모두 재현하지는 않습니다.

GitHub의 [chatbot.py](chatbot.py)에서 기본 근거 수는 5개이고, 별도 설정이 없으면 답변과 평가 모델은 모두 `gpt-4o-mini`입니다. 평가용 임베딩은 `text-embedding-3-small`입니다. 답변 모델은 `--model`, 평가 모델은 `--judge`로 변경합니다. 두 명령에 같은 `--model`, `--top`, `--run`을 지정하세요. 결과는 `outputs/`에 저장되며 같은 설정으로 재실행하면 완료된 항목을 재사용합니다. 프롬프트를 바꿨다면 `--run v2`처럼 새 이름을 지정하세요.

## 실제 DB에 연결하는 챗봇

규정 데이터가 적재된 PostgreSQL·pgvector와 색인에 사용한 것과 동일한 Ollama 임베딩 모델이 필요합니다. [config.py](config.py)를 참고해 `PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USER`, `PG_PASSWORD`와 답변 API 키를 설정하세요. DB와 모델 파일은 저장소에 포함하지 않습니다.

```powershell
python -m pip install -r requirements-live.txt
python chatbot.py ask --question "육아휴직 기간이 근속연수에 포함되나요?" --top 15
```

`ask`는 `Assistant.ask`를 호출해 DB 검색부터 인용 확장과 답변 검증까지 실행합니다.

### 최신 로컬 작업본 전용 설정

로컬 작업본에서는 `RERANK_PATH`에 Qwen 모델 폴더를 지정할 수 있습니다. BGE를 사용하려면 `RERANK_MODEL`을 `BAAI/bge-reranker-v2-m3`로 설정하고 `RERANK_PATH`를 해제합니다. 로컬 답변 모델의 기본값은 `gpt-6-luna`입니다.

로컬의 `python chatbot.py chat`은 최근 질문 3개를 프로세스 메모리에 유지하고 후속 질문에 필요한 맥락을 보충해 다시 검색합니다. 스트리밍 초안과 검증 후 최종 답변을 구분해 표시합니다. `/reset`으로 기록을 지우고 `/exit`로 종료합니다.
