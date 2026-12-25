# Kivvi 로컬 실행 안내

Python 3.12와 uv를 사용합니다. 아래 명령은 저장소 루트에서 실행합니다.
원본 프로젝트의 README와 이미지는 그대로 유지했습니다. 이 브랜치에서 사용할 명령은 아래와 같습니다.

## 규정 탐색과 그래프

한국벤처투자_내부규정 폴더를 루트에 둡니다. 로컬 정리본에는 규정 90건을 복사해 두었으며 원문과 생성 결과는 Git에서 제외합니다.

~~~powershell
uv sync --locked
uv run python scripts/parse_regs.py --all
uv run python scripts/extract_edges.py --all
uv run python scripts/build_relations.py
uv run python scripts/build_kg.py
uv run python app/web_server.py --review-only
~~~

브라우저에서 http://127.0.0.1:8765/ 를 엽니다. 규정 탐색과 편집 화면은 DB 없이 확인할 수 있습니다.
영향 분석의 하이브리드 검색에는 Ollama와 qwen3-embedding:4b-q8_0 모델이 필요합니다. 그래프 생성 후 아래 명령으로 조문과 별표를 색인합니다.

~~~powershell
uv run python scripts/build_vectors_ollama.py --from-parsed
uv run python scripts/build_ext_emb.py --model q4b
~~~

로컬 판단 모델은 IMPACT_DECIDE_PYTHON과 IMPACT_DECIDE_MODEL로 지정합니다. 설정하지 않으면 판단 모델 필터를 건너뜁니다.
전체 웹 서비스에는 기존 규정 DB와 연결 설정이 필요합니다. 준비가 끝나면 --review-only 없이 서버를 시작합니다.

## 챗봇

.env.example을 .env로 복사해 기존 PostgreSQL·pgvector 접속 정보와 모델을 설정합니다. Qwen 리랭커를 로컬에서 읽으려면 RERANK_PATH를 지정합니다.
사용 가능한 답변 모델을 OPENAI_MODEL에 지정하세요. API 모델을 사용하면 질문과 검색 근거가 전송되며 요금이 발생할 수 있습니다.

~~~powershell
uv run python chatbot.py ask --question "육아휴직 기간이 근속연수에 포함되나요?"
uv run python chatbot.py chat
~~~

chat은 최근 질문 세 개를 사용합니다. /reset으로 초기화하고 /exit로 종료합니다.
src/search는 벡터 0.9와 BM25 0.1로 순위를 합칩니다. 조별 대표 항 최대 30개를 Qwen3-Reranker-4B로 다시 정렬한 뒤 상위 15개에서 근거를 확장합니다.
src/answer는 답변과 인용을 검증합니다. src/regcheck는 규정 그래프와 개정 영향 분석을 담당합니다.

## 전처리와 테스트

~~~powershell
uv run python run.py
uv run python -m pytest -q
~~~

run.py는 검색용 청크를 out/chunks.jsonl에 만듭니다. DB 적재는 별도입니다. 청크를 만들기 전에는 동의어 원문 검증 한 건을 건너뜁니다.
현재 원문에서 보정 T041과 T048의 치환 전 문구가 발견되지 않았습니다. 원문과 수동 보정값은 유지했습니다.

실험 스크립트, 평가 데이터와 보고서는 기존 작업 폴더에 보존했습니다. retrieval, generate, ragas 명령은 기존 regulation-chatbot 폴더에서 사용합니다.
