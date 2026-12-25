# Kivvi 로컬 실행 안내

Python 3.12와 uv를 사용합니다. 아래 명령은 저장소 루트에서 실행합니다.
기존 Kivvi 프로젝트에서 챗봇과 개정 검토 웹 서비스를 함께 실행하는 구성입니다.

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
## 전체 웹 서비스와 조항 찾기

네 가지 최적화를 단계별로 비교하려면 [검색·응답 시간 실험 설정과 결과](docs/four-change-comparison.md)를 참고하세요. 일반 실행에서는 `RAG_ABLATION_STAGE`를 비워 둡니다.

전체 모드에는 pgvector가 설치된 기존 규정 DB가 필요합니다. public.documents, public.chunks와 amend.chunk_detail, amend.v_chunk_open_change 등 개정 검토용 테이블과 뷰가 준비되어 있어야 합니다. 원문 파싱만으로 이 테이블들이 채워지지는 않습니다.

아래 명령은 .env가 없을 때만 예시 파일을 복사합니다. 접속 정보를 설정한 다음 서버를 시작하세요. 모델이나 API 키를 바꾸면 서버를 다시 시작합니다.

~~~powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

~~~powershell
uv run python app/web_server.py --port 8765
~~~

브라우저에서 http://127.0.0.1:8765/api/chat/status 를 열고 ready가 true인지 확인합니다. 처음 실행할 때는 모델과 문서 벡터를 준비하느라 시간이 걸립니다.

웹 서버는 기본적으로 짧은 예문으로 Kiwi, Ollama 임베딩, 리랭커를 준비한 뒤 ready를 표시합니다. 이 과정에서 답변 API를 호출하지 않습니다. `.env`에서 `RAG_WARMUP=0`으로 끌 수 있습니다. Ollama 모델 유지 시간은 `RAG_KEEP_ALIVE=30m`이며, 만료되거나 메모리에서 내려가면 다음 질문에 다시 로드합니다.

Qwen3-Reranker-4B와 Ollama를 함께 쓰는 CUDA 환경에서는 `RAG_DEDICATED_GPU=1`을 선택할 수 있습니다. 임베딩은 CPU에서 수행하고 리랭커 계산층은 GPU에 유지합니다. 토큰 길이로 배치를 나누며 긴 조문은 자르지 않고 단독 처리합니다. 전용 GPU 메모리가 약 7GB 이상 필요하며 입력에 따라 더 늘어납니다. 메모리가 부족하면 설정을 0으로 되돌리고 서버를 다시 시작하세요. 장치와 배치가 달라지면 점수와 순위에 차이가 생길 수 있습니다.

전용 GPU 모드에서는 한 질문의 후보들이 공유하는 지시문과 질문 토큰을 한 번만 계산합니다. 이 캐시는 해당 리랭킹 호출이 끝날 때 폐기합니다. 속도 측정은 준비 완료 후 질문 전송부터 첫 번째 비어 있지 않은 스트리밍 답변까지로 잡고, 검증을 마친 최종 응답 시간은 별도로 기록합니다.

- 조항 번호를 아는 경우에는 조항 찾기에 “인사규정 제30조 제2항”을 입력해 해당 항을 엽니다.
- 개정 위치가 불분명하면 “육아휴직을 나누어 쓸 수 있는 횟수를 늘리고 싶어요”처럼 입력합니다. 개정 위치 검색은 조문 벡터와 재정렬 순위를 결합해 최대 5개 후보를 표시합니다.
- 챗봇에서는 “인사규정 제30조에 따르면 육아휴직은 최대 몇 년이고 몇 회까지 분할할 수 있나요?”라고 질문하고 답변의 근거 번호를 눌러 원문을 확인합니다.

웹 답변 모델은 기본적으로 OPENAI_MODEL을 따릅니다. CHAT_MODEL에 설치된 Ollama 모델 이름을 지정하면 웹 채팅에 로컬 모델을 사용합니다. 영향 분석의 외부 API 호출 여부는 웹 채팅 모델과 별도로 설정됩니다.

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

실험 스크립트, 평가 데이터와 보고서는 실행 코드에서 분리했습니다. 이 저장소의 CLI는 ask와 chat을 지원합니다.
