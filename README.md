# 규정 RAG 챗봇

기존 팀 프로젝트 9abin/rag-project의 4138189에서 챗봇에 필요한 모듈을 분리했다. 개정 영향 탐지와 그래프 평가는 포함하지 않는다.

## 검색 평가
Python 3.12에서 두 비공개 저장소를 같은 상위 폴더에 둔다. 다른 위치에 있다면 --data 경로를 지정한다. 아래 명령은 이 저장소 루트에서 실행한다.

```powershell
git clone https://github.com/shhan0101/regulation-chatbot-eval.git ../regulation-chatbot-eval
python chatbot.py retrieval --split validation
python chatbot.py retrieval --split test
```

표준 라이브러리만으로 저장된 상위 30개 순위를 다시 채점한다. 전체 Recall은 모든 정답 근거 중 상위 k개에서 찾은 비율이다. MRR은 첫 정답 순위 역수의 문항 평균이다. 검색을 새로 돌리지는 않는다.

## 답변 생성과 RAGAS
```powershell
python -m pip install -r requirements.txt
python chatbot.py generate --split validation --limit 2
python chatbot.py ragas --split validation --limit 2
python chatbot.py generate --split test
python chatbot.py ragas --split test
```

OPENAI_API_KEY를 환경 변수로 설정한다. generate와 ragas는 질문, 검색 근거 또는 답변을 OpenAI API로 전송하며 비용이 발생한다. 기본 답변과 평가 모델은 gpt-4o-mini다. --model 및 --judge로 변경할 수 있다. 평가용 임베딩은 text-embedding-3-small이다. 답변 모델에는 질문과 검색 상위 5개만 전달한다. 정답과 reference는 보내지 않는다. --top으로 근거 수를 바꾼다. generate와 ragas에 같은 --model, --top, --run을 지정한다. 프롬프트를 바꾸면 --run v2처럼 새 이름을 사용한다.

outputs 아래에 문항별 답변, 근거, 인용 경고와 평가 결과를 저장한다. 같은 설정으로 재실행하면 완료된 항목을 재사용한다. Faithfulness는 검색 근거에 의한 답변 뒷받침 정도를, Answer Relevancy는 질문 관련성을 평가한다. 정답 자체와의 일치 여부는 별도 검토한다. 생성 응답은 원래 Generator.answer의 모순 재검사까지 포함한다.

## 실제 DB에 연결하는 챗봇
```powershell
python -m pip install -r requirements-live.txt
python chatbot.py ask --question "육아휴직 기간이 근속연수에 포함되나요?"
```

이 경로는 기존 Assistant.ask를 호출한다. 기존 규정 데이터가 적재된 PostgreSQL·pgvector, PG_HOST, PG_PORT, PG_DATABASE, PG_USER, PG_PASSWORD, 로컬 Ollama 임베딩 모델과 답변 API 키가 필요하다. 설정은 config.py에 있다. DB와 모델 파일은 저장소에 없다. DB 기반 검색·인용 확장·검증과 고정 순위 기반 답변 평가의 결과는 구분한다.
