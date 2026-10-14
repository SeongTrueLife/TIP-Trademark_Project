<p align="center">
  <img src="assets/logo.png" alt="TIP Logo" width="200" />
</p>

<h1 align="center">TIP - Trademark Infringement Protector</h1>

<p align="center">
  <strong>실시간 상표 데이터 수집부터 법리리 기반 침해 분석까지 E2E 자동 모니터링 AI 시스템</strong>
</p>

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [LangGraph 워크플로우](#2-langgraph-워크플로우)
3. [핵심 기능 상세](#3-핵심-기능-상세)
4. [기술 스택 및 핵심 구현 (Portfolio)](#4-기술-스택-및-핵심-구현-portfolio)
5. [LLM 역할 및 모델 구성](#5-llm-역할-및-모델-구성)
6. [프로젝트 구조](#6-프로젝트-구조)
7. [인프라 및 배포](#7-인프라-및-배포)
8. [환경 설정](#8-환경-설정)
9. [실행 방법](#9-실행-방법)
10. [성과](#10-성과)

---

## 1. 프로젝트 개요

국내 상표 등록 건수는 매년 약 25만 건 이상이며, 온라인 마켓플레이스에서의 **상표권 침해 사례는 지속적으로 증가**하고 있습니다. 

기존의 상표권 침해 감시는 변리사가 수작업으로 유사 상표를 검색하고, 판례를 조사하며, 보고서를 작성하는 방식에 의존해 왔습니다.

이 과정에는 다음과 같은 문제가 존재합니다:

| 문제 | 설명 |
|---|---|
| **시간 비용** | 1건의 침해 분석 보고서 작성에 전문가 기준 평균 2~3시간 소요 |
| **확장성 한계** | 수천 개의 보호 상표 × 수만 개의 수집 상표 조합을 사람이 모두 검토하기 불가능 |
| **일관성 부재** | 담당자에 따라 유사도 판단 기준이 상이하여 분석 품질 편차 발생 |
| **실시간 대응 불가** | 신규 등록·출원 상표를 실시간으로 모니터링하기 어려움 |

**TIP**은 실시간 커머스 데이터를 자동으로 수집 및 벡터화하는 **Data Collection Pipeline**과, 상표의 **외관(Visual)·호칭(Phonetic)·관념(Conceptual)** 3가지 관점의 AI 앙상블 유사도 분석 후 **Corrective RAG**로 최종 침해 분석 보고서를 자동 검증, 발송하는 **Backend Inference Engine**으로 구성된 **End-to-End 자동화 시스템**입니다.

### 프로젝트는 20일간 진행되었으며, 총 6명의 팀원이 아래와 같이 역할을 담당하였습니다.

| 이름 | 담당 역할 |
|---|---|
| **성창훈(본인)** | **프로젝트 매니저(PM), YOLO+SAM 객체 인식 모델링, 법리 기반 다중 가중치 앙상블 알고리즘 설계 및 최적화** |
| 배*현 | Corrective RAG 구축, jina-embedding-v3 파인튜닝, Qwen2.5-7B 파인튜닝, DB 설계 및 구축, 배포 |
| 임*영 | 시각 유사 모델 개발, 관념 유사 모델 개발 |
| 정*희 | 호칭 유사 모델 개발 |
| 정*령 | 판례 PDF 데이터 전처리 (OCR) 및 시맨틱 청킹 전략 개발 |
| 이*엽 | 비동기 데이터 수집 파이프라인 구축 및 배포 |

---

## 2. LangGraph 워크플로우

- [목차로 돌아가기](#목차)

수집 파이프라인에서 적재된 수만 개의 모니터링 상표들은 보호 상표와의 1:1 쌍으로 구성되어 결합된 후 아래와 같은 LangGraph 기반 워크플로우를 타게 됩니다.

복잡한 로직 끝에 변리사가 최종적으로 확인하는 결과는 이메일로 전송된 보고서 1장 뿐이기에, 출력된 판례 정보 및 생성된 보고서의 품질이 무엇보다 중요하다고 판단하여 **검증 루프가 포함된 Corrective RAG** 시스템을 구축하였습니다.

<p align="center">
  <img src="assets/rag.PNG" alt="TIP workflow"/>
</p>

### 워크플로우 단계별 설명

| 단계 | 노드 | 처리 내용 | 사용 모델 / 도구 |
|:---:|---|---|---|
| 0 | **prev** | 임베딩된 보호 상표명과 수집 상표명의 코사인 유사도 연산으로 1차 필터링 | jina-embedding-v3 | 
| 1 | **start** | 3개 유사도 분석을 병렬 실행 (Visual, Phonetic, Conceptual) | - | 
| 2 | **visual_similarity** | 상표 이미지 128차원 벡터 간 코사인 유사도 산출 | NumPy |
| 3 | **phonetic_similarity** | 음역 변환 → 자모 분해 → JaroWinkler + Partial Ratio 동적 조합 점수 | GPT-5.1-chat, MeCab-ko, g2pk, jamo, rapidfuzz |
| 4 | **conceptual_similarity** | 이미지 캡셔닝 → 텍스트 임베딩 → 코사인 유사도 산출 | GPT-5.1-chat (Vision), text-embedding-3-large |
| 5 | **ensemble_model** | S-Curve 선형 보정 → 식별력 산출 → 동적 가중치 융합 → 위험도 책정 | GPT-5.1-chat, 파이썬 기반 통계 산출 로직 |
| 6 | **save_risk** | 위험군으로 판정된 Target 상표 데이터를 DB에 저장 | PostgreSQL |
| 7 | **generate_query** | 앙상블 분석 결과를 바탕으로 판례 검색을 위한 자연어 쿼리 생성 | GPT-4o |
| 8 | **retrieve_precedents** | HML 판정 패턴 매칭을 적용하여 유사 판례 벡터 검색 | pgvector |
| 9 | **grade_precedents** | 검색된 판례의 법리적 적합성 검증 (Structured Output) | GPT-5.1-chat |
| 10 | **web_search** | 적합 판례 부족 시, 법령정보센터 Open API로 외부 판례 보충 검색 | 법령정보센터 API |
| 11 | **generate_report** | 유사도 분석 결과 + 검색 판례를 종합한 침해 분석 보고서 생성 | Qwen-2.5-7B (vLLM) |
| 12 | **evaluate_report** | 최종 보고서 품질 평가 (Evaluation) 및 승인/재생성 결정 루프 | GPT-5.1-chat |

### Self-Correction 루프 (Corrective RAG)

워크플로우 내부에는 전체 파이프라인의 환각(Hallucination) 방지와 출력 품질 보장을 위해 **3단계의 자기 교정 루프**가 설계되어 있습니다:

| 루프 | 트리거 조건 | 최대 횟수 | 동작 |
|---|---|:---:|---|
| **Query Rewrite** | 판례 검증(노드 9) 결과 `rewrite` 플래그 발생 | 3회 | 검증 피드백을 기반으로 검색 쿼리를 재생성하여 재검색 유도 |
| **Web Search Fallback** | 판례 검증 결과 `web_search` 플래그 발생 (내부 DB 부족 시) | 3회 | 법령정보센터 API를 직접 호출하여 외부 법률 정보망 데이터로 보충 |
| **Report Regeneration** | 보고서 평가(노드 12) 점수 **70점** 미만 | 3회 | 평가된 감점 피드백을 프롬프트에 동적 반영하여 보고서 내용 재생성 |

---

## 3. 핵심 기능 상세

- [목차로 돌아가기](#목차)

### 0. 실시간 데이터 수집 및 멀티모달 자산 적재 (Data Pipeline)
네이버 API를 통해 수집된 커머스 데이터는 즉시 3-Thread(조회-처리-적재) 기반의 독립 비동기 스트리밍(Queue) 파이프라인을 탑승하여 병목 없이 처리됩니다.
- **비전 임베딩**: YOLOv11 & SAM을 통한 상표 객체 정밀 추출(Crop) + ResNet50으로 시각적 128차원 벡터 역산출 완료.
- **텍스트 임베딩**: PaddleOCR & Jina Embeddings v3로 상표명 고차원 의미 벡터 변환.
- **Batch DB 적재**: 튜닝된 데이터를 pgvector DB에 고속 Upsert 및 중복 방지.

### 1. 3-Track 멀티모달 유사도 분석 (병렬 실행 추론)
수집된 벡터들을 토대로, 각기 다른 3개의 특징점을 모방한 모델들이 동시에 병렬 추론을 시작합니다.
```
보호 상표 vs 수집 상표
    ├── 외관(Visual)   : 이미지 벡터 코사인 유사도
    ├── 호칭(Phonetic) : 한국어 음운 특성 반영 3-Tier Decision Logic
    └── 관념(Conceptual): GPT Vision 캡셔닝 → 임베딩 → 코사인 유사도
```

**외관 유사도**: DB에 사전 저장된 이미지 임베딩(ResNet) 벡터 간 코사인 유사도를 산출합니다.

**호칭 유사도**: GPT-5.1-chat으로 외래어/영문 상표명을 한국어 음역으로 변환 후, `MeCab-ko` + `g2pk`로 표준 발음을 생성합니다. 이후 자모 분해 → 한국어 음운 특성 반영 커스텀 자모 스코어링, JaroWinkler, Partial Ratio를 **단어 길이에 따라 동적 가중 조합**하는 3-Tier Decision Logic을 적용합니다.

**관념 유사도**: GPT-5.1-chat의 Vision 기능으로 양쪽 상표 이미지를 캡셔닝하고, `text-embedding-3-large`로 임베딩한 뒤 코사인 유사도를 산출합니다.

<!--
📸 이미지 삽입 권장 위치 #4: 3-Track 유사도 분석 예시
   - 실제 상표 이미지 쌍과 각 유사도 점수가 표시된 분석 결과 스크린샷
   - 예시: ![Scoring Example](docs/images/scoring-example.png)
-->

### 2. 앙상블 모델 (동적 가중치 + 위험도 분류)

3개 유사도 점수를 단순 평균하지 않고, 상표 고유 특성에 맞는 **동적 가중치**를 산출합니다:

1. **Piecewise Linear Calibration** — 각 유사도 점수를 구간별 선형 보간으로 보정
2. **거절 사유 검색** — pgvector에서 유사한 기존 심사 거절 사례를 조회하여 참고 자료로 활용
3. **GPT 기반 식별력 평가** — 상표의 시각·발음·관념 각 요소별 식별력 등급(1~5)을 평가하여 가중치로 변환
4. **위험도 결정 규칙**:
   - **Dominant Part Rule (요부 관찰)**: 식별력이 강하고 유사도가 높은 요소가 있으면 해당 점수를 최종 점수로 채택
   - **Overall Observation Rule (전체 관찰)**: 그 외 경우 가중 RMS(Root Mean Square)로 종합 점수 산출
5. **최종 위험도 분류**: H(≥0.70) / M(≥0.55) / L(≥0.40) / Safe(<0.40) 
(상세 하단 기술 포트폴리오 섹션 참조)

### 3. Corrective RAG 엔진 검증망
단순 Retrieval 추론이 아닌 **검증 $\rightarrow$ 자기 교정** 루프를 통해 판례의 품질을 보장합니다.

- **검색**: pgvector 벡터 DB에서 HML 패턴(위험도 패턴) 매칭을 적용한 유사 판례 검색
- **검증**: GPT-5.1-chat이 `JudgeDecision` Structured Output으로 적합성 판단
- **교정**: 부적합 시 쿼리 재생성(rewrite) 또는 법령정보센터 API 외부 검색(web_search)으로 보충

### 4. LLM 보고서 생성 및 자기 평가
- **생성**: Qwen-2.5-7B (Azure ML에서 vLLM으로 서빙)가 분석 결과와 판례를 종합하여 Markdown 형식 보고서 작성
- **평가**: GPT-5.1-chat이 `EvaluationResult` Structured Output으로 보고서 품질 점수(0~100) 및 피드백 생성
- **재생성**: 70점 미만 시 피드백을 반영하여 자동 재생성 (최대 3회)

### 5. 이메일 자동 발송
승인의 벽을 통과한 보고서는 타겟 상표권 단위로 묶여, 시각적인 이미지를 인라인으로 포함한 채 담당 변리사와 유관 부서에게 **HTML 이메일**로 자동 발송됩니다.

![Email Report-1](assets/email-report-1.PNG)
![Email Report-2](assets/email-report.PNG)

---

## 4. 기술 스택 및 핵심 구현 (Portfolio)

- [목차로 돌아가기](#목차)

| 분류 | 기술 | 용도 |
|---|---|---|
| **Data Collection** | YOLOv8/11, SAM 2.1, ResNet50, PaddleOCR | 상표 객체 추출 다중 딥러닝 망, 이미지 특징 벡터화, OCR |
| **Data Flow** | Python threading, asyncio, aiohttp | 비동기 I/O 최적화 멀티스레드 크롤링 파이프라인 구현 |
| **Orchestration** | LangGraph (StateGraph) | 워크플로우 상태 관리, 조건부 분기 라우팅, 병렬 추론 설계 |
| **LLM Inference** | Azure OpenAI (GPT-5.1, GPT-4o) | 판례 검증망, 보고서 채점 평가, 이미지 캡셔닝, 식별력 판단 |
| **LLM Serving** | vLLM on Azure ML | Qwen-2.5-7B 모델 오픈소스 서빙 엔진 탑재 (보고서 생성 최적화) |
| **Embedding** | jina-embedding-v3, text-embedding-3-large | 상표 텍스트 임베딩, 관념 유사도 탐색, 판례 시맨틱 검색 |
| **Database** | PostgreSQL + pgvector | 벡터 유사도 고속 탐색, 메타데이터 연산, 상표 및 판례 스키마 중앙보관 |
| **Korean NLP** | MeCab-ko, g2pk, jamo, rapidfuzz | 형태소 단위 분해, 한국어 독자적 발음 변환 시스템화 |
| **Infra & Cloud** | Azure ML Pipeline, Docker | 일일 크론(Cron) 배치 파이프라인 스케줄러, 컨테이너 리눅스 에코시스템 격리 구성 |

제가 프로젝트 매니저 및 인퍼런스 엔진 코어로서 직접 구현하고 트러블슈팅한 핵심 기술 구현 과정에 대해 설명드리겠습니다. 보다 자세한 트러블 슈팅 과정에 관한 사항항은 아래 노션 링크를 따라가면 보실 수 있습니다. 
(객체탐지 모델 : https://www.notion.so/1-2e613333b16b80099d3eec0f093e2dd3?source=copy_link)
(앙상블 모델 : https://www.notion.so/5-2ed13333b16b80f289c2c7acd3921d3c?source=copy_link)

### 1. 상표 객체 탐지(Crop) 파이프라인 고도화 (YOLOv11 + SAM)
**용도 : 실제 환경(간판, 의류 등)의 노이즈 이미지에서 상표만 정밀하게 누끼(Segmentation)를 따내 후속 AI 모델들의 인식률 파괴적 향상**

- **문제점 식별 및 한계 파악**:
  초기에는 'AI Hub 오프라인 상표 이미지 데이터' 19만 장을 이용해 YOLO 단독 모델을 학습했습니다. 하지만 정밀도(`mAP50`)가 `0.38`에 불과했습니다. 면밀히 원인 분석 결과, 원천 데이터셋의 Bounding Box가 상표의 **'도형' 부분에만 집중되어 있고 '문자' 영역에는 누락**되는 고질적 라벨링 결함이 있어, 문자 상표를 배경으로 오인하는 현상을 확인했습니다.

  <p align="center">
    <img src="assets/cat2_15034_result.jpg" alt="Bbox 누락 오류 예시" width="45%" />
    <img src="assets/manual_bbox_result_772.jpg" alt="Bbox 오류 예시 2" width="45%" />
  </p>
  <p align="center"><em>▲ 원본 데이터 라벨링 문제: 문자가 섞인 상표 영역에 대한 Bounding Box 누락</em></p>

- **의사결정 및 해결 과정**: 
  1. **아키텍처 스위칭 (YOLO + SAM)**: 라벨링 한계를 극복하기 위해 YOLOv11 모델로 개략적인 상표 위치(Bbox)만 1차 포착한 후, 이 Box 좌표를 프롬프트 삼아 파운데이션 모델인 **SAM(Segment Anything Model)**에 전달하여 정밀한 픽셀 단위 누끼를 따도록 파이프라인 매커니즘을 새롭게 설계했습니다.
  2. **우량 데이터셋 전격 교체**: 복잡한 환경 노이즈가 있고 문자와 도형 모두 완벽하게 BBox가 구축된 글로벌 상표 데이터셋 **LogoDet-3K (약 15만 장)**으로 튜닝 베이스 데이터를 전격 교체했습니다.

- **성능 최종 결과**:
  최종 100 Epoch 튜닝 시, 단일 클래스(상표) 객체에 대해 **`mAP50` 지표를 0.38 $\rightarrow$ 0.957로 무려 2.5배 이상 폭발적으로 끌어올렸으며**, 이질적인 한글 텍스트가 섞인 실전 상표 타겟팅에서도 놀라운 분할 안정성을 확보했습니다.

  <p align="center">
    <img src="assets/11_1.jpg" alt="3차 모델 테스트 결과" width="45%" />
    <img src="assets/results_4.png" alt="성능 향상 그래프" width="45%" />
  </p>
  <p align="center"><em>▲ 튜닝 모델의 실전 한글 상표 인식 테스트 (좌) / 최종 100 Epoch Loss 및 mAP 성능 우상향 결과 (우)</em></p>

### 2. 법리 기반 다중 가중치 앙상블 시스템 (Model 5) 설계
**용도 : 외관, 호칭, 관념 3개 모델의 독립적인 원시 점수(Raw Score)를 융합하여, 실제 상표법 판례 논리(식별력 유무, 요부 관찰)에 따른 최종 침해 확률 및 위험도 산출**

독립적인 3개 유사도 모델의 단순 산술 평균 계산이 가져오는 심각한 희석 오류(Dilution)를 타파하기 위해, 인간 심판관(변리사)의 논리적 사고 모형을 모방하여 **6-Node 기반 LangGraph 아키텍처**를 기획했습니다. *(최종 서비스에서는 극도의 추론 속도 확보를 위해 핵심 로직 최적화 파이썬 코드로 경량화 적용)*

- **핵심 트러블슈팅 1: 판례 데이터 및 Easy Negative 기반 자체 검증 데이터셋 시나리오(300쌍) 구축**
  실제 서비스 배포 환경에서는 침해 케이스뿐만 아니라, 누가 보아도 "비유사"한 대량의 안전한 상표(Easy Negative)가 쏟아져 들어옵니다. 이를 모델이 확실하게 필터링할 수 있는지 객관적으로 평가하기 위해, 기존 특허청 판례 데이터(200쌍)에 단순 무작위 결합으로 직접 생성해 낸 '명백한 비유사(Easy Negative)' 교란 데이터(100쌍)를 믹스하여 **총 300쌍의 자체 검증 모의고사 데이터셋을 구축**했습니다. 이를 통해 모델이 현실 세계의 노이즈 조건에서도 강건하게 작동하도록 가혹한 튜닝 기준선을 설립했습니다.

- **핵심 트러블슈팅 2: 데이터 분포 분석 기반의 개별 S-Curve 보정 (Calibration)**
  외관, 호칭, 관념 시맨틱 모델은 생성 태생이 달라 유사도 척도와 분포가 제각각 뛰노는 문제를 발견했습니다. 구축한 150개의 판례 및 Easy Test 데이터를 밀어 넣고 KDE 점수 확률 밀도 분포를 시각화한 결과, 특히 **0.6 ~ 0.8 구간에서 비유사/유사 케이스가 극적으로 겹치는 스윕(Sweep) 영역(혼돈 영역)**을 파악해냈습니다.

  <p align="center">
    <img src="assets/score_distribution_kde.png" alt="튜닝 후 점수 분포" width="80%" />
  </p>
  <p align="center"><em>▲ 각 모델의 정규화 전 원시 점수 밀도 분포 분석 차트 (실제 유사/비유사 Group Overlap 현상 포착)</em></p>
  
  정확한 등급 변별을 위해 각 모델의 통계 분포를 세밀하게 해부하여 **독립적인 Anchor Point를 모델별로 각기 다르게 설정하고 구간 선형 변환(Piecewise Linear Interpolation) 기반 수학적 S-Curve 정규화**를 수행했습니다.
  - **외관 모델**: 0.6점 기준을 0.45로 대폭 하향하여 회색지대(Gray Zone) 판독을 유보시키고 Hybrid 종합 판별로 넘기도록 유도.
  - **호칭 모델**: 비유사 상표임에도 중앙값이 70점으로 매우 높았던 과적합을 상쇄하고자, 70점까지는 강력하게 억제(Suppress)하고 80점부터 폭등시키는 S-Curve 억제 모델 채택.
  - **관념 모델**: 대형 LLM 베이스 유사도 자체가 높아(베이스 0.6점 이상 시작) 발생하던 고질적인 오탐을 잡기 위해 0.65 미만을 극적으로 깎아내리는 파라미터 튜닝 적용.

- **핵심 트러블슈팅 3: 판례법 기반 Cross-Check Safety (안전 방어 로직) 특수 구현**
  - **관념망의 환각 및 과다 해석 원천 봉쇄**: LLM 특성상 '관념' 점수만 비정상적으로 높게(0.8 이상) 책정하는 과탐지 편향성이 있었습니다. 이는 판례상 *"관념이 비슷해도 시각/호칭 요소가 현격히 다르면 혼동 우려가 적다"*는 법리에 정면으로 위배되므로, 관념 점수만 유독 돌출되고 외관/호칭은 바닥권(0.3 미만)일 경우 관념 스코어에 즉시 20%의 대규모 페널티 삭감을 부과해 안전망(Safety)을 구축했습니다.
  - **결측치 방어(Missing Value Bypass)**: 간혹 모델별 서버 딜레이 타임아웃으로 빈 값(0.0)이 들어와 전체 모델의 앙상블 점수와 재현율을 연쇄 하락시키는 현상을 방지하고자 "유효 스코어를 반환한 모델 노드 구간만 가중 계산 모수에 반영"하도록 로직을 동적으로 개조했습니다.

- **최종 침해 판정에 따른 파괴적 성과 역량 (ROC & Metrics)**
  치밀한 수치 정규화, 페널티 삭감 방어 로직 개조, 그리고 엄격한 검증용 모의고사 데이터셋을 관통시킨 2차 최종 평가 결과, 모델의 거대한 오탐지(False Positive) 파도를 걷어냄과 동시에 자칫 놓칠 뻔한 침해 상표를 그물처럼 잡아내는 포착 능력을 증명했습니다.

  가장 가시적인 실 서비스 배포 기준인 Low+ 방어선 임계선에서, **가장 중요한 리스크 방어 지표인 재현율(Recall)을 압도적인 91.80% 영역까지 끌어올리는 쾌거를 달성**했습니다. 더불어 모델의 근본적인 **분류 변별력 지표인 ROC AUC를 한 차원 높은 0.8573으로 향상**시키며, **Accuracy 80.67%, F1-Score 79.43%**라는 매우 신뢰도 높은 최종 성과 시스템을 엔지니어링 해냈습니다.

  <p align="center">
    <img src="assets/cm_Low_threshold.png" alt="Confusion Matrix(Tuned)" width="45%" />
    <img src="assets/roc_curve_low_criteria.png" alt="ROC 커브(Tuned)" width="45%" />
  </p>
  <p align="center"><em>▲ 최종 튜닝 후 Low+ 기준 방어선 확정 Confusion Matrix (좌) / AUC 0.85를 돌파한 향상된 변별력 ROC 곡선 (우)</em></p>

---

## 5. LLM 역할 및 모델 구성

- [목차로 돌아가기](#목차)

| 역할 | 모델명 | 담당하는 도메인 및 노드 | API 파이프라인 연계 방식 |
|---|---|---|---|
| **Judge / Evaluator** | GPT-5.1-chat | 판례 적합성 검증, 보고서 최종 평가, 식별력(1~5단계) 등급 채점 | Azure OpenAI · Structured Output 제약 |
| **Vision / Caption** | GPT-5.1-chat | 이미지 캡셔닝, 상표 시각적 객관적 묘사, 외래어 음역 한국어 변환 | Azure OpenAI · Vision API |
| **Query Generator** | GPT-4o | HML 등급에 맞춘 판례 검색용 자연어 쿼리 조립 | Azure OpenAI 통신 |
| **Reporter 문장 생성** | Qwen-2.5-7B | 분석 결과와 판례를 종합 요약하여 Markdown 포맷팅 보고서 작성 | vLLM 기반 오픈소스 모델 자체 서빙 배포 (Azure ML Managed Endpoint) |
| **Embedding 인코더** | text-embedding-3-large | 관념 LLM 텍스트 임베딩화, 판례 검색용 고차원 서치 | Azure OpenAI Embeddings |

> **Qwen-2.5-7B**는 Azure ML의 Managed Online Endpoint 생태계 내에서 **vLLM**으로 독립 서빙됩니다.
> OpenAI-compatible API 형식을 맞추어 제공하므로 메인 서버 내 코드 종속성 없이 `AsyncOpenAI` 클라이언트로 동일하고 쾌적하게 비동기 호출이 가능합니다.

---

## 6. 프로젝트 구조

- [목차로 돌아가기](#목차)

수십만 건의 커머스 데이터 I/O와 무거운 그래픽 연산 추론이 메인 스레드를 잡아먹지 않도록, 시스템은 크게 고속 크롤러 수집기인 `1. Data Collection Pipeline`과 LLM 지연(Latency) 관리에 특화된 `2. Backend Inference Engine`으로 완전히 분리 설계 운영됩니다.
각 노드의 프롬프트와 임계 파라미터 조율을 손쉽게 하기 위해 모든 설정값은 `yaml` 파일로 중앙 관리됩니다.
  
```text
tip-project/
├── data-collection-pipeline/         # [1. 시각/의미 데이터 적재 파이프라인]
│   ├── pipeline.py                   # 메인 파이프라인 스크립트 (3-Thread 오케스트레이션)
│   ├── requirements.txt              # 데이터 수집 및 딥러닝 모델용 의존성 라이브러리 목록
│   ├── tasks/
│   │   ├── data_fetcher.py           # 네이버 API 데이터 실시간 수집 및 전처리 필터링
│   │   ├── ai_processor.py           # 병렬 이미지 다운로더, YOLO/SAM 객체 추출 및 OCR 임베딩 추론 연산
│   │   └── db_handler.py             # Vector DB 고속 Upsert 및 데이터 맵핑 핸들러
│   └── azure_scripts/                # Azure ML Compute Cluster 스케줄 프로비저닝 매크로 스크립트
│
├── backend-inference-engine/         # [2. 앙상블 및 LangGraph AI 추론 엔진 및 제어 백엔드]
│   ├── src/
│   │   ├── main.py                   # 클라우드 배치 작업 진입 메인 코어 (Azure Container Job 타겟)
│   │   ├── container.py              # 싱글톤 DI 컨테이너 (LLM 및 DB 커넥션 풀 VectorStore 의존성 주입 관리)
│   │   │
│   │   ├── configs/
│   │   │   ├── __init__.py           # YAML 로더 탑재 + Jinja2 프롬프트 동적 렌더링 모듈
│   │   │   ├── model_config.yaml     # 모델 추론 파라미터, Threshold(임계값), 오버플로우 재시도 횟수 제한 세팅
│   │   │   └── prompts.yaml          # 복잡한 LLM System/User 프롬프트 템플릿 마크업 라이브러리
│   │   │
│   │   ├── graph/                    # [LangGraph 생태계]
│   │   │   ├── workflow.py           # StateGraph 맵 정의 (노드 바인딩, 엣지 파이프, 조건부 트리거 라우팅 제어)
│   │   │   ├── state.py              # GraphState TypedDict 데이터 파사드 스키마 보호
│   │   │   └── nodes/
│   │   │       ├── model_nodes.py    # 다중 스코어링 추론 (외관·호칭·관념) + 동적 앙상블 통합 산출 노드
│   │   │       ├── precedent_nodes.py# 쿼리 빌더 + pgvector 판례 검색/평가 노드
│   │   │       ├── report_nodes.py   # 보고서 렌더링 + 피드백 평가 감시 노드
│   │   │       └── web_search_nodes.py# 로컬 판례 DB 부족 시 법령정보센터 API 핫픽스 훅(Hook) 노드
│   │   │
│   │   ├── model/
│   │   │   └── schema.py             # Pydantic 기반 무결성 검증 모델 (상표, 판례, Structured Output 스키마)
│   │   │
│   │   ├── services/                 # [비즈니스 로직 계층]
│   │   │   ├── visual_scoring.py     # 외관 유사도 코사인 거리 연산 산출
│   │   │   ├── phonetic_scoring.py   # 호칭 유사도 딥러닝 3-Tier Decision Logic 척도 산출
│   │   │   ├── conceptual_scoring.py # 관념 캡셔닝 및 텍스트 벡터링 코사인 매칭
│   │   │   ├── ensemble.py           # 법리 앙상블 시스템 (S-Curve 동적 가중치 산출, 요부 관찰 위험도 판넬)
│   │   │   ├── precedent.py          # 판례 Corrective RAG (쿼리 생성, HML 벡터 검색, 법리 검증)
│   │   │   ├── report.py             # 리포트 메이커
│   │   │   └── send_mail.py          # HTML 포맷팅 이메일 빌더 + 본문 인라인 이미지 임베딩 SMTP 발송 컨트롤러
│   │   │
│   │   ├── tools/
│   │   │   ├── vector_store.py       # PostgreSQL pgvector 네이티브 연동 인터페이스
│   │   │   └── web_search.py         # 법령정보센터 검색 전용 Open API 클라이언트
│   │   │
│   │   └── utils/
│   │       ├── db.py                 # asyncpg 비동기 DB 커넥션 워커 풀 (싱글톤)
│   │       ├── format.py             # 텍스트 스크래핑 데이터 정규화 및 변환 포맷터
│   │       ├── llm.py                # LLM 호출 및 네트워크 Fallback 공통 핸들러
│   │       └── logger.py             # 시스템 표준 I/O 로거 팩토리
│   │
│   ├── tests/                        # 파이프라인 단위(Unit) / 통합 / E2E 회귀 테스트 케이스
│   ├── Dockerfile                    # 모델 추론 특화 커스텀 런타임 이미지 (MeCab-ko, Java 11 NLTK C++ 등 컴파일 포함)
│   ├── requirements.txt              # 백엔드 Python 의존성 라이브러리 목록
│   ├── job.yaml                      # Azure ML 단발성 디버그용 Command Job 환경 정의서
│   ├── pipeline-job.yaml             # 모니터링 전체 풀 파이프라인 워크플로우 명세 (Azure 스케줄링 마스터)
│   ├── schedule.yaml                 # 일일 자동화 Cron 스케줄 지정 (Trigger: 매일 KST 10:00)
│   └── .amlignore                    # 클라우드 업로드 시 스킵할 제외 보안 목록 (.env, /tmp 등)
```

---

## 7. 인프라 및 배포 통제 시스템 (Infra & Deploy)

- [목차로 돌아가기](#목차)

서버 파괴적 부하를 유발하는 수백만 건의 대용량 Batch 작업과 딥러닝 인퍼런스 엔진을 안전하게 소화하기 위해 전체 생태계는 **Azure Machine Learning** 기반의 자동 스케일링 파이프라인으로 컨테이너화 되어 매일 작동합니다.

![Azure Job](assets/azure-job.PNG)

### Azure ML 자동화 워크플로우 구조

```
schedule.yaml (Cron: KST 10:00 기상)
    └── pipeline-job.yaml (데이터 수집용 스레드 / 추론용 스레드 분배 관제)
            └── job.yaml 내부 Command Container Step
                    └── python -m src.main 
```

| 리소스 요소 | 구성 설정 및 클레임 | 인프라 특장점 설명 |
|---|---|---|
| **Compute Cluster** | `Standard_DS3_v2` (Auto Scale: min=0, max=2) | 파이프라인 작동 시 자동으로 노드를 최대 2개까지 스핀업(Spin-up)하여 병렬로 데이터 크롤링을 처리하고, 작업 스케줄 종료 즉시 노드 0개로 강제 스케일다운 시켜 클라우드 인프라 유지 자본을 극한으로 방어함. |
| **Pipeline Schedule** | Cron `0 1 * * *` (UTC) = 매일오전 KST 10:00 | 인간의 개입 없이 매일 오전 정각에 새로운 상표 침해를 조회하여 점심 전 변리사 사서함에 보고서를 꽂아주는 완전 무인 자동화 파이프라인 스케줄링. |
| **Job Timeout 컷오프** | 21,600초 (최대 6시간 지속) | 대규모 크롤링/인퍼런스를 위해 충분한 네트워크 딜레이 시간 보장. |
| **Custom Docker Engine** | Custom Runtime Dockerfile (`MeCab-ko`, `Java 11`) | Azure ML 기본 이미지에는 한국어 NLP 형태소 분석기나 딥러닝 의존성이 없기 때문에, 컴파일러 및 의존 자산이 탑재된 베이스 리눅스 런타임을 도커로 아예 구워내어 워크스페이스 컨테이너 타겟 환경으로 이식. |

### Qwen-2.5-7B vLLM 외부 텐서 서빙

상용 LLM API 비용을 아끼면서 빠른 속도의 대량 보고서 작성 엔진을 구축하기 위해 오픈소스 **Qwen-2.5-7B** 모델을 별도의 격리된 Azure ML Managed Online Endpoint에서 **vLLM** 텐서 코어로 서빙합니다.

- **서빙 프레임워크 베이스**: vLLM 오픈소스 (OpenAI-compatible 통신 API 지원)
- **네트워크 호출 아키텍처**: 비동기 논블로킹 패러다임이 적용된 `AsyncOpenAI` 클라이언트로 콜백 호출
- **토큰 최적화 제어 파라미터**: `temperature=0.1` (환각 억제), `max_tokens=3000` (장문 보고서 대응), `top_p=0.9` (창의적 문맥 스무딩)
- **아키텍처 강점**: 초당 수백 건의 리포트 요약이 떨어질 때 타사 서비스 쿼터 리밋(Rate Limit)을 우회할 수 있고, 응답 지연(Latency) 속도를 비약적으로 최소화시켜 쾌적함 확보.

---

## 8. 환경 설정 (Config & Secrets)

- [목차로 돌아가기](#목차)
  
강력한 보안 격리를 위해 프로젝트 루트에서 `.env` 파일을 로드하거나, 클라우드 환경에서는 Azure ML Key Vault `environment_variables`로 파라미터를 은닉해야 시스템이 구동됩니다:

```env
# 1. Pipeline Vector Data Base Network
DB_USER=<user>
DB_PASSWORD=<password>
DB_HOST=<postgres-server-url>
DB_PORT=5432
DB_NAME=<namespace>

# 2. Data Collection API (네이버 크롤링 커머스)
NAVER_CLIENT_ID=<naver-api-client-id>
NAVER_CLIENT_SECRET=<naver-api-secret>

# 3. Cloud Evaluation LLM & Embeddings (OpenAI / Jina)
AZURE_OPENAI_API_KEY=<your-azure-key>
AZURE_OPENAI_ENDPOINT=https://<your-dev-endpoint>.openai.azure.com/
JINA_EMBED_ENDPOINT=<jina-embedding-cloud-api>
JINA_EMBED_API_KEY=<jina-key>

# 4. Local Reporter LLM Server (vLLM Qwen)
VLLM_API_URL=http://<vllm-endpoint-server-ip>:8000/v1
VLLM_API_KEY=<your-vllm-security-key>

# 5. Korean Law API (법제처 외부 핫픽스용)
OPEN_API_USER_ID=<korean-law-developer-id>
OPEN_API_SEARCH_URL=http://www.law.go.kr/DRF/lawSearch.do
OPEN_API_SERVICE_URL=http://www.law.go.kr/DRF/lawService.do

# 6. Mailing Post SMTP (발신 서버 노드)
SMTP_SERVER=smtp.naver.com
SMTP_PORT=587
SMTP_USER=<bot-sender-email>
SMTP_PASSWORD=<bot-sender-password>

# 개발용 로그레벨
LOG_LEVEL=INFO
```

---

## 9. 클라우드 및 프로덕션 실행 가이드

- [목차로 돌아가기](#목차)
  
### 로컬 프로덕트 시연 (Testing 환경)

본 프로젝트는 무거운 딥러닝 환경과 가벼운 백엔드 환경을 분리하기 위해 **2개의 독립된 모듈**로 구성되어 있습니다. 각 모듈의 경로에서 의존성을 따로 설치해야 합니다.

```bash
# 1. Data Collection Pipeline 의존성 설치 (GPU/딥러닝 환경)
cd data-collection-pipeline
pip install -r requirements.txt
cd ..

# 2. Backend Inference Engine 의존성 설치 (추론/API 환경)
cd backend-inference-engine
pip install -r requirements.txt
cd ..

# 3. 파이프라인 실행: 커머스 데이터 실시간 크롤링 및 임베딩 큐(Queue) 삽입
python data-collection-pipeline/pipeline.py

# 4. 핵심 백엔드 인퍼런스 엔진 가동: Data Collection에서 쌓인 스키마들을 끌어와 앙상블 유사도 판별 후 RAG 리포트 생성 메일 발송
python -m backend-inference-engine.src.main
```

### Azure ML 클라우드 컨테이너 단발성 실행 쏴주기

```bash
# 현재 코드 스냅샷 레이어를 Azure 클라우드 컴포넌트로 패키징 후 인스턴스 위에서 즉시 1회 단독 실행(Trigger)
az ml job create \
  --file job.yaml \
  --resource-group <resource-group-space> \
  --workspace-name <development-workspace-name> \
  --stream
```

### Azure ML 영구 자동화 스케줄 등록 배치 작업

```bash
# 클러스터 스케줄 생성 플로우 (배포 후에는 건드리지 않아도 매일 KST 10:00 알아서 컨테이너 부팅 & 실행 종료됨)
az ml schedule create \
  --file schedule.yaml \
  --resource-group <resource-group-space> \
  --workspace-name <workspace-name>

# 서버단 스케줄 상태 리스트 모니터링 체크
az ml schedule show \
  --name tip-daily-schedule \
  --resource-group <resource-group-space> \
  --workspace-name <workspace-name>
```

> **🔥 배포 주의사항**: 코드 수정 후 업데이트를 하려면 반드시 기존 파이프라인 스케줄을 삭제(Delete)하고 재등록(Create)해야 Azure 시스템이 새로 커밋된 최신 로컬 코드 스냅샷의 마스터 파일들을 컨테이너 환경에 적용시킬 수 있습니다.

---

## 10. 성과

- [목차로 돌아가기](#목차)
  
기술적 혁신성을 인정받아 **[우수상]**을 수상하였습니다.

![Award](assets/award.jpg)
