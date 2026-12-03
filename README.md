# AISW 텀프로젝트 (개별 프로젝트) · 공문서 쪽 이미지 → 구조화 JSON → 문서 QA

- **Task 1 · 원본 JSON 재현:** PDF 한 쪽(jpg 한 장, 가로 1654px)을 DLA → OCR → Qwen3-0.6B 로 처리해 그 쪽의 원본 JSON(ISOFT DLA v1.0)을 만듭니다.
- **Task 2 · Document QA:** 모델이 만든 쪽 JSON 과 질문을 넣어 답과 근거 블록을 만듭니다. 질문은 배포하지 않습니다.

## 폴더 구조
🔒 고정 · ✏️ 학생이 작성·수정 · 📄 참고

```
aisw_termproject_kit/
├─ README.md          📄 이 문서
├─ requirements.txt   ✏️ 패키지 버전
├─ qa1.sh             🔒 Task 1 실행: jpg → 쪽 JSON (마지막 줄 PASS 필요)
├─ qa2.sh             🔒 Task 2 실행: 쪽 JSON + 질문 → 답 (마지막 줄 PASS 필요)
├─ examples/          📄 형식 예시
│  ├─ output_example.json/.jpg  Task 1 쪽 JSON 예시
│  ├─ question.json · qa_output.json  Task 2 질문·답 양식
│  ├─ example_output_qa1/   input/<key>.jpg → output/<key>.json   (bash qa1.sh)
│  └─ example_output_qa2/   input/task1/<key>.json + input/questions.jsonl → output/answers.jsonl   (bash qa2.sh)
├─ data/              ✏️ train · val (test 는 비공개)
├─ submission/        ✏️ 제출물
│  ├─ submission.json    학번·이름
│  ├─ harness/           실행 코드 (Task 1·2 실행, Qwen, 도구, 대화 형식)
│  ├─ engines/           dla.py · ocr.py · tools.py
│  ├─ prompts/ · agent_config.json   (선택) Qwen 프롬프트·생성 설정
│  ├─ weights/           학습 결과
│  └─ train/             학습 코드
└─ outputs/           실행 결과 (제출 안 함)
```

## `submission/` 파일
처리 순서는 DLA → OCR → Qwen3-0.6B 입니다. 파일 이름은 그대로 두고 내부 구현을 작성·수정합니다.

| 단계 | 파일 | 하는 일 (제공된 코드 기준) |
|---|---|---|
| 1 DLA | `engines/dla.py` | 쪽 이미지에서 블록(라벨·bbox) 검출 — 빈 틀, 학생 구현 |
| 2 OCR | `engines/ocr.py` | 블록 글자 읽기 — 빈 틀, 학생 구현 |
| | `engines/tools.py` | DLA·OCR 결과를 Qwen 에 넘길 형태로 정리 — 빈 틀, 학생 구현 |
| 3 Qwen | `harness/agent.py` | Qwen3-0.6B 불러오기·생성 |
| | `harness/run.py` | Task 1 실행 (`qa1.sh` 가 부름): 도구 호출 대화 → 쪽 JSON |
| | `harness/run_qa.py` | Task 2 실행 (`qa2.sh` 가 부름): 쪽 JSON + 질문 → 답 |
| | `harness/tools.py` · `protocol.py` · `qa_protocol.py` | 도구 정의, 대화 형식, 출력 해석 |

`harness/` 는 그대로 동작하는 코드가 들어 있어 `engines/` 만 구현해도 실행됩니다. 바꾸지 않는 것은 아래 두 명령의 인자와 출력 양식입니다.

| 스크립트 | 부르는 명령 | 입력 | 출력 |
|---|---|---|---|
| `qa1.sh` | `python -m harness.run --images <폴더> --out <폴더>` | `<key>.jpg` (PDF 한 쪽, key = `<문서 id>_<쪽 번호>`) | 쪽마다 `<key>.json` |
| `qa2.sh` | `python -m harness.run_qa --questions <파일> --task1 <폴더> --out <폴더>` | 질문 jsonl, 쪽 JSON 폴더 | `answers.jsonl` (질문마다 한 줄) |

## 데이터 (`data/`)
| 분할 | 쪽 | 문서 | 내용 |
|---|---|---|---|
| train | 413 | 226 | `images/` `pdf/` `dla/` |
| val | 56 | 33 | 같음 (자기 점검용) |
| test | 50 | 33 | 비공개 (채점용) |

- `images/` 쪽 이미지 — **실행 때 입력은 쪽 이미지뿐**입니다.
- `pdf/` 같은 쪽 원본 PDF, `dla/` 사람 검수 DLA 정답 — 학습용입니다.

## 시작 모델 (`submission/weights/`)

| 모델 | 받는 곳 | 넣을 곳 (제공된 코드 기준) |
|---|---|---|
| YOLO11n | https://huggingface.co/Ultralytics/YOLO11 (`yolo11n.pt`) | `submission/weights/dla/` |
| EasyOCR 한국어 | `easyocr.Reader(['ko','en'])` 첫 실행 시 `~/.EasyOCR/model/` 에 받아지는 `korean_g2.pth`, `craft_mlt_25k.pth` | `submission/weights/ocr/` |
| Qwen3-0.6B | https://huggingface.co/Qwen/Qwen3-0.6B | 키트 밖에 두고 `export AISW_QWEN=<경로>` (제출 안 함) |

## 실행
```bash
pip install -r requirements.txt
export AISW_QWEN=<Qwen3-0.6B 폴더>

bash qa1.sh                                     # 예시 쪽 → outputs/qa1/<key>.json
bash qa2.sh                                     # 예시 쪽 JSON + 질문 → outputs/qa2/answers.jsonl
bash qa1.sh submission <jpg 폴더> outputs/val     # 여러 쪽
```
- `qa1.sh`·`qa2.sh` 는 마지막 줄에 `PASS` 또는 `FAIL` 을 출력합니다.
