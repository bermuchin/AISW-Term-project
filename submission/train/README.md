# 학습 코드 (자유 형식)

학습 방법은 자유입니다. 제공된 harness·engines 는 아래 위치의 가중치를 읽습니다(내부 구현을 바꾸면 달라질 수 있음).

| 엔진 | 가중치 위치 | 불러오는 코드 |
|---|---|---|
| DLA | `weights/dla/` | `engines/dla.py` |
| OCR | `weights/ocr/` | `engines/ocr.py` |
| Qwen 어댑터 | `weights/agent/` (Task 2 용은 `weights/agent/qa/`) | `harness/agent.py` (PEFT 어댑터 형식) |

- 데이터: `data/train`, `data/val` (`images/`, `pdf/`, `dla/`). OCR 정답은 `pdf/` 의 글자 레이어에서 만들 수 있습니다.
- Qwen 학습 대화는 실행 때 쓰는 대화 형식(`harness/protocol.py`, `harness/tools.py`)과 같게 만드세요.
