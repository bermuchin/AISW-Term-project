"""제출물의 실행 코드. qa1.sh 는 `python -m harness.run`, qa2.sh 는 `python -m harness.run_qa` 를 부릅니다.

파일 이름과 실행 명령의 인자·출력 양식은 바꾸지 않습니다. 각 파일의 내부 구현은 자유롭게 고칠 수 있습니다.
처리 순서는 DLA(engines/dla.py) → OCR(engines/ocr.py) → Qwen3-0.6B(harness/agent.py) 를 따릅니다.

  run.py          Task 1 실행: 쪽 jpg → 쪽 JSON (대화 루프)
  run_qa.py       Task 2 실행: 쪽 JSON + 질문 → 답
  agent.py        Qwen3-0.6B 불러오기·생성 (생성 설정은 submission/agent_config.json)
  tools.py        Qwen 이 부르는 도구 정의(detect_layout, run_ocr)와 반환값 검사
  protocol.py     Task 1 대화 형식·도구 호출·최종 JSON 해석
  qa_protocol.py  Task 2 대화 형식·답 해석
  schema.py       v1.0 쪽 JSON 형식 검사
"""
