#!/usr/bin/env bash
# ================================================================================================
# Task 2 실행 — 모델이 만든 쪽 JSON 과 질문을 넣어 질문마다 답 JSON 을 만든다. 채점은 하지 않는다.
# 채점 서버도 이 스크립트로 학생 제출물을 실행한다(쪽 JSON 은 그 학생의 qa1.sh 출력). 마지막 줄이 "PASS" 여야 한다.
#
#   export AISW_QWEN=<Qwen3-0.6B 로컬 폴더>
#   bash qa2.sh [제출물=submission] [쪽 JSON 폴더=examples/example_output_qa2/input/task1] \
#               [질문=examples/example_output_qa2/input/questions.jsonl] [출력=outputs/qa2]
#   예) bash qa2.sh                                   → outputs/qa2/answers.jsonl (examples/example_output_qa2/output 과 같은 양식)
#
# 하는 일: 제출물·쪽 JSON·질문을 임시 폴더로 복사 → 인터넷 차단
#          → python -m harness.run_qa --questions <질문> --task1 <쪽 JSON> --out <출력> (1시간 제한) → 질문마다 답이 있는지 확인
# 파일 이름 고정, 내부 구현은 수정 가능. 답은 Qwen3-0.6B(harness/agent.py) 가 쓴다.
# ================================================================================================
set -uo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd); PY=${PYTHON:-python}
fail() { echo; echo "FAIL: $*"; exit 1; }
SUB_IN=${1:-submission}; T1=${2:-examples/example_output_qa2/input/task1}; QF=${3:-examples/example_output_qa2/input/questions.jsonl}; OUT=${4:-outputs/qa2}
[ -d "$SUB_IN" ] || fail "제출물 폴더가 없음: $SUB_IN"
[ -d "$T1" ] || fail "쪽 JSON 폴더가 없음: $T1"
[ -f "$QF" ] || fail "질문 파일이 없음: $QF"
SUB=$(cd "$SUB_IN" && pwd); T1=$(cd "$T1" && pwd)
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT";; esac

echo "[1/3] 제출물 확인"
FILES="submission.json harness/__init__.py harness/run.py harness/run_qa.py harness/agent.py harness/tools.py harness/protocol.py harness/qa_protocol.py engines/dla.py engines/ocr.py engines/tools.py"
for f in $FILES; do [ -f "$SUB/$f" ] || fail "submission/$f 가 없음 (파일 이름은 바꾸지 않습니다)"; done
$PY -c "import json,sys; json.load(open(sys.argv[1], encoding='utf-8'))" "$SUB/submission.json" || fail "submission.json 이 올바른 JSON 이 아님"
if [ -n "${AISW_QWEN:-}" ]; then
  [ -f "$AISW_QWEN/config.json" ] || fail "AISW_QWEN=$AISW_QWEN 에 Qwen3-0.6B 모델(config.json)이 없음"
else
  echo "  주의: AISW_QWEN 미지정 (채점 서버는 항상 지정)"
fi

TMP=$(mktemp -d); trap 'rm -rf "${TMP:?}"' EXIT
cp -r "$SUB" "$TMP/team"; mkdir -p "$TMP/task1"
cp "$T1"/*.json "$TMP/task1/" 2>/dev/null || true
$PY - "$QF" "$TMP/questions.jsonl" <<'P' || fail "질문 파일을 읽지 못함: $QF"
import json, sys
qf, out = sys.argv[1:3]
Q = [json.loads(l) for l in open(qf, encoding='utf-8') if l.strip()] if qf.endswith('.jsonl') else (lambda o: o if isinstance(o, list) else [o])(json.load(open(qf, encoding='utf-8')))
with open(out, 'w', encoding='utf-8') as f:
    for q in Q: f.write(json.dumps(dict(qid=q['qid'], key=q['key'], question=q['question']), ensure_ascii=False) + '\n')
P
NQ=$(grep -c . "$TMP/questions.jsonl")

echo "[2/3] Task 2 실행 (질문 ${NQ}개, 인터넷 차단)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 YOLO_OFFLINE=1
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 no_proxy=localhost,127.0.0.1
rm -rf -- "${OUT:?}"; mkdir -p "$OUT"
SECONDS=0
(cd "$TMP/team" && timeout 1h $PY -m harness.run_qa --questions "$TMP/questions.jsonl" --task1 "$TMP/task1" --out "$OUT") || fail "Task 2 실행이 중단됨 (위 오류 참고, 1시간 제한)"

echo "[3/3] 출력 확인"
read NA NF < <($PY - "$TMP/questions.jsonl" "$OUT/answers.jsonl" <<'P'
import json, os, sys
qf, af = sys.argv[1:3]
Q = [json.loads(l)['qid'] for l in open(qf, encoding='utf-8') if l.strip()]
A = {}
if os.path.exists(af):
    for l in open(af, encoding='utf-8'):
        try:
            r = json.loads(l)
            if isinstance(r, dict): A[r.get('qid')] = isinstance(r.get('answer'), str) and isinstance(r.get('evidence'), list)
        except Exception:
            pass
print(sum(q in A for q in Q), sum(A.get(q, False) for q in Q))
P
)
[ "$NA" -eq "$NQ" ] || fail "답이 질문 수만큼 없음 (질문 ${NQ}개, qid 가 맞는 답 ${NA}줄)"
echo "Task 2: 답 ${NA}/${NQ}문항, 양식({answer: 문자열, evidence: 목록})을 지킨 답 ${NF}/${NQ}, ${SECONDS}초   결과 $OUT/answers.jsonl"
echo "PASS"
