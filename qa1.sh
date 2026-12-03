#!/usr/bin/env bash
# ================================================================================================
# Task 1 실행 — PDF 한 쪽씩의 jpg 를 넣어 쪽마다 원본 JSON(v1.0)을 만든다. 채점은 하지 않는다.
# 채점 서버도 이 스크립트로 학생 제출물을 실행한다. 마지막 줄이 "PASS" 여야 한다.
#
#   export AISW_QWEN=<Qwen3-0.6B 로컬 폴더>
#   bash qa1.sh [제출물=submission] [jpg 폴더=examples/example_output_qa1/input] [출력=outputs/qa1]
#   예) bash qa1.sh                                   → outputs/qa1/156785794_1.json (examples/example_output_qa1/output 과 같은 양식)
#
# 순서 고정: DLA(engines/dla.py) → OCR(engines/ocr.py) → Qwen3-0.6B(harness/agent.py) 로 쪽 JSON 을 만든다. 파일 이름 고정, 내부 구현은 수정 가능.
# 하는 일: 제출물·입력 jpg 를 임시 폴더로 복사 → 인터넷 차단 → python -m harness.run --images <jpg> --out <출력> (3시간 제한)
#          → 쪽마다 <key>.json 이 있는지 확인
# ================================================================================================
set -uo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd); PY=${PYTHON:-python}
fail() { echo; echo "FAIL: $*"; exit 1; }
SUB_IN=${1:-submission}; IN=${2:-examples/example_output_qa1/input}; OUT=${3:-outputs/qa1}
[ -d "$SUB_IN" ] || fail "제출물 폴더가 없음: $SUB_IN"
[ -d "$IN" ] || fail "입력 폴더가 없음: $IN"
SUB=$(cd "$SUB_IN" && pwd); IN=$(cd "$IN" && pwd)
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
NPAGE=$(ls "$IN" | grep -c '\.jpg$' || true)
[ "$NPAGE" -gt 0 ] || fail "$IN 에 jpg 가 없음"

echo "[2/3] Task 1 실행 (${NPAGE}쪽, 인터넷 차단)"
TMP=$(mktemp -d); trap 'rm -rf "${TMP:?}"' EXIT
cp -r "$SUB" "$TMP/team"; mkdir -p "$TMP/input"; cp "$IN"/*.jpg "$TMP/input/"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 YOLO_OFFLINE=1
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 no_proxy=localhost,127.0.0.1
rm -rf -- "${OUT:?}"; mkdir -p "$OUT"
SECONDS=0
(cd "$TMP/team" && timeout 3h $PY -m harness.run --images "$TMP/input" --out "$OUT") || fail "Task 1 실행이 중단됨 (위 오류 참고, 3시간 제한)"

echo "[3/3] 출력 확인"
read NJSON NBAD < <($PY - "$TMP/input" "$OUT" <<'P'
import json, os, sys
img, out = sys.argv[1:3]
ok = bad = 0
for k in sorted(f[:-4] for f in os.listdir(img) if f.endswith('.jpg')):
    f = os.path.join(out, k + '.json')
    if not os.path.exists(f): continue
    try:
        ok += isinstance(json.load(open(f, encoding='utf-8')), dict)
    except Exception:
        bad += 1
print(ok, bad)
P
)
echo "Task 1: 쪽 JSON ${NJSON}/${NPAGE}쪽 (JSON 으로 읽히지 않는 파일 ${NBAD}개), ${SECONDS}초   결과 $OUT/"
[ "$NJSON" -lt "$NPAGE" ] && echo "주의: 쪽 JSON 이 없거나 읽히지 않는 쪽이 $((NPAGE - NJSON))쪽 있습니다(그 쪽은 0점)."
echo "PASS"
