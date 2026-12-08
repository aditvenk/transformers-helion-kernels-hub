#!/bin/bash
# Every model x mode once, each under the Mac's GPU locks; logs in results/matrix.log.
#   [RUNS="stock helion:none helion:quick"] bench/run_matrix.sh [models...]
cd "$(dirname "$0")/.."
export PYTHONPATH=${HELION_PATH:-$HOME/github/helion-tfx-demo}
PY=${PY:-$HOME/mex/venv-tfx215/bin/python}
LOCK="$HOME/mex/hc/bin/gpu x $HOME/mex/gpu x"
MODELS=${@:-llama31-gguf llama31-mlx gemma3-gguf glimmer-mlx}
for model in $MODELS; do
  for run in ${RUNS:-stock helion:none helion:quick}; do
    mode=${run%%:*}; effort=${run#*:}; [ "$effort" = "$run" ] && effort=none
    tag=$([ "$mode" = helion ] && echo "$effort" || echo "")
    echo "=== $model $mode effort=$effort $(date +%H:%M:%S)"
    HELION_HUB_LOG=1 HELION_HUB_AUTOTUNE_EFFORT=$effort $LOCK $PY bench/run_model.py --model $model --mode $mode \
      --gen 64 --ts 1,2,4,8,16 --prefill 512,2048 ${tag:+--tag $tag} 2>&1 \
      | grep -v -i "warn\|^\s*$\|Converting and\|Loading weights\|No kernel mapping\|Fetching\|deprecated\|forward_call\|output = func\|max_length"
  done
done
echo "=== done $(date +%H:%M:%S)"
