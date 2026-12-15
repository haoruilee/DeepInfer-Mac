# Cluster and paths for experiments/*.sh. Every value can be overridden from the environment or
# from experiments/config.local.sh (untracked), e.g. after moving the Macs to a new network.
#
# HOSTS_IP is the mesh address of each Mac in rank order (rank 0 first); HOSTS_SSH is how this
# controller reaches the same Mac ("LOCAL" = the controller itself). Same length, same order.

EXP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$EXP_DIR/.." && pwd)
[ -f "$EXP_DIR/config.local.sh" ] && source "$EXP_DIR/config.local.sh"

: "${HOSTS_IP:=192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4}"
: "${HOSTS_SSH:=test-ds-2@192.168.2.1,deepinfer@192.168.2.2,LOCAL,deepinfer@192.168.2.4}"
: "${REMOTE_REPO:=DeepInfer-Mac}"          # under each Mac's $HOME
: "${REMOTE_RUNS:=runs/exp}"               # under each Mac's $HOME
: "${MODEL_DIR:=}"                         # empty: the engine default (~/models/dsv41-mac)
: "${CACHE_GB:=4}"
: "${PREFILL_CHUNK:=64}"                   # prompts per prefill sweep; E0 finds the largest that fits
: "${PROMPT_MAX_TOKENS:=1024}"             # longer user turns are truncated (recorded in the run JSON)
: "${COOL_TEMP_C:=36}"                     # wait for every Mac's battery sensor to drop below this
: "${COOL_MAX_S:=900}"                     # ... or this long, whichever comes first
: "${PP_STAGES_4:=auto}"                   # stage split for 4-Mac pipelines (batch_pipe.py STAGES)
: "${PP_STAGES_2:=auto}"
: "${EXTRA_ENV:=}"                         # appended to every run, e.g. MESH_DIRECT=3-0:10.77.30.1
: "${RESULTS:=$EXP_DIR/results}"
: "${DATA:=$EXP_DIR/data}"
# Prompt files as the Macs see them (relative to their repo checkout; sync_code copies experiments/data).
: "${POOL:=experiments/data/pool.jsonl}"   # throughput runs (E0, E1, E2, E4, E6)
: "${EVAL:=experiments/data/eval_mix.jsonl}"  # graded runs (E3, E5)
# Set from E0's limits (results/e0_limits.json; analysis/limits.py prints the values) before E1.
: "${MAX_ROWS_PER_MAC:=1024}"              # largest decode batch one Mac holds at CACHE_GB without swapping
: "${DP_MAX_CACHE:=}"                      # largest cache a Mac holding every layer can use at C=1024
: "${PP_MAX_CACHE:=}"                      # ... a 4-stage pipeline stage
: "${HY_MAX_CACHE:=}"                      # ... a 2-stage pipeline stage
: "${QUALITY_STEPS:=768}"                  # decode budget of graded runs (E3); finish rate is reported
: "${QUALITY_ROWS:=}"                      # largest batch one Mac holds with KV for QUALITY_STEPS (E0)
: "${E0_OFFSET:=17000}"                    # E0 draws its pool prompts from here on (E1 seeds use 0, 6000, 12000)
: "${MIN_POOL:=18100}"                     # pool.jsonl records the suite needs (datasets.py --pool 19000)

IFS=',' read -r -a HIP <<< "$HOSTS_IP"
IFS=',' read -r -a HSSH <<< "$HOSTS_SSH"
NHOSTS=${#HIP[@]}
if [ "$NHOSTS" -ne "${#HSSH[@]}" ]; then
  echo "config.sh: HOSTS_IP and HOSTS_SSH differ in length" >&2
  exit 1
fi
SSH_OPTS=(-o ConnectTimeout=8 -o ServerAliveInterval=30 -o ServerAliveCountMax=40 -o BatchMode=yes)
