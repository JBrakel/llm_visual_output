#!/usr/bin/env bash
# Runs on i80i9node1: prepares Python, finds the first free GPU node in NODES, starts the
# app there and forwards its port back to this node (start.sh forwards it on to the laptop).
# Usage: bash run.sh [port] [options for app.py]
set -u

# Nodes to try, in this order. Edit this list to change the order or skip nodes.
NODES=(
    i80lenovo1 i80lenovo2 i80lenovo3 i80lenovo4 i80lenovo5 i80lenovo6
    i80nvidia3 i80nvidia4
)

port=${1:-7860}
shift $(( $# > 0 ? 1 : 0 ))
cd ~/llm_visual_output || exit 1

# Create the environment once, install packages only when requirements.txt changed
if [[ ! -x .venv/bin/pip ]]; then
    python3 -m venv .venv || exit 1
fi
if ! cmp -s requirements.txt .venv/requirements.installed; then
    .venv/bin/pip install -r requirements.txt || exit 1
    cp requirements.txt .venv/requirements.installed
fi

# Interactive terminal only if there is one, so Ctrl+C also stops the remote program
tty=()
[[ -t 0 ]] && tty=(-t)

for node in "${NODES[@]}"; do
    # Ask the node how busy its GPU is: used VRAM in MB and GPU load in %
    out=$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$node" \
        "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits") \
        || { echo "$node: not reachable"; continue; }
    IFS=', ' read -r mem util <<< "$out"

    # Free means: 0 % GPU load and less than 500 MB VRAM in use
    if (( util == 0 && mem < 500 )); then
        echo "$node: free ($mem MB, $util %), starting app.py on port $port"
        exec ssh "${tty[@]}" -o ExitOnForwardFailure=yes -L "$port:localhost:$port" "$node" \
            "cd ~/llm_visual_output && .venv/bin/python app.py --port $port $*"
    fi
    echo "$node: busy ($mem MB, $util %)"
done

echo "No free GPU found"
exit 1
