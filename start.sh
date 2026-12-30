#!/bin/bash
# Runs in WSL on the laptop: copies the app to the server, starts run.sh there and
# forwards the app's port, so the app opens at http://localhost:<port> on the laptop.
# Usage: ./start.sh                          Llama-2-7B, 4-bit
#        ./start.sh --model <id> --fp16      other options of app.py
#        ./start.sh --port 7861              if port 7860 is taken (--port must come first)
entry="da0233@i80i9node1.in8.itec.kit.edu"
dir="llm_visual_output"
cd "$(dirname "$0")" || exit 1

port=7860
if [ "$1" = "--port" ]; then
    port="$2"
    if ! [[ "$port" =~ ^[0-9]+$ ]]; then echo "Usage: ./start.sh [--port <number>] [options for app.py]"; exit 1; fi
    shift 2
fi

ssh "$entry" "mkdir -p ~/$dir" || { echo "Cannot reach the server. Is the VPN on?"; exit 1; }
scp app.py backends.py requirements.txt run.sh "$entry:$dir/" || { echo "Copy failed"; exit 1; }

echo "When the app prints 'Running on local URL', open http://localhost:$port. Ctrl+C stops it."
ssh -t -o ExitOnForwardFailure=yes -L "$port:localhost:$port" "$entry" "bash ~/$dir/run.sh $port $*"
