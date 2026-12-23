#!/bin/zsh
cd "$(dirname "$0")"
PORT=8765
echo "粉色星河圣诞树：http://localhost:$PORT"
(sleep 1 && open "http://localhost:$PORT") &
python3 -m http.server $PORT
