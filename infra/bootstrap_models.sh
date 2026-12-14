#!/usr/bin/env bash
# Create the Ollama model from the Modelfile. Run after the container is up.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker exec simpactx-local-llm ollama pull llama3
docker cp "$DIR/llm/local/Modelfile" simpactx-local-llm:/tmp/Modelfile
docker exec simpactx-local-llm ollama create llama3-local -f /tmp/Modelfile