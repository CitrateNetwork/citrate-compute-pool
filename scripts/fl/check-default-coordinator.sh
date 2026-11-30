#!/usr/bin/env bash
# L8-WP25's named check: TLS, the operator signature on the round catalogue, and a read-only
# shadow status, the way core checks a network's default coordinator.
#   scripts/fl/check-default-coordinator.sh [URL] [OPERATOR] [CHAIN_ID]
# Defaults: fl.citrate.ai, its catalogue key 0xd76A...398c, chain 40204. Needs a Python with
# deploy/coordinator/frl-send.requirements.txt installed (--require-hashes); PYTHON picks it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
url="${1:-https://fl.citrate.ai}"
operator="${2:-0xd76A68A7d491FdE6404B5F2CE596382f146b398c}"
chain="${3:-40204}"
exec "${PYTHON:-python3}" "$here/check_default_coordinator.py" --url "$url" --operator "$operator" --chain-id "$chain"
