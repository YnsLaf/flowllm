#!/bin/sh
# One-command Mac suite. Activate the Python 3.12 venv first, then:
#
#   bash scripts/mac_bench.sh
#   bash scripts/mac_bench.sh --quick
#   bash scripts/mac_bench.sh --airllm
#   flowllm selftest --quick
#   flowllm selftest --compare
#   bash scripts/mac_bench.sh --compare
#
# The same work is `flowllm selftest`. This script only finds that command.
# The banner clear happens in flowllm, and only when stdout is a terminal.

set -eu

if command -v flowllm >/dev/null 2>&1; then
  exec flowllm selftest "$@"
fi
if python3 -c "import flowllm" >/dev/null 2>&1; then
  exec python3 -m flowllm selftest "$@"
fi

echo "flowllm is not on PATH. Activate the venv, then run one of:" >&2
echo "  flowllm selftest" >&2
echo "  flowllm selftest --quick" >&2
echo "  bash scripts/mac_bench.sh" >&2
exit 1
