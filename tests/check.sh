#!/bin/sh
# Expected greedy IDs from llm.asm's NumPy reference on the pinned model.
set -eu
app=$1 model=$2
test -s "$model" || { echo "Run make model first." >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

reject() {
    if "$app" "$@" >"$tmp/out" 2>&1; then
        echo "Unexpected success: $*" >&2
        exit 1
    else
        status=$?
        test "$status" = 2 || test "$status" = 3 || exit "$status"
    fi
}
reject -m "$0"
reject -m "$model" --tokens 151936
reject -m "$model" --tokens 1,2,3 -c 2
reject -m "$model" --raw -p ''

"$app" -m "$model" -p 'What is 2+2?' -n 8 --print-tokens >"$tmp/out" 2>"$tmp/ids"
grep -Fx '2 + 2 = 4.' "$tmp/out"
grep -Fx 'PROMPT_TOKENS:151644,872,198,3838,374,220,17,10,17,30,151645,198,151644,77091,198,151667,271,151668,271' "$tmp/ids"
grep -Fx 'GEN_TOKENS:17,488,220,17,284,220,19,13' "$tmp/ids"

"$app" -m "$model" --raw -p 'The capital of France is' -n 1 >"$tmp/out"
grep -Fx ' Paris' "$tmp/out"
printf 'My name is Alice.\nWhat is my name?\n/clear\n/quit\n' |
    "$app" -m "$model" --chat -n 5 >"$tmp/chat"
sed -n '3p' "$tmp/chat" | grep -F Alice
grep -F 'History cleared.' "$tmp/chat"
echo 'PASS'
