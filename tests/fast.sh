#!/bin/sh
# The unbalanced partitions at -t 3 and -t 7 catch skipped/overlapping tails.
set -eu
app=$1 model=$2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for t in 0 65 -1 1.5; do
    if "$app" -t "$t" -m "$model" -n 1 >"$tmp/out" 2>&1; then
        echo "unexpected success with -t $t" >&2
        exit 1
    else
        status=$?
        test "$status" = 1 || exit "$status"
    fi
done

for t in 1 3 7; do
    "$app" -t "$t" -m "$model" --raw -p 'The capital of France is' -n 8 \
        --dump-logits "$tmp/$t.f32" --print-tokens >"$tmp/$t.out" 2>"$tmp/$t.ids"
    grep -Fx ' Paris, and the capital of Italy is' "$tmp/$t.out" || {
        cat "$tmp/$t.out" "$tmp/$t.ids" >&2
        exit 1
    }
    test "$(wc -c < "$tmp/$t.f32")" -eq 607744
    cmp "$tmp/1.f32" "$tmp/$t.f32"
    cmp "$tmp/1.ids" "$tmp/$t.ids"
done
echo 'Worker parity passed'
