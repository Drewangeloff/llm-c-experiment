#!/bin/sh
# One-time import of Qwen's Q8_0 checkpoint using llm.asm's pinned exporter.
set -eu
py=${PYTHON:-python3}
"$py" -c 'import numpy'
mkdir -p build
temp=$(mktemp -d build/import.XXXXXXXX)
trap 'rm -rf "$temp"' EXIT
upstream=https://raw.githubusercontent.com/alesha-pro/llm.asm/3aa1d9f97824f953baee71ab0382a45f6e2260a0/scripts
weights=https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf

check() {
    "$py" -c 'import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1048576), b""):
        h.update(chunk)
if h.hexdigest() != sys.argv[2]:
    sys.exit("SHA-256 mismatch: " + sys.argv[1])' "$1" "$2"
}
fetch() {
    curl -fLsS --retry 3 "$upstream/$1" -o "$temp/$1"
    check "$temp/$1" "$2"
}
fetch atomic_output.py 21d1070ad3af2443ac9a6b114631799660c08dfd2becfc1d6fea8ffe0fabed40
fetch export_weights.py 1186334f6522a55ef880bd0170736fc21ae661d30d99615c780e809018646e2c
fetch export_gguf_qwen3.py a319892749af318b284cf6863921e775153130d4b39119880bafac1cc0c788b7
if [ -z "${GGUF:-}" ]; then
    GGUF="$temp/model.gguf"
    curl -fL --retry 3 "$weights" -o "$GGUF"
fi
check "$GGUF" 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
"$py" "$temp/export_gguf_qwen3.py" --gguf "$GGUF" --out "$temp/model.asmbin"
check "$temp/model.asmbin" 6b81346b82853014e449d5947fab92eec3d526b3176708b4ed4954aab3f7bf41
mv -n "$temp/model.asmbin" model.asmbin
