#!/bin/sh
# Writes src/ferrite/icons.txt: every Nerd Fonts icon name with its character. Where
# several of the icon sets in there share a name, the first one below has it.
set -e
release=https://raw.githubusercontent.com/ryanoasis/nerd-fonts/v3.4.0
{
    echo "# Icon names of Nerd Fonts, written by scripts/icons.sh from $release/glyphnames.json"
    curl -fsSL "$release/LICENSE" |
        sed -n '/^The MIT License (MIT)/,/^SOFTWARE\./p;/^THE SOFTWARE\./q' | sed 's/^/# /; s/ $//'
    curl -fsSL "$release/glyphnames.json" | jq -r '
        ["md", "dev", "fa", "cod", "oct", "seti", "fae", "weather"] as $sets
        | del(.METADATA) | to_entries
        | map((.key | index("-")) as $dash
            | {name: .key[$dash + 1:], code: .value.code, rank: (.key[:$dash] as $set | $sets | index($set))})
        | map(select(.rank)) | group_by(.name) | map(min_by(.rank))
        | .[] | "\(.name) \(.code)"'
} > "$(dirname "$0")/../src/ferrite/icons.txt"
