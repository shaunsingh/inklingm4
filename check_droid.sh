#!/bin/sh
# Exercise Read with a fresh value and mirrored pixels at the same path.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
launcher=${INKLING_DROID:-$root/droid-inkling}
dir=$(mktemp -d)
trap 'rm -f "$dir/value.txt" "$dir/sample.png"; rmdir "$dir"' EXIT
cd "$dir"

probe() {
    result=$("$launcher" --cwd "$dir" --output-format json "$1")
    printf '%s\n' "$result" | jq -e --arg expected "$2" '
        .usage.by_model as $models |
        $models["custom:Inkling-0"] as $local |
        {result, duration_ms, models: ($models | keys), calls: $local.model_calls,
         pass: (.result == $expected and ($models | keys) == ["custom:Inkling-0"] and $local.model_calls == 2)} |
        ., .pass'
}

value="orchid-$(jot -r 1 1000 9999)"
printf '%s\n' "$value" > value.txt
probe 'Use the Read tool once to open value.txt in the working directory. Reply only with the string it contains.' "$value"
question='Use Read once on sample.png. Which button label is on the right in that image? Return only the label.'
cp "$root/target-right.png" sample.png
probe "$question" Save
cp "$root/target-left.png" sample.png
probe "$question" Discard
