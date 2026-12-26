#!/usr/bin/env bash
# Fetches a release's assets whose names match a regular expression from their direct addresses.
# `gh release download` asks GitHub's API once an asset, and the fine layers are ~1,100 tiles: a
# few jobs at once pass the repository's hourly limit. Here the API is asked for the list alone,
# 100 names a request, and the public mirror on Hugging Face gives it when the limit is passed.
#
# Usage: scripts/fetch-release.sh RELEASE REGEX DIR
set -euo pipefail

release=$1
regex=$2
dir=$3
repository=${GITHUB_REPOSITORY:-AdrienJKTH/panache-archive}

mirror=https://huggingface.co/api/datasets/adrien4916/air_qual_indicators/tree/main

names() {
  local id
  if id=$(gh api "repos/$repository/releases/tags/$release" --jq .id 2> /dev/null); then
    gh api --paginate "repos/$repository/releases/$id/assets?per_page=100" --jq '.[].name'
  else
    echo "GitHub's API does not list $release: its mirror does" >&2
    curl --location --fail --silent --show-error --retry 3 "$mirror/$release?limit=1000" \
      | grep -oE '"path":"[^"]+"' | sed -E 's|.*/([^/"]+)"$|\1|'
  fi
}

mkdir -p "$dir"
names | grep -E "$regex" > "$dir/.names"
base="https://github.com/$repository/releases/download/$release"
while read -r name; do
  printf 'url = "%s/%s"\noutput = "%s/%s"\n' "$base" "$name" "$dir" "$name"
done < "$dir/.names" > "$dir/.curl"
curl --config "$dir/.curl" --location --fail --silent --show-error --parallel --parallel-max 16 \
  --retry 5 --retry-all-errors
while read -r name; do
  [ -s "$dir/$name" ] || { echo "$name is missing" >&2; exit 1; }
done < "$dir/.names"
echo "$release: $(wc -l < "$dir/.names") files in $dir"
rm "$dir/.names" "$dir/.curl"
