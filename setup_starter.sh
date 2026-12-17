#!/bin/sh
set -eu
cd "$(dirname "$0")"
revision=5ba3093645b17d9994fcc24e4990073f5809392b
if [ ! -d starter ]; then
    git clone --no-checkout https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter.git starter
    git -C starter checkout --detach "$revision"
fi
if [ "$(git -C starter rev-parse HEAD)" != "$revision" ]; then
    echo "Existing starter checkout differs from pinned revision $revision" >&2
    exit 1
fi
uv --cache-dir .uv-cache sync --project starter --frozen
