#!/bin/sh
# Rebuild the local environments. Nothing here is submitted.
set -eu
cd "$(dirname "$0")"
revision=5ba3093645b17d9994fcc24e4990073f5809392b   # official starter toolkit, pinned
if [ ! -d starter ]; then
    git clone --no-checkout https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter.git starter
    git -C starter checkout --detach "$revision"
fi
uv sync --project starter --frozen                          # Python 3.14: framework, Docker gate, starter CLI
[ -d .venv-evolve ] || uv venv --python 3.12 .venv-evolve   # Python 3.12: OpenEvolve searches (A3, A4)
VIRTUAL_ENV=.venv-evolve uv pip install openevolve==0.4.1
starter/.venv/bin/python -m fora.champions --init-default
# Problem data: run `starter/.venv/bin/frontieror init` (needs a team token) or copy a data/ folder.
# The algorithm environment (.envs/) is built from the image lock on the first run.
