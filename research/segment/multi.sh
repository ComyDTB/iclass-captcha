#!/bin/bash
# run several exp.mjs configs in parallel; usage: multi.sh "<common args>" "set1" "set2" ...
common="$1"; shift
for s in "$@"; do
  if [ "$s" = "-" ]; then node research/segment/exp.mjs $common --brief | grep BRIEF & else node research/segment/exp.mjs $common --set "$s" --brief | grep BRIEF & fi
done
wait
