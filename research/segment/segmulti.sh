#!/bin/bash
# segeval-style localisation summary for several SEG settings in parallel
for s in "$@"; do
  ( node -e "
const mod=require('./research/segment/recognizer.js');
for (const kv of '$s'.split(',').filter(Boolean)) { const [k,v]=kv.split('='); const [o,key]=k.split('.'); mod[o][key]=Number(v); }
global.__mod=mod;" ; SETS="$s" node research/segment/segeval2.mjs ) &
done
wait
