#!/bin/bash
for i in $(seq 1 60); do
  if grep -q 'KSCAN_ALL_DONE' /root/logs/kscan.log 2>/dev/null; then echo DONE; break; fi
  sleep 30
done
