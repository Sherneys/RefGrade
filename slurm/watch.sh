#!/bin/bash
# Live view of this account's jobs: the queue, then the latest lines of each
# running job's log. It only reads. From your own machine:
#
#     ssh -t <you>@161.200.93.55 RefGrade/slurm/watch.sh
#
# Refreshes every 20 seconds and stops when no job is left; Ctrl-C leaves
# sooner and does not touch the jobs. Times are the cluster's clock, which is
# UTC (Thai time minus 7 hours). START_TIME is the scheduler's latest guess
# for a waiting job and is usually pessimistic.

cd "$(dirname "$0")/.." || exit 1

while true; do
    clear
    date "+%F %T on the cluster (UTC)"
    echo
    squeue -u "$USER" -o '%.9i %.16j %.9T %.9M %.9l %.11r %.20S'
    for id in $(squeue -h -u "$USER" -t R -o %i); do
        log=$(ls slurm/logs/*-"$id".out 2>/dev/null | head -1)
        [ -n "$log" ] || continue
        echo
        echo "== $log"
        # A progress bar rewrites its line with carriage returns; show the latest.
        tr '\r' '\n' < "$log" | grep -v '^ *$' | tail -n 6 | cut -c1-"$(tput cols 2>/dev/null || echo 160)"
    done
    if ! squeue -h -u "$USER" | grep -q .; then
        echo
        echo "no jobs left"
        break
    fi
    sleep 20
done
