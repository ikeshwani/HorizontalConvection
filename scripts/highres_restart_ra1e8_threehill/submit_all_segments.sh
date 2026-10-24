#!/bin/bash
# Queues the full 15-segment chain for the Ra=1e8 3-hill high-resolution (2x
# in x,z) restart, t=1000 -> 1060, 4.0 time units per segment (conservative
# vs. the ~4.9 time units/48h measured in the Step 6 test). Each segment is
# submitted with --dependency=afterany on the previous segment's job id, so
# SLURM starts segment N+1 automatically as soon as segment N finishes --
# whether it completed, failed, or was killed on its wall-time limit (afterany,
# not afterok: even if a segment gets killed before reaching its own
# stop_time, the 1.0-time-unit checkpoint cadence means the next segment's
# pickup=true can only lose at most ~1 time unit of progress, so it's still
# worth letting the chain continue automatically rather than stalling it).
#
# Usage: bash submit_all_segments.sh
# DO NOT RUN without explicit go-ahead -- see README.md.

set -euo pipefail

SCRIPT_DIR="/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/highres_restart_ra1e8_threehill"
LOG_DIR="/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_threehill_HIGHRES_2xz_restart1000/logs"
CHAIN_LOG="$LOG_DIR/segment_chain_job_ids.txt"

N_SEGMENTS=15
DT_PER_SEGMENT=4.0
T_RESTART=1000.0

echo "# segment  stop_time  jobid  dependency" > "$CHAIN_LOG"

prev_jobid=""
for seg in $(seq 1 $N_SEGMENTS); do
    stop_time=$(awk "BEGIN { printf \"%.1f\", $T_RESTART + $DT_PER_SEGMENT * $seg }")

    dep_args=()
    dep_desc="none"
    if [ -n "$prev_jobid" ]; then
        dep_args=(--dependency="afterany:$prev_jobid")
        dep_desc="afterany:$prev_jobid"
    fi

    jobid=$(sbatch \
        --parsable \
        --job-name="HIGHRES-3hill-seg${seg}" \
        --output="${LOG_DIR}/output_message_seg${seg}.%j.out" \
        --export="ALL,SEGMENT=${seg},STOPTIME=${stop_time}" \
        "${dep_args[@]}" \
        "$SCRIPT_DIR/submit_highres_restart.sh")

    echo "$seg  $stop_time  $jobid  $dep_desc"
    echo "$seg  $stop_time  $jobid  $dep_desc" >> "$CHAIN_LOG"

    prev_jobid="$jobid"
done

echo ""
echo "Queued $N_SEGMENTS segments. Chain log: $CHAIN_LOG"
