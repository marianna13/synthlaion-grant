LOGS="/p/project1/laionize/marianna/dc_agent/synthlaion-grant/logs"

JOBS=$(ls ${LOGS}/*.out | xargs -n 1 basename | sed 's/\.out$//')

SCRIPT="/p/project1/laionize/marianna/dc_agent/synthlaion-grant/analyze_training_log.py"
CMD="${SCRIPT} /p/project1/laionize/marianna/dc_agent/synthlaion-grant/logs/\${JOB_NAME}.out \
    --json > /p/project1/laionize/marianna/dc_agent/synthlaion-grant/data/\${JOB_NAME}.json"

for JOB_NAME in ${JOBS}; do
    echo "Processing ${JOB_NAME}"
    eval ${CMD}
done