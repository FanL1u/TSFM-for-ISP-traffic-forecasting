#!/bin/bash

# Check if experiments.csv exists
if [ ! -f "experiments.csv" ]; then
    echo "Error: experiments.csv not found!"
    exit 1
fi

# Common parameters
COMMON_PARAMS="--train_split 0.45 --val_split 0.25 --test_split 0.3 --batch_size 64 --scaler_type minmax --scaling --save_every_n_files 50"

# Target attribute
TS_ATTRIBUTES="n_bytes"

# Results tracking configuration
mkdir -p experiments
RESULTS_TRACKER="experiments/experiment_tracker.csv"

# Initialize tracker CSV file with header if it doesn't exist
if [ ! -f "$RESULTS_TRACKER" ]; then
    echo "experiment_id,result_directory,context_length,prediction_length,fewshot_percent,aggregation_level,data_group,method,exogenous,target_attribute,status" > "$RESULTS_TRACKER"
fi

# Count total experiments
total_experiments=$(grep -v "^#" experiments.csv | grep -v "^context_length" | grep -v "^\s*$" | wc -l)
experiment_count=1

echo "=== Running Experiments from experiments.csv ==="
echo "Total experiments to run: $total_experiments"
echo "Target attribute: $TS_ATTRIBUTES"
echo ""

# Read CSV file line by line
while IFS=',' read -r context_length prediction_length fewshot_percent aggregation_level data_group method exogenous || [ -n "$context_length" ]; do
    
    # Skip header line
    if [ "$context_length" = "context_length" ]; then
        continue
    fi
    
    # Skip comment lines (starting with #)
    if [[ "$context_length" =~ ^#.*$ ]] || [[ "$context_length" =~ ^[[:space:]]*$ ]]; then
        continue
    fi
    
    # Trim whitespace from variables
    context_length=$(echo "$context_length" | xargs)
    prediction_length=$(echo "$prediction_length" | xargs)
    fewshot_percent=$(echo "$fewshot_percent" | xargs)
    aggregation_level=$(echo "$aggregation_level" | xargs)
    data_group=$(echo "$data_group" | xargs)
    method=$(echo "$method" | xargs)
    exogenous=$(echo "$exogenous" | xargs)
    
    # Skip if any required field is empty or just dots
    if [ -z "$context_length" ] || [ -z "$prediction_length" ] || [ -z "$data_group" ] || [ -z "$aggregation_level" ] || [ "$context_length" = "." ]; then
        continue
    fi
    
    # Generate timestamp
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_DIR="results/$TIMESTAMP"
    mkdir -p $LOG_DIR
    
    # Set exogenous columns if enabled
    EXOGENOUS_PARAMS=""
    if [ "$exogenous" = "on" ]; then
        EXOGENOUS_PARAMS="--conditional_columns n_packets n_flows --observable_columns is_weekend is_holiday"
    fi
    
    # Generate experiment ID
    EXP_ID=$(printf "exp_%03d" $experiment_count)
    
    echo "Running experiment $experiment_count/$total_experiments (ID: $EXP_ID):"
    echo "  Context: $context_length, Prediction: $prediction_length"
    echo "  Data: $data_group, Aggregation: $aggregation_level"
    echo "  Method: $method, Few-shot: $fewshot_percent%, Exogenous: $exogenous"
    echo "  Result directory: $LOG_DIR"
    
    # Create specific log file name for this experiment
    LOG_FILE="$LOG_DIR/run_${context_length}_${prediction_length}_${data_group}_${aggregation_level}_${method}_fs${fewshot_percent}_exo${exogenous}.log"
    
    # Run the experiment
    python evaluation.py \
        --context_length $context_length \
        --prediction_length $prediction_length \
        --data_group $data_group \
        --aggregation_level $aggregation_level \
        --timestamp $TIMESTAMP \
        --target_attributes $TS_ATTRIBUTES \
        --fewshot_percent $fewshot_percent \
        $EXOGENOUS_PARAMS \
        $COMMON_PARAMS \
        &> "$LOG_FILE"
    
    # Check if the command succeeded and log to tracker
    if [ $? -eq 0 ]; then
        echo " Experiment $experiment_count completed successfully"
        STATUS="success"
    else
        echo " Experiment $experiment_count failed - check $LOG_FILE for details"
        STATUS="failed"
    fi
    
    # Log experiment to tracker CSV
    echo "$EXP_ID,$TIMESTAMP,$context_length,$prediction_length,$fewshot_percent,$aggregation_level,$data_group,$method,$exogenous,$TS_ATTRIBUTES,$STATUS" >> "$RESULTS_TRACKER"
    
    # Increment counter
    ((experiment_count++))
    
    echo ""
    
    # Sleep between experiments to avoid resource conflicts
    sleep 5
    
done < <(grep -v "^#" experiments.csv | grep -v "^\." | sed 's/#.*$//')

echo ""
echo "=== All experiments completed ==="
echo "Total experiments run: $((experiment_count - 1))"
echo "Experiment tracker saved to $RESULTS_TRACKER"