#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# Batched Few-Shot Experiment Runner

# Check if experiments.csv exists
if [ ! -f "experiments.csv" ]; then
    echo "Error: experiments.csv not found!"
    exit 1
fi

# Configuration
BATCH_SIZE=30  # Process 30 files at a time
COMMON_PARAMS="--train_split 0.45 --val_split 0.25 --test_split 0.3 --batch_size 64 --scaler_type minmax --scaling --save_every_n_files 50"
TS_ATTRIBUTES="n_bytes"
PROCESSED_DATA_DIR="$ROOT_DIR/processed_data"

# Results tracking
mkdir -p experiments
RESULTS_TRACKER="experiments/experiment_tracker.csv"

# Initialize tracker CSV if it doesn't exist
if [ ! -f "$RESULTS_TRACKER" ]; then
    echo "experiment_id,result_directory,context_length,prediction_length,fewshot_percent,aggregation_level,data_group,method,exogenous,target_attribute,batch_num,batch_size,total_batches,status" > "$RESULTS_TRACKER"
fi

# Function to get all file IDs for a given data group and aggregation level
get_file_ids() {
    local data_group=$1
    local aggregation_level=$2
    local data_path="$PROCESSED_DATA_DIR/$data_group/$aggregation_level"
    
    if [ ! -d "$data_path" ]; then
        echo "Error: Data directory not found: $data_path" >&2
        return 1
    fi
    
    # Get all CSV files, extract numeric IDs, and sort
    find "$data_path" -name "*.csv" -type f | \
        xargs -n 1 basename | \
        sed 's/.csv$//' | \
        grep -E '^[0-9]+$' | \
        sort -n
}

# Count total experiments
total_experiments=$(grep -v "^#" experiments.csv | grep -v "^context_length" | grep -v "^\s*$" | wc -l)
experiment_count=1

echo "========================================="
echo "Batched Few-Shot Experiment Runner"
echo "========================================="
echo "Total experiments: $total_experiments"
echo "Target attribute: $TS_ATTRIBUTES"
echo "Batch size: $BATCH_SIZE files per batch"
echo ""

# Read experiments.csv
while IFS=',' read -r context_length prediction_length fewshot_percent aggregation_level data_group method exogenous || [ -n "$context_length" ]; do
    
    # Skip header
    if [ "$context_length" = "context_length" ]; then
        continue
    fi
    
    # Skip comments and empty lines
    if [[ "$context_length" =~ ^#.*$ ]] || [[ "$context_length" =~ ^[[:space:]]*$ ]]; then
        continue
    fi
    
    # Trim whitespace
    context_length=$(echo "$context_length" | xargs)
    prediction_length=$(echo "$prediction_length" | xargs)
    fewshot_percent=$(echo "$fewshot_percent" | xargs)
    aggregation_level=$(echo "$aggregation_level" | xargs)
    data_group=$(echo "$data_group" | xargs)
    method=$(echo "$method" | xargs)
    exogenous=$(echo "$exogenous" | xargs)
    
    # Skip if required fields are empty
    if [ -z "$context_length" ] || [ -z "$prediction_length" ] || [ -z "$data_group" ] || [ -z "$aggregation_level" ]; then
        continue
    fi
    
    # Generate shared timestamp for this entire experiment (all batches)
    SHARED_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_DIR="results/$SHARED_TIMESTAMP"
    mkdir -p "$LOG_DIR"
    
    # Set exogenous parameters
    EXOGENOUS_PARAMS=""
    if [ "$exogenous" = "on" ]; then
        EXOGENOUS_PARAMS="--conditional_columns n_packets n_flows --observable_columns is_weekend is_holiday"
    fi
    
    # Generate experiment ID
    EXP_ID=$(printf "exp_%03d" $experiment_count)
    
    echo ""
    echo "========================================="
    echo "Experiment $experiment_count/$total_experiments (ID: $EXP_ID)"
    echo "========================================="
    echo "Context: $context_length, Prediction: $prediction_length"
    echo "Data: $data_group, Aggregation: $aggregation_level"
    echo "Method: $method, Few-shot: $fewshot_percent%, Exogenous: $exogenous"
    echo "Result directory: $LOG_DIR"
    echo ""
    
    # Get all file IDs for this data group/aggregation
    echo "Discovering time series files..."
    FILE_IDS=($(get_file_ids "$data_group" "$aggregation_level"))
    
    if [ ${#FILE_IDS[@]} -eq 0 ]; then
        echo "ERROR: No files found for $data_group/$aggregation_level"
        echo "$EXP_ID,$SHARED_TIMESTAMP,$context_length,$prediction_length,$fewshot_percent,$aggregation_level,$data_group,$method,$exogenous,$TS_ATTRIBUTES,0,0,0,no_files" >> "$RESULTS_TRACKER"
        ((experiment_count++))
        continue
    fi
    
    TOTAL_FILES=${#FILE_IDS[@]}
    NUM_BATCHES=$(( (TOTAL_FILES + BATCH_SIZE - 1) / BATCH_SIZE ))
    
    echo "Found $TOTAL_FILES time series files"
    echo "Will process in $NUM_BATCHES batches of $BATCH_SIZE files"
    echo ""
    
    # Process files in batches
    BATCH_NUM=1
    OVERALL_STATUS="success"
    
    for ((i=0; i<TOTAL_FILES; i+=BATCH_SIZE)); do
        # Calculate batch range
        START_IDX=$i
        END_IDX=$((i + BATCH_SIZE - 1))
        if [ $END_IDX -ge $TOTAL_FILES ]; then
            END_IDX=$((TOTAL_FILES - 1))
        fi
        
        ACTUAL_BATCH_SIZE=$((END_IDX - START_IDX + 1))
        
        # Extract file IDs for this batch
        BATCH_FILE_IDS=("${FILE_IDS[@]:$START_IDX:$ACTUAL_BATCH_SIZE}")
        
        echo "----------------------------------------"
        echo "Batch $BATCH_NUM/$NUM_BATCHES: Processing $ACTUAL_BATCH_SIZE files (indices $START_IDX to $END_IDX)"
        echo "File IDs: ${BATCH_FILE_IDS[@]:0:5}..."  # Show first 5 IDs
        echo "----------------------------------------"
        
        # Create batch-specific log file
        BATCH_LOG_FILE="$LOG_DIR/batch_${BATCH_NUM}_${context_length}_${prediction_length}_fs${fewshot_percent}.log"
        
        # Run evaluation for this batch
        python evaluation.py \
            --context_length $context_length \
            --prediction_length $prediction_length \
            --data_group $data_group \
            --aggregation_level $aggregation_level \
            --timestamp $SHARED_TIMESTAMP \
            --target_attributes $TS_ATTRIBUTES \
            --fewshot_percent $fewshot_percent \
            --file_ids ${BATCH_FILE_IDS[@]} \
            $EXOGENOUS_PARAMS \
            $COMMON_PARAMS \
            2>&1 | tee "$BATCH_LOG_FILE"
        
        # Check batch status
        if [ ${PIPESTATUS[0]} -eq 0 ]; then
            echo " Batch $BATCH_NUM completed successfully"
            BATCH_STATUS="success"
        else
            echo " Batch $BATCH_NUM failed - check $BATCH_LOG_FILE"
            BATCH_STATUS="failed"
            OVERALL_STATUS="partial_failure"
        fi
        
        # Log batch to tracker
        echo "$EXP_ID,$SHARED_TIMESTAMP,$context_length,$prediction_length,$fewshot_percent,$aggregation_level,$data_group,$method,$exogenous,$TS_ATTRIBUTES,$BATCH_NUM,$ACTUAL_BATCH_SIZE,$NUM_BATCHES,$BATCH_STATUS" >> "$RESULTS_TRACKER"
        
        # Increment batch counter
        ((BATCH_NUM++))
        
        # Pause between batches to allow memory cleanup
        if [ $BATCH_NUM -le $NUM_BATCHES ]; then
            echo ""
            echo "Pausing 15 seconds for memory cleanup before next batch..."
            sleep 15
            echo ""
        fi
    done
    
    echo ""
    echo "========================================="
    echo "Experiment $EXP_ID complete: $OVERALL_STATUS"
    echo "Total batches processed: $NUM_BATCHES"
    echo "Results consolidated in: $LOG_DIR/ttm_comprehensive_results.csv"
    echo "========================================="
    
    # Increment experiment counter
    ((experiment_count++))
    
    # Longer pause between experiments
    if [ $experiment_count -le $total_experiments ]; then
        echo ""
        echo "Pausing 20 seconds before next experiment..."
        sleep 20
    fi
    
done < <(grep -v "^#" experiments.csv | grep -v "^\." | sed 's/#.*$//')

echo ""
echo "========================================="
echo "ALL EXPERIMENTS COMPLETED"
echo "========================================="
echo "Total experiments: $((experiment_count - 1))"
echo "Tracker saved to: $RESULTS_TRACKER"
echo ""
echo "Results location pattern: results/TIMESTAMP/ttm_comprehensive_results.csv"
echo "========================================="
