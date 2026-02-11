#!/usr/bin/env python3
"""
TTM Zero-shot & Few-shot Time Series Evaluation Script
"""

import os
import tempfile
import math
import time
import numpy as np
import pandas as pd
from datetime import datetime
import json
import warnings
from pathlib import Path
import sys
import glob
import argparse

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import (
    EarlyStoppingCallback, 
    Trainer, 
    TrainingArguments, 
    set_seed, 
    EvalPrediction
)

from tsfm_public import TimeSeriesPreprocessor, TrackingCallback, get_datasets, count_parameters, TimeSeriesForecastingPipeline, TinyTimeMixerForPrediction
from tsfm_public.toolkit.time_series_preprocessor import prepare_data_splits
from tsfm_public.toolkit.visualization import plot_predictions
from tsfm_public.toolkit.get_model import get_model
from tsfm_public.toolkit.lr_finder import optimal_lr_finder
from torch.utils.data import Subset
from sklearn.metrics import mean_absolute_error as mae
from sklearn import preprocessing
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error, mean_squared_error

# Suppress warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION AND CONSTANTS
# =============================================================================

TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"
SEED = 42
num_epochs = 10
timestamp_column = "time"
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_DIR = str((BASE_DIR / ".." / "processed_data").resolve())
RESULTS_DIR = BASE_DIR / "results"
PLOT_SAMPLES = 10

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def get_args_parser():
    """Create argument parser for configurable parameters"""
    parser = argparse.ArgumentParser(description='TTM Time Series Zero-shot & Few-shot Evaluation')
    
    # Model parameters
    parser.add_argument('--context_length', type=int, default=512, help='Context length for TTM model (default: 512)')
    parser.add_argument('--prediction_length', type=int, default=48, help='Prediction length (default: 48)')
    parser.add_argument('--data_group', type=str, default="ip_addresses_sample",
                       choices=["institution_subnets", "institutions", "ip_addresses_sample"],
                       help='Data group to process (default: ip_addresses_sample)')
    parser.add_argument('--aggregation_level', type=str, default="agg_1_hour",
                       choices=["agg_10_minutes", "agg_1_hour", "agg_1_day"],
                       help='Aggregation level (default: agg_1_hour)')
    parser.add_argument('--target_attributes', nargs='+', type=str, default=None,
                       help='Target attributes to evaluate. Use "all" for all available attributes, '
                            'or specify one or more attributes (e.g., --target_attributes n_flows n_packets). '
                            'Default: all attributes for the aggregation level')
    parser.add_argument('--train_split', type=float, default=0.45,
                       help='Training split ratio (default: 0.45)')
    parser.add_argument('--val_split', type=float, default=0.25,
                       help='Validation split ratio (default: 0.25)')
    parser.add_argument('--test_split', type=float, default=0.3,
                       help='Test split ratio (default: 0.3)')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size (default: 64)')
    parser.add_argument('--scaler_type', type=str, default="minmax",
                       choices=["minmax", "standard", "robust"],
                       help='Scaler type (default: minmax)')
    parser.add_argument('--scaling', action='store_true', default=True,
                       help='Enable scaling (default: True)')
    parser.add_argument('--no_scaling', dest='scaling', action='store_false',
                       help='Disable scaling')
    parser.add_argument('--file_ids', nargs='+', type=int, default=None,
                       help='Specific file IDs to process (default: auto-detect all)')
    parser.add_argument('--save_every_n_files', type=int, default=50,
                       help='Save results every N files (default: 50)')
    parser.add_argument('--timestamp', type=str, default=None,
                        help='Timestamp for output directory (default: auto-generate)')
    parser.add_argument('--fewshot_percent', type=int, default=0,
               help='Use exactly K train windows (e.g., 0, 5, 10).')
    parser.add_argument('--save_plots', action='store_true', default=False,
                        help='Save plot (default: False)')
    parser.add_argument('--conditional_columns', nargs='+', type=str, default=[],
                       help='Conditional columns for the model (default: empty list)')
    parser.add_argument('--observable_columns', nargs='+', type=str, default=[],
                       help='Observable columns for the model (default: empty list)')

    return parser

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_all_file_ids(group, aggregation):
    """Get all available file IDs for a given group and aggregation from processed data"""
    data_dir = os.path.join(PROCESSED_DATA_DIR, group, aggregation)
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    file_ids = []
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        if filename.endswith('.csv'):
            try:
                file_id = int(filename.replace('.csv', ''))
                file_ids.append(file_id)
            except ValueError:
                continue  # Skip non-numeric filenames
    
    file_ids.sort()  # Sort for consistent ordering
    return file_ids

# =============================================================================
# DATA PROCESSING
# =============================================================================

def load_processed_data(data_path):
    """Load preprocessed time series data"""
    print(f"Loading processed data from: {data_path}")
    
    # Load preprocessed file
    df = pd.read_csv(data_path)
    
    # Convert time column to datetime
    df['time'] = pd.to_datetime(df['time'])
    
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['time'].min()} to {df['time'].max()}")
    
    return df

def validate_data_length(df, file_id, output_dir, context_length, prediction_length, splits, require_at_least_windows=1):
    """
    Exclude if any split (train/val/test) is too short to yield at least
    `require_at_least_windows` sliding windows of size (L+H).
    """
    N = len(df)
    L, H = context_length, prediction_length
    need = L + H

    train_len = int(N * splits["train"])
    val_len   = int(N * splits["val"])
    test_len  = N - train_len - val_len

    def n_windows(n_points):  # stride=1
        return max(0, n_points - need + 1)

    train_win = n_windows(train_len)
    val_win   = n_windows(val_len)
    test_win  = n_windows(test_len)

    too_short = []
    if train_len < need or train_win < require_at_least_windows:
        too_short.append(("train", train_len, train_win))
    if val_len < need or val_win < require_at_least_windows:
        too_short.append(("val", val_len, val_win))
    if test_len < need or test_win < require_at_least_windows:
        too_short.append(("test", test_len, test_win))

    if too_short:
        print(f"  Excluding {file_id}: need≥{need}, got lengths/windows -> {too_short}")
        exclude_csv = os.path.join(output_dir, "exclude.csv")
        row = {
            "file_id": file_id, "N": N, "need_context_plus_horizon": need,
            "train_len": train_len, "val_len": val_len, "test_len": test_len,
            "train_windows": train_win, "val_windows": val_win, "test_windows": test_win,
            "require_at_least_windows": require_at_least_windows,
            "too_short": str(too_short),
        }
        hdr = not os.path.exists(exclude_csv)
        pd.DataFrame([row]).to_csv(exclude_csv, mode="a", header=hdr, index=False)
        return False
    return True

# =============================================================================
# EVALUATION METRICS
# =============================================================================
def compute_metrics(p: EvalPrediction):

    predictions = p.predictions[0]
    targets = p.label_ids

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)
    
    r2 = r2_score(targets, predictions)
    rmse = root_mean_squared_error(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "mse": float(mse),
    }

# =============================================================================
# TTM EVALUATION FUNCTIONS
# =============================================================================

def zeroshot_evaluate_ttm(target_attr, df, output_dir, file_id, 
                         context_length, prediction_length, batch_size, scaling, 
                         scaler_type, split_config, save_plots, fewshot_percent,
                         conditional_columns, observable_columns):

    print("Starting zeroshot_forecast\n")

    column_specifiers = {
        "timestamp_column": timestamp_column,
        "id_columns": [],
        "target_columns": [target_attr],
        "conditional_columns": conditional_columns,
        "observable_columns": observable_columns,
    }

    # Initialize & train preprocessor
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=prediction_length,
        scaling=scaling,
        encode_categorical=True,
        scaler_type=scaler_type,
        scaling_id_columns=[],
    )

    # Load pre-trained TTM model
    print(f"Loading TTM model: {TTM_MODEL_PATH}")

    print(f"Number of input channels: {tsp.num_input_channels}")
    print(f"Target channels: {tsp.prediction_channel_indices}")
    print(f"Exogenous channels: {tsp.exogenous_channel_indices}")

    # model = TinyTimeMixerForPrediction.from_pretrained(
    #     TTM_MODEL_PATH,
    #     context_length=context_length,
    #     prediction_length=prediction_length,
    #     num_input_channels=tsp.num_input_channels,  
    #     prediction_channel_indices=tsp.prediction_channel_indices,  
    #     exogenous_channel_indices=tsp.exogenous_channel_indices, 
    # )
    
    model = get_model(
        model_path=TTM_MODEL_PATH, context_length=context_length, prediction_length=prediction_length
    )

    train_dataset, val_dataset, test_dataset = get_datasets(
        tsp,
        df,
        split_config=split_config,
        use_frequency_token=model.config.resolution_prefix_tuning,
        seed=SEED
    )

    zeroshot_trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=os.path.join(output_dir, "output"),
            per_device_eval_batch_size=64,
            seed=SEED,
            dataloader_num_workers=0, 
            label_names=["future_values"],
        ),
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("+" * 20, "Test zero-shot", "+" * 20)
    eval_results = zeroshot_trainer.evaluate(test_dataset)
    print("\neval_results\n")
    print(eval_results)
    print("+" * 40)

    eval_runtime = eval_results["eval_runtime"]          # total seconds over the eval loop
    n_eval_windows = len(test_dataset)                  # each item = one sliding window
    n_test_points  = int(len(df) * split_config["test"])  

    def per100(val, denom):
        return float("nan") if denom <= 0 else val / (denom / 100.0)

    eval_time_per100_points_s  = per100(eval_runtime, n_test_points)
    eval_time_per100_windows_s = per100(eval_runtime, n_eval_windows)

    # Save plots if requested
    if save_plots:
        plot_predictions(
            model=zeroshot_trainer.model,
            dset=test_dataset,
            plot_dir=output_dir,
            num_plots=10,
            plot_prefix="test_zeroshot",
            channel=0,
        )
    
    results = {
        'TS_ATTRIBUTE': target_attr,
        'FEWSHOT_PERCENT': fewshot_percent,
        'EVAL_TIME': eval_results['eval_runtime'],
        "EVAL_TIME_PER100_POINTS_S": eval_time_per100_points_s,
        "EVAL_TIME_PER100_WINDOWS_S": eval_time_per100_windows_s,
        'EVAL_SAMPLES_PER_SEC': eval_results.get('eval_samples_per_second'),
        'EVAL_STEPS_PER_SEC': eval_results.get('eval_steps_per_second'),
        "TRAINING_TIME": 0,
        "TRAIN_SAMPLES_PER_SEC": 0,
        "TRAIN_STEPS_PER_SEC": 0,
        "TRAIN_LOSS": 0,
        "TRAIN_TIME_PER100_POINTS_S": 0,
        "TRAIN_TIME_PER100_WINDOWS_S": 0,
        'METRICS': {
            'rmse': eval_results['eval_rmse'],
            'mse': eval_results['eval_mse'],
            'mae': eval_results['eval_mae'],
            'r2': eval_results['eval_r2'],
        },
        'CONTEXT_LENGTH': context_length,
        'PREDICTION_LENGTH': prediction_length,
        'TEST_SAMPLES': len(test_dataset),
    }
    
    return results

def fewshot_evaluate_ttm(target_attr, df, output_dir, file_id, 
                         context_length, prediction_length, batch_size, scaling, 
                         scaler_type, split_config, save_plots, fewshot_percent,
                         conditional_columns, observable_columns):

    print("-" * 20, f"Running few-shot {fewshot_percent}%", "-" * 20)

    column_specifiers = {
        "timestamp_column": timestamp_column,
        "id_columns": [],
        "target_columns": [target_attr],
        "conditional_columns": conditional_columns,
        "observable_columns": observable_columns,
    }

    # Initialize & train preprocessor
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=prediction_length,
        scaling=scaling,
        encode_categorical=True,
        scaler_type=scaler_type,
        scaling_id_columns=[],
    )
    
    # Load pre-trained TTM model
    print(f"Loading TTM model: {TTM_MODEL_PATH}")

    print(f"Number of input channels: {tsp.num_input_channels}")
    print(f"Target channels: {tsp.prediction_channel_indices}")
    print(f"Exogenous channels: {tsp.exogenous_channel_indices}")

    # model = TinyTimeMixerForPrediction.from_pretrained(
    #     TTM_MODEL_PATH,
    #     context_length=context_length,
    #     prediction_length=prediction_length,
    #     num_input_channels=tsp.num_input_channels,  
    #     prediction_channel_indices=tsp.prediction_channel_indices,  
    #     exogenous_channel_indices=tsp.exogenous_channel_indices, 
    #     enable_forecast_channel_mixing=True,
    #     decoder_mode="mix_channel",
    #     # head_dropout=0.7, # defaults to 0.2
    # )

    model = get_model(
        model_path=TTM_MODEL_PATH, 
        context_length=context_length, 
        prediction_length=prediction_length,
        decoder_mode="mix_channel",
        enable_forecast_channel_mixing=True,
        prediction_channel_indices=tsp.prediction_channel_indices, 
        num_input_channels=tsp.num_input_channels, 
        exogenous_channel_indices=tsp.exogenous_channel_indices, 
    )

    train_dataset, val_dataset, test_dataset = get_datasets(
        tsp,
        df,
        split_config=split_config,
        fewshot_fraction=fewshot_percent / 100,
        fewshot_location="last",
        use_frequency_token=model.config.resolution_prefix_tuning,
        seed=SEED
    )

    freeze_backbone = True

    if freeze_backbone:
        print(
            "Number of params before freezing backbone",
            count_parameters(model),
        )

        # Freeze the backbone of the model
        for param in model.backbone.parameters():
            param.requires_grad = False

        # Count params
        print(
            "Number of params after freezing the backbone",
            count_parameters(model),
        )

    learning_rate, model = optimal_lr_finder(
        model,
        train_dataset,
        batch_size=64,
        enable_prefix_tuning=True,
    )
    print("OPTIMAL SUGGESTED LEARNING RATE =", learning_rate)

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "output"),
        overwrite_output_dir=True,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        do_eval=True,
        eval_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=2 * batch_size,
        dataloader_num_workers=1,
        report_to="none",
        save_strategy="no",
        logging_strategy="epoch",
        save_total_limit=0,
        logging_dir=os.path.join(output_dir, "log"),
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        label_names=["future_values"],
        eval_accumulation_steps=64,
    )

    # Create callbacks
    early_stopping_callback = EarlyStoppingCallback(
        early_stopping_patience=2,
        early_stopping_threshold=0.0,
    )
    tracking_callback = TrackingCallback()
    
    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    scheduler = OneCycleLR(
        optimizer,
        learning_rate,
        epochs=num_epochs,
        steps_per_epoch=math.ceil(len(train_dataset) / batch_size),
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[early_stopping_callback, tracking_callback],
        optimizers=(optimizer, scheduler),
        compute_metrics=compute_metrics,
    )

    print("\nStarting few-shot training...\n")
    train_output = trainer.train()
    print("\ntrain_output\n")
    print(train_output)
    train_metrics = train_output.metrics 

    training_time = float(train_metrics.get("train_runtime", 0.0))  # seconds

    n_total_points   = len(df)
    n_train_points   = int(n_total_points * split_config['train'])
    n_train_windows  = len(train_dataset)

    def per100(val, denom):
        return float("nan") if denom <= 0 else val / (denom / 100.0)

    train_time_per100_points_s  = per100(training_time, n_train_points)
    train_time_per100_windows_s = per100(training_time, n_train_windows)
    
    # Evaluation
    print("+" * 20, f"Test MSE after few-shot {fewshot_percent}% fine-tuning", "+" * 20)
    eval_results = trainer.evaluate(test_dataset)
    print("\neval_results\n")
    print(eval_results)
    print("+" * 40)

    eval_runtime = float(eval_results.get("eval_runtime", 0.0))  # seconds for full eval loop
    n_eval_windows = int(len(test_dataset))                         # each item is one sliding window
    n_test_points  = int(len(df) * split_config["test"])            # raw rows in test segment

    def per100(val, denom):
        return float("nan") if denom <= 0 else val / (denom / 100.0)

    eval_time_per100_points_s  = per100(eval_runtime, n_test_points)
    eval_time_per100_windows_s = per100(eval_runtime, n_eval_windows)

    # plot
    if save_plots:
        plot_predictions(
            model=trainer.model,
            dset=train_dataset,
            plot_dir=output_dir,
            timestamp_column=timestamp_column,
            plot_prefix="test_fewshot",
            indices=[5, 1090, 100, 300, 600, 800, 1000, 1500],
            channel=0,
        )
    
    results = {
        'TS_ATTRIBUTE': target_attr,
        'FEWSHOT_PERCENT': fewshot_percent,
        'EVAL_TIME': eval_results['eval_runtime'],
        "EVAL_TIME_PER100_POINTS_S": eval_time_per100_points_s,
        "EVAL_TIME_PER100_WINDOWS_S": eval_time_per100_windows_s,
        'EVAL_SAMPLES_PER_SEC': eval_results.get('eval_samples_per_second'),
        'EVAL_STEPS_PER_SEC': eval_results.get('eval_steps_per_second'),
        "TRAINING_TIME": float(train_metrics.get("train_runtime", 0.0)),
        "TRAIN_SAMPLES_PER_SEC": train_metrics.get("train_samples_per_second"),
        "TRAIN_STEPS_PER_SEC": train_metrics.get("train_steps_per_second"),
        "TRAIN_LOSS": train_metrics.get("train_loss"),
        "TRAIN_TIME_PER100_POINTS_S": train_time_per100_points_s,
        "TRAIN_TIME_PER100_WINDOWS_S": train_time_per100_windows_s,
        'METRICS': {
            'rmse': eval_results['eval_rmse'],
            'mse': eval_results['eval_mse'],
            'mae': eval_results['eval_mae'],
            'r2': eval_results['eval_r2'],
        },
        'CONTEXT_LENGTH': context_length,
        'PREDICTION_LENGTH': prediction_length,
        'TEST_SAMPLES': len(test_dataset),
    }
    
    return results

# =============================================================================
# RESULT SAVING FUNCTIONS
# =============================================================================

def save_results_batch(results_batch, output_dir, batch_number, context_length, prediction_length, fewshot_percent):
    """Save a batch of results to CSV only"""
    if not results_batch:
        return
    
    # Create CSV summary for this batch
    successful_results = [r for r in results_batch if 'ERROR' not in r]
    
    if successful_results:
        summary_data = []
        for result in successful_results:
            summary_data.append({
                'TS_ID': result.get('FILE_ID', 'unknown'),
                'TS_ATTRIBUTE': result['TS_ATTRIBUTE'],
                'FEWSHOT_PERCENT': fewshot_percent,
                'EVAL_TIME': result['EVAL_TIME'],
                "EVAL_TIME_PER100_POINTS_S": result['EVAL_TIME_PER100_POINTS_S'],
                "EVAL_TIME_PER100_WINDOWS_S": result['EVAL_TIME_PER100_WINDOWS_S'],
                'EVAL_SAMPLES_PER_SEC': result['EVAL_SAMPLES_PER_SEC'],
                'EVAL_STEPS_PER_SEC': result['EVAL_STEPS_PER_SEC'],
                "TRAINING_TIME": result['TRAINING_TIME'],
                "TRAIN_SAMPLES_PER_SEC": result['TRAIN_SAMPLES_PER_SEC'],
                "TRAIN_STEPS_PER_SEC": result['TRAIN_STEPS_PER_SEC'],
                "TRAIN_LOSS": result['TRAIN_LOSS'],
                "TRAIN_TIME_PER100_POINTS_S": result['TRAIN_TIME_PER100_POINTS_S'],
                "TRAIN_TIME_PER100_WINDOWS_S": result['TRAIN_TIME_PER100_WINDOWS_S'],
                'RMSE': result['METRICS']['rmse'],
                'MAE': result['METRICS']['mae'],
                'MSE': result['METRICS']['mse'],
                'R2': result['METRICS']['r2'],
                'CONTEXT_LENGTH': context_length,
                'PREDICTION_LENGTH': prediction_length,
                'TEST_SAMPLES': result['TEST_SAMPLES']
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        # Append to CSV
        comprehensive_csv = os.path.join(output_dir, "ttm_comprehensive_results.csv")
        
        # Write header if this is the first batch
        write_header = not os.path.exists(comprehensive_csv)
        summary_df.to_csv(comprehensive_csv, mode='a', header=write_header, index=False)
    
    return len(results_batch)


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================

def run_evaluation(args):
    """
    Run TTM evaluation with incremental saving
    """
    
    # Get file IDs
    if args.file_ids is not None:
        file_ids = args.file_ids
    else:
        file_ids = get_all_file_ids(args.data_group, args.aggregation_level)
    
    # Get target attributes based on arguments
    target_attributes = args.target_attributes
    
    print(f"\n{'='*60}")
    print(f"Experiment Configs")
    print(f"{'='*60}")
    print(f"Group: {args.data_group}, Aggregation: {args.aggregation_level}")
    print(f"Files: {len(file_ids)} total files")
    print(f"Target Attributes: {target_attributes}")
    print(f"Conditional columns: {args.conditional_columns}")
    print(f"Observable columns: {args.observable_columns}")
    print(f"Save frequency: Every {args.save_every_n_files} files")
    print(f"Context Length: {args.context_length}, Prediction Length: {args.prediction_length}")
    print(f"Batch Size: {args.batch_size}, Scaler: {args.scaler_type}, Scaling: {args.scaling}")
    print(f"Splits: Train={args.train_split}, Val={args.val_split}, Test={args.test_split}")
    print(f"Fewshot percent value is: {args.fewshot_percent}")
    print(f"Save plots: {args.save_plots} (total files: {len(file_ids)})")
    
    # Create timestamped output directory
    if args.timestamp is not None:
        timestamp = args.timestamp
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = RESULTS_DIR / timestamp
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_dir = str(output_dir)
    
    # Save configuration to output directory
    config_info = vars(args)
    config_info['total_files'] = len(file_ids)
    config_info['file_ids'] = file_ids
    config_info['seed'] = SEED
    
    config_file = os.path.join(output_dir, "experiment_config.json")
    with open(config_file, 'w') as f:
        json.dump(config_info, f, indent=2)
    
    # Initialize tracking variables
    all_results = []
    batch_results = []
    files_processed = 0
    batch_number = 1

    split_config = {"train": args.train_split, "val": args.val_split, "test": args.test_split}
    
    # Process each file
    for file_idx, file_id in enumerate(file_ids, 1):
        print(f"\n{'='*60}")
        print(f"Processing File {file_idx}/{len(file_ids)}: {file_id}")
        print(f"{'='*60}")
        
        try:
            # Load preprocessed data
            data_path = os.path.join(PROCESSED_DATA_DIR, args.data_group, args.aggregation_level, f"{file_id}.csv")
            
            # Load data
            df = load_processed_data(data_path)

            # Validate data length - skip this file if too short
            if not validate_data_length(df, file_id, output_dir, args.context_length, args.prediction_length, split_config):
                print(f"  Skipping file {file_id} due to insufficient data length")
                continue
            
            # Evaluate each target attribute for this file
            file_results = []
            
            # Single-target mode: evaluate each target attribute separately
            for attr_idx, target_attr in enumerate(target_attributes, 1):
                print(f"  [{attr_idx}/{len(target_attributes)}] {target_attr}")
                
                try:
                    # Run evaluation
                    if args.fewshot_percent == 0:
                        results = zeroshot_evaluate_ttm(
                            target_attr, df, output_dir, file_id,
                            args.context_length, args.prediction_length, args.batch_size,
                            args.scaling, args.scaler_type, split_config,
                            args.save_plots, args.fewshot_percent,
                            args.conditional_columns, args.observable_columns
                        )
                    else:
                        results = fewshot_evaluate_ttm(
                            target_attr, df, output_dir, file_id,
                            args.context_length, args.prediction_length, args.batch_size,
                            args.scaling, args.scaler_type, split_config,
                            args.save_plots, args.fewshot_percent,
                            args.conditional_columns, args.observable_columns
                        )
                    
                    # Add file ID to results
                    results['FILE_ID'] = file_id
                    file_results.append(results)
                    
                except Exception as e:
                    print(f"    Error: {e}")
                    # Add error result
                    error_result = {
                        'FILE_ID': file_id,
                        'TS_ATTRIBUTE': target_attr,
                        'ERROR': str(e),
                        'TIMESTAMP': datetime.now().isoformat()
                    }
                    file_results.append(error_result)
            
            # Add this file's results to batch
            batch_results.extend(file_results)
            all_results.extend(file_results)
            files_processed += 1
            
            # Save batch if we've reached the save interval
            if files_processed % args.save_every_n_files == 0:
                save_results_batch(batch_results, output_dir, batch_number, args.context_length, args.prediction_length, args.fewshot_percent)
                batch_results = []  # Clear batch
                batch_number += 1
        
        except Exception as e:
            print(f"  Error processing file {file_id}: {e}")
            files_processed += 1
    
    # Save any remaining results in the final batch
    if batch_results:
        save_results_batch(batch_results, output_dir, batch_number, args.context_length, args.prediction_length, args.fewshot_percent)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Total files processed: {files_processed}")
    print(f"Total evaluations: {len(all_results)}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")

    return all_results

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function"""
    
    # Parse command line arguments
    parser = get_args_parser()
    args = parser.parse_args()
    
    print("\nCommand line arguments parsed successfully.")
    
    # Set seed for reproducibility
    set_seed(SEED)
    
    # Create results directories if they don't exist
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # Run evaluation
    results = run_evaluation(args)
    
    return results

if __name__ == "__main__":
    results = main()
