#!/usr/bin/env python3
"""
Time Series Preprocessing Script
Handles temporal feature engineering and data loading & time merging for multiple time series files.
"""

import os
import glob
import argparse
import pandas as pd
from datetime import datetime
from pathlib import Path
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def get_args_parser():
    """Create argument parser for preprocessing parameters"""
    parser = argparse.ArgumentParser(description='Time Series Preprocessing Script')
    
    parser.add_argument('data_dir', type=str,
                       help='Path to directory containing time series CSV files')
    parser.add_argument('time_file', type=str,
                       help='Path to the time file (CSV with id_time and time columns)')
    parser.add_argument('output_dir', type=str,
                       help='Directory to save processed time series files')
    parser.add_argument('--weekends_holidays_file', type=str, required=True,
                       help='Path to weekends and holidays CSV file')
    
    return parser

# =============================================================================
# DATA PROCESSING FUNCTIONS
# =============================================================================

def load_weekends_holidays(file_path):
    """Load weekends and holidays data"""
    print(f"Loading weekends and holidays from: {file_path}")
    
    df_calendar = pd.read_csv(file_path)
    df_calendar['Date'] = pd.to_datetime(df_calendar['Date'])
    
    weekend_dates = set(df_calendar[df_calendar['Type'] == 'Weekend']['Date'].dt.date)
    holiday_dates = set(df_calendar[df_calendar['Type'] == 'Holiday']['Date'].dt.date)
    
    print(f"Loaded {len(weekend_dates)} weekend dates and {len(holiday_dates)} holiday dates")
    return weekend_dates, holiday_dates

def add_temporal_features(df, weekend_dates, holiday_dates):
    """Add temporal features - only weekends and holidays binary flags"""
    df = df.copy()
    
    # Convert to datetime and handle timezone
    df['time'] = pd.to_datetime(df['time'], utc=True)
    
    # Convert to timezone-naive for date comparison (use UTC time)
    # This ensures consistent date extraction regardless of original timezone
    df_time_utc = df['time'].dt.tz_convert('UTC').dt.tz_localize(None)
    
    # Calendar features - only weekends and holidays
    df['is_weekend'] = df_time_utc.dt.date.apply(lambda x: x in weekend_dates).astype(int)
    df['is_holiday'] = df_time_utc.dt.date.apply(lambda x: x in holiday_dates).astype(int)
    
    return df

def fill_missing_values(train_df, train_time_ids):
    """Handle missing time periods in the data. Missing values are filled with zeros"""
    missing_time_ids = train_time_ids[~train_time_ids.isin(train_df.id_time)]
    
    if len(missing_time_ids) == 0:
        return train_df
    
    # Create DataFrame for missing time periods
    df_missing = pd.DataFrame()
    df_missing['id_time'] = missing_time_ids.values
    
    # Fill all other columns with 0
    for column in train_df.columns:
        if column != "id_time":
            df_missing[column] = 0  # Zero imputation
    
    # Combine and sort
    result_df = pd.concat([train_df, df_missing], ignore_index=True)
    result_df = result_df.sort_values(by="id_time").reset_index(drop=True)
    
    return result_df[train_df.columns]  # Maintain original column order

def process_single_file(data_path, df_times, weekend_dates, holiday_dates):
    """Process a single time series file"""
    
    # Load time series file
    df = pd.read_csv(data_path)
    
    # Check if file has data
    if len(df) == 0:
        print(f"    Warning: No data points found in {data_path}")
        return None
    
    # Find traffic start information
    traffic_start_time_id = df['id_time'].min()
    
    # Find corresponding time information
    time_matches = df_times[df_times['id_time'] == traffic_start_time_id]
    if len(time_matches) == 0:
        print(f"    Warning: Traffic start time_id {traffic_start_time_id} not found in time file")
        return None
        
    first_time = time_matches['time'].iloc[0]
    print(f"    Traffic starts at id_time: {traffic_start_time_id}, time: {first_time}")
    
    # Create subset of times starting from traffic start
    df_times_subset = df_times[df_times['id_time'] >= traffic_start_time_id].reset_index(drop=True)
    print(f"    Using time range from traffic start: {len(df_times_subset)} time points")
    
    # Fill missing values only for the traffic period (zero imputation)
    df_filled = fill_missing_values(df, df_times_subset['id_time'])
    
    # Add time column from the subset
    df_filled['time'] = df_times_subset['time'].values
    
    # Reorder columns (time first)
    df_final = df_filled[['time'] + [col for col in df_filled.columns if col != 'time']]

    # Add temporal features
    df_final = add_temporal_features(df_final, weekend_dates, holiday_dates)
    
    print(f"    Processed data shape: {df_final.shape}")
    print(f"    Date range: {df_final['time'].min()} to {df_final['time'].max()}")
    
    return df_final

# =============================================================================
# MAIN PREPROCESSING FUNCTION
# =============================================================================

def preprocess_all_files(data_dir, time_file, output_dir, weekends_holidays_file):
    """
    Preprocess all time series files in the given directory
    
    Args:
        data_dir: Directory containing time series CSV files (flat structure)
        time_file: Path to time file with id_time and time columns
        output_dir: Directory to save processed files
        weekends_holidays_file: Path to weekends and holidays CSV
    """
    
    print(f"Starting preprocessing...")
    print(f"Data directory: {data_dir}")
    print(f"Time file: {time_file}")
    print(f"Output directory: {output_dir}")
    print(f"Weekends/holidays file: {weekends_holidays_file}")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load weekends and holidays
    weekend_dates, holiday_dates = load_weekends_holidays(weekends_holidays_file)
    
    # Load time file with proper timezone handling
    print(f"\nLoading time file: {time_file}")
    df_times = pd.read_csv(time_file)
    # Parse timestamps with UTC flag to handle timezone-aware timestamps
    df_times['time'] = pd.to_datetime(df_times['time'], utc=True)
    print(f"Time file loaded: {len(df_times)} time points")
    print(f"Time range: {df_times['time'].min()} to {df_times['time'].max()}")
    
    # Find all CSV files in the data directory (flat structure)
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    csv_files.sort()  # Sort for consistent processing order
    
    print(f"\nFound {len(csv_files)} CSV files to process")
    
    # Process each file
    processed_count = 0
    error_count = 0
    empty_count = 0
    empty_files = []
    
    # Create log file for tracking
    log_file = os.path.join(output_dir, "preprocessing_log.txt")
    
    with open(log_file, 'w') as log:
        log.write(f"Preprocessing started at: {datetime.now()}\n")
        log.write(f"Data directory: {data_dir}\n")
        log.write(f"Time file: {time_file}\n")
        log.write(f"Total files found: {len(csv_files)}\n\n")
        
        for file_idx, file_path in enumerate(csv_files, 1):
            filename = os.path.basename(file_path)
            
            print(f"\n[{file_idx}/{len(csv_files)}] Processing: {filename}")
            log.write(f"[{file_idx}/{len(csv_files)}] Processing: {filename}\n")
            
            try:
                # Process the file
                processed_df = process_single_file(file_path, df_times, weekend_dates, holiday_dates)
                
                if processed_df is not None and len(processed_df) > 0:
                    # Save processed file with same name in output directory
                    output_path = os.path.join(output_dir, filename)
                    processed_df.to_csv(output_path, index=False)
                    
                    processed_count += 1
                    print(f"    Saved to: {output_path}")
                    log.write(f"    Saved to: {output_path}\n")
                else:
                    empty_count += 1
                    empty_files.append(filename)
                    print(f"    Skipped (empty or no valid data)")
                    log.write(f"    Skipped (empty or no valid data)\n")
                    
            except Exception as e:
                error_count += 1
                error_msg = f"    Error: {str(e)}"
                print(error_msg)
                log.write(error_msg + "\n")
        
        # Write summary
        summary = f"""
Preprocessing completed at: {datetime.now()}
Total files found: {len(csv_files)}
Successfully processed: {processed_count}
Empty/invalid files: {empty_count}
Errors: {error_count}
"""
        print(summary)
        log.write(summary)

        if empty_files:
            log.write("Empty/invalid file list:\n")
            for name in empty_files:
                log.write(f"  - {name}\n")
    
    # Create summary CSV
    summary_df = pd.DataFrame({
        'metric': ['total_files', 'processed', 'empty', 'errors'],
        'count': [len(csv_files), processed_count, empty_count, error_count]
    })
    summary_df.to_csv(os.path.join(output_dir, "preprocessing_summary.csv"), index=False)
    
    return {
        'total_files': len(csv_files),
        'processed': processed_count,
        'empty': empty_count,
        'errors': error_count
    }

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function"""
    
    # Parse command line arguments
    parser = get_args_parser()
    args = parser.parse_args()
    
    # Validate input paths
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory does not exist: {args.data_dir}")
    
    if not os.path.exists(args.time_file):
        raise ValueError(f"Time file does not exist: {args.time_file}")
        
    if not os.path.exists(args.weekends_holidays_file):
        raise ValueError(f"Weekends/holidays file does not exist: {args.weekends_holidays_file}")
    
    print("Arguments validated successfully.")
    
    # Run preprocessing
    results = preprocess_all_files(
        data_dir=args.data_dir,
        time_file=args.time_file,
        output_dir=args.output_dir,
        weekends_holidays_file=args.weekends_holidays_file
    )
    
    print(f"\n{'='*60}")
    print("PREPROCESSING COMPLETED")
    print(f"Results: {results}")
    print(f"Processed files saved to: {args.output_dir}")
    print(f"{'='*60}")
    
    return results

if __name__ == "__main__":
    results = main()
