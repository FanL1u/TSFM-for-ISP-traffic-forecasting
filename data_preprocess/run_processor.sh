#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# - agg_1_hour: institutions, institution_subnets, ip_addresses_sample
# - agg_10_minutes: institutions

python processor.py \
    "$ROOT_DIR/dataset/institutions/agg_1_hour" \
    "$ROOT_DIR/dataset/times/times_1_hour.csv" \
    "$ROOT_DIR/processed_data/institutions/agg_1_hour" \
    --weekends_holidays_file "$ROOT_DIR/dataset/weekends_and_holidays.csv"

python processor.py \
    "$ROOT_DIR/dataset/institution_subnets/agg_1_hour" \
    "$ROOT_DIR/dataset/times/times_1_hour.csv" \
    "$ROOT_DIR/processed_data/institution_subnets/agg_1_hour" \
    --weekends_holidays_file "$ROOT_DIR/dataset/weekends_and_holidays.csv"

python processor.py \
    "$ROOT_DIR/dataset/ip_addresses_sample/agg_1_hour" \
    "$ROOT_DIR/dataset/times/times_1_hour.csv" \
    "$ROOT_DIR/processed_data/ip_addresses_sample/agg_1_hour" \
    --weekends_holidays_file "$ROOT_DIR/dataset/weekends_and_holidays.csv"

python processor.py \
    "$ROOT_DIR/dataset/institutions/agg_10_minutes" \
    "$ROOT_DIR/dataset/times/times_10_minutes.csv" \
    "$ROOT_DIR/processed_data/institutions/agg_10_minutes" \
    --weekends_holidays_file "$ROOT_DIR/dataset/weekends_and_holidays.csv"
