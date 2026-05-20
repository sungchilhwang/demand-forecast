import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import openpyxl
import pandas as pd
import argparse

def fill_submission(template_path, predictions: dict, output_path: str):
    wb = openpyxl.load_workbook(template_path)
    ws = wb.active
    filled = 0

    for row in ws.iter_rows(min_row=2):
        date_cell, demand_cell = row[0], row[2]
        if date_cell.value is None:
            continue
        date_str = pd.Timestamp(date_cell.value).strftime('%Y-%m-%d')
        if date_str in predictions:
            demand_cell.value = int(predictions[date_str])
            filled += 1
            print(f"  {date_str} ({row[1].value}): {predictions[date_str]:,}")

    wb.save(output_path)
    print(f"\n✅ {filled}일 기입 완료 → {output_path}")

def validate_submission(output_path: str):
    wb = openpyxl.load_workbook(output_path, read_only=True)
    empty = [r for r in wb.active.iter_rows(values_only=True)
             if r[0] is not None and r[2] is None]
    if empty:
        print(f"❌ 미기입 {len(empty)}개 행 발견")
    else:
        print("✅ 28일 전체 기입 완료 — 제출 준비 완료")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='output/retail_sales_history_submitted.xlsx')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)
    pred_path = 'output/predictions.csv'

    if not os.path.exists(pred_path):
        print("❌ output/predictions.csv 없음. 07_ensemble.py를 먼저 실행하세요.")
        sys.exit(1)

    pred_df = pd.read_csv(pred_path)
    predictions = dict(zip(pred_df['date'], pred_df['demand_forecast'].astype(int)))

    fill_submission('data/retail_sales_history.xlsx', predictions, args.output)
    validate_submission(args.output)
