import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_data

plt.rcParams['font.family'] = 'DejaVu Sans'

df = load_data()
print("=" * 60)
print("EDA 리포트")
print("=" * 60)
print(f"전체 기간: {df['date'].min().date()} ~ {df['date'].max().date()}")
print(f"총 일수:   {len(df)}일")
print(f"평균 판매: {df['demand'].mean():.0f} | 표준편차: {df['demand'].std():.0f}")
print(f"최대:      {df['demand'].max()} | 최소: {df['demand'].min()}")
print()

dow_map = {0:'월',1:'화',2:'수',3:'목',4:'금',5:'토',6:'일'}
df['dow_num'] = df['date'].dt.dayofweek
print("요일별 평균 판매량:")
for d, name in dow_map.items():
    mean_val = df[df['dow_num'] == d]['demand'].mean()
    print(f"  {name}: {mean_val:.0f}")

print()
print("연도별 평균:")
for y, g in df.groupby(df['date'].dt.year):
    print(f"  {y}: {g['demand'].mean():.0f}")

print()
print("공휴일 효과:")
print(f"  일반일:  {df[df['nat_holiday']==0]['demand'].mean():.0f}")
print(f"  공휴일:  {df[df['nat_holiday']==1]['demand'].mean():.0f}")
print(f"  day_off: {df[df['day_off']==1]['demand'].mean():.0f}")

os.makedirs('output', exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0,0].plot(df['date'], df['demand'], alpha=0.6, linewidth=0.5)
axes[0,0].set_title('전체 판매량 시계열')
axes[0,0].set_xlabel('날짜')

dow_avg = df.groupby('dow_num')['demand'].mean()
axes[0,1].bar([dow_map[i] for i in range(7)], [dow_avg.get(i, 0) for i in range(7)], color='steelblue')
axes[0,1].set_title('요일별 평균 판매량')

month_avg = df.groupby(df['date'].dt.month)['demand'].mean()
axes[1,0].bar(range(1,13), [month_avg.get(m, 0) for m in range(1,13)], color='salmon')
axes[1,0].set_title('월별 평균 판매량')
axes[1,0].set_xlabel('월')

year_avg = df.groupby(df['date'].dt.year)['demand'].mean()
axes[1,1].plot(year_avg.index, year_avg.values, 'o-', color='green')
axes[1,1].set_title('연도별 평균 판매량 (트렌드)')

plt.tight_layout()
plt.savefig('output/eda_report.png', dpi=150)
plt.close()
print("\n✅ EDA 차트 저장: output/eda_report.png")
