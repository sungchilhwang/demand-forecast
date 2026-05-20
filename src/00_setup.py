import subprocess, sys

packages = [
    "prophet",
    "lightgbm",
    "xgboost",
    "statsmodels",
    "scikit-learn",
    "shap",
    "openpyxl",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "holidays",
    "optuna",
]

for pkg in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print(f"✅ {pkg} installed")

print("\n✅ 모든 패키지 설치 완료")
