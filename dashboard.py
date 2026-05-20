import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
os.chdir(os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json, io, subprocess

st.set_page_config(
    page_title="소매 판매 수요예측 대시보드",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown('<meta name="google" content="notranslate">', unsafe_allow_html=True)

st.markdown("""
<style>
.metric-card {
    background: #f8f9fa; border-radius: 10px;
    padding: 16px 20px; border-left: 4px solid #4C72B0; margin-bottom: 8px;
}
.metric-title { font-size: 13px; color: #666; margin-bottom: 4px; }
.metric-value { font-size: 28px; font-weight: 700; color: #1a1a2e; }
.metric-sub   { font-size: 12px; color: #888; margin-top: 2px; }
.upload-box {
    background: #1e2a3a; border: 1.5px dashed #4C72B0;
    border-radius: 8px; padding: 12px; margin: 8px 0;
}
section[data-testid="stSidebar"] { background: #1a1a2e; }
section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
</style>
""", unsafe_allow_html=True)

PYTHON = r"C:\Users\user\anaconda3\envs\demand_forecast\python.exe"
DOW_KR = {0:'월', 1:'화', 2:'수', 3:'목', 4:'금', 5:'토', 6:'일'}
MODEL_COLOR = {
    'LightGBM': '#4C72B0', 'Prophet': '#DD8452',
    'XGBoost':  '#55A868', 'SARIMA':  '#C44E52', '앙상블': '#1a1a2e',
}

# ── CSV 파싱 유틸 ─────────────────────────────────────────────────────────
REQUIRED_COLS = ['date', 'demand']
COL_ALIASES = {
    'date':         ['date', 'Date', 'DATE', '날짜', 'ds'],
    'dow':          ['dow', 'Day-of-Week', 'day_of_week', 'dayofweek', '요일'],
    'demand':       ['demand', 'Demand', 'DEMAND', '판매량', 'y', 'sales'],
    'day_off':      ['day_off', 'Day-off', 'dayoff', '휴무', 'holiday_off'],
    'nat_holiday':  ['nat_holiday', 'National-Holiday', 'national_holiday', '공휴일'],
}

def detect_and_rename(df: pd.DataFrame):
    """업로드 CSV의 컬럼명을 내부 표준명으로 자동 매핑."""
    rename_map = {}
    for std, aliases in COL_ALIASES.items():
        for col in df.columns:
            if col in aliases:
                rename_map[col] = std
                break
    df = df.rename(columns=rename_map)
    # 없는 선택 컬럼은 기본값으로 채움
    if 'day_off'     not in df.columns: df['day_off']     = 0
    if 'nat_holiday' not in df.columns: df['nat_holiday'] = 0
    if 'dow'         not in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['dow']  = df['date'].dt.strftime('%A')
    df['date'] = pd.to_datetime(df['date'])
    df['demand'] = pd.to_numeric(df['demand'], errors='coerce')
    return df

def validate_df(df: pd.DataFrame):
    errors = []
    for col in REQUIRED_COLS:
        if col not in df.columns:
            errors.append(f"필수 컬럼 누락: `{col}`")
    if 'date' in df.columns and df['date'].isna().any():
        errors.append("날짜 파싱 실패 행이 있습니다.")
    if 'demand' in df.columns and df['demand'].isna().sum() > len(df) * 0.5:
        errors.append("판매량(demand) 결측이 50% 초과입니다.")
    return errors

# ── 기본 데이터 로드 ─────────────────────────────────────────────────────
@st.cache_data
def load_default_history():
    from preprocess import load_data
    df = load_data()
    df['dow_num']    = df['date'].dt.dayofweek
    df['year']       = df['date'].dt.year
    df['month']      = df['date'].dt.month
    df['is_weekend'] = df['dow_num'] >= 5
    return df

@st.cache_data
def load_predictions_from_disk():
    preds = {}
    for name, path in [
        ('LightGBM', 'output/lgb_predictions.csv'),
        ('Prophet',  'output/prophet_predictions.csv'),
        ('XGBoost',  'output/xgb_predictions.csv'),
        ('SARIMA',   'output/sarima_predictions.csv'),
        ('앙상블',   'output/predictions.csv'),
    ]:
        if os.path.exists(path):
            d = pd.read_csv(path)
            d['date'] = pd.to_datetime(d['date'])
            preds[name] = d
    return preds

@st.cache_data
def load_cv_weights():
    if os.path.exists('output/cv_weights.json'):
        with open('output/cv_weights.json') as f:
            return json.load(f)
    return None

@st.cache_data
def load_best_params():
    result = {}
    for name, path in [('LightGBM','output/lgb_best_params.json'),
                        ('XGBoost', 'output/xgb_best_params.json')]:
        if os.path.exists(path):
            with open(path) as f:
                result[name] = json.load(f)
    return result

# ── session_state 초기화 ──────────────────────────────────────────────────
if 'uploaded_df'  not in st.session_state: st.session_state.uploaded_df  = None
if 'upload_name'  not in st.session_state: st.session_state.upload_name  = None
if 'custom_preds' not in st.session_state: st.session_state.custom_preds = None
if 'run_log'      not in st.session_state: st.session_state.run_log      = []
if 'cfg_horizon'  not in st.session_state: st.session_state.cfg_horizon  = 28
if 'cfg_models'   not in st.session_state: st.session_state.cfg_models   = ['Prophet','LightGBM','XGBoost','SARIMA']
if 'cfg_dirty'    not in st.session_state: st.session_state.cfg_dirty    = False
if 'cfg_data_key' not in st.session_state: st.session_state.cfg_data_key = None

# ── 설정 저장 ─────────────────────────────────────────────────────────────
MODEL_KEY = {'Prophet':'prophet','LightGBM':'lgb','XGBoost':'xgb','SARIMA':'sarima'}

def write_config(train_start, train_end, horizon, selected_models):
    cfg = {
        'train_start':       str(train_start),
        'train_end':         str(train_end),
        'forecast_horizon':  horizon,
        'models':            [MODEL_KEY[m] for m in selected_models],
    }
    os.makedirs('output', exist_ok=True)
    with open('output/run_config.json', 'w') as f:
        json.dump(cfg, f, indent=2)

# ── 파이프라인 실행 ───────────────────────────────────────────────────────
def run_pipeline(selected_models, progress_bar, status_text):
    model_scripts = {
        'Prophet':  ('Prophet 학습 중...',  'src/03_prophet.py'),
        'LightGBM': ('LightGBM 학습 중...', 'src/04_lightgbm.py'),
        'XGBoost':  ('XGBoost 학습 중...',  'src/05_xgboost.py'),
        'SARIMA':   ('SARIMA 학습 중...',   'src/06_sarima.py'),
    }
    scripts = [(msg, scr) for m, (msg, scr) in model_scripts.items() if m in selected_models]
    scripts.append(('앙상블 실행 중...', 'src/07_ensemble.py'))

    logs = []
    env  = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONPATH': 'src'}
    for i, (msg, scr) in enumerate(scripts):
        status_text.markdown(f"**{msg}**")
        progress_bar.progress(i / len(scripts))
        result = subprocess.run(
            [PYTHON, scr],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            cwd=os.getcwd(), env=env,
        )
        logs.append(f"[{scr}]\n{result.stdout[-800:] if result.stdout else ''}"
                    f"{result.stderr[-400:] if result.stderr else ''}")
        if result.returncode != 0 and 'sarima' not in scr.lower():
            status_text.error(f"{scr} 실패")
    progress_bar.progress(1.0)
    status_text.success("예측 완료!")
    return logs

# ── 현재 활성 데이터 결정 ─────────────────────────────────────────────────
default_hist = load_default_history()
cv_data      = load_cv_weights()
params       = load_best_params()

if st.session_state.uploaded_df is not None:
    hist_df  = st.session_state.uploaded_df
    is_custom = True
    preds    = st.session_state.custom_preds or load_predictions_from_disk()
else:
    hist_df  = default_hist
    is_custom = False
    preds    = load_predictions_from_disk()

train_df = hist_df[hist_df['demand'].notna() & (hist_df['demand'] > 0)].copy()


# ════════════════════════════════════════════════════════════════════════
# 사이드바
# ════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛒 수요예측 시스템")
    st.markdown("---")
    page = st.radio(
        "메뉴",
        ["📈 예측 결과", "🔍 과거 데이터 분석", "🤖 모델 성능 비교"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # ── CSV 업로드 ────────────────────────────────────────────────────
    st.markdown("### 📂 데이터 업로드")
    uploaded_file = st.file_uploader(
        "CSV 파일을 드래그하거나 클릭해서 업로드",
        type=["csv"],
        help="컬럼: date, demand 필수 / dow, day_off, nat_holiday 선택",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            raw    = pd.read_csv(uploaded_file)
            parsed = detect_and_rename(raw)
            errors = validate_df(parsed)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                parsed['dow_num']    = parsed['date'].dt.dayofweek
                parsed['year']       = parsed['date'].dt.year
                parsed['month']      = parsed['date'].dt.month
                parsed['is_weekend'] = parsed['dow_num'] >= 5

                if st.session_state.upload_name != uploaded_file.name:
                    st.session_state.uploaded_df  = parsed
                    st.session_state.upload_name  = uploaded_file.name
                    st.session_state.custom_preds = None
                    st.session_state.run_log      = []
                    st.session_state.cfg_dirty    = True
                    st.session_state.cfg_data_key = None   # 날짜 기본값 재설정 트리거
                    parsed[['date','dow','demand','day_off','nat_holiday']].to_excel(
                        'data/retail_sales_history.xlsx', index=False
                    )
                    st.cache_data.clear()

                st.success(f"✅ {uploaded_file.name}")
                st.caption(f"{len(parsed):,}행 · {parsed['date'].min().date()} ~ {parsed['date'].max().date()}")
                with st.expander("컬럼 매핑 확인"):
                    st.dataframe(parsed[['date','demand','day_off','nat_holiday']].head(5))
        except Exception as ex:
            st.error(f"파일 파싱 오류: {ex}")

    if st.session_state.uploaded_df is not None:
        if st.button("↩ 기본 데이터로 복원", use_container_width=True):
            st.session_state.uploaded_df  = None
            st.session_state.upload_name  = None
            st.session_state.custom_preds = None
            st.session_state.run_log      = []
            st.session_state.cfg_data_key = None
            import shutil
            if os.path.exists('data/.retail_sales_history_backup.xlsx'):
                shutil.copy('data/.retail_sales_history_backup.xlsx',
                            'data/retail_sales_history.xlsx')
            st.cache_data.clear()
            st.rerun()

    st.markdown("---")

    # ── 분석 설정 ─────────────────────────────────────────────────────
    st.markdown("### ⚙️ 분석 설정")

    # 데이터가 바뀌면 날짜 기본값을 데이터에 맞게 리셋
    _data_key = st.session_state.upload_name or "default"
    if st.session_state.cfg_data_key != _data_key:
        _valid = hist_df[hist_df['demand'].notna() & (hist_df['demand'] > 0)]['date']
        st.session_state.cfg_train_start = _valid.min().date()
        st.session_state.cfg_train_end   = _valid.max().date()
        st.session_state.cfg_data_key    = _data_key

    _min_d = hist_df['date'].min().date()
    _max_d = hist_df['date'].max().date()

    # 학습 데이터 기간
    st.markdown("**학습 데이터 기간**")
    _col1, _col2 = st.columns(2)
    with _col1:
        cfg_train_start = st.date_input(
            "시작", value=st.session_state.cfg_train_start,
            min_value=_min_d, max_value=_max_d, key="w_train_start",
        )
    with _col2:
        cfg_train_end = st.date_input(
            "종료", value=st.session_state.cfg_train_end,
            min_value=_min_d, max_value=_max_d, key="w_train_end",
        )

    # 예측 기간
    cfg_horizon = st.slider("예측 기간 (일)", 7, 90,
                             st.session_state.cfg_horizon, key="w_horizon")

    # 사용 모델 선택
    ALL_MODELS = ['Prophet', 'LightGBM', 'XGBoost', 'SARIMA']
    cfg_models = st.multiselect(
        "사용 모델 선택", ALL_MODELS,
        default=st.session_state.cfg_models, key="w_models",
    )
    if not cfg_models:
        st.warning("최소 1개 모델을 선택해야 합니다.")
        cfg_models = ['LightGBM']

    # 설정 변경 감지
    _prev = (st.session_state.cfg_train_start, st.session_state.cfg_train_end,
             st.session_state.cfg_horizon,      tuple(st.session_state.cfg_models))
    _curr = (cfg_train_start, cfg_train_end, cfg_horizon, tuple(cfg_models))
    if _curr != _prev:
        st.session_state.cfg_dirty = True

    # 설정값 세션에 저장
    st.session_state.cfg_train_start = cfg_train_start
    st.session_state.cfg_train_end   = cfg_train_end
    st.session_state.cfg_horizon     = cfg_horizon
    st.session_state.cfg_models      = cfg_models

    if st.session_state.cfg_dirty:
        st.info("설정이 변경되었습니다. 예측을 재실행하세요.")

    st.markdown("---")

    # ── 예측 실행 버튼 ────────────────────────────────────────────────
    if cfg_train_start >= cfg_train_end:
        st.error("학습 종료일이 시작일보다 늦어야 합니다.")
    else:
        if st.button("🚀 예측 실행", use_container_width=True, type="primary"):
            write_config(cfg_train_start, cfg_train_end, cfg_horizon, cfg_models)
            prog = st.progress(0)
            stxt = st.empty()
            logs = run_pipeline(cfg_models, prog, stxt)
            st.session_state.run_log   = logs
            st.session_state.cfg_dirty = False
            new_preds = {}
            _pred_files = [
                ('LightGBM', 'output/lgb_predictions.csv'),
                ('Prophet',  'output/prophet_predictions.csv'),
                ('XGBoost',  'output/xgb_predictions.csv'),
                ('SARIMA',   'output/sarima_predictions.csv'),
                ('앙상블',   'output/predictions.csv'),
            ]
            for name, path in _pred_files:
                if os.path.exists(path):
                    d = pd.read_csv(path)
                    d['date'] = pd.to_datetime(d['date'])
                    new_preds[name] = d
            st.session_state.custom_preds = new_preds
            st.rerun()

    if st.session_state.run_log:
        with st.expander("실행 로그"):
            for log in st.session_state.run_log:
                st.text(log[:600])

    st.markdown("---")
    # 데이터 출처 및 현재 설정 요약
    if is_custom:
        st.markdown(f"**데이터** 📂 {st.session_state.upload_name}")
    else:
        st.markdown("**데이터** 기본 (retail_sales_history.xlsx)")
    st.markdown(f"**학습 기간** {cfg_train_start} ~ {cfg_train_end}")
    st.markdown(f"**예측 기간** {cfg_horizon}일")
    st.markdown(f"**모델** {', '.join(cfg_models)}")

    if cv_data and not is_custom:
        st.markdown("---")
        st.markdown("**앙상블 가중치**")
        key_map = {'lgb':'LightGBM','prophet':'Prophet','xgb':'XGBoost','sarima':'SARIMA'}
        wt_items = []
        for item in cv_data['weights'].split(','):
            k, v = item.split('=')
            wt_items.append((key_map.get(k.strip(), k), float(v)))
        for name, w in sorted(wt_items, key=lambda x: -x[1]):
            st.markdown(f"`{name}` {w:.3f}")


# ════════════════════════════════════════════════════════════════════════
# PAGE 1: 예측 결과
# ════════════════════════════════════════════════════════════════════════
if page == "📈 예측 결과":
    st.title("📈 28일 수요예측 결과")

    if is_custom:
        st.info(f"📂 업로드 데이터 사용 중: **{st.session_state.upload_name}** — 예측 재실행이 필요하면 사이드바의 [🚀 예측 재실행] 버튼을 누르세요.")

    ens = preds.get('앙상블')
    if ens is None:
        st.warning("예측 파일이 없습니다. 사이드바에서 [🚀 예측 재실행]을 눌러주세요.")
        st.stop()

    pred_col = [c for c in ens.columns if c != 'date'][0]
    ens_vals = ens[pred_col].values
    weekend_mask = ens['date'].dt.dayofweek >= 5

    c1, c2, c3, c4 = st.columns(4)
    for col, (title, val, sub, color) in zip([c1,c2,c3,c4], [
        ("예측 평균 판매량", f"{int(ens_vals.mean()):,}", "개/일", "#4C72B0"),
        ("주말 평균",        f"{int(ens_vals[weekend_mask].mean()):,}", "개/일", "#55A868"),
        ("평일 평균",        f"{int(ens_vals[~weekend_mask].mean()):,}", "개/일", "#DD8452"),
        ("주말/평일 비율",   f"{ens_vals[weekend_mask].mean()/ens_vals[~weekend_mask].mean():.2f}x", "주말이 평일 대비", "#C44E52"),
    ]):
        with col:
            st.markdown(f"""<div class="metric-card" style="border-color:{color}">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-sub">{sub}</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 모델별 예측 비교")

    col_sel = st.columns(len(preds))
    show_models = {}
    defaults = {'앙상블': True, 'LightGBM': True, 'Prophet': True, 'XGBoost': False, 'SARIMA': False}
    for i, name in enumerate(preds):
        with col_sel[i]:
            show_models[name] = st.checkbox(name, value=defaults.get(name, True))

    fig = go.Figure()
    _show_from = ens['date'].min() - pd.Timedelta(days=cfg_horizon)
    recent = train_df[train_df['date'] >= _show_from][['date','demand']]
    fig.add_trace(go.Scatter(
        x=recent['date'], y=recent['demand'], mode='lines',
        name='직전 실적', line=dict(color='#aaa', width=1.5, dash='dot'), opacity=0.7,
    ))
    for name, df in preds.items():
        if not show_models.get(name): continue
        col_name = [c for c in df.columns if c != 'date'][0]
        is_ens = name == '앙상블'
        fig.add_trace(go.Scatter(
            x=df['date'], y=df[col_name],
            mode='lines+markers' if is_ens else 'lines', name=name,
            line=dict(color=MODEL_COLOR.get(name,'#999'), width=3.5 if is_ens else 1.8,
                      dash='solid' if is_ens else 'dash'),
            marker=dict(size=6) if is_ens else None,
        ))
    fig.add_vrect(x0=str(ens['date'].min().date()), x1=str(ens['date'].max().date()),
                  fillcolor='#4C72B0', opacity=0.04, line_width=0)
    fig.update_layout(
        height=420, hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        xaxis_title='날짜', yaxis_title='판매량 (개)',
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
        yaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
        margin=dict(t=10, b=40),
    )
    st.plotly_chart(fig)

    st.markdown("---")
    col_tbl, col_dl = st.columns([3, 1])
    with col_tbl:
        st.markdown("#### 28일 예측값 상세")

    ens_table = ens.copy()
    ens_table.columns = ['날짜', '예측 판매량']
    ens_table['요일'] = ens_table['날짜'].dt.dayofweek.map(DOW_KR)
    ens_table['구분'] = ens_table['날짜'].dt.dayofweek.apply(lambda x: '🔵 주말' if x >= 5 else '평일')
    ens_table['날짜'] = ens_table['날짜'].dt.strftime('%Y-%m-%d')
    ens_table = ens_table[['날짜', '요일', '구분', '예측 판매량']]

    st.dataframe(
        ens_table.style.apply(
            lambda row: ['background-color:#e8f4fd']*len(row) if '주말' in row['구분'] else ['']*len(row),
            axis=1
        ).format({'예측 판매량': '{:,}'}),
        height=320,
    )
    with col_dl:
        st.markdown("#### &nbsp;")
        submitted = 'output/retail_sales_history_submitted.xlsx'
        if os.path.exists(submitted):
            with open(submitted, 'rb') as f:
                st.download_button("📥 Excel 다운로드", f.read(),
                    'retail_sales_history_submitted.xlsx',
                    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    use_container_width=True)
        buf = io.BytesIO()
        ens_table.to_csv(buf, index=False, encoding='utf-8-sig')
        st.download_button("📥 CSV 다운로드", buf.getvalue(),
            'demand_forecast_28days.csv', 'text/csv', use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 2: 과거 데이터 분석
# ════════════════════════════════════════════════════════════════════════
elif page == "🔍 과거 데이터 분석":
    st.title("🔍 과거 데이터 분석 (EDA)")

    if is_custom:
        st.info(f"📂 업로드 데이터 분석 중: **{st.session_state.upload_name}**")

    _eda_df = hist_df[
        (hist_df['date'] >= pd.Timestamp(cfg_train_start)) &
        (hist_df['date'] <= pd.Timestamp(cfg_train_end)) &
        hist_df['demand'].notna() & (hist_df['demand'] > 0)
    ].copy()
    clean = _eda_df[_eda_df['day_off'] == 0].copy()

    c1, c2, c3, c4 = st.columns(4)
    hol_effect = int((1 - clean[clean['nat_holiday']==1]['demand'].mean() /
                      clean[clean['nat_holiday']==0]['demand'].mean()) * 100) if clean['nat_holiday'].sum() > 0 else 0
    for col, (title, val, sub, color) in zip([c1,c2,c3,c4], [
        ("학습 기간",      f"{len(_eda_df):,}일", f"{cfg_train_start} ~ {cfg_train_end}", "#4C72B0"),
        ("일 평균 판매",   f"{int(clean['demand'].mean()):,}개", f"표준편차 {int(clean['demand'].std()):,}", "#55A868"),
        ("최대 판매량",    f"{int(clean['demand'].max()):,}개", "주말 성수기", "#DD8452"),
        ("공휴일 영향",    f"-{hol_effect}%", "대비 일반일", "#C44E52"),
    ]):
        with col:
            st.markdown(f"""<div class="metric-card" style="border-color:{color}">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-sub">{sub}</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # 전체 시계열
    st.markdown("#### 전체 판매량 시계열")
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=_eda_df['date'], y=_eda_df['demand'], mode='lines',
        line=dict(color='#4C72B0', width=0.8),
        fill='tozeroy', fillcolor='rgba(76,114,176,0.08)',
    ))
    for yr in range(_eda_df['date'].dt.year.min()+1, _eda_df['date'].dt.year.max()+2):
        fig_ts.add_vline(x=f'{yr}-01-01', line_dash='dot', line_color='gray', opacity=0.4)
    fig_ts.update_layout(
        height=280, showlegend=False, hovermode='x',
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
        margin=dict(t=10, b=40),
    )
    st.plotly_chart(fig_ts)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### 요일별 평균 판매량")
        dow_avg = clean.groupby('dow_num')['demand'].mean().reset_index()
        dow_avg['요일'] = dow_avg['dow_num'].map(DOW_KR)
        fig_dow = go.Figure(go.Bar(
            x=dow_avg['요일'], y=dow_avg['demand'].round().astype(int),
            marker_color=['#C44E52' if x >= 5 else '#4C72B0' for x in dow_avg['dow_num']],
            text=dow_avg['demand'].round().astype(int).apply(lambda x: f'{x:,}'),
            textposition='outside',
        ))
        fig_dow.update_layout(height=300, showlegend=False, plot_bgcolor='white',
            paper_bgcolor='white', yaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
            margin=dict(t=20, b=40))
        st.plotly_chart(fig_dow)

        st.markdown("#### 월별 평균 판매량")
        month_names = {i: f'{i}월' for i in range(1,13)}
        month_avg = clean.groupby('month')['demand'].mean().reset_index()
        fig_mon = go.Figure(go.Bar(
            x=month_avg['month'].map(month_names), y=month_avg['demand'].round().astype(int),
            marker_color='#55A868',
            text=month_avg['demand'].round().astype(int).apply(lambda x: f'{x:,}'),
            textposition='outside',
        ))
        fig_mon.update_layout(height=300, showlegend=False, plot_bgcolor='white',
            paper_bgcolor='white', yaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
            margin=dict(t=20, b=40))
        st.plotly_chart(fig_mon)

    with col_r:
        st.markdown("#### 연도별 평균 판매량 (성장 트렌드)")
        year_avg = clean.groupby('year')['demand'].mean().reset_index()
        fig_yr = go.Figure()
        fig_yr.add_trace(go.Bar(x=year_avg['year'].astype(str),
            y=year_avg['demand'].round().astype(int),
            marker_color='rgba(76,114,176,0.3)', showlegend=False))
        fig_yr.add_trace(go.Scatter(x=year_avg['year'].astype(str),
            y=year_avg['demand'].round().astype(int),
            mode='lines+markers+text',
            line=dict(color='#4C72B0', width=2.5), marker=dict(size=8),
            text=year_avg['demand'].round().astype(int).apply(lambda x: f'{x:,}'),
            textposition='top center', showlegend=False))
        fig_yr.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
            yaxis=dict(showgrid=True, gridcolor='#f0f0f0'), margin=dict(t=20, b=40))
        st.plotly_chart(fig_yr)

        st.markdown("#### 요일 × 연도 히트맵")
        pivot = clean.groupby(['year','dow_num'])['demand'].mean().unstack()
        pivot.columns = [DOW_KR[c] for c in pivot.columns]
        fig_heat = px.imshow(pivot, color_continuous_scale='Blues',
            aspect='auto', text_auto='.0f')
        fig_heat.update_layout(height=300, coloraxis_showscale=False, margin=dict(t=20,b=40))
        st.plotly_chart(fig_heat)

    # 업로드 데이터 원본 미리보기
    if is_custom:
        st.markdown("---")
        st.markdown("#### 업로드 데이터 미리보기")
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            n_rows = st.slider("표시 행 수", 5, 100, 20)
        with col_f2:
            show_all_cols = st.checkbox("전체 컬럼 표시", value=False)

        show_cols = list(hist_df.columns) if show_all_cols else ['date','dow_num','demand','day_off','nat_holiday']
        show_cols = [c for c in show_cols if c in hist_df.columns]
        st.dataframe(hist_df[show_cols].head(n_rows))


# ════════════════════════════════════════════════════════════════════════
# PAGE 3: 모델 성능 비교
# ════════════════════════════════════════════════════════════════════════
elif page == "🤖 모델 성능 비교":
    st.title("🤖 모델 성능 비교")

    _all_cv = {
        'Prophet':  [5.54, 5.99, 5.07, 6.65],
        'LightGBM': [8.15, 6.69, 7.07, 6.23],
        'XGBoost':  [7.63, 6.13, 8.51, 7.11],
        'SARIMA':   [6.61, 5.83, 8.18, 18.13],
    }
    cv_results = {k: v for k, v in _all_cv.items() if k in cfg_models}
    mean_mapes = {k: np.mean(v) for k, v in cv_results.items()}
    best_model = min(mean_mapes, key=mean_mapes.get)

    cols = st.columns(4)
    for col, (name, mape) in zip(cols, sorted(mean_mapes.items(), key=lambda x: x[1])):
        badge = ' 🏆' if name == best_model else ''
        color = '#55A868' if name == best_model else MODEL_COLOR.get(name, '#999')
        with col:
            st.markdown(f"""<div class="metric-card" style="border-color:{color}">
                <div class="metric-title">{name}{badge}</div>
                <div class="metric-value">{mape:.2f}%</div>
                <div class="metric-sub">평균 CV MAPE</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### 모델별 평균 MAPE")
        sorted_m = sorted(mean_mapes.items(), key=lambda x: x[1])
        fig_bar = go.Figure(go.Bar(
            x=[v for _, v in sorted_m], y=[n for n, _ in sorted_m],
            orientation='h',
            marker_color=[MODEL_COLOR.get(n,'#999') for n,_ in sorted_m],
            text=[f'{v:.2f}%' for _, v in sorted_m], textposition='outside',
        ))
        fig_bar.update_layout(height=300, showlegend=False, plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(title='MAPE (%)', showgrid=True, gridcolor='#f0f0f0', range=[0,13]),
            margin=dict(t=10, b=40, l=80))
        st.plotly_chart(fig_bar)

        if cv_data:
            st.markdown("#### 앙상블 가중치")
            key_map = {'lgb':'LightGBM','prophet':'Prophet','xgb':'XGBoost','sarima':'SARIMA'}
            wt_names, wt_vals = [], []
            for item in cv_data['weights'].split(','):
                k, v = item.split('=')
                wt_names.append(key_map.get(k.strip(), k))
                wt_vals.append(float(v))
            total = sum(wt_vals); wt_vals = [v/total for v in wt_vals]
            fig_pie = go.Figure(go.Pie(
                labels=wt_names, values=wt_vals,
                marker_colors=[MODEL_COLOR.get(n,'#999') for n in wt_names],
                textinfo='label+percent', hole=0.35,
            ))
            fig_pie.update_layout(height=300, showlegend=False, margin=dict(t=10,b=10))
            st.plotly_chart(fig_pie)

    with col_r:
        st.markdown("#### Fold별 MAPE 추이 (Walk-forward CV)")
        _n_folds   = max(len(v) for v in cv_results.values()) if cv_results else 4
        fold_labels = [f'Fold {i+1}' for i in range(_n_folds)]
        fig_fold = go.Figure()
        for name, mapes in cv_results.items():
            fig_fold.add_trace(go.Scatter(
                x=fold_labels, y=list(reversed(mapes)),
                mode='lines+markers', name=name,
                line=dict(color=MODEL_COLOR.get(name,'#999'), width=2),
                marker=dict(size=8),
            ))
        fig_fold.update_layout(height=300, hovermode='x unified', plot_bgcolor='white',
            paper_bgcolor='white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
            yaxis=dict(title='MAPE (%)', showgrid=True, gridcolor='#f0f0f0'),
            margin=dict(t=30, b=40))
        st.plotly_chart(fig_fold)

        st.markdown("#### Optuna 최적 파라미터")
        if params:
            tabs = st.tabs(list(params.keys()))
            for tab, (model_name, info) in zip(tabs, params.items()):
                with tab:
                    param_df = pd.DataFrame(list(info['params'].items()), columns=['파라미터','최적값'])
                    param_df['최적값'] = param_df['최적값'].apply(
                        lambda x: f'{x:.6f}' if isinstance(x, float) else str(x))
                    st.dataframe(param_df, hide_index=True)
                    st.caption(f"Optuna CV MAPE: {info['cv_mape']:.2f}%")
        else:
            st.info("파라미터 파일이 없습니다.")

    st.markdown("---")
    st.markdown("#### 알고리즘별 예측값 테이블")

    if preds:
        # 날짜 기준으로 모든 모델 예측값 합치기
        _model_order = ['Prophet', 'LightGBM', 'XGBoost', 'SARIMA', '앙상블']
        _tbl = None
        for _name in _model_order:
            if _name not in preds:
                continue
            _df = preds[_name].copy()
            _col = [c for c in _df.columns if c != 'date'][0]
            _df = _df.rename(columns={_col: _name})[['date', _name]]
            _tbl = _df if _tbl is None else _tbl.merge(_df, on='date', how='outer')

        if _tbl is not None:
            _tbl = _tbl.sort_values('date').reset_index(drop=True)
            _tbl['요일'] = pd.to_datetime(_tbl['date']).dt.dayofweek.map(DOW_KR)
            _tbl['구분'] = pd.to_datetime(_tbl['date']).dt.dayofweek.apply(
                lambda x: '🔵 주말' if x >= 5 else '평일')
            _tbl['날짜'] = pd.to_datetime(_tbl['date']).dt.strftime('%Y-%m-%d')

            # 열 순서: 날짜 / 요일 / 구분 / 모델들
            _active_models = [m for m in _model_order if m in _tbl.columns]
            _display_cols  = ['날짜', '요일', '구분'] + _active_models
            _tbl = _tbl[_display_cols]

            # 앙상블 열 스타일 (굵게)
            def _style_row(row):
                styles = [''] * len(row)
                if '주말' in str(row.get('구분', '')):
                    styles = ['background-color:#e8f4fd'] * len(row)
                return styles

            _fmt = {m: '{:,.0f}' for m in _active_models}
            st.dataframe(
                _tbl.style
                    .apply(_style_row, axis=1)
                    .format(_fmt, na_rep='-')
                    .applymap(lambda v: 'font-weight:bold; color:#1a1a2e'
                              if isinstance(v, (int, float)) else '',
                              subset=['앙상블'] if '앙상블' in _active_models else []),
                height=460,
                hide_index=True,
            )

            # 요약 통계 (선택된 모델만)
            st.markdown("##### 요약 통계")
            _summary_rows = []
            for _m in _active_models:
                if _m not in _tbl.columns:
                    continue
                _vals = pd.to_numeric(_tbl[_m], errors='coerce').dropna()
                _summary_rows.append({
                    '모델': _m,
                    '평균': f"{_vals.mean():,.0f}",
                    '최소': f"{_vals.min():,.0f}",
                    '최대': f"{_vals.max():,.0f}",
                    '표준편차': f"{_vals.std():,.0f}",
                })
            st.dataframe(pd.DataFrame(_summary_rows), hide_index=True)

            # CSV 다운로드
            _buf = io.BytesIO()
            _tbl.to_csv(_buf, index=False, encoding='utf-8-sig')
            st.download_button(
                "📥 전체 예측 테이블 CSV 다운로드", _buf.getvalue(),
                'forecast_all_models.csv', 'text/csv',
                use_container_width=True,
            )
    else:
        st.info("예측 파일이 없습니다. 사이드바에서 [🚀 예측 실행]을 눌러주세요.")
