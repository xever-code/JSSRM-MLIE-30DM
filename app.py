import os
import base64
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import joblib



from sklearn.ensemble import RandomForestRegressor

# 必须首先显式导入 enable_iterative_imputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# 页面配置
st.set_page_config(
    page_title="A machine learning-based prediction model for 30-day mortality in patients with infective endocarditis",
    page_icon="🔬",
    layout="wide",
)

# 加载模型 & 从模型读取特征变量
# 缓存：Streamlit 每次控件变动都会重跑整个脚本，不缓存就会反复加载
@st.cache_resource
def load_model():
    return joblib.load('./random_forest.pkl')


# 插补器惰性加载：拟合一次约 1.2 秒，只有真正遇到缺失值时才需要它
@st.cache_resource(show_spinner="Fitting imputer on training data (first time only)…")
def get_imputer(feature_names):
    train_data = pd.read_excel('data_train.xlsx')
    imp = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=100, random_state=42),
        max_iter=10,
        random_state=42,
    )
    imp.fit(train_data[list(feature_names)])
    return imp


mm = load_model()
vars = list(mm.feature_names_in_)

# 特征变量显示标签（含单位）
FEATURE_LABELS = {
    "surge": "Surgery",
    "LLPR": "LLPR",
    "CRP": "CRP",
    "PLT": "PLT",
    "PT-INR": "PT-INR",
    "APTT": "APTT",
    "TG": "TG",
    "Urea": "Urea",
}

# LLPR = LDH / 淋巴细胞百分比，不直接输入，由下面两项在后台计算
LDH_LABEL = "LDH (U/L)"
LYM_LABEL = "Lymphocyte percentage (%)"

# 输入框默认值：取自 data_train.xlsx 第一行（label = 0，30 天存活）
# 该行 LLPR = 58.030303，拆回 LDH / 淋巴% 不唯一，取生理上最相容的一组 383 / 6.6
DEFAULTS = {
    'surge': 0.0,
    'LDH': 383.0,
    'LYM': 6.6,
    'CRP': 112.7718,
    'PLT': 161.0,
    'PT-INR': 1.48,
    'APTT': 32.4,
    'TG': 1.64,
    'Urea': 14.85,
}
# 批量上传时淋巴细胞百分比列名的可选写法
LYM_ALIASES = ["Lymphocyte%", "Lym%", "LYM%", "Lymphocyte percentage", "Lymphocyte_percentage"]

# 初始化 session_state 中的 data
# 创建一个空的DataFrame来存储预测数据（LDH 与淋巴细胞百分比一并留档，便于回溯 LLPR 的来源）
RESULT_COLS = ['LDH', 'Lymphocyte%'] + vars + ['Probability (%)', 'Label']
if 'data' not in st.session_state or list(st.session_state['data'].columns) != RESULT_COLS:
    st.session_state['data'] = pd.DataFrame(columns=RESULT_COLS)

# 在主页面上显示数据
st.header('A machine learning-based prediction model for 30-day mortality in patients with infective endocarditis')

# 创建一个侧边栏
st.sidebar.header('Parameters Input')

# 输入框
input_vals = []
ldh = lym_pct = 0.0
for var in vars:
    if var == 'LLPR':
        # LLPR 由 LDH 与淋巴细胞百分比现场计算
        ldh = st.sidebar.number_input(LDH_LABEL, min_value=0.0, value=DEFAULTS['LDH'], step=1.0)
        lym_pct = st.sidebar.number_input(LYM_LABEL, min_value=0.0, max_value=100.0, value=DEFAULTS['LYM'], step=0.1)
        llpr = ldh / lym_pct if lym_pct > 0 else 0.0
        st.sidebar.caption(
            f"LLPR = LDH / Lymphocyte% = **{llpr:.4f}**" if lym_pct > 0
            else "LLPR = — （需填写淋巴细胞百分比）")
        input_vals.append(llpr)
    elif var == 'surge':
        # 二分类项：用单选按钮限定为 0 / 1，杜绝数字框录入 2、0.5 之类的非法值
        choice = st.sidebar.radio(
            FEATURE_LABELS['surge'],
            options=[0, 1],
            index=int(DEFAULTS['surge']),
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
            horizontal=True,
        )
        input_vals.append(float(choice))
    else:
        label = FEATURE_LABELS.get(var, var)
        input_vals.append(st.sidebar.number_input(label, min_value=0.0, value=DEFAULTS.get(var, 0.0)))

# If button is pressed
if st.sidebar.button("Submit"):
    if lym_pct <= 0:
        st.error("Lymphocyte percentage must be greater than 0 to compute LLPR.")
        st.stop()

    # Store inputs into dataframe
    X = pd.DataFrame([input_vals], columns=vars)

    # 仅在确实存在缺失时才动用插补器（无缺失时它是恒等变换，没必要付拟合开销）
    if X.isna().any().any():
        X[X.columns] = get_imputer(tuple(vars)).transform(X)

    # Get prediction
    for index, row in X.iterrows():
        data1 = row.to_frame()
        data2 = pd.DataFrame(data1.values.T, columns=data1.index)
        result_prob = mm.predict_proba(data2)[0][1]
        result_pct = round(float(result_prob) * 100, 2)

    # Output prediction
    st.text(f"30-day mortality probability in IE patients: {result_pct}%")

    # 创建一个新的DataFrame来存储用户输入的数据
    new_data = pd.DataFrame([[ldh, lym_pct] + input_vals + [result_pct, None]],
                            columns=st.session_state['data'].columns)

    # 将预测结果添加到新数据中
    st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 上传文件按钮
uploaded_file = st.file_uploader("Upload an Excel file", type=["xlsx", "xls"])

if uploaded_file is not None:
    # 读取 Excel 文件
    df = pd.read_excel(uploaded_file)

    # 文件未直接给出 LLPR 时，尝试用 LDH / 淋巴细胞百分比算出来
    lym_col = next((c for c in LYM_ALIASES if c in df.columns), None)
    if 'LLPR' not in df.columns and 'LDH' in df.columns and lym_col:
        df['LLPR'] = df['LDH'] / df[lym_col].replace(0, np.nan)
        st.info(f"Computed LLPR from LDH / {lym_col}")

    # 检查是否所有必需的列都存在
    missing_cols = [col for col in vars if col not in df.columns]
    if missing_cols and 'LLPR' in missing_cols:
        st.caption(f"Tip: provide either an `LLPR` column, or `LDH` plus one of {LYM_ALIASES}.")

    if missing_cols:
        st.error(f"Missing columns in the uploaded file: {', '.join(missing_cols)}")
    else:
        # 批量插补缺失值
        feature_data = df[vars].copy().astype(float)  # 统一转 float，避免 int64 赋值报错
        feature_data = feature_data.replace(0, np.nan)
        df[vars] = feature_data  # 同步回 df，保证 dtype 一致
        mask = feature_data.isna().any(axis=1)
        if mask.any():
            imputed_array = get_imputer(tuple(vars)).transform(feature_data)
            df.loc[mask, vars] = imputed_array[mask]
            st.info(f"Imputed {mask.sum()} rows with missing values")

        # 逐行读取数据并进行预测
        for _, row in df.iterrows():
            # 提取每一行数据并转换为模型输入格式
            X = pd.DataFrame([row[vars].values], columns=vars)

            # 进行预测
            result_prob = mm.predict_proba(X)[0][1]
            result_pct = round(float(result_prob) * 100, 2)

            # 获取标签列的值
            label_column = 'label'
            label = row[label_column] if label_column in row else None

            # 将结果添加到 session_state 的 data 中
            row_ldh = row['LDH'] if 'LDH' in row else None
            row_lym = row[lym_col] if lym_col and lym_col in row else None
            new_data = pd.DataFrame([[row_ldh, row_lym] + row[vars].tolist() + [result_pct, label]],
                                    columns=st.session_state['data'].columns)
            st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 显示更新后的 data
st.write(st.session_state['data'])

# Footer

st.write(
    "<p style='font-size: 12px;'>Disclaimer: This mini app is designed to provide general information and is not a substitute for professional medical advice or diagnosis. Always consult with a qualified healthcare professional if you have any concerns about your health.</p>",
    unsafe_allow_html=True)

# Logo + 团队署名（右下角，base64 嵌入避免列宽度限制）

st.markdown('<div style="font-size: 12px; text-align: right;">Powered by MyLab+ X i-Research Q Consulting Team</div>',
            unsafe_allow_html=True )
try:
    with open("./logo.jpg", "rb") as f:
        logo_b64 = base64.b64encode(f.read()).decode()
    st.markdown(
        f'<div style="text-align: right;">'
        f'<img src="data:image/jpeg;base64,{logo_b64}" width="120">'
        f'</div>',
        unsafe_allow_html=True)
except Exception:
    pass
