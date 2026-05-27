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
mm = joblib.load('./random_forest.pkl')
vars = list(mm.feature_names_in_)

# 特征变量显示标签（含单位）
FEATURE_LABELS = {
    "Surge": "Surge",
    "LLPR": "LLPR",
    "CRP": "CRP",
    "PLT": "PLT",
    "PT-INR": "PT-INR",
    "APTT": "APTT",
    "TG": "TG",
    "Urea": "Urea",
}

# 初始化 session_state 中的 data
# 创建一个空的DataFrame来存储预测数据
if 'data' not in st.session_state:
    st.session_state['data'] = pd.DataFrame(
        columns=vars + ['Probability (%)','Label'])

# 在主页面上显示数据
st.header('A machine learning-based prediction model for 30-day mortality in patients with infective endocarditis')

# 创建一个侧边栏
st.sidebar.header('Parameters Input')

#数据处理
# 1. 读取Excel文件
train_data = pd.read_excel('data_train.xlsx')

# 4. 初始化随机森林填补器
imputer = IterativeImputer(
    estimator=RandomForestRegressor(n_estimators=100, random_state=42),
    max_iter=10,
    random_state=42
)

# 5. 在训练数据上拟合填补器
imputer.fit(train_data[vars])

# 输入框
input_vals = []
for var in vars:
    label = FEATURE_LABELS.get(var, var)
    input_vals.append(st.sidebar.number_input(label, min_value=0.0, value=0.0))

# If button is pressed
if st.sidebar.button("Submit"):
    # Store inputs into dataframe
    X = pd.DataFrame([input_vals], columns=vars)

    trans = imputer.transform(X)
    X[X.columns] = trans

    # Get prediction
    for index, row in X.iterrows():
        data1 = row.to_frame()
        data2 = pd.DataFrame(data1.values.T, columns=data1.index)
        result_prob = mm.predict_proba(data2)[0][1]
        result_pct = round(float(result_prob) * 100, 2)

    # Output prediction
    st.text(f"30-day mortality probability in IE patients: {result_pct}%")

    # 创建一个新的DataFrame来存储用户输入的数据
    new_data = pd.DataFrame([input_vals + [result_pct, None]],
                            columns=st.session_state['data'].columns)

    # 将预测结果添加到新数据中
    st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 上传文件按钮
uploaded_file = st.file_uploader("Upload an Excel file", type=["xlsx", "xls"])

if uploaded_file is not None:
    # 读取 Excel 文件
    df = pd.read_excel(uploaded_file)

    # 检查是否所有必需的列都存在
    missing_cols = [col for col in vars if col not in df.columns]

    if missing_cols:
        st.error(f"Missing columns in the uploaded file: {', '.join(missing_cols)}")
    else:
        # 批量插补缺失值
        feature_data = df[vars].copy().astype(float)  # 统一转 float，避免 int64 赋值报错
        feature_data = feature_data.replace(0, np.nan)
        df[vars] = feature_data  # 同步回 df，保证 dtype 一致
        mask = feature_data.isna().any(axis=1)
        if mask.any():
            imputed_array = imputer.transform(feature_data)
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
            new_data = pd.DataFrame([row[vars].tolist() + [result_pct, label]],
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
