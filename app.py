from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
@st.cache_resource
def train():
    df = pd.read_csv(Path(__file__).parent / "StudentPerformanceFactors.csv")
    threshold = df["Exam_Score"].median()
    y = (df["Exam_Score"] >= threshold).astype(int)
    X = df.drop(columns=["Exam_Score"])
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ])
    a,b,c,d = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model = Pipeline([("preprocessor",pre),("classifier",LogisticRegression(max_iter=1000))])
    model.fit(a,c)
    pred = model.predict(b)
    return df, X, model, threshold, d, pred

df, X, model, threshold, actual, predicted = train()
st.title("🎓 Student Performance Predictor")
st.caption("RCA Project | Logistic Regression")
a,b,c = st.columns(3)
a.metric("Dataset records",len(df))
b.metric("Input features",len(X.columns))
c.metric("Test accuracy",f"{accuracy_score(actual,predicted):.2%}")
st.info(f"Higher performance means an exam score at or above the dataset median ({threshold:g}), not an official passing grade.")
predict_tab, eval_tab, data_tab = st.tabs(["Prediction","Model evaluation","Dataset overview"])
with predict_tab:
    with st.form("student"):
        values = {}
        cols = st.columns(3)
        for i, name in enumerate(X.columns):
            with cols[i%3]:
                label = name.replace("_"," ")
                if pd.api.types.is_numeric_dtype(X[name]):
                    values[name] = st.number_input(label, min_value=int(X[name].min()), max_value=int(X[name].max()), value=int(X[name].median()), step=1)
                else:
                    values[name] = st.selectbox(label, sorted(X[name].dropna().unique().tolist()))
        submit = st.form_submit_button("Predict Student Performance")
    if submit:
        row = pd.DataFrame([values],columns=X.columns)
        result = model.predict(row)[0]
        prob = model.predict_proba(row)[0,1]
        st.subheader("Higher performance" if result else "Lower performance")
        st.metric("Estimated probability of higher performance",f"{prob:.2%}")
        st.caption("Educational demonstration only; not for decisions about individual students.")
with eval_tab:
    fig, ax = plt.subplots()
    sns.heatmap(confusion_matrix(actual,predicted),annot=True,fmt="d",cmap="Blues",xticklabels=["Lower","Higher"],yticklabels=["Lower","Higher"],ax=ax)
    ax.set(xlabel="Predicted",ylabel="Actual",title="Confusion matrix")
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.DataFrame(classification_report(actual,predicted,target_names=["Lower","Higher"],output_dict=True)).T)
    st.caption("Original notebook methodology: median threshold calculated from the full dataset before splitting. Results are dataset-specific.")
with data_tab:
    st.bar_chart(pd.Series({"Lower":int((df.Exam_Score<threshold).sum()),"Higher":int((df.Exam_Score>=threshold).sum())}))
    st.dataframe(df.head(20))
    st.dataframe(df.isna().sum().rename("Missing values"))
