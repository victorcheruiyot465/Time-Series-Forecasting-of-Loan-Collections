import os
import streamlit as st
import pandas as pd
from src.forecast import load_series,compare_forecasts,evaluate

st.set_page_config(page_title="Collections Forecast Studio",page_icon="⌁",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}.stButton>button{background:#d8b75a;color:#15191f;font-weight:700}</style>",unsafe_allow_html=True)
st.title("Collections Forecast Studio")
st.caption("Compare a seasonal-naive baseline with SARIMAX on a chronological holdout.")
st.info("The default series is synthetic. Forecasts are illustrative and not cash-flow commitments.")
with st.sidebar:
    st.header("Forecast settings")
    horizon=st.slider("Holdout months",6,24,12)
    run=st.button("Rebuild forecast",use_container_width=True)
if run or "collections_result" not in st.session_state:
    with st.spinner("Fitting the seasonal models..."):
        series=load_series(os.getenv("COLLECTIONS_CSV"))
        actual,forecasts=compare_forecasts(series,test_periods=int(horizon))
        rows={name:evaluate(actual,pred) for name,pred in forecasts.items()}
        chart=actual.rename("Actual").to_frame()
        for name,pred in forecasts.items(): chart[name.replace("_"," ").title()]=pred
        st.session_state["collections_result"]={"rows":rows,"chart":chart}
result=st.session_state["collections_result"]
rows=result["rows"]; chart=result["chart"]
a,b,c=st.columns(3)
a.metric("Holdout months",len(chart))
b.metric("Seasonal naive MAE",f"{rows['seasonal_naive']['mae']:,.0f}")
c.metric("SARIMAX MAE",f"{rows['sarimax']['mae']:,.0f}")
st.subheader("Actual collections and holdout forecasts")
st.line_chart(chart)
st.subheader("Error comparison")
st.dataframe(pd.DataFrame(rows).T,use_container_width=True)
st.caption("For real use, compare rolling forecast origins and account for write-offs, holidays, portfolio growth, and policy changes.")
