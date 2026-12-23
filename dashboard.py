"""Local retrospective simulator for the CIS 480 project."""
import altair as alt
import streamlit as st
import pandas as pd
from pathlib import Path
from policy import choose,evaluate
st.set_page_config(page_title="Fraud review simulation",layout="wide")
@st.cache_data
def data():
    return pd.read_csv(Path(__file__).resolve().parent/'outputs'/'test_scores.csv')
D=data()
st.title("Which purchases should analysts review?")
st.caption("CIS 480  /  Synthetic test period  /  120,000 purchases over 40 days. Adjusting assumptions here is exploratory.")
with st.sidebar:
    st.header("Daily investigation budget")
    budget=st.select_slider("Reviews per 1,000 purchases",options=[1,5,10,20],value=5)
    fee=st.slider("Review cost ($)",0,30,5)
    fric=st.slider("Extra cost per false alert ($)",0,60,20)
    recover=st.slider("Preventable loss (%)",0,100,80,5)/100
    th=st.number_input("Probability cutoff for comparison",0.,1.,.5,.001,format="%.4f")
    st.caption("Each day includes 3,000 purchases. All costs and intervention effects are assumptions.")
rows={}
for label,pol in [('No reviews','none'),('Largest amount','amount'),('Highest probability','probability'),('Probability cutoff','threshold'),('Positive expected benefit','benefit')]:
    mask=choose(D,pol,budget,fee,fric,recover,th)
    rows[label]=evaluate(D,mask,fee,fric,recover)
r=rows['Positive expected benefit']
st.subheader("Positive expected benefit")
c=st.columns(4)
c[0].metric("Modeled cost",f"${r['cost']:,.2f}")
c[1].metric("Savings vs. probability",f"${rows['Highest probability']['cost']-r['cost']:,.2f}")
c[2].metric("Fraud dollars flagged",f"{r['share']:.1%}")
c[3].metric("False alerts",r["fp"])
st.subheader("Policies under the same daily limit")
frame=pd.DataFrame(rows).T
frame.columns=['Reviews','Frauds','False alerts','Precision','Recall','Flagged ($)','Dollar recall','Cost ($)']
costs=frame[["Cost ($)"]].rename_axis("Policy").reset_index()
chart=alt.Chart(costs).mark_bar().encode(
    x=alt.X("Cost ($):Q", axis=alt.Axis(format="$,.0f", tickCount=5)),
    y=alt.Y("Policy:N", sort=None, axis=alt.Axis(labelLimit=200), title=None),
    tooltip=["Policy:N", alt.Tooltip("Cost ($):Q", format="$,.2f")],
).properties(height=220)
st.altair_chart(chart,width="stretch")
st.dataframe(frame.style.format({k:('{:.1%}' if k in ['Precision','Recall','Dollar recall'] else '{:,.2f}' if '$' in k else '{:,.0f}') for k in frame},na_rep='—'),width='stretch')
st.caption("The no-review cost is the full fraud exposure. A false alert is a legitimate purchase sent for review. No transaction is automatically declined.")
st.subheader("Investigation queue")
day=st.slider("Simulation day",161,200,161)
A=D[mask & (D.day==day)].copy()
A['Exposure ($)']=A.amount*A.p
A['Benefit ($)']=A['Exposure ($)']*recover-fee-(1-A.p)*fric
A=A.sort_values('Benefit ($)',ascending=False).drop(columns=['day','y']).rename(columns={'id':'Transaction','p':'Probability','amount':'Amount ($)'})
st.dataframe(A.style.format({'Probability':'{:.2%}','Amount ($)':'{:,.2f}','Exposure ($)':'{:,.2f}','Benefit ($)':'{:,.2f}'}),hide_index=True,width='stretch')
st.download_button(
    "Download daily queue (CSV)",
    data=A.to_csv(index=False),
    file_name=f"investigation_queue_day_{day}.csv",
    mime="text/csv",
    on_click="ignore",
)
st.caption("Rank uses only the predicted probability and transaction amount. Historical labels are used only to evaluate the policies.")
