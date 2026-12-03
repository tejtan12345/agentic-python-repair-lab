import os
import requests
import streamlit as st

st.set_page_config(page_title="Python Repair Lab",layout="wide")
st.title("Agentic Python Repair Lab")
st.caption("Select a known buggy program, reproduce its failures, and inspect the candidate patch and ten-agent trace.")
base=os.environ.get("REPAIR_API","http://127.0.0.1:8000")
try:
    r=requests.get(base+"/cases",timeout=5)
    r.raise_for_status()
    choices=[row["name"] for row in r.json()]
except requests.RequestException:
    st.error("Start the local repair API to begin.")
    st.stop()
case=st.selectbox("Benchmark program",choices)
if st.button("Run repair",type="primary"):
    try:
        with st.spinner("Analyzing candidates and running agents..."):
            response=requests.post(base+"/repair/"+case,timeout=240)
            response.raise_for_status()
            st.session_state["result"]=response.json()
    except requests.RequestException as error:
        st.error(f"Repair failed: {error}")
if "result" in st.session_state:
    result=st.session_state["result"]
    st.subheader(result["case"])
    a,b,c=st.columns(3)
    a.metric("Candidates",result["candidate_count"])
    b.metric("Public-test passing",result["public_passing_candidates"])
    c.metric("Selected",result["selected"])
    st.code(result["diff"] or "No accepted patch",language="diff")
    st.write("Visible test results")
    st.json(result["public_tests"])
    with st.expander("Retrieved code and repair guidance"):
        st.json(result["retrieval"])
    with st.expander("Ten-agent trace",expanded=True):
        for step in result["trace"]:
            st.markdown("**"+step["agent"]+"**")
            st.json({k:v for k,v in step.items() if k!="agent"})
