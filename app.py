"""Local-only benchmark and incremental news explorer."""
from pathlib import Path
import json
import sqlite3

import streamlit as st

st.set_page_config(page_title="Financial News Intelligence", layout="wide")
st.title("Financial News Intelligence")
run = Path(st.sidebar.text_input("Run directory", "outputs/runs/fixture"))
default = run / "metrics.json"
if not default.exists():
    default = Path("metrics.json")
if default.exists():
    data = json.loads(default.read_text(encoding="utf-8"))
    with st.expander("Benchmark details"):
        st.json(data)
else:
    st.info("Run: python -m src.cli fixture --out outputs/runs/fixture")

database = Path(st.sidebar.text_input("Incremental SQLite database", "outputs/runs/incremental.sqlite"))
if database.is_file():
    uri = database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as con:
        exists=con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='incremental_news'").fetchone()
        if exists:
            counts=dict(con.execute("SELECT topic,count(*) FROM incremental_news GROUP BY topic"))
            st.metric("Distinct stored records",sum(counts.values()))
            if counts:
                st.bar_chart([{"topic":k,"count":v} for k,v in counts.items()],x="topic",y="count")
                topic=st.selectbox("Topic", ["All"]+sorted(counts))
                term=st.text_input("Find in headline").strip()
                args=["%"+term+"%"]
                query="SELECT published_at,title,topic,url FROM incremental_news WHERE title LIKE ?"
                if topic!="All":
                    query+=" AND topic=?";args.append(topic)
                con.row_factory=sqlite3.Row
                results=con.execute(query+" ORDER BY published_at DESC LIMIT 100",args).fetchall()
                st.dataframe([dict(x) for x in results],hide_index=True)
        else:
            st.info("This database does not contain an incremental news table.")
