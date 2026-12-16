from pathlib import Path
import json
import streamlit as st
st.set_page_config(page_title='Financial News Intelligence',layout='wide'); st.title('Financial News Intelligence')
run=Path(st.sidebar.text_input('Run directory','outputs/runs/fixture'))
if (run/'metrics.json').exists(): st.json(json.loads((run/'metrics.json').read_text()))
else: st.info('Run: python -m src.cli fixture --out outputs/runs/fixture')
