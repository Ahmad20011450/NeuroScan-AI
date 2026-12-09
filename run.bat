@echo off
cd /d "C:\Users\USER\Desktop\tugas akhir\code"
start chrome http://localhost:8501
python -m streamlit run app.py
pause