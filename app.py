import streamlit as st
import numpy as np
import mne
import tensorflow as tf
import plotly.graph_objects as go
import time

st.set_page_config(
    page_title="كشف نوبات الصرع",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    body, .main { background-color: #f0f9ff; }
    .header-box {
        background: linear-gradient(135deg, #0ea5e9, #38bdf8);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        color: white;
    }
    .header-title { font-size: 1.8rem; font-weight: 800; margin: 0; color: white; }
    .header-sub { font-size: 0.95rem; margin: 4px 0 0; color: #e0f2fe; }
    .metric-card {
        background: white; border-radius: 14px; padding: 18px;
        text-align: center; border-top: 4px solid #38bdf8;
        box-shadow: 0 2px 10px rgba(14,165,233,0.1);
    }
    .metric-value { font-size: 1.9rem; font-weight: 800; color: #0ea5e9; margin: 4px 0; }
    .metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
    .section-box {
        background: white; border-radius: 14px; padding: 20px;
        box-shadow: 0 2px 10px rgba(14,165,233,0.08);
        margin-bottom: 16px; border: 1px solid #e0f2fe;
    }
    .section-title {
        font-size: 1rem; font-weight: 700; color: #0369a1;
        margin-bottom: 12px; padding-bottom: 8px; border-bottom: 2px solid #e0f2fe;
    }
    .result-normal {
        background: #f0fdf4; border: 2px solid #16a34a;
        border-radius: 14px; padding: 20px; text-align: center;
    }
    .result-seizure {
        background: #fff1f2; border: 2px solid #dc2626;
        border-radius: 14px; padding: 20px; text-align: center;
    }
    .table-row-seizure {
        background: #fff1f2; border-left: 4px solid #dc2626;
        padding: 10px 16px; margin: 6px 0; border-radius: 6px; font-size: 0.9rem; color: #1e293b;
    }
    .table-row-normal {
        background: #f0fdf4; border-left: 4px solid #16a34a;
        padding: 10px 16px; margin: 6px 0; border-radius: 6px; font-size: 0.9rem; color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header-box">
    <p class="header-title">🧠 كشف نوبات الصرع بواسطة CNN</p>
    <p class="header-sub">نظام الكشف المبكر عن الصرع بالتعلم العميق (CNN) على إشارات EEG &nbsp;|&nbsp; قاعدة بيانات CHB-MIT</p>
</div>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("cnn_seizure_model.keras")
    except:
        return tf.keras.models.load_model("cnn_seizure_model.h5")

model = load_model()

# Upload
uploaded = st.file_uploader("📁 رفع ملف EEG (.edf)", type=["edf"])

if uploaded:
    with open("temp.edf", "wb") as f:
        f.write(uploaded.read())

    progress = st.progress(0, text="جارٍ قراءة ملف EDF...")
    raw = mne.io.read_raw_edf("temp.edf", preload=True, verbose=False)
    progress.progress(25, text="جارٍ ترشيح الإشارة (0.5 - 40 هرتز)...")
    raw.filter(l_freq=0.5, h_freq=40, verbose=False)
    progress.progress(50, text="جارٍ التطبيع والتقسيم إلى مقاطع...")
    data, _ = raw[:]
    sfreq = raw.info['sfreq']
    data_norm = (data - data.mean()) / data.std()
    segment_length = int(sfreq * 1)
    step = segment_length

    segments = []
    for start in range(0, data_norm.shape[1] - segment_length, step):
        seg = data_norm[:, start:start + segment_length]
        segments.append(seg)

    X = np.array(segments)[..., np.newaxis]
    progress.progress(80, text="جارٍ التنبؤ بواسطة CNN...")
    preds = model.predict(X, verbose=0)
    progress.progress(100, text="اكتمل التحليل!")
    time.sleep(0.3)
    progress.empty()

    seizure_segments = int(np.sum(preds > 0.5))
    total_segments = len(preds)
    seizure_ratio = seizure_segments / total_segments
    seizure_detected = seizure_ratio > 0.04
    prob = float(np.mean(preds))
    confidence = prob * 100 if seizure_detected else (1 - prob) * 100
    duration = data.shape[1] / sfreq

    # Metric Cards
    st.markdown("---")
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("المدة", f"{duration:.0f} ث"),
        ("القنوات", str(raw.info['nchan'])),
        ("إجمالي المقاطع", str(total_segments)),
        ("مقاطع النوبات", str(seizure_segments)),
        ("دقة النموذج", f"{confidence:.1f}%"),
    ]
    for col, (label, value) in zip([c1, c2, c3, c4, c5], cards):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Sinyal + Hasil
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="section-box"><div class="section-title">📈 مراقبة إشارة EEG</div>', unsafe_allow_html=True)
        ch_data = data[0] * 1e6
        t = np.arange(len(ch_data)) / sfreq
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=ch_data, mode='lines', line=dict(color='#0ea5e9', width=0.8), name='EEG Ch1'))

        for i, p in enumerate(preds):
            if p > 0.5:
                x0 = i * step / sfreq
                x1 = x0 + segment_length / sfreq
                fig.add_vrect(x0=x0, x1=x1, fillcolor="#dc2626", opacity=0.15, line_width=0)

        fig.update_layout(
            title=f"الملف: {uploaded.name}",
            xaxis_title="الزمن (ثانية)", yaxis_title="السعة (uV)",
            height=360, plot_bgcolor='#f8fafc', paper_bgcolor='white',
            xaxis=dict(showgrid=True, gridcolor='#e2e8f0'),
            yaxis=dict(showgrid=True, gridcolor='#e2e8f0'),
            margin=dict(l=10, r=10, t=40, b=40), font=dict(color='#1e293b')
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-box"><div class="section-title">📋 نتيجة التشخيص</div>', unsafe_allow_html=True)
        if seizure_detected:
            st.markdown('<div class="result-seizure"><div style="font-size:2.5rem;">⚠️</div><h2 style="color:#dc2626; margin:4px 0;">نوبة صرع</h2><p style="color:#dc2626; margin:0; font-size:0.9rem;">تم اكتشاف نشاط نوبات</p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-normal"><div style="font-size:2.5rem;">✅</div><h2 style="color:#16a34a; margin:4px 0;">طبيعي</h2><p style="color:#16a34a; margin:0; font-size:0.9rem;">لم يتم اكتشاف نوبات</p></div>', unsafe_allow_html=True)

        st.markdown(f"""
        <br>
        <div style="background:#f0f9ff; border-radius:10px; padding:14px; border:1px solid #bae6fd;">
            <div style="font-size:0.8rem; color:#64748b; margin-bottom:6px;">نسبة مقاطع النوبات</div>
            <div style="font-size:1.4rem; font-weight:700; color:#0ea5e9;">{seizure_ratio*100:.2f}%</div>
            <div style="font-size:0.8rem; color:#94a3b8;">{seizure_segments} من {total_segments} مقطع</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Tabel Waktu Kejang
    st.markdown('<div class="section-box"><div class="section-title">⏱️ تفاصيل أوقات النوبات</div>', unsafe_allow_html=True)
    seizure_times = [i * step / sfreq for i, p in enumerate(preds) if p > 0.5]

    if seizure_times:
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            st.markdown(f'<div style="background:#fff1f2; border-radius:10px; padding:14px; text-align:center; border:1px solid #fecaca;"><div style="font-size:0.8rem; color:#dc2626;">عدد النوبات</div><div style="font-size:1.6rem; font-weight:700; color:#dc2626;">{len(seizure_times)}</div></div>', unsafe_allow_html=True)
        with tc2:
            st.markdown(f'<div style="background:#fff1f2; border-radius:10px; padding:14px; text-align:center; border:1px solid #fecaca;"><div style="font-size:0.8rem; color:#dc2626;">أول وقت</div><div style="font-size:1.6rem; font-weight:700; color:#dc2626;">{seizure_times[0]:.1f} ث</div></div>', unsafe_allow_html=True)
        with tc3:
            st.markdown(f'<div style="background:#fff1f2; border-radius:10px; padding:14px; text-align:center; border:1px solid #fecaca;"><div style="font-size:0.8rem; color:#dc2626;">آخر وقت</div><div style="font-size:1.6rem; font-weight:700; color:#dc2626;">{seizure_times[-1]:.1f} ث</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**قائمة مقاطع النوبات:**")
        cols = st.columns(3)
        for idx, t_s in enumerate(seizure_times[:15]):
            with cols[idx % 3]:
                st.markdown(f'<div class="table-row-seizure">المقطع {idx+1}: من {t_s:.1f} ث إلى {t_s+1:.1f} ث</div>', unsafe_allow_html=True)
        if len(seizure_times) > 15:
            st.caption(f"... و{len(seizure_times)-15} مقطع آخر")
    else:
        st.markdown('<div class="table-row-normal">لم يتم اكتشاف أي مقطع نوبات في هذا الملف</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="background:white; border-radius:14px; padding:40px; text-align:center;
                border: 2px dashed #bae6fd; box-shadow: 0 2px 10px rgba(14,165,233,0.08);">
        <div style="font-size:3rem;">📂</div>
        <h3 style="color:#0ea5e9; margin:8px 0;">ارفع ملف EDF للبدء</h3>
        <p style="color:#94a3b8; margin:0;">سيقوم النظام بتحليل إشارة EEG واكتشاف النوبات تلقائياً</p>
    </div>
    """, unsafe_allow_html=True)