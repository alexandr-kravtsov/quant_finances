"""JERICHON Terminal — existing black/red design, new Trade Flow worker."""
from pathlib import Path
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.agents.executor.bundle import discover
from live.mark6_engine import Mark6Engine, install_and_start
from live import trading_controller

st.set_page_config(page_title='TERMINAL — Live Trading',page_icon='⚡',layout='wide')
st.markdown('''<style>
.main, .stApp { background-color: #0a0a0a; color: #d0d0d0; }
[data-testid="stSidebar"] {background:linear-gradient(180deg,#1a0000 0%,#0d0000 100%) !important;border-right:2px solid #8b0000 !important;box-shadow:0 0 8px #8b0000;}
[data-testid="stSidebar"] * {color:#ffcccc !important;}
[data-testid="stSidebar"] > div:first-child {border-right:3px solid #8b0000 !important;}
h1,h2,h3,h4 {color:#ff4444;text-shadow:0 0 14px #8b0000;font-family:'Courier New',monospace;}
.stButton>button {background:linear-gradient(135deg,#8b0000,#ff0000);color:white;border:1px solid #ff4444;border-radius:10px;font-weight:700;min-height:45px;transition:0.3s;}
.stButton>button:hover {background:linear-gradient(135deg,#a00000,#ff3333);box-shadow:0 0 20px #ff6666;}
.stTextInput>div>div,.stNumberInput>div>div,.stSelectbox>div>div {background-color:#1a0000;border:2px solid #8b0000;border-radius:8px;color:#ffcccc;}
.card {background:#100505;border:1px solid #444;border-radius:12px;padding:16px;margin:8px 0;}
.bull {border-color:#00ff88;box-shadow:0 0 12px #00ff8844;}.bear {border-color:#ff0040;box-shadow:0 0 12px #ff004044;}
.ticker {font-size:1.5rem;font-weight:800;color:#ff4444;}.price {font-size:1.15rem;color:#fff;}
.buy {color:#00ff88;font-weight:800;}.sell {color:#ff0040;font-weight:800;}.flat {color:#888;font-weight:800;}
.pnl-pos {color:#00ff88;font-weight:bold;}.pnl-neg {color:#ff0040;font-weight:bold;}
</style>''',unsafe_allow_html=True)

st.markdown('# ⚡ TERMINAL — LIVE TRADING')
st.caption('Trade Flow Mark 6.4 / 6.6 · CatBoost · Raw Trades · PAPER на реальных рыночных данных')
if 'mark6_detail' not in st.session_state:st.session_state.mark6_detail=None

def sign_label(v):return ('BUY','buy') if v>1e-12 else ('SELL','sell') if v< -1e-12 else ('FLAT','flat')
def money(v):return f'{v:,.2f} ₽' if v is not None else '—'

def card(engine,t,v):
    lots=v.get('lots',0); eq=v['equity']; cap=v['capital']; pnl=(eq/cap-1)*100; sig,cls=sign_label(v.get('target',0.)); price=money(v.get('price')); state=v['state']; paused=v['paused']; pclass='pnl-pos' if pnl>=0 else 'pnl-neg'; side='LONG' if lots>0 else 'SHORT' if lots<0 else 'NONE'; border='bull' if lots>0 else 'bear' if lots<0 else ''
    st.markdown(f'''<div class="card {border}"><div style="display:flex;justify-content:space-between;align-items:center"><div class="ticker">{t}</div><div style="color:#888;font-size:.8rem">{'⏸ ПАУЗА' if paused else '▶ '+state}</div></div><div class="price">{price}</div><div class="{cls}" style="font-size:1.2rem;margin:8px 0">{sig}</div><div style="font-size:.9rem;color:#ccc">Позиция: <b>{side}</b><br>Лоты: <b>{abs(lots)}</b> | Акции: <b>{abs(v.get('shares',0))}</b><br>PnL: <span class="{pclass}">{pnl:+.2f}%</span> ({eq:,.0f} ₽)<br>Цель модели: {v.get('target',0.):+.2f} | Decisions: {v.get('decisions',0)}</div></div>''',unsafe_allow_html=True)
    if v.get('error'):st.error(v['error'])
    a,b=st.columns(2)
    if a.button('▶ Возобновить' if paused else '⏸ Остановить',key=f'm6_pause_{t}',disabled=state in ('HALTED','STOPPED')):engine.set_paused(t,not paused);st.rerun()
    if b.button('🔍 Детали',key=f'm6_detail_{t}'):st.session_state.mark6_detail=t;st.rerun()

def details(t,v):
    if st.button('⬅ Назад к терминалу'):st.session_state.mark6_detail=None;st.rerun()
    st.markdown(f'## 📊 Детали торговли: {t}')
    a,b,c,d=st.columns(4);a.metric('💰 Капитал',money(v['capital']));b.metric('📈 PnL',money(v['equity']-v['capital']));c.metric('🎯 Лоты',v.get('lots',0));d.metric('⚡ Signal',sign_label(v.get('target',0))[0])
    st.caption(f"Run {v.get('run_id','—')} | W={v.get('window','—')} | H={v.get('horizon','—')} s | {v.get('policy','—')} | lot={v.get('lot_size','—')}")
    if v.get('forecast'):
        f=v['forecast'];a,b,c,d=st.columns(4);a.metric('P(down)',f"{f['down']:.2%}");b.metric('P(flat)',f"{f['flat']:.2%}");c.metric('P(up)',f"{f['up']:.2%}");d.metric('μ, bps',f"{f['mu']:+.3f}")
    chart=v.get('chart',[]);fills=v.get('fills',[])
    if chart:
        fig=go.Figure(go.Scatter(x=[x[0] for x in chart],y=[x[1] for x in chart],mode='lines',name='Close',line=dict(color='#00ff88',width=2)))
        for side,color,symbol in [('BUY','#00ff88','triangle-up'),('SELL','#ff0040','triangle-down')]:
            rows=[f for f in fills if f['side']==side]
            if rows:fig.add_trace(go.Scatter(x=[f['ts'] for f in rows],y=[f['price'] for f in rows],mode='markers',name=side+' PAPER',marker=dict(symbol=symbol,size=10,color=color)))
        fig.update_layout(template='plotly_dark',height=500,margin=dict(l=10,r=10,t=40,b=20),xaxis_title='Время (Europe/Moscow)',yaxis_title='Цена',legend=dict(orientation='h',y=1.05),uirevision=t)
        st.plotly_chart(fig,use_container_width=True,key=f'm6_chart_{t}')
    else:st.info('Ожидание сделок…')
    st.markdown('### 📜 История сделок по тикеру (PAPER)')
    if fills:
        df=pd.DataFrame(fills);st.dataframe(df,use_container_width=True,height=300);st.download_button('CSV (последние 200 исполнений)',df.to_csv(index=False).encode('utf-8-sig'),f'{t}_paper.csv',key=f'm6_csv_{t}')
    else:st.info('Сделок пока не было.')
    if v.get('error'):st.error(v['error'])

engine=trading_controller.get_engine()
if engine is not None and not isinstance(engine,Mark6Engine):
    if engine.snapshot().get('running'):
        st.error('Старый AFML engine ещё запущен. Остановите его перед запуском Mark 6.');st.stop()
    engine=None
if engine is None or (not engine.running and not engine.alive()):
    st.markdown('### ⚙️ Настройка параметров торговли')
    models=discover(ROOT/'models/mark_6')
    if not models:st.error('Нет пар *_model.pkl и *_strategy.json в models/mark_6/<TICKER>/');st.stop()
    selected=st.multiselect('Выберите инструменты для торговли',list(models),default=list(models))
    total=st.number_input('Капитал на все инструменты (₽)',min_value=1.0,value=100000.0,step=5000.0)
    if selected:
        st.markdown('#### 💰 Распределение капитала');cols=st.columns(min(3,len(selected)))
        for i,t in enumerate(selected):cols[i%len(cols)].metric(t,money(total/len(selected)))
    st.info('PAPER: реальные данные, целые лоты и симуляция исполнений. Торговые заявки БКС не отправляются. Режим LIVE заблокирован до проверки брокерского контура и golden replay.')
    if st.button('🚀 ЗАПУСТИТЬ ТЕРМИНАЛ',use_container_width=True,type='primary',disabled=not selected):
        e=Mark6Engine(ROOT,{t:models[t] for t in selected},float(total))
        try:install_and_start(e)
        except RuntimeError as exc:st.error(str(exc));st.stop()
        st.session_state.mark6_detail=None;st.rerun()
else:
    @st.fragment(run_every='5s')
    def monitor():
        snap=engine.snapshot(); states=snap['tickers']; st.markdown('### 🎛️ Панель управления')
        a,b,c,d=st.columns(4);a.metric('ENGINE','RUNNING' if engine.running else 'STOPPING');b.metric('BCS MODE','PAPER');c.metric('Equity',money(sum(v['equity'] for v in states.values())))
        if d.button('⏹ ОСТАНОВИТЬ ТЕРМИНАЛ',disabled=not engine.running):engine.stop();st.rerun()
        st.caption('Остановка прекращает обработку; не является закрытием брокерских позиций. Пауза не закрывает PAPER-позицию; 23:00 MSK — расчётное закрытие.')
        t=st.session_state.mark6_detail
        if t in states:details(t,states[t])
        else:
            cols=st.columns(min(3,len(states)))
            for i,(t,v) in enumerate(states.items()):
                with cols[i%len(cols)]:card(engine,t,v)
            with st.expander('🔬 ДИАГНОСТИКА'):
                st.dataframe(pd.DataFrame([{k:v.get(k) for k in ['ticker','state','run_id','raw_count','decisions','fill_count','lag','reference_equity','updated','error']} for v in states.values()]),use_container_width=True,hide_index=True)
        if not engine.running and not engine.alive():st.rerun()
    monitor()
