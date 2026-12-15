"""JERICHON Terminal — existing black/red design, new Trade Flow worker."""
from pathlib import Path
from html import escape
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from live.mark6_history import events_csv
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

def money(v):return f'{v:,.2f} ₽' if v is not None else '—'
def seconds(v):return '—' if v is None else f'{v:.2f} с'
def millis(v):return '—' if v is None else f'{v:.1f} мс'
def position(v):
    n=v.get('lots',0)
    return ('LONG','buy','bull') if n>0 else ('SHORT','sell','bear') if n<0 else ('НЕТ ПОЗИЦИИ','flat','')
STATUS={'RECOVERING':'Восстановление признаков без исполнения','HISTORY_RETRY':'Ожидание лимита ALOR HTTP','CUTOFF_UNRESOLVED':'Нет свежей сделки для закрытия PAPER','CLOCK_CHECK':'Проверка времени','WARMING':'Прогрев','WAITING_NEW_SIGNAL':'Ожидание нового сигнала','STALE_SIGNAL':'Возраст сигнала/цены выше выбранного лимита', 'TAPE_RETRY':'Поток временно не согласован — повторяем запрос', 'HALTED':'Остановлен','NOT_ARMED':'Исполнение отключено','NO_PRICE':'Нет цены','FILLED':'Виртуальное исполнение','NO_POSITION_CHANGE':'Позиция не изменена','INSUFFICIENT_CAPITAL':'Недостаточно капитала на лот','PAUSED':'Пауза','CUTOFF':'Закрытие сессии'}

def card(engine,t,v):
    lots=v.get('lots',0); eq=v['equity']; state=v['state']; paused=v['paused']; side,cls,border=position(v)
    pnl=v.get('session_pnl',0.); pct=v.get('session_pnl_pct',0.); pct_text='—' if pct is None else f'{pct:+.2f}%'; pclass='pnl-pos' if pnl>=0 else 'pnl-neg'
    status=state if state in ('HALTED','STOPPED') else STATUS.get(v.get('execution_status'), 'Ожидание')
    alor_info=(f'Источник: ALOR WS | последняя доставка: {millis(v.get("wire_age_ms"))}<br>Последняя сделка в потоке: {seconds(v.get("alor_last_trade_age_seconds"))} назад<br>Отставание модели от потока: {seconds(v.get("alor_backlog_seconds"))} | очередь: {v.get("alor_queued_trades",0)} / буфер: {v.get("alor_pending_trades",0)}<br>Ожидание в буфере/очереди: {millis(v.get("alor_batch_queue_ms"))} | расчёт пакета: {millis(v.get("batch_compute_ms"))}<br>Последний сигнал: ожидание следующей сделки {seconds(v.get("entry_wait_seconds"))} + до проверки {seconds(v.get("entry_to_check_seconds"))}<br>Смещение часов: {millis(v.get("clock_offset_ms"))} | ± {millis(v.get("clock_uncertainty_ms"))}<br>Источник времени: {escape(str(v.get("clock_source") or "—"))}<br>Прогрев: {v.get("alor_warm_rows",0)} строк / {v.get("alor_warm_span_seconds",0):.0f} с<br>История: {v.get("history_loaded_days",0)}/5 {escape(str(v.get("history_loading_date") or ""))}<br>') if v.get('data_source')=='ALOR_WS' else 'Источник: MOEX REST<br>'
    st.markdown(f'''<div class="card {border}"><div style="display:flex;justify-content:space-between;align-items:center"><div class="ticker">{escape(t)}</div><div style="color:#bbb;font-size:.8rem">{escape(state)}</div></div><div class="price">{money(v.get('price'))}</div><div class="{cls}" style="font-size:1.2rem;margin:8px 0">{side}</div><div style="font-size:.9rem;color:#ddd">Лоты: <b>{abs(lots)}</b> | Акции: <b>{abs(v.get('shares',0))}</b><br>Цена входа: {money(v.get('entry'))}<br>PnL за день (текущий запуск): <span class="{pclass}">{pnl:+,.2f} ₽ ({pct_text})</span><br>Equity: {money(eq)}<br>Исполнений за день: <b>{v.get('session_fills',0)}</b><br>Эталонных исполнений (без задержки, дробные): <b>{v.get('reference_fills',0)}</b><br>Эталонных закрытых эпизодов: {v.get('reference_episodes',0)}<br>Цель модели: {v.get('target',0.):+.2f}<br>{alor_info}Возраст последней обработанной сделки: {seconds(v.get('lag'))} | сигнал при проверке: {seconds(v.get('signal_age'))}<br>Лимит PAPER: {v.get('paper_max_age',5):g} с | устаревших проверок: {v.get('stale_count',0)}<br>Из них могли изменить направление: {v.get('stale_action_count',0)}<br>Объединено в пачках: {v.get('superseded_count',0)} | позиция без изменений: {v.get('no_change_count',0)}<br>Повторов API: {v.get('retry_count',0)}<br>Последний результат: {escape(status)}</div></div>''',unsafe_allow_html=True)
    if v.get('position_unresolved'):st.warning('PAPER-позиция остаётся открытой; закрытие не подтверждено. Equity — оценка по последней цене.')
    if v.get('recovery_epochs'):st.warning(f"Восстановлений: {v['recovery_epochs']}. Эталон после сброса — отдельный сегмент, не сопоставим с целой сессией.")
    if v.get('error'):st.error(v['error'])
    a,b=st.columns(2)
    if a.button('▶ Возобновить' if paused else '⏸ Пауза',key=f'm6_pause_{t}',disabled=state in ('HALTED','STOPPED')):engine.set_paused(t,not paused);st.rerun()
    if b.button('🔍 Детали',key=f'm6_detail_{t}'):st.session_state.mark6_detail=t;st.rerun()

def details(t,v):
    if st.button('⬅ Назад к терминалу'):st.session_state.mark6_detail=None;st.rerun()
    st.markdown(f'## 📊 Детали торговли: {t}')
    a,b,c,d=st.columns(4);a.metric('💰 Капитал',money(v['capital']));b.metric('📈 PnL за день',money(v.get('session_pnl',0)));c.metric('🎯 Лоты',v.get('lots',0));d.metric('Позиция',position(v)[0])
    st.caption(f"Run {v.get('run_id','—')} | W={v.get('window','—')} | H={v.get('horizon','—')} s | {v.get('policy','—')} | lot={v.get('lot_size','—')}")
    if v.get('history_dates'):st.caption('Даты завершённых сессий прогрева: '+', '.join(v['history_dates']))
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
        df=pd.DataFrame(fills);st.dataframe(df,use_container_width=True,height=300);st.caption('Последние 200 исполнений; полный журнал доступен ниже.')
    else:st.info('Сделок пока не было.')
    if v.get('logpath'):st.caption('Журнал: '+v['logpath'])
    if v.get('position_unresolved'):st.warning('PAPER-позиция остаётся открытой; закрытие не подтверждено. Equity — оценка по последней цене.')
    if v.get('recovery_epochs'):st.warning(f"Восстановлений: {v['recovery_epochs']}. Эталон после сброса — отдельный сегмент, не сопоставим с целой сессией.")
    if v.get('error'):st.error(v['error'])

def archive():
    with st.expander('📁 Архив PAPER — все запуски'):
        paths=sorted((ROOT/'data/live_state/mark6').glob('*/*.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not paths:st.info('Журналов пока нет.');return
        chosen=st.selectbox('Журнал',paths,format_func=lambda p:f'{p.stem} | {p.parent.name}',key='mark6_archive_path')
        st.caption(str(chosen.relative_to(ROOT)))
        kind=st.selectbox('Тип экспорта',['paper_fill','decision','poll','tape_retry','late_trade','http_retry','recovery_start','recovery_end','halt'],format_func=lambda k:{'paper_fill':'Все исполнения','decision':'Решения модели','poll':'Задержки и состояние','tape_retry':'Повторные запросы API','late_trade':'Запоздавшие сделки АЛОР','http_retry':'HTTP повторы','recovery_start':'Начало восстановления','recovery_end':'Конец восстановления','halt':'Остановки'}[k],key='mark6_archive_kind')
        if st.button('Подготовить CSV',key='mark6_prepare_csv'):
            st.session_state.mark6_export=(str(chosen),kind,events_csv(chosen,kind))
        cached=st.session_state.get('mark6_export')
        if cached and cached[:2]==(str(chosen),kind):st.download_button('Скачать CSV',cached[2],f'{chosen.stem}_{chosen.parent.name}_{kind}.csv',key='mark6_archive_csv')
        st.caption('JSONL на диске содержит также исходные сделки и метаданные. CSV — снимок на момент подготовки.')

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
    source=st.radio('Источник оперативных сделок', ['alor','moex'],format_func=lambda x:'АЛОР WebSocket (PAPER)' if x=='alor' else 'AlgoPack REST (резерв)',key='mark6_source')
    if source=='alor':st.caption('Модель: секунды MOEX; исходное время АЛОР сохраняется отдельно. Прогрев: 5 завершённых дней АЛОР (кэш/HTTP), затем последние сделки WS и минимум 5 минут покрытия. При разрыве — HALTED. Поздняя сделка: ограниченное восстановление только при плоской PAPER-позиции, без догоняющих исполнений.')
    age=5. if source=='alor' else st.radio('Допустимый возраст данных/сигнала для PAPER', [5.,30.],format_func=lambda x:'5 с — строгий контроль (по умолчанию)' if x==5 else '30 с — эксперимент с задержанным REST-потоком',key='mark6_paper_age')
    if age==30:st.warning('Эксперимент PAPER: разрешено до 30 с возраста сигнала и последней сделки. Цена последней полученной сделки MOEX — только приближение, не цена исполнения БКС. Результат нельзя считать эквивалентом Golden Replay или LIVE.')
    st.info('PAPER: реальные данные, целые лоты и симуляция исполнений. Торговые заявки БКС не отправляются. Исследовательский интервал сигнал → следующая сделка остаётся 5 с. LIVE заблокирован.')
    too_many=source=='alor' and len(selected)>10
    if too_many:st.error('Для АЛОР выберите не более 10 тикеров (один WS на тикер).')
    if st.button('🚀 ЗАПУСТИТЬ ТЕРМИНАЛ',use_container_width=True,type='primary',disabled=not selected or too_many):
        e=Mark6Engine(ROOT,{t:models[t] for t in selected},float(total),paper_max_age=age,source=source)
        try:install_and_start(e)
        except RuntimeError as exc:st.error(str(exc));st.stop()
        st.session_state.mark6_detail=None;st.rerun()
else:
    @st.fragment(run_every='5s')
    def monitor():
        snap=engine.snapshot(); states=snap['tickers']; st.markdown('### 🎛️ Панель управления')
        a,b,c,d=st.columns(4);a.metric('ENGINE',('HALTED' if all(v['state']=='HALTED' for v in states.values()) else 'RUNNING') if engine.running else 'STOPPING');b.metric('MODE','PAPER / '+('ALOR WS' if next(iter(states.values())).get('data_source')=='ALOR_WS' else 'MOEX REST'));c.metric('Equity',money(sum(v['equity'] for v in states.values())))
        if d.button('⏹ ОСТАНОВИТЬ ТЕРМИНАЛ',disabled=not engine.running):engine.stop();st.rerun()
        if any(v.get('paper_max_age',5)>5 for v in states.values()):st.warning('PAPER 30 с: задержанный поток, последняя сделка MOEX как proxy цены; не результат LIVE.')
        st.caption('Эталонные исполнения — дробный портфель, после прогрева; не виртуальные исполнения по текущей цене. Остановка прекращает обработку; не является закрытием брокерских позиций. Пауза не закрывает PAPER-позицию; 23:00 MSK — попытка PAPER-закрытия по свежей наблюдаемой сделке; иначе позиция остаётся открытой.')
        t=st.session_state.mark6_detail
        if t in states:details(t,states[t])
        else:
            cols=st.columns(min(3,len(states)))
            for i,(t,v) in enumerate(states.items()):
                with cols[i%len(cols)]:card(engine,t,v)
            with st.expander('🔬 ДИАГНОСТИКА'):
                st.dataframe(pd.DataFrame([{k:v.get(k) for k in ['ticker','data_source','state','run_id','wire_age_ms','alor_last_trade_age_seconds','alor_last_receive_age_seconds','alor_backlog_seconds','alor_queued_trades','alor_pending_trades','alor_batch_queue_ms','batch_compute_ms','entry_wait_seconds','entry_to_check_seconds','alor_group_grace_ms','clock_source','clock_offset_ms','clock_uncertainty_ms','clock_ntp_hosts','clock_https_samples','alor_warm_rows','alor_warm_span_seconds','alor_ws_live','alor_snapshot_rows','alor_duplicates','raw_count','decisions','live_decisions','events_count','reference_fills','reference_episodes','fill_count','lag','signal_age','paper_max_age','stale_count','stale_action_count','superseded_count','eligible_count','no_change_count','retry_count','execution_status','session_pnl','reference_equity','updated','error']} for v in states.values()]),use_container_width=True,hide_index=True)
        if not engine.running and not engine.alive():st.rerun()
    monitor()

archive()
