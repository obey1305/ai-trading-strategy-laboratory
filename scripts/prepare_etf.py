"""Download SPY adjusted daily data and visualize descriptive history."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
import pandas as pd
import yfinance as yf
from plotly.subplots import make_subplots
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1]

def daily_returns(prices):
 if prices.empty or prices.isna().any() or (prices<=0).any():raise ValueError('Expected positive nonmissing prices')
 return prices.pct_change(fill_method=None)

def main():
 # Fixed completed calendar years avoid incomplete current-session observations.
 frame=yf.download('SPY',start='2016-01-01',end='2026-01-01',auto_adjust=False,actions=True,progress=False,multi_level_index=False)
 if frame.empty:raise RuntimeError('Yahoo returned no data; no fabricated fallback is used')
 required=['Open','High','Low','Close','Adj Close','Volume']
 if any(c not in frame for c in required):raise ValueError('Missing expected columns')
 if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:raise ValueError('Invalid date index')
 if frame[required].isna().any().any():raise ValueError('Missing OHLCV data')
 if (frame['Volume']<0).any():raise ValueError('Negative volume')
 frame['Daily_Return']=daily_returns(frame['Adj Close'])
 frame.index.name='Date'
 path=ROOT/'data/SPY_daily.csv';frame.to_csv(path)
 fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.06,subplot_titles=('SPY adjusted close (USD)','Reported trading volume (shares)','Adjusted close-to-close return (%)'))
 fig.add_trace(go.Scatter(x=frame.index,y=frame['Adj Close'],name='Adjusted close'),row=1,col=1)
 fig.add_trace(go.Bar(x=frame.index,y=frame['Volume'],name='Volume'),row=2,col=1)
 fig.add_trace(go.Scatter(x=frame.index,y=frame['Daily_Return']*100,name='Daily return (%)'),row=3,col=1)
 fig.update_layout(height=950,title='Days 17–18 · SPY historical data · 2016–2025',template='plotly_white',showlegend=False)
 fig.write_html(ROOT/'results/SPY_history.html',include_plotlyjs=True)
 report=dict(ticker='SPY',source='Yahoo Finance via yfinance',start_inclusive='2016-01-01',end_exclusive='2026-01-01',downloaded_utc=datetime.now(timezone.utc).isoformat(),rows=len(frame),first_date=str(frame.index[0].date()),last_date=str(frame.index[-1].date()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),adjustment='Explicit auto_adjust=False; returns use provider Adj Close, reflecting provider split/dividend adjustments. Volume is reported volume, not adjusted dollar turnover.',first_return='Undefined and preserved as missing; no artificial zero.',limitations='Descriptive historical data only. Vendor adjustments may be revised. No strategy, prediction or executable trade is included.')
 (ROOT/'results/data_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
