import yfinance as yf
from datetime import date, datetime, timedelta
n_years=1
today_date = date.today().strftime("%Y-%m-%d")
start_date = datetime.now() - timedelta(days=n_years * 365)
print('start', start_date, 'end', today_date)
data = yf.download('AAPL', start=start_date, end=today_date)
print('raw index type:', type(data.index))
try:
    data.reset_index(inplace=True)
except Exception as e:
    print('reset_index error', e)
print('shape', data.shape)
print('columns', data.columns.tolist())
print(data.head())
with open('yf_sample_head.csv','w', encoding='utf-8') as f:
    data.head().to_csv(f)
print('wrote yf_sample_head.csv')
