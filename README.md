# QQQ Quantitative Trading Strategy

A machine learning–driven trading strategy for the **QQQ ETF** (Invesco Nasdaq-100 ETF), built end-to-end in Python using PyTorch, Polars, and Altair. The project covers the full quant research pipeline: data ingestion, feature engineering, model training, backtesting, and live-order simulation with realistic transaction costs.

---

## Performance (Out-of-Sample)

> Backtest period: **Oct 2023 – Oct 2025** · Train/test split: **75/25** · 121 test trades

| Metric | Value |
|---|---|
| **Annualized Sharpe Ratio** | **4.34** |
| **Max Drawdown** | **-2.98%** |
| Win Rate | 63.6% |
| Compound Return (test set) | +37.0% |
| Avg Winning Trade | +0.76% log return |
| Avg Losing Trade | -0.62% log return |

### Production Backtest — Apr 2025 to Oct 2025 (122 live-simulated trades)

| Sizing Strategy | Net Return |
|---|---|
| Constant sizing (taker fees) | +22.1% |
| Compounding sizing (taker fees) | +24.3% |
| Compounding + 2× leverage | +48.7% |
| Compounding + 4× leverage | +97.4% |

Transaction costs: `maker_fee = 0.0%`, `taker_fee = 0.01%` (1 basis point, representing regulatory fees and spread).

---

## Project Structure

```
.
├── QQQ_Trading_Strategy_part_1.ipynb   # Data, feature engineering, model training & selection
├── QQQ_Trading_Strategy_part_2.ipynb   # Position sizing, transaction costs, leverage experiments
├── QQQ_Trading_Strategy_part_3.ipynb   # Live system architecture, streaming data pipeline
├── research.py                         # Shared utilities: training, evaluation, visualisation
├── models.py                           # PyTorch model definitions
└── qqq_model_weights.pth               # Saved weights of the best model
```

---

## Methodology

### 1 · Data
Daily OHLCV data for QQQ is downloaded via `yfinance` (Oct 2023 – Oct 2025, 487 trading days). The raw Yahoo Finance multi-level DataFrame is flattened into a clean Polars DataFrame with columns `datetime`, `open`, `high`, `low`, `close`, `volume`.

### 2 · Feature Engineering
The target variable is the **1-day forward log return** of the close price:

```
target = log(close_t / close_{t-1})
```

Auto-regressive lag features are computed up to 4 steps back. The best model uses lags 1, 2, and 3 as predictors.

### 3 · Model
A **PyTorch linear regression model** (`y = Wx + b`) trained with the **L1 (MAE) loss** function. L1 loss was selected over MSE and Huber loss through systematic benchmarking across all single- and multi-feature combinations — it produced the most robust out-of-sample Sharpe ratio.

Training uses the **L-BFGS optimizer** with strong Wolfe line search for fast, stable convergence.

### 4 · Evaluation
All model selection is done **strictly out-of-sample** using a chronological 75/25 train/test split (no shuffling). Performance is evaluated via:
- Annualized Sharpe ratio (annualization factor: √252)
- Max drawdown (log-space)
- Win rate and expected value per trade

### 5 · Position Sizing & Transaction Costs
Part 2 explores three sizing regimes applied to the live-simulated test window:
- **Constant sizing** — fixed notional per trade
- **Compounding sizing** — reinvest profits, letting position size grow with the equity curve
- **Leverage** — applies Reg T–style margin (2×–4×) on top of compounding

### 6 · Live System (Part 3)
Part 3 implements a streaming order-execution framework with a `DequeWindow` (9× faster than NumPy for rolling feature computation) and a `BasicTakerStrat` strategy class that wraps the trained model for tick-by-tick signal generation.

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/your-username/qqq-trading-strategy.git
cd qqq-trading-strategy

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install torch polars altair yfinance matplotlib tqdm

# 4. Run the notebooks in order
jupyter notebook QQQ_Trading_Strategy_part_1.ipynb
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Model definition and training |
| `polars` | Fast DataFrame operations |
| `yfinance` | Market data download |
| `altair` | Interactive visualisation |
| `matplotlib` | Static plots |
| `numpy` | Numerical utilities |
| `tqdm` | Progress bars |

---

## Key Design Decisions

**Why L1 loss?** Mean absolute error is more robust to the fat-tailed return distribution of equity markets than MSE. In benchmarking across all lag combinations, L1 consistently produced higher out-of-sample Sharpe ratios than MSE or Huber loss.

**Why log returns?** Log returns are time-additive and roughly symmetric, making them better-behaved targets for linear models. The equity curve is computed as a cumulative sum of log returns, which naturally represents compounding.

**Why L-BFGS?** Second-order optimisation converges faster and more stably than Adam/SGD for this problem size, and avoids the need to tune a learning rate manually.

---

## Disclaimer

This project is for educational purposes only. Past backtest performance does not guarantee future results. Nothing here constitutes financial advice.
# QQQ-Quant-Strategy
# QQQ-Quant-Strategy
