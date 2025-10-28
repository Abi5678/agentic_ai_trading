# Agentic AI Trading System

An AI-powered stock trading agent using Deep Q-Network (DQN) reinforcement learning to make trading decisions. This system learns optimal buy/sell/hold strategies through training on historical stock data.

## 🚀 Features

- **Deep Reinforcement Learning**: Uses PyTorch-based DQN to learn trading strategies
- **Interactive Configuration**: Input your own stock symbol, date range, and training parameters
- **Smart Trading Environment**: Simulates realistic trading with buy/sell/hold actions
- **Real-time Data**: Attempts to download real stock data via yfinance
- **Fallback Support**: Uses synthetic data if real-time download fails
- **Customizable Training**: Adjust number of training episodes for your needs

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## 🔧 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd agentic_ai_trading
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

1. Run the trading agent:
```bash
python3 multi_agent.py
```

2. Enter your configuration when prompted:
   - **Stock Ticker Symbol**: Enter any stock ticker (e.g., AAPL, NVDA, MSFT, GOOGL)
   - **Start Date**: Enter start date in YYYY-MM-DD format
   - **End Date**: Enter end date in YYYY-MM-DD format
   - **Training Episodes**: Enter number of training episodes (default: 500)

## 📊 Example Run

```
============================================================
Trading Agent Configuration
============================================================
Enter stock ticker symbol (e.g., AAPL, NVDA, MSFT): AAPL
Enter start date (YYYY-MM-DD, e.g., 2020-01-01): 2020-01-01
Enter end date (YYYY-MM-DD, e.g., 2024-12-31): 2024-12-31
Enter number of training episodes (default: 500): 500

Configuration:
  Symbol: AAPL
  Start Date: 2020-01-01
  End Date: 2024-12-31
  Training Episodes: 500
============================================================
```

## 🧠 How It Works

### 1. Data Collection
- Downloads historical stock data using yfinance
- Falls back to synthetic data if download fails
- Creates technical indicators (SMA_5, SMA_20, Returns)

### 2. Trading Environment
- Simulates realistic trading environment with:
  - Initial balance: $10,000
  - Actions: BUY, SELL, HOLD
  - Reward: Final profit/loss

### 3. DQN Agent
- Neural network architecture:
  - Input layer: 4 features (Close price, SMA_5, SMA_20, Returns)
  - Hidden layers: 2 layers with 64 neurons each
  - Output layer: 3 actions (HOLD, BUY, SELL)
- Training uses:
  - Experience replay
  - Epsilon-greedy exploration
  - Q-learning with discount factor (gamma = 0.95)

### 4. Trading Strategy
The agent learns to:
- Buy when it predicts price will rise
- Sell when it predicts price will fall
- Hold when uncertain about market direction

## 📁 Project Structure

```
agentic_ai_trading/
├── multi_agent.py          # Main trading agent code
├── requirements.txt        # Python dependencies
└── README.md              # Project documentation
```

## 📦 Dependencies

- **yfinance**: Stock data downloading
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **torch**: Deep learning framework (PyTorch)
- **multitasking**: Concurrent operations

See `requirements.txt` for specific versions.

## 🎯 Training Parameters

- **Learning Rate**: 0.001
- **Discount Factor (Gamma)**: 0.95
- **Epsilon Start**: 1.0 (100% exploration)
- **Epsilon End**: 0.01 (1% exploration)
- **Epsilon Decay**: 0.995
- **Batch Size**: 32
- **Memory Size**: 2000 experiences

## ⚠️ Important Notes

1. **Educational Purpose**: This is an educational project demonstrating reinforcement learning concepts in trading
2. **Not Financial Advice**: Do not use this for actual trading decisions
3. **Data Availability**: Real-time data depends on yfinance API availability
4. **Model Performance**: Results vary based on data quality and market conditions

## 🔍 Limitations

- Synthetic data is randomly generated (not real market data)
- yfinance may occasionally fail to download real data
- Model doesn't account for transaction fees, slippage, or market impact
- Results on synthetic data don't reflect real trading performance

## 🛠️ Future Enhancements

- [ ] Add more technical indicators (RSI, MACD, Bollinger Bands)
- [ ] Implement transaction costs and slippage
- [ ] Add portfolio management features
- [ ] Support for multiple stocks
- [ ] Real-time trading integration
- [ ] Visualization of trading performance
- [ ] Backtesting framework

## 📄 License

This project is open source and available for educational purposes.

## 👤 Author

Created for learning and demonstration purposes.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## ⭐ Acknowledgments

- Built with PyTorch
- Stock data provided by yfinance
- Reinforcement learning concepts inspired by DeepMind's DQN paper

