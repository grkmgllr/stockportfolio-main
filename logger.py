import json
import os
from datetime import datetime



def save_evaluation_log(args, final_returns, total_profits, total_trades, mean_prices, overall_return, total_trades_all):
    """
    Save evaluation results and arguments to a structured log file.
    
    Parameters
    ----------
    args : Namespace
        Model and training arguments
    final_returns : torch.Tensor
        Final returns for each stock
    total_profits : torch.Tensor
        Total profits for each stock
    total_trades : torch.Tensor
        Total trades for each stock
    mean_prices : torch.Tensor
        Mean prices for each stock
    overall_return : float
        Overall portfolio return
    total_trades_all : float
        Total trades across all stocks
    """
    # Create logs directory if it doesn't exist
    log_dir = "evaluation_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # Create timestamp for unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Convert tensors to lists for JSON serialization
    final_returns_list = final_returns.cpu().tolist() if torch.is_tensor(final_returns) else final_returns
    total_profits_list = total_profits.cpu().tolist() if torch.is_tensor(total_profits) else total_profits
    total_trades_list = total_trades.cpu().tolist() if torch.is_tensor(total_trades) else total_trades
    mean_prices_list = mean_prices.cpu().tolist() if torch.is_tensor(mean_prices) else mean_prices
    
    # Prepare evaluation results
    evaluation_results = {
        "timestamp": timestamp,
        "experiment_info": {
            "model_type": "StockAgent_with_TimesNet",
            "decision_network": "ResidualDecisionMaker",
            "individual_predictions": True,
            "training_completed": True
        },
        "model_configuration": {
            "d_model": args.d_model,
            "input_features": args.input_features,
            "out_features": args.out_features,
            "num_layers": args.num_layers,
            "top_k": args.top_k,
            "hidden_size": args.hidden_size,
            "decision_activation": args.decision_activation,
            "d_ff": args.d_ff,
            "num_kernels": args.num_kernels,
            "dropout": args.dropout,
            "embed": args.embed,
            "freq": args.freq,
            "use_norm": bool(args.use_norm),
            "moving_avg": args.moving_avg,
            "decomp_method": args.decomp_method
        },
        "data_configuration": {
            "train_stocks": args.train_stocks,
            "test_stocks": args.test_stocks,
            "num_stocks": args.num_stock,
            "train_start_date": args.train_start_date,
            "train_end_date": args.train_end_date,
            "test_start_date": args.test_start_date,
            "test_end_date": args.test_end_date,
            "T_lookback": args.T_lookback,
            "T_target": args.T_target
        },
        "training_configuration": {
            "total_iterations": args.totaliter,
            "learning_rate": args.lr,
            "weight_decay": args.wd,
            "batch_size": args.batch_size,
            "optimizer": args.optimizer,
            "scheduler": args.scheduler,
            "milestones": args.milestones,
            "decision_loss_weight": args.decision_loss_weight,
            "forecast_loss_weight": args.forecast_loss_weight,
            "use_binary_loss": args.use_binary_loss
        },
        "trading_configuration": {
            "confidence_threshold": args.conf_th,
            "stop_loss_margin": args.out_marg,
            "profit_target_margin": args.sell_marg,
            "decision_target_margin": args.target_marg
        },
        "evaluation_results": {
            "overall_performance": {
                "total_trades": int(total_trades_all),
                "total_profit": float(total_profits.sum()),
                "overall_return_percent": float(overall_return),
                "average_profit_per_trade": float(total_profits.sum() / total_trades_all) if total_trades_all > 0 else 0.0
            },
            "individual_stock_performance": []
        }
    }
    
    # Add individual stock results
    for stock_idx in range(args.num_stock):
        stock_result = {
            "stock_name": args.test_stocks[stock_idx],
            "stock_index": stock_idx,
            "total_trades": int(total_trades_list[stock_idx]),
            "total_profit": float(total_profits_list[stock_idx]),
            "return_percent": float(final_returns_list[stock_idx]),
            "mean_price": float(mean_prices_list[stock_idx]),
            "average_profit_per_trade": float(total_profits_list[stock_idx] / total_trades_list[stock_idx]) if total_trades_list[stock_idx] > 0 else 0.0
        }
        evaluation_results["evaluation_results"]["individual_stock_performance"].append(stock_result)
    
    # Save as JSON
    json_filename = f"evaluation_log_{timestamp}.json"
    json_filepath = os.path.join(log_dir, json_filename)
    
    with open(json_filepath, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
    
    # Save as human-readable text
    txt_filename = f"evaluation_summary_{timestamp}.txt"
    txt_filepath = os.path.join(log_dir, txt_filename)
    
    with open(txt_filepath, 'w', encoding='utf-8') as f:
        f.write("STOCK PORTFOLIO TRADING AI - EVALUATION RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Model: StockAgent with ResidualDecisionMaker\n")
        f.write(f"Device: {args.device}\n\n")
        
        f.write("MODEL CONFIGURATION:\n")
        f.write("-" * 30 + "\n")
        f.write(f"  Architecture: TimesNet + ResidualDecisionMaker\n")
        f.write(f"  Input Features: {args.input_features}\n")
        f.write(f"  Output Features: {args.out_features}\n")
        f.write(f"  Hidden Size: {args.hidden_size}\n")
        f.write(f"  Dropout: {args.dropout}\n")
        f.write(f"  Lookback Window: {args.T_lookback}\n")
        f.write(f"  Target Window: {args.T_target}\n\n")
        
        f.write("TRADING CONFIGURATION:\n")
        f.write("-" * 30 + "\n")
        f.write(f"  Confidence Threshold: {args.conf_th}\n")
        f.write(f"  Profit Target: {args.sell_marg}x\n")
        f.write(f"  Stop Loss: {args.out_marg}x\n")
        f.write(f"  Decision Target: {args.target_marg}x\n\n")
        
        f.write("DATA CONFIGURATION:\n")
        f.write("-" * 30 + "\n")
        f.write(f"  Test Stocks: {args.test_stocks}\n")
        f.write(f"  Test Period: {args.test_start_date} to {args.test_end_date}\n")
        f.write(f"  Number of Stocks: {args.num_stock}\n\n")
        
        f.write("FINAL EVALUATION RESULTS:\n")
        f.write("=" * 60 + "\n\n")
        
        for stock_idx in range(args.num_stock):
            f.write(f"Stock {args.test_stocks[stock_idx]}:\n")
            f.write(f"  Total Trades: {int(total_trades_list[stock_idx])}\n")
            f.write(f"  Total Profit: ${total_profits_list[stock_idx]:.2f}\n")
            f.write(f"  Return: {final_returns_list[stock_idx]:.2f}%\n")
            if total_trades_list[stock_idx] > 0:
                avg_profit = total_profits_list[stock_idx] / total_trades_list[stock_idx]
                f.write(f"  Avg Profit per Trade: ${avg_profit:.2f}\n")
            f.write("\n")
        
        f.write("OVERALL PERFORMANCE:\n")
        f.write("-" * 30 + "\n")
        f.write(f"  Total Trades: {int(total_trades_all)}\n")
        f.write(f"  Total Profit: ${total_profits.sum():.2f}\n")
        f.write(f"  Overall Return: {overall_return:.2f}%\n")
        if total_trades_all > 0:
            f.write(f"  Avg Profit per Trade: ${total_profits.sum() / total_trades_all:.2f}\n")
        f.write("=" * 60 + "\n")
    
    print(f"\nEvaluation results saved to:")
    print(f"  JSON: {json_filepath}")
    print(f"  Summary: {txt_filepath}")
    
    return json_filepath, txt_filepath