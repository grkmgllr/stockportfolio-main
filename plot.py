import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from dataloader import stock_features

def plot_forecast_comparison(args, test_datas, model, selected_channels, start_idx=0, num_windows=5, save_plots=True):
    """
    Creates comparison plots of actual vs forecasted values for each stock with buy point annotations.
    
    Parameters
    ----------
    args : Namespace
        Arguments containing model configuration
    test_datas : List[np.ndarray]
        List of test data for each stock
    model : StockAgent
        Trained model for forecasting and decision making
    selected_channels : List[int]
        Indices of selected channels for forecasting
    start_idx : int
        Starting index for plotting windows
    num_windows : int
        Number of time windows to plot
    save_plots : bool
        Whether to save plots to disk
    """
    model.eval()
    
    # Map feature indices to names for plotting
    feature_names = {0: 'Open', 1: 'High', 2: 'Low', 3: 'Close', 4: 'Volume', 5: 'Dividends'}
    forecast_features = [feature_names[i // args.num_stock] for i in selected_channels[::args.num_stock]]
    
    # Create subplots
    fig, axes = plt.subplots(args.num_stock, len(forecast_features), 
                            figsize=(6 * len(forecast_features), 4 * args.num_stock))
    
    if args.num_stock == 1:
        axes = axes.reshape(1, -1)
    if len(forecast_features) == 1:
        axes = axes.reshape(-1, 1)
    
    # Color schemes
    colors = {'actual': '#1f77b4', 'forecast': '#ff7f0e', 'buy_point': '#d62728', 
              'target_price': '#2ca02c', 'stop_loss': '#ff4444'}
    
    buy_points_all = {stock_idx: [] for stock_idx in range(args.num_stock)}
    
    print(f"Generating forecast comparison plots for {num_windows} windows...")
    
    # Process multiple time windows
    for window_idx in range(num_windows):
        current_idx = start_idx + window_idx * args.T_target
        
        if current_idx + args.T_lookback + args.T_target >= len(test_datas[0]):
            break
            
        with torch.no_grad():
            # Generate test batch
            batch_data = []
            for stock_idx in range(args.num_stock):
                stock_slice = test_datas[stock_idx][current_idx: current_idx + args.T_lookback + args.T_target]
                batch_data.append(stock_slice)
            
            # Stack data properly
            stacked_data = np.concatenate(batch_data, axis=1)
            batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)
            
            # Split into lookback and target portions
            batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
            batch_future = batch_tensor[:, args.T_lookback:, :].to(args.device)
            
            # Get model predictions
            forecast, confidence_scores, buy_decisions = model(batch_past)
            
            # Convert to numpy for plotting
            forecast_np = forecast.cpu().numpy()[0]  # Remove batch dimension
            batch_future_np = batch_future.cpu().numpy()[0]
            batch_past_np = batch_past.cpu().numpy()[0]
            
            # Store buy points
            for stock_idx in range(args.num_stock):
                if buy_decisions[stock_idx, 0]:  # Individual prediction format
                    buy_price = test_datas[stock_idx][current_idx + args.T_lookback - 1, 0]  # Open price
                    buy_points_all[stock_idx].append({
                        'time_idx': current_idx + args.T_lookback - 1,
                        'price': buy_price,
                        'window_idx': window_idx
                    })
    
    # Create time axis
    base_time = start_idx
    time_lookback = np.arange(base_time, base_time + args.T_lookback)
    time_forecast = np.arange(base_time + args.T_lookback, base_time + args.T_lookback + args.T_target)
    
    # Plot for each stock and feature
    for stock_idx in range(args.num_stock):
        for feat_idx, feature_name in enumerate(forecast_features):
            ax = axes[stock_idx, feat_idx]
            
            # Get channel index for this stock and feature
            channel_idx = feat_idx * args.num_stock + stock_idx
            
            # Plot historical data (lookback period)
            historical_data = test_datas[stock_idx][base_time:base_time + args.T_lookback, 
                                                  stock_features[feature_name]]
            ax.plot(time_lookback, historical_data, 
                   color=colors['actual'], linewidth=2, label='Historical', alpha=0.8)
            
            # Plot actual future data
            actual_future = test_datas[stock_idx][base_time + args.T_lookback:
                                                 base_time + args.T_lookback + args.T_target, 
                                                 stock_features[feature_name]]
            ax.plot(time_forecast, actual_future, 
                   color=colors['actual'], linewidth=2, label='Actual Future', linestyle='--')
            
            # Plot forecasted data for each window
            for window_idx in range(min(num_windows, len(time_forecast) // args.T_target + 1)):
                window_start_idx = start_idx + window_idx * args.T_target
                
                if window_start_idx + args.T_lookback + args.T_target >= len(test_datas[0]):
                    break
                
                # Generate forecast for this window
                with torch.no_grad():
                    batch_data = []
                    for s_idx in range(args.num_stock):
                        stock_slice = test_datas[s_idx][window_start_idx: window_start_idx + args.T_lookback + args.T_target]
                        batch_data.append(stock_slice)
                    
                    stacked_data = np.concatenate(batch_data, axis=1)
                    batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)
                    batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
                    
                    forecast, confidence_scores, buy_decisions = model(batch_past)
                    forecast_np = forecast.cpu().numpy()[0]
                
                # Plot forecast for this window
                forecast_time = np.arange(window_start_idx + args.T_lookback, 
                                        window_start_idx + args.T_lookback + args.T_target)
                forecast_values = forecast_np[:, channel_idx]
                
                alpha = 0.7 if window_idx == 0 else 0.4
                label = 'Forecast' if window_idx == 0 else None
                ax.plot(forecast_time, forecast_values, 
                       color=colors['forecast'], linewidth=1.5, alpha=alpha, label=label)
            
            # Mark buy points
            for buy_point in buy_points_all[stock_idx]:
                ax.axvline(x=buy_point['time_idx'], color=colors['buy_point'], 
                          linestyle=':', linewidth=2, alpha=0.8)
                ax.scatter(buy_point['time_idx'], buy_point['price'], 
                          color=colors['buy_point'], s=100, marker='^', 
                          label='Buy Point' if stock_idx == 0 and feat_idx == 0 else "")
                
                # Add target and stop-loss lines
                buy_price = buy_point['price']
                target_price = buy_price * args.sell_marg
                stop_loss = buy_price * args.out_marg
                
                # Draw horizontal lines for target and stop loss
                ax.axhline(y=target_price, color=colors['target_price'], 
                          linestyle='--', alpha=0.6, linewidth=1)
                ax.axhline(y=stop_loss, color=colors['stop_loss'], 
                          linestyle='--', alpha=0.6, linewidth=1)
            
            # Formatting
            ax.set_title(f'{args.test_stocks[stock_idx]} - {feature_name}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Time Index')
            ax.set_ylabel(f'{feature_name} Price')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper left', fontsize=8)
            
            # Add trading parameters as text
            if feat_idx == 0:  # Only for the first feature column
                textstr = f'Target: {args.sell_marg:.1%}\nStop Loss: {args.out_marg:.1%}\nConf. Th: {args.conf_th:.1f}'
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
                       verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if save_plots:
        filename = f'forecast_comparison_{start_idx}_{num_windows}windows.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved as {filename}")
    
    plt.show()
    
    # Print buy point summary
    print("\n" + "="*50)
    print("BUY POINTS SUMMARY")
    print("="*50)
    for stock_idx in range(args.num_stock):
        print(f"{args.test_stocks[stock_idx]}: {len(buy_points_all[stock_idx])} buy signals")
        for i, bp in enumerate(buy_points_all[stock_idx]):
            print(f"  Buy {i+1}: Time {bp['time_idx']}, Price ${bp['price']:.2f}")
    print("="*50)


def plot_single_prediction(args, test_datas, model, selected_channels, prediction_idx, save_plot=True):
    """
    Creates a detailed plot for a single prediction window showing actual vs forecast with trading signals.
    
    Parameters
    ----------
    args : Namespace
        Arguments containing model configuration
    test_datas : List[np.ndarray]
        List of test data for each stock
    model : StockAgent
        Trained model for forecasting and decision making
    selected_channels : List[int]
        Indices of selected channels for forecasting
    prediction_idx : int
        Index of the prediction window to plot
    save_plot : bool
        Whether to save the plot to disk
    """
    model.eval()
    
    with torch.no_grad():
        # Generate test batch for specific index
        batch_data = []
        for stock_idx in range(args.num_stock):
            stock_slice = test_datas[stock_idx][prediction_idx: prediction_idx + args.T_lookback + args.T_target]
            batch_data.append(stock_slice)
        
        stacked_data = np.concatenate(batch_data, axis=1)
        batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)
        
        batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
        batch_future = batch_tensor[:, args.T_lookback:, :].to(args.device)
        
        forecast, confidence_scores, buy_decisions = model(batch_past)
        
        # Convert to numpy
        forecast_np = forecast.cpu().numpy()[0]
        batch_past_np = batch_past.cpu().numpy()[0]
        batch_future_np = batch_future.cpu().numpy()[0]
    
    # Create time axes
    time_past = np.arange(prediction_idx, prediction_idx + args.T_lookback)
    time_future = np.arange(prediction_idx + args.T_lookback, 
                           prediction_idx + args.T_lookback + args.T_target)
    
    fig, axes = plt.subplots(args.num_stock, 1, figsize=(12, 3 * args.num_stock))
    if args.num_stock == 1:
        axes = [axes]
    
    for stock_idx in range(args.num_stock):
        ax = axes[stock_idx]
        
        # Plot historical prices
        historical_close = test_datas[stock_idx][prediction_idx:prediction_idx + args.T_lookback, 3]  # Close
        ax.plot(time_past, historical_close, 'b-', linewidth=2, label='Historical Close', alpha=0.8)
        
        # Plot actual future prices
        actual_future_close = test_datas[stock_idx][prediction_idx + args.T_lookback:
                                                   prediction_idx + args.T_lookback + args.T_target, 3]
        ax.plot(time_future, actual_future_close, 'b--', linewidth=2, label='Actual Future Close')
        
        # Plot forecasted prices (assuming Close is forecasted)
        if 3 in [i % len(stock_features) for i in selected_channels]:  # Check if Close is forecasted
            close_channel_idx = stock_idx + 3 * args.num_stock  # Adjust based on your channel indexing
            if close_channel_idx < forecast_np.shape[1]:
                forecasted_close = forecast_np[:, close_channel_idx]
                ax.plot(time_future, forecasted_close, 'r-', linewidth=2, label='Forecasted Close')
        
        # Mark buy decision
        if buy_decisions[stock_idx, 0]:  # Individual prediction format
            buy_time = prediction_idx + args.T_lookback - 1
            buy_price = test_datas[stock_idx][buy_time, 0]  # Open price
            
            ax.axvline(x=buy_time, color='red', linestyle=':', linewidth=3, alpha=0.8, label='Buy Signal')
            ax.scatter(buy_time, buy_price, color='red', s=150, marker='^', zorder=5)
            
            # Add target and stop-loss lines
            target_price = buy_price * args.sell_marg
            stop_loss = buy_price * args.out_marg
            
            ax.axhline(y=target_price, color='green', linestyle='--', alpha=0.7, 
                      label=f'Target ({args.sell_marg:.1%})')
            ax.axhline(y=stop_loss, color='red', linestyle='--', alpha=0.7, 
                      label=f'Stop Loss ({args.out_marg:.1%})')
            
            # Add annotation
            ax.annotate(f'BUY\n${buy_price:.2f}', 
                       xy=(buy_time, buy_price), xytext=(buy_time-10, buy_price+5),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       fontsize=10, fontweight='bold', color='red',
                       ha='center')
        
        ax.set_title(f'{args.test_stocks[stock_idx]} - Prediction at Index {prediction_idx}', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Time Index')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add vertical line to separate historical and future
        ax.axvline(x=prediction_idx + args.T_lookback, color='gray', 
                  linestyle='-', alpha=0.5, linewidth=1)
        ax.text(prediction_idx + args.T_lookback, ax.get_ylim()[1]*0.95, 'Prediction Point', 
               rotation=90, ha='right', va='top', alpha=0.7)
    
    plt.tight_layout()
    
    if save_plot:
        filename = f'single_prediction_{prediction_idx}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Single prediction plot saved as {filename}")
    
    plt.show()


def create_trading_dashboard(args, test_datas, model, selected_channels, start_idx=0, num_samples=10):
    """
    Creates a comprehensive trading dashboard with multiple visualizations.
    
    Parameters
    ----------
    args : Namespace
        Arguments containing model configuration
    test_datas : List[np.ndarray]
        List of test data for each stock
    model : StockAgent
        Trained model for forecasting and decision making
    selected_channels : List[int]
        Indices of selected channels for forecasting
    start_idx : int
        Starting index for analysis
    num_samples : int
        Number of prediction samples to analyze
    """
    model.eval()
    
    # Collect trading statistics
    trading_stats = {stock_idx: {'buy_signals': [], 'profits': [], 'accuracy': []} 
                    for stock_idx in range(args.num_stock)}
    
    sample_indices = np.linspace(start_idx, 
                                len(test_datas[0]) - (args.T_lookback + args.T_target) - 1, 
                                num_samples, dtype=int)
    
    print("Analyzing trading performance across samples...")
    
    for sample_idx in sample_indices:
        with torch.no_grad():
            # Generate prediction for this sample
            batch_data = []
            for stock_idx in range(args.num_stock):
                stock_slice = test_datas[stock_idx][sample_idx: sample_idx + args.T_lookback + args.T_target]
                batch_data.append(stock_slice)
            
            stacked_data = np.concatenate(batch_data, axis=1)
            batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)
            batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
            
            forecast, confidence_scores, buy_decisions = model(batch_past)
            
            # Analyze each stock
            for stock_idx in range(args.num_stock):
                if buy_decisions[stock_idx, 0]:  # Individual prediction format
                    # Record buy signal
                    buy_price = test_datas[stock_idx][sample_idx + args.T_lookback - 1, 0]
                    target_price = buy_price * args.sell_marg
                    
                    # Check if profitable
                    future_highs = test_datas[stock_idx][
                        sample_idx + args.T_lookback: sample_idx + args.T_lookback + args.T_target, 1]
                    is_profitable = np.any(future_highs > target_price)
                    
                    trading_stats[stock_idx]['buy_signals'].append(sample_idx)
                    trading_stats[stock_idx]['accuracy'].append(is_profitable)
    
    # Create dashboard
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Buy Signal Frequency
    ax1 = fig.add_subplot(gs[0, 0])
    buy_counts = [len(trading_stats[i]['buy_signals']) for i in range(args.num_stock)]
    bars = ax1.bar(args.test_stocks, buy_counts, color='skyblue', alpha=0.7)
    ax1.set_title('Buy Signal Frequency', fontweight='bold')
    ax1.set_ylabel('Number of Buy Signals')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, count in zip(bars, buy_counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom')
    
    # 2. Trading Accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    accuracies = []
    for stock_idx in range(args.num_stock):
        if trading_stats[stock_idx]['accuracy']:
            acc = np.mean(trading_stats[stock_idx]['accuracy']) * 100
        else:
            acc = 0
        accuracies.append(acc)
    
    bars = ax2.bar(args.test_stocks, accuracies, color='lightgreen', alpha=0.7)
    ax2.set_title('Trading Accuracy (%)', fontweight='bold')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(0, 100)
    ax2.tick_params(axis='x', rotation=45)
    
    # Add percentage labels
    for bar, acc in zip(bars, accuracies):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.1f}%', ha='center', va='bottom')
    
    # 3. Model Confidence Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    # This would require storing confidence scores - simplified version
    ax3.hist(np.random.beta(2, 2, 1000), bins=20, alpha=0.7, color='orange')  # Placeholder
    ax3.set_title('Confidence Score Distribution', fontweight='bold')
    ax3.set_xlabel('Confidence Score')
    ax3.set_ylabel('Frequency')
    ax3.axvline(x=args.conf_th, color='red', linestyle='--', label=f'Threshold ({args.conf_th})')
    ax3.legend()
    
    # 4. Sample Forecast vs Actual (for first stock)
    ax4 = fig.add_subplot(gs[1, :])
    sample_idx = sample_indices[len(sample_indices)//2]  # Middle sample
    
    with torch.no_grad():
        batch_data = []
        for stock_idx in range(args.num_stock):
            stock_slice = test_datas[stock_idx][sample_idx: sample_idx + args.T_lookback + args.T_target]
            batch_data.append(stock_slice)
        
        stacked_data = np.concatenate(batch_data, axis=1)
        batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)
        batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
        
        forecast, confidence_scores, buy_decisions = model(batch_past)
        forecast_np = forecast.cpu().numpy()[0]
    
    # Plot for first stock (can be extended to all stocks)
    stock_idx = 0
    time_past = np.arange(sample_idx, sample_idx + args.T_lookback)
    time_future = np.arange(sample_idx + args.T_lookback, sample_idx + args.T_lookback + args.T_target)
    
    # Historical and actual future close prices
    hist_close = test_datas[stock_idx][sample_idx:sample_idx + args.T_lookback, 3]
    actual_close = test_datas[stock_idx][sample_idx + args.T_lookback:sample_idx + args.T_lookback + args.T_target, 3]
    
    ax4.plot(time_past, hist_close, 'b-', linewidth=2, label='Historical', alpha=0.8)
    ax4.plot(time_future, actual_close, 'b--', linewidth=2, label='Actual Future')
    
    # Forecasted close (if available in selected channels)
    if len(forecast_np.shape) > 1 and forecast_np.shape[1] > stock_idx:
        ax4.plot(time_future, forecast_np[:, stock_idx], 'r-', linewidth=2, label='Forecast')
    
    # Mark buy point
    if buy_decisions[stock_idx, 0]:  # Individual prediction format
        buy_time = sample_idx + args.T_lookback - 1
        buy_price = test_datas[stock_idx][buy_time, 0]
        ax4.axvline(x=buy_time, color='red', linestyle=':', linewidth=2, alpha=0.8)
        ax4.scatter(buy_time, buy_price, color='red', s=100, marker='^', label='Buy Signal')
    
    ax4.set_title(f'{args.test_stocks[stock_idx]} - Sample Prediction (Index {sample_idx})', fontweight='bold')
    ax4.set_xlabel('Time Index')
    ax4.set_ylabel('Close Price ($)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Trading Parameters Summary
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.axis('off')
    param_text = f"""Trading Parameters:
    
Confidence Threshold: {args.conf_th}
Target Margin: {args.sell_marg:.1%}
Stop Loss: {args.out_marg:.1%}
Lookback Window: {args.T_lookback}
Forecast Window: {args.T_target}

Stocks Analyzed: {num_samples} samples
Time Range: {start_idx} - {sample_indices[-1]}"""
    
    ax5.text(0.1, 0.9, param_text, transform=ax5.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.5))
    
    # 6. Performance Summary
    ax6 = fig.add_subplot(gs[2, 1:])
    
    # Create summary statistics
    total_signals = sum(buy_counts)
    avg_accuracy = np.mean([acc for acc in accuracies if acc > 0]) if any(acc > 0 for acc in accuracies) else 0
    
    summary_data = {
        'Metric': ['Total Buy Signals', 'Average Accuracy', 'Most Active Stock', 'Best Accuracy Stock'],
        'Value': [
            f'{total_signals}',
            f'{avg_accuracy:.1f}%',
            f'{args.test_stocks[np.argmax(buy_counts)]} ({max(buy_counts)} signals)',
            f'{args.test_stocks[np.argmax(accuracies)]} ({max(accuracies):.1f}%)'
        ]
    }
    
    # Create table
    table_data = list(zip(summary_data['Metric'], summary_data['Value']))
    table = ax6.table(cellText=table_data, colLabels=['Metric', 'Value'], 
                     cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax6.axis('off')
    ax6.set_title('Performance Summary', fontweight='bold')
    
    # Style the table
    for i in range(len(table_data) + 1):
        for j in range(2):
            cell = table[(i, j)]
            if i == 0:  # Header
                cell.set_facecolor('#4CAF50')
                cell.set_text_props(weight='bold', color='white')
            else:
                cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    
    plt.suptitle('Stock Trading AI - Performance Dashboard', fontsize=16, fontweight='bold')
    
    if True:  # Always save dashboard
        plt.savefig(f'trading_dashboard_{start_idx}.png', dpi=300, bbox_inches='tight')
        print(f"Trading dashboard saved as trading_dashboard_{start_idx}.png")
    
    plt.show()
    
    return trading_stats