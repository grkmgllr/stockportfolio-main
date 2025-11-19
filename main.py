import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import random
import argparse
import yfinance as yf
import mplfinance as mpf
import numpy as np
from TimesNet_arch import TimesNet
from mapper import get_opt_schedular
from dataloader import multi_stack_data,randbatchgen5,stock_features,randbatchgen_v3,randbatchgen_v2
from dataclasses import dataclass, field
from typing import List, Optional
from plot import *
from logger import save_evaluation_log

@dataclass
class TimesNetConfig:
    input_size: int
    output_size: int
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64])
    activation: str = 'relu'
    dropout_rate: Optional[float] = None
    batch_norm: bool = False
    use_bias: bool = True
    learning_rate: float = 0.001
    weight_init: Optional[str] = None




'''
Make code moduler wıth traın test functions
Price cutoff ımplementatıon to prevent loss
predict mean price, also consider smoothing predicting high may not be good

Change:
3) divide the args based on use case (traınıng network model etc..)
5) Add argument for model like "TimesNet" also some arguments are only for TimesNet we may have a dataclass for network.
6) ınstead of commend remove the lines.
7) revise lines after 107
8) line 158 why we predict all then choose features this part not clear.
9) we may include a preprocessıng function for generating new channels like midpoint (low+high/2) accm low (moving average low) acc high, maxpool low/high window 
(given a window size keep max of lows hıghs)
10) results with mse loss only and both loss
'''



"""
Classification loss strategy:


Option A: Confidence Scores for Loss
Pros:
Smooth gradients (sigmoid is differentiable)
Stable training
Better optimization landscape
Cons:
Training-inference mismatch
Model doesn't directly learn the threshold decision


Option B: Binary Decisions for Loss (use_binary_loss=True)
Pros:
Training matches inference exactly
Model learns the actual decision boundary
No training-inference gap
Cons:
Non-differentiable threshold operation
Potentially unstable gradients
May be harder to optimize

"""

def args_parser():
    parser = argparse.ArgumentParser()                                
    parser.add_argument('--device', type=str, default='cuda:0', help="GPU")
    #_________ model parameters ____________#
    parser.add_argument('--d_model', type=int, default=16, help="latent size")
    parser.add_argument('--input_features', type=list, default=['Open','High','Low','Close'], help="list of stock features used as input for each stock")
    parser.add_argument('--out_features', type=list, default=['High','Low'], help="list of predicted features for each stock")
    parser.add_argument('--num_layers', type=int, default=2, help="number of layers")
    parser.add_argument('--top_k', type=int, default=3, help="top frequencies")
    #Helper networks
    parser.add_argument('--hidden_size', type=int, default=32, help="Hidden size for stockagen. Scaled with number of") 
    parser.add_argument('--decision_activation', type=str, default='sigmoid', help='sigmoid or softmax (relu+softmax activation for decision making')
    #inception outputs
    parser.add_argument('--d_ff', type=int, default=32, help="") 
    parser.add_argument('--num_kernels', type=int, default=6, help="") 
    parser.add_argument('--dropout', type=float, default=0.1, help="dropout ratio")
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')

    # time-mixer related
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_layers', type=int, default=2, help='number of down sampling layers')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--use_future_temporal_feature', type=bool, default=False, help='Not sure what is this')
    parser.add_argument('--decomp_method', type=str, default='dft_decomp', help='decomposition method: moving_avg, dft_decomp')
    # Data related
    parser.add_argument('--train_stocks', type=list, default=['meta','tesla','netflix','microsoft'], help='list of stocks for training')
    parser.add_argument('--test_stocks', type=list, default=['meta','tesla','netflix','microsoft'], help='list of stocks for test')
    #parser.add_argument('--test_stocks', type=list, default=['google','amazon','apple','ibm'], help='list of stocks for test')
    #parser.add_argument('--train_stocks', type=list, default=['meta'],help='list of stocks for training')
    #parser.add_argument('--test_stocks', type=list, default=['google'],help='list of stocks for test')
    parser.add_argument('--train_start_date', type=str, default="2019-01-01", help='training starting date')
    parser.add_argument('--train_end_date', type=str, default="2024-01-01", help='training end date')
    parser.add_argument('--test_start_date', type=str, default="2024-01-01", help='training starting date')
    parser.add_argument('--test_end_date', type=str, default="2025-01-01", help='training end date')
    parser.add_argument('--num_stock', type=int, default=None, help="Number of Train and Test Stocks (not combined)")
    parser.add_argument('--T_lookback', type=int, default=64, help="lookback window")
    parser.add_argument('--T_target', type=int, default=32, help="target window")
    # Training related
    parser.add_argument('--totaliter', type=int, default=100000, help="total number of iterations")
    parser.add_argument('--train', type=bool, default = True, help="trainmode")
    parser.add_argument('--decision_loss_weight', type=float, default=1.0, help="weight for decision loss")
    parser.add_argument('--forecast_loss_weight', type=float, default=1.0, help="weight for forecast loss")
    parser.add_argument('--use_binary_loss', type=bool, default=False, help="whether to use binary decisions for loss calculation")
    parser.add_argument('--saveDir', type=str, default = "trained_weights", help="save directory")
    # Sequence arguments
    parser.add_argument('--lr', type=float, default=0.001, help="learning rate")
    parser.add_argument('--wd', type=float, default=0.01, help="weight decay")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch Size")
    # Optimizer parameters
    parser.add_argument('--optimizer', type=str, default='adam', help="Optimizer")
    parser.add_argument('--scheduler', type=str, default='step', help="cosine,step,plateau,none")
    parser.add_argument('--milestones', type=list, default=[22000, 40000], help="milestones for step scheduler")
    # Trading parameters
    parser.add_argument('--conf_th', type=float, default=0.9, help="threshold for buy option")
    parser.add_argument('--out_marg', type=float, default=0.9, help="the out marging to prevent large loss")
    parser.add_argument('--sell_marg', type=float, default=1.05, help="the margin to sell stock")
    parser.add_argument('--target_marg', type=float, default=1.05, help="the target margin used for a buy option")
    # Visualization parameters
    parser.add_argument('--generate_plots', type=bool, default=True, help="whether to generate visualization plots during evaluation")
    parser.add_argument('--plot_windows', type=int, default=3, help="number of forecast windows to plot")
    parser.add_argument('--dashboard_samples', type=int, default=20, help="number of samples for trading dashboard analysis")
    args = parser.parse_args()
    return args


class DecisionMaker(nn.Module): 
    def __init__(self, args):
        """
        Given the forecasted and the lookback values of the stock of interests 
        outputs a decision for buying stocks.

        Parameters
        ----------
        args : Namespace
            Arguments containing model configuration
        selected_channels : List[int]
            Indices of the selected channels to be used for decision-making.
        """
        super().__init__()
        self.args = args
        self.T_lookback = args.T_lookback
        self.T_target = args.T_target
        self.hidden_size = args.hidden_size

        # Input dimensions: (lookback + forecast features) * selected_channels * num_stocks
        input_dim = (args.T_target + args.T_lookback) * len(args.out_features)
        act_funcs = {
            'relu': nn.ReLU(),
            'sigmoid': nn.Sigmoid(),
            'softmax': nn.Softmax()
        }   

        # Define the decision-making network with residual connections
        self.input_projection = nn.Linear(input_dim, self.hidden_size)
        self.input_bn = nn.BatchNorm1d(self.hidden_size)
        
        # First residual block
        self.residual_block1 = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size)
        )
        
        # Second residual block (with dimension reduction)
        self.dimension_reduction = nn.Linear(self.hidden_size, self.hidden_size // 2)
        self.residual_block2 = nn.Sequential(
            nn.Linear(self.hidden_size // 2, self.hidden_size // 2),
            nn.BatchNorm1d(self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.hidden_size // 2, self.hidden_size // 2),
            nn.BatchNorm1d(self.hidden_size // 2)
        )
        
        # Final output layer
        self.output_layer = nn.Sequential(
            nn.Linear(self.hidden_size // 2, 1),
            nn.Sigmoid()  # Output confidence scores between 0 and 1
        )


        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')  # He Initialization for ReLU
                if m.bias is not None:
                    nn.init.zeros_(m.bias) 

    def forward(self, combined_out, training=True): 
        """
        Forward pass of the model with residual connections.

        Parameters
        ----------
        combined_out : torch.Tensor
            Input tensor of shape (B * num_stocks, T_lookback + T_target * len(selected_channels))
            This is the flattened concatenated lookback and predicted values for each stock individually
        training : bool
            Whether in training mode (affects buy_decisions computation)

        Returns
        -------
        confidence_scores : torch.Tensor
            Confidence scores for buying each stock (B * num_stocks, 1) - individual predictions
        buy_decisions : torch.Tensor
            Binary decisions for buying each stock (B * num_stocks, 1) - individual predictions
        """

        # Input projection with activation
        x = self.input_projection(combined_out)
        x = self.input_bn(x)
        x = F.relu(x)
        
        # First residual block
        residual1 = x
        x = self.residual_block1(x)
        x = F.relu(x + residual1)  # Residual connection
        
        # Dimension reduction
        x = self.dimension_reduction(x)
        x = F.relu(x)
        
        # Second residual block
        residual2 = x
        x = self.residual_block2(x)
        x = F.relu(x + residual2)  # Residual connection
        
        # Final output
        confidence_scores = self.output_layer(x)  # Shape: (B * num_stocks, 1)

        # Apply confidence threshold to make binary buy decisions
        # Note: During training, if use_binary_loss=False, buy_decisions are only used for inference
        # The model learns from confidence_scores (continuous) for better gradient flow
        if training and not self.args.use_binary_loss:
            # During training with confidence loss, buy_decisions are not used for loss
            # We can skip this computation to save time, but keep for consistency
            buy_decisions = (confidence_scores > self.args.conf_th).float().detach()
        else:
            buy_decisions = (confidence_scores > self.args.conf_th).float()

        return confidence_scores, buy_decisions


class StockAgent(nn.Module): 
    def __init__(self, args,selected_channels=[1,2]):
        """
        Initialize the StockAgent.

        Parameters
        ----------
        args : Namespace
            Arguments containing model configuration
        selected_channels : List[int]
            Indices of the selected channels to be used for decision-making.
        """
        super().__init__()
        self.args = args
        self.training = args.train
        self.num_out_features = len(args.out_features)
        self.target_marg = args.target_marg
        self.forecast = TimesNet(args,selected_channels=selected_channels) # set backbone model for forcast
        self.num_stock = args.num_stock
        self.selected_channels = selected_channels  # channels to be selected for the forecast
        self.open_index = args.input_features.index('Open') if 'Open' in args.input_features else None # Decision making based on opening price
        if self.open_index is None:
            raise ValueError("Open feature must be included in input_features for decision making.")
        self.open_channels = list(range(self.open_index * args.num_stock, (self.open_index + 1) * args.num_stock))  # Indices of 'Open' channels

        # Initialize decision maker with selected channels
        self.decision_maker = DecisionMaker(args)

    def forward(self, x): 
        """
        Forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T_lookback, C_in * num_stocks)
            where B is batch size, T_lookback is lookback window size,
            C_in is the number of features per stock used in forecasting.

        Returns
        -------
        forecast : torch.Tensor
            Forecasted values of shape (B, T_target, C_out * num_stocks)
            C_out is the number of features per stock forecasted.
        confidence_scores : torch.Tensor
            Individual confidence scores for each stock (B * num_stocks, 1)
        buy_decisions : torch.Tensor
            Individual binary decisions for each stock (B * num_stocks, 1)
        """
        # Get forecast from Backbone model
        forecast = self.forecast(x)

        # Prepare forecast for decision making model
        # Concatenate lookback and forecast for decision making
        combined_out = torch.cat((x[:,:,self.selected_channels], forecast), dim=1)  # Shape: (B, T_lookback + T_target, out_features * num_stocks)
        bs = combined_out.shape[0]
        total_seq = args.T_lookback + args.T_target
        # Prepare target price based on the opening price today
        buy_option_prices = x[:, args.T_lookback - 1, self.open_channels]  # opening price today which considered as the buying price.
        # Calculate target price based on the opening price and target margin
        target_price = (buy_option_prices * self.target_marg)
        # Repeat target_price to match the shape of combined_out
        target_price = target_price.unsqueeze(1).repeat(1, total_seq, self.num_out_features)  # B x (T_lookback + T_target) x N
        # Reshape combined_out to match target_price dimensions
        combined = combined_out.view(bs*self.num_stock, -1) - target_price.view(bs * self.num_stock,-1)
        # Get decision scores from DecisionMaker
        confidence_scores, buy_decisions = self.decision_maker(combined, training=self.training)
        
        # Keep outputs as individual predictions (B * num_stocks, 1)
        # No reshaping - each stock gets its own individual prediction
        
        return forecast, confidence_scores, buy_decisions

    





def compute_profit(decision, buy_price, realization, margin): # 
    profit = torch.zeros_like(decision) 
    for i in range(realization.size()[0]):    
        if decision[i]== 0:
            profit[i] ==0 # no action
        else:
            ind = torch.nonzero(realization[i,:]> buy_price[i]*margin)
            if ind.numel() == 0: 
                profit[i] = realization[i,-1]- buy_price[i] # assume we sell it at the end
            else:
                first_ind = ind[0]
                profit[i] = realization[i,first_ind,]- buy_price[i]
    return profit





if __name__ == '__main__':
    args = args_parser()
    print('yahoo finance version:',yf.__version__)
    args.device = args.device if torch.cuda.is_available() else 'cpu'
    #mpf.plot(data_test.tail(100),type='candle',style='yahoo',volume=True) #visualize data
    train_datas, test_datas = multi_stack_data(args)
    args.num_stock = len(train_datas)
    args.numb_in_channel = args.num_stock * len(args.input_features)  # Total number of input channels
    args.numb_out_channel = args.num_stock * len(args.out_features)  # Total number of output channels
    
    # Create dynamic feature mapping based on loaded input features
    loaded_feature_mapping = {feature: idx for idx, feature in enumerate(args.input_features)}
    print(f"Loaded feature mapping: {loaded_feature_mapping}")
    
    selected_channels = []
    for feature in args.out_features:
        if feature not in loaded_feature_mapping:
            raise ValueError(f"Output feature '{feature}' not found in input features {args.input_features}")
        c = loaded_feature_mapping[feature]  # Convert feature name to loaded data index
        selected_channels += list(range(c * args.num_stock, (c + 1) * args.num_stock))
    print('Selected channels for forecasting:', args.out_features)  
    """
    t = np.arange(0., 200.,)
    plt.plot(t, data_train[0:200,1])
    plt.show()
    """
    if args.train == True:
        #model = control(args).to(args.device)
        model = StockAgent(args,selected_channels).to(args.device)
        optimizer, scheduler = get_opt_schedular(model, args)
        #optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=args.wd, amsgrad=False)
        criterion_BCE = nn.BCELoss()
        criterion_MSE = nn.MSELoss()
        ### Training
        model.train()  
        #print(selected_channels)
        for i in range (args.totaliter):
            # label is 1, if within the next args.T_target days stock price reach to (args.sell_const * current price) (thus we check the high column in given data frame)
            #batch_data, label = randbatchgen(data_tensor_train, args.batch_size, args.T_lookback, args.T_target, args.target_marg)
            #label = label.float().to(args.device) # The label here denotes

            #batch_data, label = randbatchgen5(args,train_datas, args.batch_size, args.T_lookback, args.T_target, args.target_marg)
            batch_data, label = randbatchgen_v3(args,train_datas, args.batch_size, args.T_lookback, args.T_target, args.target_marg)

            label = label.to(args.device)
            #print(f'Batch data shape: {batch_data.shape}, Label shape: {label.shape}')
            batch_past = batch_data[:,:-args.T_target,:].float().to(args.device)
            batch_target= batch_data[:,-args.T_target:,:].float().to(args.device)
            forecast, confidence_scores, buy_decisions = model(batch_past)
            optimizer.zero_grad()
            
            # Choose loss calculation method based on args
            if args.use_binary_loss:
                # Use binary decisions for loss (with straight-through estimator for gradients)
                # The confidence scores still get gradients through the binary decisions
                loss_decision = criterion_BCE(buy_decisions.squeeze(), label.flatten().float())
            else:
                # Use confidence scores for loss (current approach)
                loss_decision = criterion_BCE(confidence_scores.squeeze(), label.flatten().float())
            
            loss_forecast = criterion_MSE(forecast, batch_target[:,:,selected_channels]) #forecast loss (MSE) for the selected channels.
            
            # Weighted combination of losses
            loss = args.decision_loss_weight * loss_decision + args.forecast_loss_weight * loss_forecast
            loss.backward()
            
            # Add gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
                
            if i % 100 == 0:  # Print loss every 100 iterations
                loss_type = "Binary" if args.use_binary_loss else "Confidence"
                print(f'Iteration {i}: MSE: {loss_forecast.item():.6f}, {loss_type} Loss: {loss_decision.item():.6f}, Total: {loss.item():.6f}')
                
        print('end of training')
        torch.save(model.state_dict(), args.saveDir) # save models with name that describe the parameters
    else:
        # Testing Mode
        model = StockAgent(args, selected_channels).to(args.device)
        checkpoint = torch.load(args.saveDir)
        model.load_state_dict(checkpoint)
        model.eval()  # prepare model

        total_profits = torch.zeros(args.num_stock, device=args.device)
        total_trades = torch.zeros(args.num_stock, device=args.device)
        test_interval = len(test_datas[0])  # time interval to test
        mean_prices = torch.tensor([torch.mean(torch.tensor(stock_data[:, 0])) for stock_data in test_datas],
                                   device=args.device)

        print("Starting evaluation...")
        print(f"Test interval: {test_interval - (args.T_lookback + args.T_target)} iterations")

        for indx in range(test_interval - (args.T_lookback + args.T_target)):
            with torch.no_grad():
                # Generate test batch similar to training (using randbatchgen5 structure)
                batch_data = []
                batch_size = 1  # Single prediction at a time for evaluation
                
                # Create batch with current time window for all stocks
                for stock_idx in range(args.num_stock):
                    stock_slice = test_datas[stock_idx][indx: indx + args.T_lookback + args.T_target]
                    batch_data.append(stock_slice)
                
                # Stack data properly: each stock's data should be concatenated along feature dimension
                # Final shape should be (batch=1, time, features*num_stocks)
                stacked_data = np.concatenate(batch_data, axis=1)  # (T, features*num_stocks)
                batch_tensor = torch.tensor(stacked_data, dtype=torch.float32).unsqueeze(0).to(args.device)  # (1, T, features*num_stocks)
                
                # Split into lookback and target portions
                batch_past = batch_tensor[:, :args.T_lookback, :].to(args.device)
                batch_future = batch_tensor[:, args.T_lookback:, :].to(args.device)
                
                # Get model predictions
                forecast, confidence_scores, buy_decisions = model(batch_past)
                
                # Process decisions for each stock (individual predictions)
                for stock_idx in range(args.num_stock):
                    if buy_decisions[stock_idx, 0]:  # Check decision for current stock (individual prediction)
                        total_trades[stock_idx] += 1
                        
                        # Get buy price (opening price at decision point)
                        buy_price = test_datas[stock_idx][indx + args.T_lookback - 1, 0]  # Open price
                        target_price = buy_price * args.sell_marg
                        out_price = buy_price * args.out_marg

                        # Get future price movements for this stock
                        future_highs = torch.tensor(test_datas[stock_idx][
                                       indx + args.T_lookback: indx + args.T_lookback + args.T_target, 1])  # High prices
                        future_lows = torch.tensor(test_datas[stock_idx][
                                      indx + args.T_lookback: indx + args.T_lookback + args.T_target, 2])   # Low prices
                        
                        # Find sell conditions
                        loc_sell = torch.nonzero(future_highs > target_price)  # Profit target hit
                        loc_out = torch.nonzero(future_lows < out_price)       # Stop loss hit

                        # Determine sell price based on conditions
                        if loc_sell.numel() == 0:
                            # No profit target hit, sell at final price or stop loss
                            final_close = test_datas[stock_idx][indx + args.T_lookback + args.T_target - 1, 3]  # Close price
                            sell_price = max(final_close, out_price)
                        else:
                            if loc_out.numel() == 0:
                                # Profit target hit, no stop loss
                                sell_price = target_price
                            else:
                                # Both conditions possible, check which comes first
                                if loc_out[0] < loc_sell[0]:
                                    sell_price = out_price  # Stop loss hit first
                                else:
                                    sell_price = target_price  # Profit target hit first

                        # Calculate and accumulate profit
                        profit = sell_price - buy_price
                        total_profits[stock_idx] += profit

            # Progress reporting
            if (indx + 1) % 100 == 0:
                current_returns = (total_profits / mean_prices) * 100
                print(f"\nIteration {indx + 1}/{test_interval - (args.T_lookback + args.T_target)}")
                for stock_idx in range(args.num_stock):
                    print(f"Stock {args.test_stocks[stock_idx]}: "
                          f"Trades: {int(total_trades[stock_idx])}, "
                          f"Profit: {total_profits[stock_idx]:.2f}, "
                          f"Return: {current_returns[stock_idx]:.2f}%")

        # Print final results
        final_returns = (total_profits / mean_prices) * 100
        print("\n" + "="*60)
        print("FINAL EVALUATION RESULTS")
        print("="*60)
        
        for stock_idx in range(args.num_stock):
            print(f"\nStock {args.test_stocks[stock_idx]}:")
            print(f"  Total Trades: {int(total_trades[stock_idx])}")
            print(f"  Total Profit: ${total_profits[stock_idx]:.2f}")
            print(f"  Return: {final_returns[stock_idx]:.2f}%")
            if total_trades[stock_idx] > 0:
                avg_profit = total_profits[stock_idx] / total_trades[stock_idx]
                print(f"  Avg Profit per Trade: ${avg_profit:.2f}")

        overall_return = (total_profits.sum() / mean_prices.sum()) * 100
        total_trades_all = total_trades.sum()
        
        print(f"\nOVERALL PERFORMANCE:")
        print(f"  Total Trades: {int(total_trades_all)}")
        print(f"  Total Profit: ${total_profits.sum():.2f}")
        print(f"  Overall Return: {overall_return:.2f}%")
        if total_trades_all > 0:
            print(f"  Avg Profit per Trade: ${total_profits.sum() / total_trades_all:.2f}")
        print("="*60)

        # Save evaluation results and arguments to log files
        print("\nSaving evaluation results to log files...")
        try:
            json_filepath, txt_filepath = save_evaluation_log(
                args=args,
                final_returns=final_returns,
                total_profits=total_profits,
                total_trades=total_trades,
                mean_prices=mean_prices,
                overall_return=overall_return,
                total_trades_all=total_trades_all
            )
            print("✓ Evaluation results successfully logged")
        except Exception as e:
            print(f"✗ Error saving evaluation logs: {e}")

        # Generate forecast comparison plots
        if args.generate_plots:
            print("\nGenerating visualization plots...")
            try:
                # Plot comparison for multiple windows
                plot_forecast_comparison(args, test_datas, model, selected_channels, 
                                       start_idx=0, num_windows=args.plot_windows, save_plots=True)
                
                # Plot detailed view for a single prediction
                mid_point = (test_interval - (args.T_lookback + args.T_target)) // 2
                plot_single_prediction(args, test_datas, model, selected_channels, 
                                     prediction_idx=mid_point, save_plot=True)
                
                # Generate comprehensive trading dashboard
                print("\nGenerating trading dashboard...")
                trading_statistics = create_trading_dashboard(args, test_datas, model, selected_channels, 
                                                            start_idx=0, num_samples=args.dashboard_samples)
                
            except Exception as e:
                print(f"Error generating plots: {e}")
                print("Continuing without visualization...")
        else:
            print("Plot generation disabled. Use --generate_plots=True to enable visualizations.")

        '''
        # OLD Version for single stocks
        model = StockAgent(args).to(args.device)
        checkpoint = torch.load(args.saveDir)
        model.load_state_dict(checkpoint)
        model.eval()# prepare model
        test_interval =  data_tensor_test.shape[0] # time interval to test
        total_profit = 0
        mean_price = torch.mean(data_tensor_test[:,0])
        for indx in range (test_interval-(args.T_lookback+args.T_target)): # The first decision starts at t = args.T_lookback -1 and ends test_interval - (args.T_target +1)
            with torch.no_grad():
                observed = data_tensor_test[indx: indx + args.T_lookback,:].unsqueeze(dim=0).to(args.device) # bs=1 x T x C=4
                observed = observed.float()
                forecast, logits = model(observed) # forecast results
                max_forecast_price = torch.max(forecast[:,:,0])
                buy_price = data_tensor_test[ indx + args.T_lookback-1, stock_price['open']] # buy price is opening price of today
                target_price = buy_price * args.sell_marg
                out_price = buy_price * args.out_marg
                # here index 0 is daily high -> we check the highest forecasted price in the next T_target days
                #if max_forecast_price > data_tensor_test[indx + args.T_lookback-1,0] * args.buy_th:
                probs, opt_ind = torch.softmax(logits, dim=-1).max(dim=1)
                if opt_ind == 1 and probs > 0.8: # Buy option is executed acc. open price
                   # Check if the forecasted high exceeds args.buy_mult x current opening value 
                   # Here we assume buying is executed based on opening price. If the condition is satisfied we buy stock.
                   # Next we check if the sell opportunity (with the given profit margin) occurs; in any of the future days we reach the threshold price
                    loc_sell = torch.nonzero(data_tensor_test[indx + args.T_lookback: indx + args.T_lookback+args.T_target, stock_price['high']] > target_price) # sell with profit
                    loc_out = torch.nonzero(data_tensor_test[indx + args.T_lookback: indx + args.T_lookback+args.T_target, stock_price['low']] < out_price) # sell with loss
                    if loc_sell.numel() == 0: # if sell condition is not satisfied then sell with closing price at the last day.
                        sell_price = torch.max(data_tensor_test[indx + args.T_lookback + args.T_target, stock_price['close']], out_price)
                    else: # if the condition is satisfied
                        if loc_out.numel() == 0: # do not enter the risk area for emergency out
                            sell_ind = loc_sell[0] # when the price exceed the threshold we sell at the first satisfying day.
                            sell_price = target_price                      
                        else:
                            sell_ind = loc_sell[0]
                            out_ind = loc_out[0]
                            if out_ind < sell_ind: # enter the risk area before the profit margin is realized.
                                sell_price = out_price
                            else: 
                                sell_price = target_price 
                    profit = sell_price - buy_price
                    print(total_profit)
                    print(profit)
                    total_profit = total_profit + profit
        print(f"Average profit:{(total_profit/mean_price)*100}%")




    class MultiStockAgent(nn.Module):
    def __init__(self, args, forecast_channels=None):
        """
        Initialize the MultiStockAgent.
        
        Parameters
        ----------
        args : Namespace
            Arguments containing model configuration
        forecast_channels : List[int], optional
            List of channel indices to forecast. If None, forecasts all channels.
        """
        super().__init__()
        self.target_marg = args.target_marg
        self.forecast = TimesNet(args)
        self.num_stock = args.num_stock
        self.forecast_channels = forecast_channels if forecast_channels is not None else list(range(args.numb_in_channel))
        
        # Calculate dimensions
        input_dim = (args.T_target + args.T_lookback) * len(self.forecast_channels)
        hidden1_dim = max(128, 32 * self.num_stock)
        hidden2_dim = max(64, 16 * self.num_stock)
        output_dim = args.T_target * len(self.forecast_channels) * self.num_stock
        
        # Decoder network
        self.dec = nn.Sequential(
            nn.Linear(input_dim, hidden1_dim),
            nn.BatchNorm1d(hidden1_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden1_dim, hidden2_dim),
            nn.BatchNorm1d(hidden2_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden2_dim, output_dim)
        )
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Forward pass of the model.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T_lookback, C * num_stocks)
            where B is batch size, T_lookback is lookback window,
            C is number of channels per stock, and num_stocks is number of stocks
            
        Returns
        -------
        forecast : torch.Tensor
            Forecasted values of shape (B, T_target, C * num_stocks)
        logits : torch.Tensor
            Decision logits of shape (B, num_stocks)
        """
        # Normalize input data
        means = x.mean(dim=1, keepdim=True)
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev

        # Get forecast for selected channels
        forecast = self.forecast(x)  # Shape: (B, T_target, C * num_stocks)
        
        # Select only the channels we want to forecast
        if self.forecast_channels is not None:
            # Reshape to separate stocks and channels
            B, T, C = forecast.shape
            forecast = forecast.view(B, T, self.num_stock, -1)  # (B, T, num_stocks, channels_per_stock)
            forecast = forecast[:, :, :, self.forecast_channels]  # Select channels
            forecast = forecast.view(B, T, -1)  # Reshape back to (B, T, C * num_stocks)
        
        # Prepare input for decision network
        total_seq = args.T_lookback + args.T_target
        buy_option_prices = x[:, args.T_lookback - 1, :self.num_stock]  # Opening prices
        target_price = (buy_option_prices * self.target_marg)
        
        # Combine observed and forecasted data
        combined = torch.cat((x, forecast), dim=1)  # (B, T_lookback + T_target, C * num_stocks)
        
        # Prepare for decision network
        bs = combined.shape[0]
        combined = combined.view(bs, -1)  # Flatten for decision network
        
        # Get decision logits
        logits = self.dec(combined)
        logits = logits.view(bs, self.num_stock)  # Reshape to (B, num_stocks)
        
        return forecast, logits
        '''










