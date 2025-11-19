# Imported from PTST work https://github.com/yuqinie98/PatchTST
import torch
from torch import nn
import mplfinance as mpf
import pandas as pd


class RevIN(nn.Module):
    """
    Parameters
    ----------
    num_features : int
        the number of features/channels in the input
  
    dim2reduce : list
        list of dimension indicies we compute statistics ( mean and std)
   
    selected channels : list
        list of selected channel indicies for the output
    """
        
    def __init__(self, num_features: int, c_out:int, dim2reduce=[1], selected_channels=[1,2], eps=1e-5, affine=True, subtract_last=False):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.dimreduce = tuple(dim2reduce) # 
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.selected_channels = selected_channels
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        if self.subtract_last:
            self.last = x[:,-1,:].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=self.dimreduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=self.dimreduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps*self.eps)

        x = x * self.stdev[:,:,self.selected_channels]
        if self.subtract_last:
            x = x + self.last[:,:,self.selected_channels]
        else:
            x = x + self.mean[:,:,self.selected_channels]
        return x
    

def plot(
    actual_df,
    predicted_df,
    actual_columns,
    predicted_columns,
    title="Actual vs Predicted",
    style="yahoo",
    volume=True,
    mav=(5, 10),
    pred_color="red",
    pred_label="Predicted"
):
    """
    Plots actual (candlestick) and predicted (line) data on the same chart.

    Parameters
    ----------
    actual_df : pandas.DataFrame
        DataFrame with actual OHLCV data.
    predicted_df : pandas.DataFrame
        DataFrame with predicted data (must have same index as actual_df or overlap).
    actual_columns : dict
        Mapping for actual data columns: {'Open': ..., 'High': ..., 'Low': ..., 'Close': ..., 'Volume': ...}
    predicted_columns : list or str
        Column(s) in predicted_df to plot as line(s) (e.g., 'Close' or ['Close']).
    title : str
        Plot title.
    style : str
        mplfinance style.
    volume : bool
        Show volume.
    mav : tuple
        Moving averages.
    pred_color : str
        Color for predicted line(s).
    pred_label : str
        Label for predicted line(s).
    """
    # Prepare actual data
    actual_plot = actual_df.rename(columns={
        actual_columns['Open']: 'Open',
        actual_columns['High']: 'High',
        actual_columns['Low']: 'Low',
        actual_columns['Close']: 'Close',
        actual_columns.get('Volume', None): 'Volume' if 'Volume' in actual_columns else None
    })
    actual_plot = actual_plot[[col for col in ['Open', 'High', 'Low', 'Close', 'Volume'] if col in actual_plot.columns]]

    # Prepare predicted data
    if isinstance(predicted_columns, str):
        predicted_columns = [predicted_columns]
    addplots = []
    for col in predicted_columns:
        addplots.append(
            mpf.make_addplot(
                predicted_df[col],
                color=pred_color,
                width=2,
                panel=0,
                secondary_y=False,
                label=pred_label if len(predicted_columns) == 1 else f"{pred_label} {col}"
            )
        )

    # Plot
    mpf.plot(
        actual_plot,
        type='candle',
        style=style,
        title=title,
        volume=volume and 'Volume' in actual_plot.columns,
        mav=mav,
        addplot=addplots,
        show_nontrading=True,
        returnfig=False,
        tight_layout=True,
        ylabel="Price"
    )