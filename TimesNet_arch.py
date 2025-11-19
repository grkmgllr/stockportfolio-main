import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import math
from utils import RevIN
from inception_model import Inception_Block_V1


def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1) # take fft over T (weights of frequency)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1) # average over batch and channels
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list # find period 1/freq
    return period, abs(xf).mean(-1)[:, top_list]



class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1) # max_len x 1
        div_term = (torch.arange(0, d_model, 2).float() # d_model/2
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term) # even indicies sin max_len x d_model
        pe[:, 1::2] = torch.cos(position * div_term) # odd indicies cos max_len x d_model

        pe = pe.unsqueeze(0) # 1 x max_len x d_model
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)] # 1 x T (sequence length) x d_model



class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        # inputs are combined over channel also in time domain
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False) 
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu') # initialization of the Conv1d weights

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2) #before conv switch to B x C = C_in x T - conv over T combined through channels
        return x # B x T' X N' = d_model


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model) # input to latent mapping
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        #self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
        #                                            freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
        #    d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x): 
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class TimesBlock(nn.Module):
    def __init__(self, args):
        super(TimesBlock, self).__init__()
        self.seq_len = args.T_lookback
        self.pred_len = args.T_target
        self.k = args.top_k ## top frequencies 
        # parameter-efficient design
        self.conv = nn.Sequential(
            Inception_Block_V1(args.d_model, args.d_ff,
                               num_kernels=args.num_kernels),
            nn.GELU(),
            Inception_Block_V1(args.d_ff, args.d_model,
                               num_kernels=args.num_kernels)
        )

    def forward(self, x):
        B, T, N = x.size() # batchsize x sequence length (after embedding) x numb channel (after embedding)
        period_list, period_weight = FFT_for_Period(x, self.k) # return list of dominant periods

        res = [] # initially empty list
        for i in range(self.k): # go over top k frequency
            period = period_list[i] # ith dominant frequency
            # padding
            if (self.seq_len + self.pred_len) % period != 0: # if the length of the sequence is not diviseble by period
                length = (((self.seq_len + self.pred_len) // period) + 1) * period # make length diviseble
                padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = (self.seq_len + self.pred_len)
                out = x
            # reshape
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous() # divide T into periods --> makes its 2d
            # B x numb_period x T' x N (number of channel after initial embedding)
            # B x N x numb_period x T' -> N is the channel and (numb_period x T') is 2D spatial 
            out = self.conv(out) # here we process it as 2d input
            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N) # B x numb_period x T' x N 
            res.append(out[:, :(self.seq_len + self.pred_len), :]) # back to B x T' x N configuration (also get rid of zero-padded parts)
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(
            1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, -1)
        # residual connection
        res = res + x
        return res


class TimesNet(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=ju_Uqw384Oq
    """

    def __init__(self, args,selected_channels=[1,2]):
        super(TimesNet, self).__init__()
        self.model = nn.ModuleList([TimesBlock(args)
                                    for _ in range(args.num_layers)])
        self.enc_embedding = DataEmbedding(args.numb_in_channel, args.d_model) # 
        self.layer = args.num_layers
        self.pred_len = args.T_target
        self.seq_len = args.T_lookback
        self.layer_norm = nn.LayerNorm(args.d_model)
        self.predict_linear = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
        self.projection = nn.Linear(args.d_model, args.numb_out_channel, bias=True)
        self.revin_layer = RevIN(args.numb_in_channel,args.numb_out_channel,selected_channels=selected_channels, affine=False, subtract_last=False)

    def forecast(self, x_enc):
        # Normalization from Non-stationary Transformer B x T x C * N_stock
        # Normalization over time
        x_enc = self.revin_layer(x_enc, 'norm')

        # embedding
        enc_out = self.enc_embedding(x_enc)  # [B x T' X N' ] where N' = d_model
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(
            0, 2, 1)  # first make temporal domain last dimension, then  map T_lookback variables to T_lookback + T_target variables.
        # reshape B x T'' x N', where T'' = T_lookback + T_target
        # TimesNet
        for i in range(self.layer): # go over each TimesBlock
            enc_out = self.layer_norm(self.model[i](enc_out))
        dec_out = self.projection(enc_out)# project back B x T'' x N' --> B x T'' x C_out 

        # De-Normalization from Non-stationary Transformer 
        dec_out = self.revin_layer(dec_out, 'denorm')
        return dec_out



    def forward(self, x_enc):
        dec_out = self.forecast(x_enc)
        dec_out_pred = dec_out[:, -self.pred_len:, :]  # [B, T_target, C]
        return dec_out_pred

