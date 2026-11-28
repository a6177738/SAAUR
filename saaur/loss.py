# -*- coding: utf-8 -*-
"""RPI adaptive uncertainty loss for four-source training.
Preserves the experiment BCE, sigma, alpha, and reduction definitions.
Accepts a scalar c or a four-source vector [P1,P2,P3,P4].
"""
import torch
from torch import nn
from torch.nn import functional as F

class RPIAdaptiveCLoss(nn.Module):
    def __init__(self, alpha_min=0.5, alpha_max=1.5, max_sigma=10.0):
        super().__init__()
        self.alpha_min=float(alpha_min); self.alpha_max=float(alpha_max); self.max_sigma=float(max_sigma)

    def forward(self, logits, uncertainty_raw, pseudo, c):
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(f'logits must be [B,1,H,W], got {tuple(logits.shape)}')
        expected=(logits.shape[0],4,*logits.shape[-2:])
        if tuple(pseudo.shape)!=expected or tuple(uncertainty_raw.shape)!=expected:
            raise ValueError(f'pseudo and uncertainty_raw must be {expected}')
        with torch.autocast(device_type=logits.device.type,enabled=False):
            labels=pseudo.detach().float().clamp(0,1)
            raw=uncertainty_raw.float()
            if not torch.isfinite(raw).all() or not torch.isfinite(labels).all():
                raise FloatingPointError('Nonfinite uncertainty or pseudo labels')
            sigma=F.softplus(raw).clamp(max=self.max_sigma)
            alpha=(1.0/F.softplus(sigma).mean(dim=(2,3)).clamp_min(1e-8)).clamp(self.alpha_min,self.alpha_max)
            bce=F.binary_cross_entropy_with_logits(logits.float().expand_as(labels),labels,reduction='none')
            effective_weight=torch.exp(-sigma)
            c_tensor=torch.as_tensor(c,device=logits.device,dtype=torch.float32)
            if c_tensor.numel()==1:
                c_vec=c_tensor.reshape(1).expand(4)
            elif c_tensor.ndim==1 and c_tensor.numel()==4:
                c_vec=c_tensor
            else:
                raise ValueError('c must be scalar or 4-element vector ordered P1,P2,P3,P4')
            if not torch.isfinite(c_vec).all() or (c_vec<=0).any():
                raise ValueError('c must be finite positive')
            c_broadcast=c_vec.reshape(1,4,1,1)
            weighted=alpha[:,:,None,None]*(bce*effective_weight+c_broadcast*sigma)
            total=weighted.mean(dim=(0,2,3)).sum()/alpha.mean().clamp_min(1e-8)
            bce_term=(alpha[:,:,None,None]*bce*effective_weight).mean(dim=(0,2,3)).sum()/alpha.mean().clamp_min(1e-8)
            uncertainty_term=(alpha[:,:,None,None]*c_broadcast*sigma).mean(dim=(0,2,3)).sum()/alpha.mean().clamp_min(1e-8)
            logs={'total':total,'bce_raw_mean':bce.mean().detach(),
                  'bce_weighted':bce_term.detach(),'uncertainty_term':uncertainty_term.detach(),
                  'sigma_mean':sigma.mean().detach(),'sigma_std':sigma.std(unbiased=False).detach(),
                  'effective_weight_mean':effective_weight.mean().detach(),
                  'alpha_mean':alpha.mean().detach(),'alpha_std':alpha.std(unbiased=False).detach(),
                  'c':c_vec.mean().detach(),'bce_over_c':(bce.mean()/c_vec.mean().clamp_min(1e-8)).detach()}
            for j,name in enumerate(('P1','P2','P3','P4')):
                logs[f'alpha_{name}']=alpha[:,j].mean().detach()
                logs[f'sigma_{name}']=sigma[:,j].mean().detach()
                logs[f'weight_{name}']=effective_weight[:,j].mean().detach()
                logs[f'bce_{name}']=bce[:,j].mean().detach()
                logs[f'c_{name}']=c_vec[j].detach()
                logs[f'bce_weighted_{name}'] = (
                    alpha[:, j, None, None] * bce[:, j] * effective_weight[:, j]
                ).mean().detach()
                logs[f'uncertainty_term_{name}'] = (
                    alpha[:, j, None, None] * c_vec[j] * sigma[:, j]
                ).mean().detach()
                logs[f'sigma_std_{name}'] = sigma[:, j].std(unbiased=False).detach()
            logs['sigma_min'] = sigma.min().detach()
            logs['sigma_max'] = sigma.max().detach()
            logs['effective_weight_min'] = effective_weight.min().detach()
            logs['effective_weight_max'] = effective_weight.max().detach()
            logs['c_min'] = c_vec.min().detach()
            logs['c_max'] = c_vec.max().detach()
            return logs
