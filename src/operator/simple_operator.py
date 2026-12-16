import numpy as np
import torch
from typing import List



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Define the exact solution and its derivatives
#################################
## unsteady 1 D Wave
#################################
def u(x, a, c):
    """
    :param x: x = (t, x)
    """
    t = x[:,0:1]
    x = x[:,1:2]
    return np.sin(np.pi * x) * np.cos(c * np.pi * t) + \
            a * np.sin(2 * c * np.pi* x) * np.cos(4 * c  * np.pi * t)

def u_t(x,a, c):
    t = x[:,0:1]
    x = x[:,1:2]
    u_t = -  c * np.pi * np.sin(np.pi * x) * np.sin(c * np.pi * t) - \
            a * 4 * c * np.pi * np.sin(2 * c * np.pi* x) * np.sin(4 * c * np.pi * t)
    return u_t

def u_tt(x, a, c):
    t = x[:,0:1]
    x = x[:,1:2]
    u_tt = -(c * np.pi)**2 * np.sin( np.pi * x) * np.cos(c * np.pi * t) - \
            a * (4 * c * np.pi)**2 *  np.sin(2 * c * np.pi* x) * np.cos(4 * c * np.pi * t)
    return u_tt

def u_xx(x, a, c):
    t = x[:,0:1]
    x = x[:,1:2]
    u_xx = - np.pi**2 * np.sin( np.pi * x) * np.cos(c * np.pi * t) - \
              a * (2 * c * np.pi)** 2 * np.sin(2 * c * np.pi* x) * np.cos(4 * c * np.pi * t)
    return  u_xx

def r(x, a, c):
    return u_tt(x, a, c) - c**2 * u_xx(x, a, c)
########################################################


###################################################
## unsteady 1 D Heat
###################################
def T(x,a):
    t=x[:,0:1]
    x=x[:,1:2]
    return np.exp(-a*np.pi*np.pi*t)*np.sin(np.pi*x)
def T_t(x,a):
    t=x[:,0:1]
    x=x[:,1:2]
    return -a * np.pi**2 * np.exp(-a * np.pi**2 * t) * np.sin(np.pi * x)
def T_xx(x,a):
    t=x[:,0:1]
    x=x[:,1:2]
    return -(np.pi**2) * np.exp(-a * np.pi**2 * t) * np.sin(np.pi * x)
def Hr(x,a):
     return a*T_xx(x,a)-T_t(x,a) 
#################################################################

###################################################
## Cavity 2D unsteady
###################################
def U(x):
    return np.zeros_like(x[:,1:]) #colomn x[t,x,y]

#################################################################
#################################
## unsteady 1 D Wave and Heat
#################################

def operator(u, t, x, c,case:str,arch:str, sigma_t=1.0, sigma_x=1.0):
    residual=None
    if arch=="SPLINE":
        sigma_t,sigma_x=1,1
    if arch=="MLP":
        sigma_x=sigma_x
        sigma_t=sigma_t
    if case=="WAVE":
        u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    
        u_tt = torch.autograd.grad(
            u_t, t, 
            grad_outputs=torch.ones_like(u_t),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
        u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x

        u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x     
        residual = u_tt - c**2 * u_xx
    elif case=="HEAT":
        u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
        u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
        u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x 
        residual=c*u_xx-u_t
    else:
        raise ValueError(f"ERROR: Case '{case}' tidak ditemukan! Gunakan 'WAVE' atau 'HEAT'.")
    return residual 

def operator_wave_mlp(u, t, x, c, sigma_t=1.0, sigma_x=1.0):
    residual=None
    u_t = torch.autograd.grad(
        u, t, 
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
        )[0] / sigma_t
    
    u_tt = torch.autograd.grad(
        u_t, t, 
        grad_outputs=torch.ones_like(u_t),
        retain_graph=True,
        create_graph=True
        )[0] / sigma_t
    u_x = torch.autograd.grad(
        u, x, 
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
        )[0] / sigma_x

    u_xx = torch.autograd.grad(
        u_x, x, 
        grad_outputs=torch.ones_like(u_x),
        retain_graph=True,
        create_graph=True
        )[0] / sigma_x     
    residual = u_tt - c**2 * u_xx
    return residual 

def operator_heat_mlp(u, t, x, alpha, sigma_t=1.0, sigma_x=1.0):
    residual=None
    
    u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x 
    residual=alpha*u_xx-u_t
    return residual 

def operator_wave_spline(u, t, x, c):
    residual=None
    u_t = torch.autograd.grad(
        u, t, 
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
        )[0] 
    
    u_tt = torch.autograd.grad(
        u_t, t, 
        grad_outputs=torch.ones_like(u_t),
        retain_graph=True,
        create_graph=True
        )[0] 
    u_x = torch.autograd.grad(
        u, x, 
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
        )[0] 

    u_xx = torch.autograd.grad(
        u_x, x, 
        grad_outputs=torch.ones_like(u_x),
        retain_graph=True,
        create_graph=True
        )[0]      
    residual = u_tt - c**2 * u_xx
    return residual 

def operator_heat_spline(u, t, x, alpha):
    residual=None
    
    u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] 
    u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] 
    u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0]  
    residual=alpha*u_xx-u_t
    return residual 



def operator_cavity(u,v,p,t,x,y, c,arch:str, sigma_t=1.0, sigma_x=1.0, sigma_y=1.0):
    if arch=="SPLINE":
        sigma_t,sigma_x,sigma_y=1,1,1
    if arch=="MLP":
        sigma_x=sigma_x
        sigma_t=sigma_t
        sigma_y=sigma_y

    u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    
    v_t = torch.autograd.grad(
            v, t, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    u_y = torch.autograd.grad(
            u, y, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y

    u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x 
    u_yy = torch.autograd.grad(
            u_y, y, 
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y 
    v_y = torch.autograd.grad(
            v, y, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y
    v_x = torch.autograd.grad(
            v, x, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x

    v_yy = torch.autograd.grad(
            v_y, y, 
            grad_outputs=torch.ones_like(v_y),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y      
    v_xx = torch.autograd.grad(
            v_x, x, 
            grad_outputs=torch.ones_like(v_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    p_x = torch.autograd.grad(
            p, x, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    p_y = torch.autograd.grad(
            p, y, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y
    
    res_cont=u_x+v_y
    res_Xmom=u_t+u*u_x+v*u_y+p_x-1/c*(u_xx+u_yy)
    res_Ymom=v_t+u*v_x+v*v_y+p_y-1/c*(v_xx+v_yy)
    return res_cont,res_Xmom,res_Ymom


def operator_cavity_mlp(u,v,p,t,x,y, Re, sigma_t=1.0, sigma_x=1.0, sigma_y=1.0):

    u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    
    v_t = torch.autograd.grad(
            v, t, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_t
    u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    u_y = torch.autograd.grad(
            u, y, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y

    u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x 
    u_yy = torch.autograd.grad(
            u_y, y, 
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y 
    v_y = torch.autograd.grad(
            v, y, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y
    v_x = torch.autograd.grad(
            v, x, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x

    v_yy = torch.autograd.grad(
            v_y, y, 
            grad_outputs=torch.ones_like(v_y),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y      
    v_xx = torch.autograd.grad(
            v_x, x, 
            grad_outputs=torch.ones_like(v_x),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    p_x = torch.autograd.grad(
            p, x, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_x
    p_y = torch.autograd.grad(
            p, y, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0] / sigma_y
    
    res_cont=u_x+v_y
    res_Xmom=u_t+u*u_x+v*u_y+p_x-1/Re*(u_xx+u_yy)
    res_Ymom=v_t+u*v_x+v*v_y+p_y-1/Re*(v_xx+v_yy)
    return res_cont,res_Xmom,res_Ymom

def operator_cavity_spline(u,v,p,t,x,y, Re):

    u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0] 
    
    v_t = torch.autograd.grad(
            v, t, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0]
    u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0]
    u_y = torch.autograd.grad(
            u, y, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
            )[0]

    u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0] 
    u_yy = torch.autograd.grad(
            u_y, y, 
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
            )[0] 
    v_y = torch.autograd.grad(
            v, y, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0]
    v_x = torch.autograd.grad(
            v, x, 
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
            )[0]

    v_yy = torch.autograd.grad(
            v_y, y, 
            grad_outputs=torch.ones_like(v_y),
            retain_graph=True,
            create_graph=True
            )[0]      
    v_xx = torch.autograd.grad(
            v_x, x, 
            grad_outputs=torch.ones_like(v_x),
            retain_graph=True,
            create_graph=True
            )[0]
    p_x = torch.autograd.grad(
            p, x, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0]
    p_y = torch.autograd.grad(
            p, y, 
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
            )[0]
    
    res_cont=u_x+v_y
    res_Xmom=u_t+u*u_x+v*u_y+p_x-1/Re*(u_xx+u_yy)
    res_Ymom=v_t+u*v_x+v*v_y+p_y-1/Re*(v_xx+v_yy)
    return res_cont,res_Xmom,res_Ymom



