import os
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Callable
from pathlib import Path
import scipy.io 

def setlogger(
        save_dir:str
        )->None:
    os.makedirs(save_dir, exist_ok=True) #buat folder sesuai alamat save dir, jika ada maka abaikan
    log_dir=os.path.join(save_dir,"logs")
    os.makedirs(log_dir,exist_ok=True)

    return log_dir

def log_loss(
        loss_dir:str,
        it:int,
        loss_bcs:float,
        loss_ut:float,
        loss_pde:float,
        loss_total:float,
        loss_bcs_log:list[np.ndarray]=[],
        loss_ut_log:list[np.ndarray]=[],
        loss_pde_log:list[np.ndarray]=[],
        loss_total_log:list[np.ndarray]=[]
        )->None:
       
    os.makedirs(loss_dir, exist_ok=True)
    if not os.path.exists(loss_dir):
        with open(loss_dir,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['it','loss_bcs','loss_ut','loss_pde','loss_total'])
    
    loss_dir=os.path.join(loss_dir,'loss_history.csv')
    with open(loss_dir,'a',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([it+1,loss_bcs,loss_ut,loss_pde,loss_total])
    if (it+1)%1000==0:
        #ambil alamat parent directory saja
        loss_dir=os.path.dirname(loss_dir) 
        loss_plot_dir=os.path.join(loss_dir,"loss_plot")
        os.makedirs(loss_plot_dir,exist_ok=True)
        alamat_loss_plot=os.path.join(loss_plot_dir,f'loss_history_{it+1}.png')
        plt.figure(figsize=(6, 5))
        plt.plot(loss_pde_log, label=r'$\mathcal{L}_{pde}$')
        plt.plot(loss_bcs_log, label=r'$\mathcal{L}_{u}$')
        plt.plot(loss_ut_log, label=r'$\mathcal{L}_{u_t}$')
        plt.plot(loss_total_log,label=r'$\mathcal{L}_{total}$')
        plt.yscale('log')
        plt.xlabel('iterations')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(alamat_loss_plot,dpi=300,bbox_inches='tight')
        plt.close()

def plot_eign_value(
        loss_plot_dir: str,
        it: int,
        ev_u,
        ev_ut,
        ev_pde,
        name: str
) -> None:
    import os
    import matplotlib.pyplot as plt
    
    alamat_folder = os.path.join(loss_plot_dir, name)
    os.makedirs(alamat_folder, exist_ok=True)
    alamat_plot = os.path.join(alamat_folder, f"eign_value_history_{it+1}.png")
    
    # 1. Fungsi pengaman untuk mengecek data kosong atau angka 0 murni
    def is_empty_or_zero(data):
        if data is None:
            return True
        if isinstance(data, (int, float)) and data == 0:
            return True
        if hasattr(data, '__len__') and len(data) == 0:
            return True
            
        import numpy as np
        import torch
        if isinstance(data, (np.ndarray, torch.Tensor)):
            return (data == 0).all()
        elif isinstance(data, list):
            try:
                return all(v == 0 for v in data)
            except ValueError:
                return all((v == 0).all() if hasattr(v, 'all') else v == 0 for v in data)
                
        return False

    # 2. Filter plot yang aktif
    all_plots = [
        {"data": ev_u, "title": r'Eigenvalues of ${K}_u$', "skip": is_empty_or_zero(ev_u)},
        {"data": ev_ut, "title": r'Eigenvalues of ${K}_{u_t}$', "skip": is_empty_or_zero(ev_ut)},
        {"data": ev_pde, "title": r'Eigenvalues of ${K}_{r}$', "skip": is_empty_or_zero(ev_pde)}
    ]
    
    active_plots = [p for p in all_plots if not p["skip"]]
    n_kolom = len(active_plots)
    
    if n_kolom == 0:
        print(f"Iterasi {it+1}: Semua data eigenvalue kosong/0. Plot dilewati.")
        return

    # 3. Setup canvas gambar secara dinamis
    lebar_fig = n_kolom * 6  
    fig = plt.figure(figsize=(lebar_fig, 5))

    urutan_index = [0, 1, 4, -1]
    labels_list = ['$n=0$', '$n=10,000$', '$n=40,000$', '$n=80,000$']
    
    # 4. Looping otomatis hanya untuk data yang valid (Looping ini menggantikan plot_helper)
    last_ax = None
    for current_idx, plot_info in enumerate(active_plots, start=1):
        ax = plt.subplot(1, n_kolom, current_idx)
        data = plot_info["data"]
        
        for i, idx in enumerate(urutan_index):
            if idx < len(data) and (idx >= 0 or len(data) > 1):
                ls = '-' if idx == 0 else '--'
                plt.plot(data[idx], ls, label=labels_list[i])  
        
        plt.xscale('log')
        plt.yscale('log')
        plt.title(plot_info["title"])
        last_ax = ax

    # 5. Pasang Legend Global
    if last_ax:
        handles, labels_legend = last_ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels_legend, loc="lower center", 
                       bbox_to_anchor=(0.5, -0.05), borderaxespad=0, 
                       bbox_transform=fig.transFigure, ncol=4)
        
    plt.tight_layout()
    plt.savefig(alamat_plot, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_u(
        loss_log_dir:str,
        it:int,
        t:np.meshgrid,
        x:np.meshgrid,
        U_gTruth:Torch.tensor,
        R_gTruth:Torch.tensor,
        U_pred:Torch.tensor,
        R_pred:Torch.tensor
):
    folder_plot_u=os.path.join(loss_log_dir,'plot_u')
    os.makedirs(folder_plot_u, exist_ok=True)
    alamat_plot_u=os.path.join(folder_plot_u,f'plot_u_{it+1}.jpg')
    plt.figure(figsize=(18, 9))
    plt.subplot(2, 3, 1)
    plt.pcolor(t, x, U_gTruth, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x_1$')
    plt.ylabel('$x_2$')
    plt.title('Exact u(t, x)')
    plt.tight_layout()

    plt.subplot(2, 3, 2)
    plt.pcolor(t, x, U_pred, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$t$')
    plt.ylabel('$x$')
    plt.title('Predicted u(t, x)')
    plt.tight_layout()

    plt.subplot(2, 3, 3)
    plt.pcolor(t, x, np.abs(U_gTruth - U_pred), cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$t$')
    plt.ylabel('$x$')
    plt.title('Absolute error')
    plt.tight_layout()

    plt.subplot(2, 3, 4)
    plt.pcolor(t, x, R_gTruth, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$t$')
    plt.ylabel('$x$')
    plt.title('Exact r(t, x)')
    plt.tight_layout()

    plt.subplot(2, 3, 5)
    plt.pcolor(t, x, R_pred, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$t$')
    plt.ylabel('$x$')
    plt.title('Predicted r(t, x)')
    plt.tight_layout()

    plt.subplot(2, 3, 6)
    plt.pcolor(t, x, np.abs(R_gTruth - R_pred), cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$t$')
    plt.ylabel('$x$')
    plt.title('Absolute error')
    plt.tight_layout()
    plt.savefig(alamat_plot_u,dpi=300,bbox_inches='tight')
    plt.close()

def plot_u_cavity(
        loss_log_dir:str,
        it:int,
        x:np.meshgrid,
        y:np.meshgrid,
        U_gTruth:Torch.tensor,
        V_gTruth:Torch.tensor,
        P_gTruth:Torch.tensor,
        U_pred:Torch.tensor,
        V_pred:Torch.tensor,
        P_pred:Torch.tensor
):
    folder_plot_u=os.path.join(loss_log_dir,'plot_u')
    os.makedirs(folder_plot_u, exist_ok=True)
    alamat_plot_u=os.path.join(folder_plot_u,f'plot_u_{it+1}.jpg')
    plt.figure(figsize=(18, 9))
    plt.subplot(3, 3, 1)
    plt.pcolor(x, y, U_gTruth, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Matlab u(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 2)
    plt.pcolor(x, y, U_pred, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Predicted u(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 3)
    plt.pcolor(x, y, np.abs(U_gTruth - U_pred), cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Absolute error u')
    plt.tight_layout()

    plt.subplot(3, 3, 4)
    plt.pcolor(x, y, V_gTruth, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Matlab v(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 5)
    plt.pcolor(x, y, V_pred, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Predicted v(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 6)
    plt.pcolor(x, y, np.abs(V_gTruth - V_pred), cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Absolute error v')
    plt.tight_layout()

    plt.subplot(3, 3, 7)
    plt.pcolor(x, y, P_gTruth, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Matlab p(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 8)
    plt.pcolor(x, y, P_pred, cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Predicted p(x, y)')
    plt.tight_layout()

    plt.subplot(3, 3, 9)
    plt.pcolor(x, y, np.abs(P_gTruth - P_pred), cmap='jet', shading='auto')
    plt.colorbar()
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Absolute error p')
    plt.tight_layout()
    

    plt.savefig(alamat_plot_u,dpi=300,bbox_inches='tight')
    plt.close()


def relative_l2_norm_log(
        loss_log_dir:str,
        it:int,
        u_gTruth:Torch.tensor,
        R_gTruth:Torch.tensor,
        u_pred:Torch.tensor,
        r_pred:Torch.tensor
):
    # Predictions
    u_pred = u_pred
    #r_pred = r_pred
    error_u = np.linalg.norm(u_gTruth - u_pred, 2) / np.linalg.norm(u_gTruth, 2)
    #error_r = np.linalg.norm(R_gTruth - r_pred, 2) / np.linalg.norm(R_gTruth, 2)

    os.makedirs(loss_log_dir, exist_ok=True)
    if not os.path.exists(loss_log_dir):
        with open(loss_log_dir,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['it','error_u'])
    alamat_l2_norm = os.path.join(loss_log_dir, f"L2_norm.csv")
    with open(alamat_l2_norm,'a',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([it+1,error_u])

def relative_l2_norm_log_cav(
        loss_log_dir:str,
        it:int,
        u_gTruth:Torch.tensor,
        v_gTruth:Torch.tensor,
        p_gTruth:Torch.tensor,
        u_pred:Torch.tensor,
        v_pred:Torch.tensor,
        p_pred:Torch.tensor
):  
    error_u = np.linalg.norm(u_gTruth - u_pred, 2) / np.linalg.norm(u_gTruth, 2)
    error_v = np.linalg.norm(v_gTruth - v_pred, 2) / np.linalg.norm(v_gTruth, 2)
    error_p = np.linalg.norm(p_gTruth - p_pred, 2) / np.linalg.norm(p_gTruth, 2)

    os.makedirs(loss_log_dir, exist_ok=True)
    if not os.path.exists(loss_log_dir):
        with open(loss_log_dir,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['it','error_u', 'error_v','error_p'])
    alamat_l2_norm = os.path.join(loss_log_dir, f"L2_norm.csv")
    with open(alamat_l2_norm,'a',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([it+1,error_u,error_v,error_p])



def time_logger(
        alamat_dir:str,
        start:time,
        end:time
        ):
    os.makedirs(alamat_dir,exist_ok=True)
    alamat_file=os.path.join(alamat_dir,'logs')
    os.makedirs(alamat_file,exist_ok=True)
    delta=end-start
    if not os.path.exists(alamat_file):
        with open(alamat_file,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['start_time','end_time','lama'])
    alamat_file=os.path.join(alamat_file,'lama_waktu.csv')
    with open(alamat_file,'a',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([start,end,delta])

 #simpan_eign_history
def save_eign_history(
        loss_plot_dir:str,
        ev_u,
        ev_ut,
        ev_pde,
        name:str
):
    folder_log_eign=loss_plot_dir
    os.makedirs(folder_log_eign,exist_ok=True)
    file_path=os.path.join(folder_log_eign,f'{name}.npz')
    np.savez_compressed(
        file_path,
        ev_u=np.array(ev_u),
        ev_ut=np.array(ev_ut),
        ev_pde=np.array(ev_pde)
    )
    print(f'Simpan_eign_history di: {file_path}')
    
def read_file_mat(file_name:str):
    CURRENT_DIR=Path(__file__).resolve().parent
    ROOT_DIR=CURRENT_DIR.parent.parent
    file_path=ROOT_DIR/"data"/"1_second"/f"{file_name}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan di sistem: {file_path}")
    
    mat=scipy.io.loadmat(str(file_path))

    #cari keys yang diperlukan
    keys=mat.keys()
    target_key=[k for k in keys if not k.startswith('__')]
    varname=target_key[0]
    data_mat=mat[varname]
    baris,kolom=data_mat.shape
    return data_mat,(baris,kolom)        
