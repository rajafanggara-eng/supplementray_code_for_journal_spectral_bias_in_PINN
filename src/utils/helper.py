import numpy as np
import torch
from torch.func import functional_call, jacrev
from typing import List, Tuple


def normalisasi_data(
          sampler:object,
          N:int,
          mu:float,
          sigma:float,
          device:str
          )->tuple[torch.Tensor,torch.Tensor]:
    X,Y=sampler.sample(N)
    X_norm=(X-mu)/sigma
    X_tensor=torch.from_numpy(X_norm).float().to(device).detach()
    X_tensor.requires_grad_(True)
    Y_tensor=torch.from_numpy(Y).float().to(device).detach()
    
    return X_tensor,Y_tensor

def normalisasi_min_max(
          sampler:object,
          N:int,
          device:str,
          range_min:float=-1.0,
          range_max:float=1.0,
          )->list[torch.Tensor,torch.Tensor]:
    X,Y=sampler.sample(N)
    #coords_tensor=torch.tensor(coords,dtype=torch.float64)
    X_norm=-1+(X-np.min(X))*(range_max-range_min)/(np.max(X)-np.min(X))
    X_tensor=torch.from_numpy(X_norm).float().to(device).detach()
    X_tensor.requires_grad_(True)
    Y_tensor=torch.from_numpy(Y).float().to(device).detach()
    return X_tensor,Y_tensor 

          
    

def compute_jacobian(output: torch.Tensor, params: list,device:str) -> List[torch.Tensor]:
        #perlu dilakukan transpose dulu agar tidak salah urutan untuk kolom matrix >1.
        n_kolom=output.shape[1]
        if n_kolom>1:
             output=output.T
        output = output.reshape(-1)
        J_weigth, J_List,J_bias = [], [],[]
        for i, p in enumerate(params):#memasangkan index i dengan data p yang berasal dari parameter
            grad, = torch.autograd.grad(output, p, (torch.eye(len(output)).to(device),), 
                                       retain_graph=True, allow_unused=True, is_grads_batched=True)
            if grad is not None:
                grad_flattened=grad.reshape(len(output),-1)
                if i%2==0: #urutan_genap
                    J_weigth.append(grad_flattened)
                else:#urutan ganjil   
                    J_bias.append(grad_flattened)
                    combined=torch.cat((J_weigth[-1],grad_flattened),1)
                    J_List.append(combined)

                
        return J_List,J_weigth,J_bias

def compute_jacobian_kan(
          output: torch.Tensor, 
          model: torch.nn.Module,
          device:str) -> List[torch.Tensor]:
        
        #perlu dilakukan transpose dulu agar tidak salah urutan untuk kolom matrix >1.
        n_kolom=output.shape[1]
        if n_kolom>1:
             output=output.T
        output = output.reshape(-1)
        J_base, J_List,J_wspline,J_scaler = [], [],[],[]
        identity_matrix=torch.eye(len(output),device=device)
        # List temporer khusus untuk menampung komponen dalam satu layer sebelum di-concat
        current_layer_components: List[torch.Tensor] = []
        for fullname, p in model.named_parameters():#memasangkan index i dengan data p yang berasal dari parameter
            
            if p is None or not p.requires_grad:
                 continue
            params_name=fullname.split('.')[-1]
            
            grad, = torch.autograd.grad(
                                        output, 
                                        p, 
                                        (identity_matrix,), #harus bentuk list
                                       retain_graph=True, 
                                       allow_unused=True, 
                                       is_grads_batched=True
                                       )
            if grad is not None:
                grad_flattened=grad.reshape(len(output),-1)
                if params_name=='base_weight': 
                    if len(current_layer_components)>0:
                         J_List.append(torch.cat(current_layer_components,dim=1))
                         current_layer_components=[] #reset

                    J_base.append(grad_flattened)
                    current_layer_components.append(grad_flattened)
                elif params_name=="spline_weight":   
                    J_wspline.append(grad_flattened)
                    current_layer_components.append(grad_flattened)
                elif params_name=='spline_scaler':
                    J_scaler.append(grad_flattened)
                    current_layer_components.append(grad_flattened)
        if len(current_layer_components)>0:
             J_List.append(torch.cat(current_layer_components,dim=1))

                
        return J_List,J_base,J_scaler,J_wspline






def compute_jacobian_safe(output: torch.Tensor, params: list, device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """
    Solusi Offloading CPU: Menghitung Jacobian secara sekuensial dan menyimpannya di CPU RAM
    untuk menghindari fragmentasi memori VRAM GPU pada model besar seperti 'a3'.
    """
    if output.dim() > 1 and output.shape[1] > 1:
        output = output.T
        
    output = output.reshape(-1)
    N_out = len(output) # Bernilai 900
    
    # Inisialisasi list penampung kosong langsung di memori CPU untuk menghemat VRAM
    rows_per_param = [[] for _ in range(len(params))]
    
    # 1. Mulai mencicil 900 baris secara sekuensial
    for idx in range(N_out):
        scalar_output = output[idx]
        
        grads = torch.autograd.grad(
            scalar_output, params, 
            retain_graph=True, 
            allow_unused=True
        )
        
        for i, g in enumerate(grads):
            if g is not None:
                # KUNCINYA DI SINI: Pindahkan tensor hasil per baris langsung ke CPU (.cpu())
                # Ini akan langsung mengosongkan VRAM GPU pada setiap iterasi loop
                g_flat_cpu = g.flatten().detach().cpu()
                rows_per_param[i].append(g_flat_cpu.unsqueeze(0))
                
    # 2. Lakukan proses penjahitan matriks sepenuhnya di dalam RAM CPU
    J_weight = []
    J_bias = []
    J_List = []
    
    for i in range(len(params)):
        # Penggabungan dilakukan di CPU, aman dari CUDA OOM
        grad_flattened_cpu = torch.cat(rows_per_param[i], dim=0) # Ukuran [900, P_layer]
        
        if i % 2 == 0: 
            J_weight.append(grad_flattened_cpu)
        else: 
            J_bias.append(grad_flattened_cpu)
            # Penggabungan horizontal layer dilakukan di RAM CPU
            combined_cpu = torch.cat((J_weight[-1], grad_flattened_cpu), dim=1)
            J_List.append(combined_cpu)
            
    # Mengembalikkan list tensor yang berada di CPU RAM
    return J_List, J_weight, J_bias


def compute_jacobian_fast(model_nn, X_batch, params, device):
    """
    Metode Tercepat & Hemat VRAM: Menggunakan torch.func.jacrev + functional_call.
    Menghilangkan loop Python 900 kali dan kebal terhadap CUDA OOM di GPU.
    
    Args:
        model_nn: Objek Neural Network Anda (misal: self.nn)
        X_batch: Koordinat input yang sudah digabungkan, berukuran [300, 3]
        params: List atau Dict dari model_nn.parameters()
    """
    # 1. Ubah params list menjadi dictionary nama parameter (wajib untuk functional_call)
    params_dict = dict(model_nn.named_parameters())
    
    # 2. Definisikan fungsi forward pass fungsional murni untuk 1 baris koordinat
    def forward_single_point(p_dict, single_x):
        # single_x memiliki ukuran [3] -> ubah jadi [1, 3] agar bisa masuk network
        out = functional_call(model_nn, p_dict, single_x.unsqueeze(0))
        # out berukuran [1, 3] -> ratakan menjadi 1D vector berukuran [3]
        return out.flatten()

    # 3. Hitung fungsi Jacobian untuk SATU titik data terhadap parameter
    # argnums=0 berarti kita mencari turunan terhadap argumen pertama (params_dict)
    jacobian_fn = jacrev(forward_single_point, argnums=0)
    
    # 4. Gunakan vmap untuk memparalelkan fungsi jacobian di atas untuk seluruh 300 titik data
    # in_dims=(None, 0) artinya params_dict tidak di-split, sedangkan X_batch di-split pada barisnya
    jac_dict_batched = torch.vmap(jacobian_fn, in_dims=(None, 0))(params_dict, X_batch)
    
    # 5. Susun hasil dictionary parameter tersebut menjadi J_total, J_weight, J_bias Anda
    J_weight = []
    J_bias = []
    J_param_list = []
    
    # Ambil ukuran data fisik
    N_pts = X_batch.shape[0] # 300
    
    for i, (name, grad_tensor) in enumerate(jac_dict_batched.items()):
        # Bentuk awal grad_tensor dari vmap adalah: [300, 3, *shape_parameter]
        # Kita ubah bentuknya menjadi matriks 2D: [900, P_layer]
        # Menggunakan .reshape() agar posisi (u1,v1,p1, u2,v2,p2) tersusun rapi otomatis
        grad_flattened = grad_tensor.reshape(N_pts * 3, -1)
        
        if i % 2 == 0:
            J_weight.append(grad_flattened)
        else:
            J_bias.append(grad_flattened)
            combined_layer = torch.cat((J_weight[-1], grad_flattened), dim=1)
            J_param_list.append(combined_layer)
            
    return J_param_list, J_weight, J_bias




def compute_ntk(J1: list, d1: int, J2: list, d2: int,device:str) -> torch.Tensor:
        
        #ketika matrix kosong, maka->
        if len(J1) == 0 or len(J2) == 0:
             return torch.zeros(d1, d2, device=device)

        row_actual=J1[0].shape[0]
        Ker = torch.zeros((row_actual,row_actual),device=device)
        for i in range(len(J1)): 
                Ker += torch.matmul(J1[i], J2[i].t())

        if row_actual>d1: #kasus CAVITY
            u_J=Ker[0:d1,0:d2]
            v_J=Ker[d1:2*d1,d2:2*d2]
            p_J=Ker[2*d1:3*d1,2*d2:3*d2]
            J_total=u_J+v_J+p_J
            return J_total

        else:
            return Ker

def compute_jacobian_fast_spline(model_nn, X_batch, device):
    """
    Metode Tercepat & Hemat VRAM untuk Model Spline:
    Menggabungkan torch.func.jacrev + vmap dengan logika ekstraksi parameter kustom
    (base_weight, spline_weight, spline_scaler) per layer.
    
    Args:
        model_nn: Objek Neural Network Spline Anda
        X_batch: Koordinat input yang sudah digabungkan [N, 3]
        device: Perangkat komputasi ('cpu' atau 'cuda')
    """
    # 1. Ambil dictionary dari named parameters model
    params_dict = dict(model_nn.named_parameters())
    
    # 2. Definisikan fungsi forward pass fungsional murni untuk 1 baris koordinat
    def forward_single_point(p_dict, single_x):
        out = functional_call(model_nn, p_dict, single_x.unsqueeze(0))
        return out.flatten()

    # 3. Buat fungsi operator Jacobian terhadap seluruh parameter
    jacobian_fn = jacrev(forward_single_point, argnums=0)
    
    # 4. Paralelisasi operasi untuk seluruh batch titik data menggunakan vmap
    if X_batch.device != torch.device(device):
        X_batch = X_batch.to(device)
        
    jac_dict_batched = torch.vmap(jacobian_fn, in_dims=(None, 0))(params_dict, X_batch)
    
    # 5. GABUNGAN PARSING PARAMETER SPLINE KUSTOM
    J_List = []
    J_base = []
    J_scaler = []
    J_wspline = []
    
    current_layer_components = []
    N_pts = X_batch.shape[0]
    

    for name, grad_tensor in jac_dict_batched.items():
        if grad_tensor is not None:
            # Bentuk awal grad_tensor dari vmap: [N_pts, 3, *shape_parameter]
            N_coloum=grad_tensor.shape[1]
            total_output_dim = N_pts * N_coloum # Panjang output flattened (u1, v1, p1, u2, ...)
            # Diubah menjadi bentuk matriks 2D sesuai panjang total_output_dim Anda
            grad_flattened = grad_tensor.reshape(total_output_dim, -1)
            
            # Ambil bagian nama parameter paling ujung (misal: 'layer1.base_weight' -> 'base_weight')
            params_name = name.split('.')[-1]
            
            if params_name == 'base_weight': 
                if len(current_layer_components) > 0:
                     J_List.append(torch.cat(current_layer_components, dim=1))
                     current_layer_components = [] # Reset untuk layer baru

                J_base.append(grad_flattened)
                current_layer_components.append(grad_flattened)
                
            elif params_name == "spline_weight":   
                J_wspline.append(grad_flattened)
                current_layer_components.append(grad_flattened)
                
            elif params_name == 'spline_scaler':
                J_scaler.append(grad_flattened)
                current_layer_components.append(grad_flattened)
                
    # Jangan lupa memasukkan komponen dari layer terakhir setelah loop selesai
    if len(current_layer_components) > 0:
         J_List.append(torch.cat(current_layer_components, dim=1))

    return J_List, J_base, J_scaler, J_wspline
