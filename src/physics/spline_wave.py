import torch
import os
import numpy as np
from src.nn.bspline import KAN
from src.operator.simple_operator import u,r,operator_wave_spline
from typing import List,Optional
from src.utils.logger import setlogger,log_loss,plot_eign_value,relative_l2_norm_log,plot_u,save_eign_history
from scipy.interpolate import griddata
from src.utils.helper import normalisasi_min_max,compute_ntk,compute_jacobian_kan



class SPLINE_WAVE:
    def __init__(self, 
                 layers: list, 
                 ics_sampler: Sampler, 
                 bcs_sampler: Sampler,
                 res_sampler: Sampler, 
                 kernel_size: int,
                 device:str,
                 coord:list, 
                 save_dir:Optional[str]=None,
                 ) -> None:
        
        # Mengambil variabel global
        self.device = device 
        self.save_dir=save_dir
        self.coord=coord
        # set folder logger
        self.dir_logger=setlogger(save_dir=save_dir)
        print(self.dir_logger)
        
        # 1. Normalization 
        X, _ = res_sampler.sample(np.int32(1e5))
        self.mu_X, self.sigma_X = X.mean(0), X.std(0)
        self.mu_t, self.sigma_t = self.mu_X[0], self.sigma_X[0]
        self.mu_x, self.sigma_x = self.mu_X[1], self.sigma_X[1]
            
            
        # 2. Samplers & Constants
        self.ics_sampler, self.bcs_sampler, self.res_sampler = ics_sampler, bcs_sampler, res_sampler
        
        # 3. NTK Settings & Logger
        self.kernel_size: int = kernel_size
        self.D1 = self.D2 = self.D3 = self.kernel_size
        self.ev_u_log:List[np.ndarray] = []
        self.ev_ut_log:List[np.ndarray] = []
        self.ev_pde_log:List[np.ndarray] = []
        self.ev_uW_log:List[np.ndarray] = []
        self.ev_utW_log:List[np.ndarray] = []
        self.ev_pdeW_log:List[np.ndarray] = []
        self.ev_uB_log:List[np.ndarray] = []
        self.ev_utB_log:List[np.ndarray] = []
        self.ev_pdeB_log:List[np.ndarray] = []
        self.ev_uScaller_log:List[np.ndarray] = []
        self.ev_utScaller_log:List[np.ndarray] = []
        self.ev_pdeScaller_log:List[np.ndarray] = []
       


        # 4. Neural Network
        
        self.nn = KAN(layers, self.device).to(self.device)
        

        # 5. Optimizer & Scheduler
        self.optimizer_Adam = torch.optim.Adam(params=self.nn.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-08)
        self.my_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=self.optimizer_Adam, gamma=0.9)
        
        # 6. Weights (Lambda)
        self.lam_u_val: torch.Tensor = torch.tensor(1.0).float().to(self.device)
        self.lam_ut_val: torch.Tensor = torch.tensor(1.0).float().to(self.device)
        self.lam_r_val: torch.Tensor = torch.tensor(1.0).float().to(self.device)


        # 7. Loggers
        self.loss_bcs_log: List[np.ndarray] = []
        self.loss_ut_ics_log:List[np.ndarray]=[]
        self.loss_res_log: List[np.ndarray] = []
        self.loss_total_log:List[np.ndarray] = []

        # 8. weights_logger
        self.lam_u_log = []
        self.lam_ut_log = []
        self.lam_r_log = [] 

    def net_u(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.nn(torch.cat([t, x], dim=1)) if x.dim() > 0 else self.nn(torch.cat([t, x], dim=0))

    def net_u_t(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        u = self.net_u(t, x)
        u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0] 
        return u_t

    def net_r(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        u = self.net_u(t, x)
        c=2
        return operator_wave_spline(u, t, x,c)
    
 
    def train(self, nIter: int = 10000, batch_size: int = 128, log_NTK: bool = False, update_lam: bool = False) -> None:
        self.nn.train()
        for it in range(nIter):

            ##. Fetch          
            X_ics, u_ics = normalisasi_min_max(self.ics_sampler, batch_size // 3,self.device)
            X_bc1, _ = normalisasi_min_max(self.bcs_sampler[0], batch_size // 3,self.device) #left cavity
            X_bc2, _ = normalisasi_min_max(self.bcs_sampler[1], batch_size // 3,self.device) #right cavity
            X_res, _ = normalisasi_min_max(self.res_sampler, batch_size,self.device)
            
            ##. Predict
            u_p_ics = self.net_u(X_ics[:, 0:1], X_ics[:, 1:2])
            u_p_bc1 = self.net_u(X_bc1[:, 0:1], X_bc1[:, 1:2])
            u_p_bc2 = self.net_u(X_bc2[:, 0:1], X_bc2[:, 1:2])
            r_p = self.net_r(X_res[:, 0:1], X_res[:, 1:2])
            u_t_p_ics = self.net_u_t(X_ics[:, 0:1], X_ics[:, 1:2])
            ## loss
            loss_bcs = torch.mean(u_p_bc1**2) + torch.mean(u_p_bc2**2)+ torch.mean((u_ics - u_p_ics)**2)
            loss_res = torch.mean(r_p**2)
                
            loss_ut = torch.mean(u_t_p_ics**2)
            loss_total = loss_bcs + loss_ut + loss_res
            loss = self.lam_u_val * loss_bcs + self.lam_ut_val * loss_ut + self.lam_r_val * loss_res
               
            # 4. Optimize
            self.optimizer_Adam.zero_grad() #menghapus nilai grad_fn sebelumnya
            loss.backward()
            # agar nilai loss, tidak langsung naik mendadak
            torch.nn.utils.clip_grad_norm_(self.nn.parameters(), max_norm=1.0)
            self.optimizer_Adam.step()


            # 5. NTK Calculation
            if (log_NTK and (it+1)%100)==0:
                params = list(self.nn.parameters())
                #store K_u,K_ut,K_r
                K_u,K_uW,K_uB=0,0,0
                K_ut,K_utW,K_utB=0,0,0
                K_r,K_rW,K_rB=0,0,0

                J_ut = J_utW = J_utB = None
                K_ut = K_utW = K_utB = None
                K_uScale=K_utScale=K_rScale=J_uScale=J_utScale=J_rScale=0
                print("Compute NTK...")
                
                
                
                X_bc_batch = torch.cat([X_ics, X_bc1, X_bc2],dim=0) #Penggabungan batch X_ics dan X_bc agar menjadi 300
                # menghitung prediksi ulang, karena graph dihapus setelah backward
                u_ntk_pred = self.net_u(X_bc_batch[:,0:1], X_bc_batch[:,1:2])
                r_ntk_pred = self.net_r(X_res[:,0:1], X_res[:,1:2])
                
                X_ics, u_ics = normalisasi_min_max(self.ics_sampler, batch_size,self.device )# Ini untuk kasus Wave dimasukan ke u_t_ntk_pred
                u_t_ntk_pred = self.net_u_t(X_ics[:,0:1], X_ics[:,1:2])         
                # hitung jacob_matrix
                J_u,J_uB,J_uScale,J_uW = compute_jacobian_kan(u_ntk_pred, self.nn,self.device)
                J_r,J_rB,J_rScale,J_rW = compute_jacobian_kan(r_ntk_pred, self.nn,self.device)
                J_ut,J_utB,J_utScale,J_utW = compute_jacobian_kan(u_t_ntk_pred, self.nn,self.device)
                #hitung kernel
                K_u = compute_ntk(J_u, len(u_ntk_pred), J_u, len(u_ntk_pred),self.device)
                K_uW = compute_ntk(J_uW, len(u_ntk_pred), J_uW, len(u_ntk_pred),self.device)
                K_uB = compute_ntk(J_uB, len(u_ntk_pred), J_uB, len(u_ntk_pred),self.device)
                K_r = compute_ntk(J_r, len(r_ntk_pred), J_r, len(r_ntk_pred),self.device)
                K_rW = compute_ntk(J_rW, len(r_ntk_pred), J_rW, len(r_ntk_pred),self.device)
                K_rB = compute_ntk(J_rB, len(r_ntk_pred), J_rB, len(r_ntk_pred),self.device)
                K_ut = compute_ntk(J_ut, len(u_t_ntk_pred), J_ut, len(u_t_ntk_pred),self.device)
                K_utW = compute_ntk(J_utW, len(u_t_ntk_pred), J_utW, len(u_t_ntk_pred),self.device)
                K_utB = compute_ntk(J_utB, len(u_t_ntk_pred), J_utB, len(u_t_ntk_pred),self.device)
                K_uScale = compute_ntk(J_uScale, len(u_ntk_pred), J_uScale, len(u_ntk_pred),self.device)
                K_rScale = compute_ntk(J_rScale, len(r_ntk_pred), J_rScale, len(r_ntk_pred),self.device)
                K_utScale=compute_ntk(J_utScale, len(u_t_ntk_pred), J_utScale, len(u_t_ntk_pred),self.device)
                #ubah ke numpy
                K_ut = K_ut.detach().cpu().numpy()
                K_utW = K_utW.detach().cpu().numpy()
                K_utB = K_utB.detach().cpu().numpy()
                K_u= K_u.detach().cpu().numpy()
                K_r = K_r.detach().cpu().numpy()
                K_uW= K_uW.detach().cpu().numpy()
                K_rW = K_rW.detach().cpu().numpy()
                K_uB= K_uB.detach().cpu().numpy()
                K_rB = K_rB.detach().cpu().numpy()
                K_utScale=K_utScale.detach().cpu().numpy()
                K_uScale=K_uScale.detach().cpu().numpy()
                K_rScale=K_rScale.detach().cpu().numpy() 
                            
                #compute trace
                tr_u, tr_ut, tr_r = np.trace(K_u), np.trace(K_ut), np.trace(K_r)
                total_tr = tr_u + tr_ut + tr_r 
                
                #hitung eign value
                ev_u=np.linalg.eigvals(K_u)
                ev_ut=np.linalg.eigvalsh(K_ut)
                ev_utW=np.linalg.eigvalsh(K_utW)
                ev_utB=np.linalg.eigvalsh(K_utB)
                ev_pde=np.linalg.eigvalsh(K_r)
                ev_uW=np.linalg.eigvalsh(K_uW)
                ev_pdeW=np.linalg.eigvalsh(K_rW)
                ev_uB=np.linalg.eigvalsh(K_uB)
                ev_pdeB=np.linalg.eigvalsh(K_rB)
                ev_ut=np.linalg.eigvalsh(K_ut)
                ev_utW=np.linalg.eigvalsh(K_utW)
                ev_utB=np.linalg.eigvalsh(K_utB)
                ev_uScaller=np.linalg.eigvals(K_uScale)
                ev_utScaller=np.linalg.eigvals(K_utScale)
                ev_pdeScaller=np.linalg.eigvals(K_rScale)

                #sorting eign value
                ev_u_sorted=np.sort(ev_u)[::-1]
                ev_ut_sorted=np.sort(ev_ut)[::-1]
                ev_utW_sorted=np.sort(ev_utW)[::-1]
                ev_utB_sorted=np.sort(ev_utB)[::-1]
                ev_pde_sorted=np.sort(ev_pde)[::-1]
                ev_uW_sorted=np.sort(ev_uW)[::-1] 
                ev_pdeW_sorted=np.sort(ev_pdeW)[::-1]   
                ev_uB_sorted=np.sort(ev_uB)[::-1] 
                ev_pdeB_sorted=np.sort(ev_pdeB)[::-1]
                ev_ut_sorted=np.sort(ev_ut)[::-1]
                ev_utW_sorted=np.sort(ev_utW)[::-1]
                ev_utB_sorted=np.sort(ev_utB)[::-1]
                ev_uScaller_sorted=np.sort(ev_uScaller)[::-1]
                ev_utScaller_sorted=np.sort(ev_utScaller)[::-1]
                ev_pdeScaller_sorted=np.sort(ev_pdeScaller)[::-1]
                #Store eign value and plot
                if (it+1) % 10000==0 or (it+1)==100:
                    self.ev_u_log.append(ev_u_sorted)
                    self.ev_ut_log.append(ev_ut_sorted)
                    self.ev_utW_log.append(ev_utW_sorted)
                    self.ev_utB_log.append(ev_utB_sorted)
                    self.ev_pde_log.append(ev_pde_sorted)
                    self.ev_uW_log.append(ev_uW_sorted)
                    self.ev_pdeW_log.append(ev_pdeW_sorted)
                    self.ev_uB_log.append(ev_uB_sorted)
                    self.ev_pdeB_log.append(ev_pdeB_sorted)
                    self.ev_ut_log.append(ev_ut_sorted)
                    self.ev_utW_log.append(ev_utW_sorted)
                    self.ev_utB_log.append(ev_utB_sorted)
                    self.ev_uScaller_log.append(ev_uScaller_sorted)
                    self.ev_utScaller_log.append(ev_utScaller_sorted)
                    self.ev_pdeScaller_log.append(ev_pdeScaller_sorted)


                    #logging total_eign_
                    plot_eign_value(self.dir_logger,it,self.ev_u_log,self.ev_ut_log,self.ev_pde_log,'TotalEign')
                    save_eign_history(self.dir_logger,self.ev_u_log,self.ev_ut_log,self.ev_pde_log,'TotalEign')
                    #logging weigth_eign
                    plot_eign_value(self.dir_logger,it,self.ev_uW_log,self.ev_utW_log,self.ev_pdeW_log,'WeigthEign')
                    save_eign_history(self.dir_logger,self.ev_uW_log,self.ev_utW_log,self.ev_pdeW_log,'WeigthEign')
                    #logging scaller_eign karena tidak ada base
                    plot_eign_value(self.dir_logger,it,self.ev_uScaller_log,self.ev_utScaller_log,self.ev_pdeScaller_log,'ScallerEign')
                    save_eign_history(self.dir_logger,self.ev_pdeScaller_log,self.ev_utScaller_log,self.ev_pdeScaller_log,'ScallerEign')
                   

                if update_lam:
                    lam_u_raw = (total_tr / tr_u).item() 
                    lam_r_raw = (total_tr / tr_r).item() 
                    lam_ut_raw= (total_tr / tr_ut).item() 
                    self.lam_u_val = torch.tensor(lam_u_raw, device=self.device).float().detach()
                    self.lam_r_val = torch.tensor(lam_r_raw, device=self.device).float().detach()
                    self.lam_ut_val = torch.tensor(lam_ut_raw, device=self.device).float().detach()
                    
                    
                    # Store NTK weights
                    self.lam_u_log.append(self.lam_u_val)
                    self.lam_ut_log.append(self.lam_ut_val)
                    self.lam_r_log.append(self.lam_r_val)
                
                del J_ut, K_ut,J_u, J_r, K_u, K_r
                torch.cuda.empty_cache()    
                      
            if it+1 % 1000 == 0:
                self.my_lr_scheduler.step()
                

            # 6. Logging & Printing
            if (it+1) % 100 == 0:
                # Store
                self.loss_bcs_log.append(loss_bcs.detach().cpu().numpy())
                self.loss_res_log.append(loss_res.detach().cpu().numpy())
                self.loss_ut_ics_log.append(loss_ut.detach().cpu().numpy())
                self.loss_total_log.append(loss_total.detach().cpu().numpy())

                # Print
                print('It: %d, Loss: %.3e, Loss_res: %.3e, Loss_bcs: %.3e, Loss_ut: %.3e' %
                      (it+1, loss.item(), loss_res.item(), loss_bcs.item(), loss_ut.item()))
                
                print(f'  lambda_u: {self.lam_u_val.item():.3e} | lambda_ut: {self.lam_ut_val.item():.3e} | lambda_r: {self.lam_r_val.item():.3e}')

                # loss_logger dan plot_grafik loss
                log_loss(self.dir_logger,it,loss_bcs.item(),loss_ut.item(),loss_res.item(),loss.item(),self.loss_bcs_log,self.loss_ut_ics_log,self.loss_res_log,self.loss_total_log)


            if (it+1)%5000==0:
                # L2_norm_logger dan Plot_U
                #persiapkan t dan x 
                example=200
                t = np.linspace(self.coord[0, 0],self.coord[1, 0], example)[:, None]
                x = np.linspace(self.coord[0, 1],self.coord[1, 1], example)[:, None]
                t, x = np.meshgrid(t,x,indexing='ij')
                X_test = np.hstack((t.flatten()[:, None], x.flatten()[:, None]))
                u_pred=self.predict_u(X_test)
                r_pred=self.predict_r(X_test)
                a=0.5
                c=2
                u_gTruth = u(X_test, a,c)
                r_gTruth = r(X_test, a, c)  
                relative_l2_norm_log(self.dir_logger,it,u_gTruth,r_gTruth,u_pred,r_pred,)

                #plot kontur predicted u vs aktual
                U_gTruth = griddata(X_test, u_gTruth.flatten(), (t, x), method='cubic')
                R_gTruth = griddata(X_test, r_gTruth.flatten(), (t, x), method='cubic')
                U_pred = griddata(X_test, u_pred.flatten(), (t, x), method='cubic')
                R_pred = griddata(X_test, r_pred.flatten(), (t, x), method='cubic')
                plot_u(self.dir_logger,it,t,x,U_gTruth,R_gTruth,U_pred,R_pred)

    
             



           
            # 7 FITUR SIMPAN: ckpoint             
            if self.save_dir and (it+1) % 10000 == 0:
                # Pastikan folder ada
                os.makedirs(self.save_dir, exist_ok=True) 
                ckpt_dir = os.path.join(self.save_dir,"checkpoint")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir,f"WAVE_{it+1}.pth") 
                #penulisan file, hanya membutuhkan alamat directory saja.
                torch.save({
                    'model_state_dict': self.nn.state_dict(),
                    'optimizer_state_dict': self.optimizer_Adam.state_dict(),
                    'loss': loss.item()
                }, ckpt_path)
                print(f"[SAVE] Checkpoint tersimpan di {ckpt_path}")

            


    # Evaluates predictions at test points
    def predict_u(self, X_test):
    
        X_star = -1+(X_test-np.min(X_test))*(1.0-(-1.0))/(np.max(X_test)-np.min(X_test))
        
        t = torch.tensor(X_star[:, 0:1], requires_grad=True).float().to(self.device)
        x = torch.tensor(X_star[:, 1:2], requires_grad=True).float().to(self.device)

        self.nn.eval()
        with torch.no_grad():
            u_star = self.net_u(t, x)
        u_star = u_star.detach().cpu().numpy()
        return u_star

    # Evaluates predictions at test points
    def predict_r(self, X_test):
          
        X_star = -1+(X_test-np.min(X_test))*(1.0-(-1.0))/(np.max(X_test)-np.min(X_test))
        
        t = torch.tensor(X_star[:, 0:1], requires_grad=True).float().to(self.device)
        x = torch.tensor(X_star[:, 1:2], requires_grad=True).float().to(self.device)
        
        self.nn.eval()
        r_star = self.net_r(t, x)
        r_star = r_star.detach().cpu().numpy()
        return r_star

    
    
