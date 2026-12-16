import sys
from pathlib import Path
import scipy.io # Dikembalikan menggunakan scipy karena file bukan v7.3
import numpy as np
import matplotlib.pyplot as plt

def read_and_plot_pressure():
    # 1. Atur jalur folder secara dinamis (Eksekusi langsung dari folder utils)
    CURRENT_DIR = Path(__file__).resolve().parent
    ROOT_DIR = CURRENT_DIR.parent.parent
    file_path = ROOT_DIR / "data" / "0_1_second"/"u_velo.mat"
    
    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan di sistem: {file_path}")
        
    print(f"Membaca file data dari: {file_path}")
    
    # 2. Memuat file berbasis MATLAB v6 / v7 standar menggunakan scipy
    mat = scipy.io.loadmat(str(file_path))
    
    keys = list(mat.keys())
    print(f"Variabel terdeteksi di dalam file .mat: {keys}")
    target_key = [k for k in keys if 'internal' in k.lower() or 'cavity' in k.lower()]
    if not target_key:
        target_key = [k for k in keys if not k.startswith('__')]
        
    var_name = target_key[0]
    print(f"Mengekstrak data dari variabel: '{var_name}'")
    
    # Extract matriks data asli
    data_mat = mat[var_name]
    print(f"Dimensi data asli yang dimuat: {data_mat.shape}")

    # 3. Ekstrak Koordinat dan Variabel Tekanan (P) untuk Grid 80x80
    n_x = 200
    n_y = 200
    
    # Memastikan dimensi data tepat 2D murni berukuran 80x80
    if len(data_mat.shape) == 2 and data_mat.shape[0] == n_y and data_mat.shape[1] == n_x:
        print("Mendeteksi format data matriks 2D murni (80x80) berisi nilai P saja.")
        
        # Buat koordinat dasar grid otomatis
        x_base = np.linspace(0, 1, n_x)
        y_base = np.linspace(0, 1, n_y)
        X_orig, Y_orig = np.meshgrid(x_base, y_base)
        
        # Data Z diambil langsung dari matriks P murni tersebut
        Z_orig = data_mat
    else:
        # Pengecualian keamanan jika format data ternyata tidak sesuai asumsi P murni 80x80
        raise ValueError(f"Format data tidak sesuai untuk matriks P murni 2D 80x80. Dimensi terdeteksi: {data_mat.shape}")

    # =================================================================
    # PROSES ROTASI: MENUKAR DATA SUMBU Y MENJADI DATA SUMBU X
    # Menggunakan Transpose (.T) pada grid dan nilai agar orientasi berputar
    # =================================================================
    X = Y_orig.T
    Y = X_orig.T
    Z = Z_orig.T
    # =================================================================


    print(f"Ukuran akhir matriks Kontur Tekanan (P): {Z.shape}")

    # 4. Pembuatan Plot Kontur Tekanan 2D
    plt.figure(figsize=(8, 7))
    contour_filled = plt.contourf(X, Y, Z, levels=100, cmap='coolwarm')
    plt.contour(X, Y, Z, levels=15, colors='black', alpha=0.15, linewidths=0.5)
    
    cbar = plt.colorbar(contour_filled, fraction=0.046, pad=0.04)
    cbar.set_label('Distribusi Tekanan $P$ ($p$)', rotation=270, labelpad=20, fontsize=11)
    
    plt.title('Plot Kontur Distribusi Tekanan 2D ($P$)', fontsize=13, pad=15)
    plt.xlabel('Sumbu X')
    plt.ylabel('Sumbu Y')
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    
    # 5. Tampilkan langsung ke Layar
    print("\n[PROSES] Membuka jendela grafik kontur Tekanan...")
    plt.show()

if __name__ == "__main__":
    read_and_plot_pressure()
