import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        device,
        grid_size=5,                                                    # banyaknya kotak
        spline_order=3,                                                 
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,                                                  # toleransi jarak pasak tiang pancang
        grid_range=[-1, 1],                                             # range, tiang pasak
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.device=device

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h   
                + grid_range[0]                                         # Buat koordinate tiang pancang
            )
            .expand(in_features, -1)                                    #kopi koordinat tiang pancang sebanyak input, hasil tidak berurutan
            .contiguous()                                               #menyalin alamat agar urutannya sama
        )                               
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
            .to(device)
        )                                                               # matrix 3x3,untuk menyimpan data weight masing ada 8 value yang bisa diubah
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )                                                           # simpan nilai scaler spline

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()
        self.to(self.device)

    def reset_parameters(self):
        torch.nn.init.kaiming_normal_(
            self.base_weight, a=math.sqrt(5) * self.scale_base
        )
        with torch.no_grad():
            noise = (
                (
                                # banyaknya tiang pancang,
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_normal_(
                    self.spline_scaler, a=math.sqrt(5) * self.scale_spline
                )

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).mengambil banyaknya data sesuai batch_size tiap input

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features  #pastikan bahwa dimensi x harus 2 dimensi, dan x memiliki kolom sebanyak in_feature

        grid: torch.Tensor = (
            self.grid
        )  # (koordinate seluruh titik termasuk koordinat titik kerja dan titik lebih kiri-kanan
        x = x.unsqueeze(-1)
        # spline orde 0
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)       #menghasilkan basis dengan nilai 1/0 dari nilai True/False dari operasi &
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)]) #<----(x mines grid)
                / (grid[:, k:-1] - grid[:, : -(k + 1)]) #<----(tiang kiri mines tiang kanan) 
                * bases[:, :, :-1] #<----basis lama kiri, dimensinya dikurang 1 data
            ) + (
                (grid[:, k + 1 :] - x) #<----(grid mines x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:] #<----basis lama kanan, dimensinya dikurang 1 data
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.view(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        output = spline_output  # + base_output

        output = output.view(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


class KAN(torch.nn.Module):
    def __init__(
        self,
        layers_hidden,
        device,
        grid_size=7,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KAN, self).__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        #self.device=device
        self.device = torch.device(device)    
        self.layers = torch.nn.ModuleList()
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    device=self.device,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )
        self.to(self.device)
    def forward(self, x: torch.Tensor, update_grid=False):
        for layer in self.layers:
            if x.device !=self.device:
                x=x.to(self.device)
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
            
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )


class PINNKAN(nn.Module):
    def __init__(self, network, activation=None):
        super(PINNKAN, self).__init__()
        self.model = KAN(network)
        self.activation = activation
        self.network = network
        self.layers = nn.ModuleList()

    def forward(self, x, x_min=0, x_max=1):
        # T, X, Y = torch.meshgrid(x[:, 0], x[:, 1], x[:, 2], indexing="ij")
        # coordinates = torch.stack([T.flatten(), X.flatten(), Y.flatten()], dim=1).to(
        #     self.device
        # )
        # coordinates.requires_grad = True  # Ensure coordinates require grad
        return self.model(x)


"""
# koordinate yang terbentuk torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]   
                           
#[-2.2, -1.8, -1.4,  -1.0, -0.6, -0.2, 0.2, 0.6, 1.0,  1.4, 1.8, 2.2]
# yang dikontrol hanya hanya pada 6 titik pancang
# -1.0     -0.6         -0.2            0.2         0.6      1.0 


#   Kotak 1      Kotak 2      Kotak 3      Kotak 4      Kotak 5
# [--------]   [--------]   [--------]   [--------]   [--------]

# |        |   |        |   |        |   |        |   |        |
# O        O   O        O   O        O   O        O   O        O
# 1          2            3             4           5          6  <-- TOTAL: 6 TIANG!
# -1.0     -0.6         -0.2            0.2         0.6      1.0    sebelum noise


# Logika nois
# Sumbu Y (Nilai Noise: antara -0.5 s.d +0.5) nilai noise diberikan pada arah sumbu Y
#       ^
# +0.5  |          (X=-0.6, Y=+0.3)
#
#       |             O
#  0.0  |----------------------------------------------- (Garis Datar Nol)
#       |      O              O              O      O
# -0.5  |   (X=-1.0)       (X=-0.2)       (X=0.6) (X=1.0)

#       |                               O
#       |                            (X=0.2)
#       +----------------------------------------------------> Sumbu X
#            -1.0    -0.6   -0.2     0.2    0.6    1.0
#          [=============================================]
#                     Area Kerja Utama Grid



# algoritma terbentuknya kotak pada basis :
# bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
#1. Potongan Kiri (grid[:, :-1])   :  O--------O--------O--------O--------O
#   (Hanya menyediakan tiang kiri)   -2.2     -1.8     -1.4     -1.0     -0.6

#2. Potongan Kanan (grid[:, 1:])   :           O--------O--------O--------O--------O
#   (Hanya menyediakan tiang kanan)           -1.8     -1.4     -1.0     -0.6     -0.2
#
#                                              ||
#                                              || ( Dipertemukan via operasi '&' )
#                                              
#
#3. Hasil Kotak Terbentuk          :  [Kotak 1][Kotak 2][Kotak 3][Kotak 4][Kotak 5]
#   (Rentang Interval Sempurna)       -2.2 s.d -1.8 s.d -1.4 s.d -1.0 s.d -0.6 s.d
#                                     -1.8     -1.4     -1.0     -0.6     -0.2
"""