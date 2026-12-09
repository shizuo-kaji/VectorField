# 開境界の矩形における自然 Helmholtz–Hodge 分解

`natural_helmholtz_hodge_decomposition(field)` は、四辺が観測窓を表す等間隔の格子速度に使える。入力格子上の勾配成分 `gradient`、Hamiltonian 成分 `hamiltonian`、調和残差 `harmonic` と、最初の2成分のスカラーポテンシャルを返す。例えば領域を通り抜ける一様な流れは、全て調和残差に入る。

```python
import numpy as np
from vectorfield import Grid2D, VectorField2D, natural_helmholtz_hodge_decomposition

grid = Grid2D(np.linspace(-2, 2, 81), np.linspace(-1, 1, 61))
x, y = np.meshgrid(grid.x, grid.y)
field = VectorField2D(x + 1, y - 0.5, grid=grid)
parts = natural_helmholtz_hodge_decomposition(field)
reconstructed = parts.gradient.values + parts.hamiltonian.values + parts.harmonic.values
np.testing.assert_allclose(reconstructed, field.values, atol=1e-14)
```

## 境界の意味

矩形 $D$ の内部で速度 $(u,v)$ の発散 $d=\partial_x u+\partial_y v$ と渦度 $c=\partial_x v-\partial_y u$ をとり、この二つの**源**を矩形の外でゼロに延長する。観測窓を横切る流れや循環を許す。連続モデルでは、窓の外の源が内部に誘起する速度は調和成分に入る。[Bhatia・Pascucci・Bremer, The Natural Helmholtz-Hodge Decomposition for Open-Boundary Flow Analysis](https://bhatiaharsh.github.io/docs/pubs/2014_TVCG_nHHD.pdf)

自由空間の Green 関数 $G(r)=\log(|r|/\ell)/(2\pi)$ と畳み込みを用いて $\phi=G*d$、$H=-G*c$ とする。$\Delta\phi=d$、$\Delta H=-c$ となり、パッケージの符号規約で速度を復元できる。

$$
(u,v)=\nabla\phi + (H_y,-H_x) + h.
$$

$\ell$ は矩形の長辺の長さに取り、最後に各ポテンシャルの格子点平均がゼロになるよう加法定数を決める。この処理は総発散・総循環に対する速度の応答を保つ。矩形内の成分同士は直交するとは限らず、各成分のエネルギーの和は入力のエネルギーと異なり得る。

## 離散化と精度

各セル内の速度を双線形とし、その周囲の法線流束と接線方向の循環を物理面積で割って、セル平均の発散と渦度を求める。この平均を各セル内で一定とする。セル全体にわたる $G,\partial_xG,\partial_yG$ の積分を解析式で評価するため、頂点がセル角と重なる特異点にも任意のカットオフを設ける必要がない。返す速度はこの連続ポテンシャルを微分してから格子点に評価した値であり、標本化したポテンシャルの有限差分には別の離散化誤差がある。

自由空間カーネルにゼロ詰め FFT を使い、周期コピーが混入しない範囲を切り出す。格子点数 $N=n_x n_y$ に対して時間は $O(N\log N)$、メモリは $O(N)$。残差は各点で $h=(u,v)-\nabla\phi-(H_y,-H_x)$ と計算するので、三成分の和は丸め誤差内で入力に戻る。離散残差の発散と渦度にはセル平均化や解像度による誤差が残る。

入力は `boundary="cropped"` の非周期矩形で、各軸がそれぞれ等間隔であることが条件。x と y の間隔は異なってよい。二重周期格子には `fft_helmholtz_hodge_decomposition` を使用する。
