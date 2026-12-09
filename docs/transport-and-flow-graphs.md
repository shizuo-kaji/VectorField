# 変位場と近傍方向の解析

## 連続密度を点に輸送する

`semidiscrete_transport` は矩形上の連続分布と目標点の間で、二乗距離の平均を最小化する輸送を計算する。たとえば、幅2・高さ1の一様密度を左端と右端の2点に質量比1対3で送ると、矩形は左端から0.5の位置で分かれる。

```python
import numpy as np
from vectorfield import Grid2D, semidiscrete_transport

grid = Grid2D([0, 1, 2], [0, 1])
plan = semidiscrete_transport(grid, [[0, 0.5], [2, 0.5]], masses=[1, 3])
np.testing.assert_allclose(plan.centroids, [[0.25, 0.5], [1.25, 0.5]])
np.testing.assert_allclose(plan.displacements([[0.1, 0.5], [1.3, 0.5]]),
                           [[-0.1, 0], [0.7, 0]])
```

格子軸は密度区画の辺を指定する。`density[j, i]` に区画内で一定の非負密度を入れると、非等間隔格子でも面積を掛けて確率に正規化する。配列形状は `(ny-1, nx-1)`。目標の各質量は正とし、同じ位置の点はあらかじめまとめる。両分布の総質量は1に正規化される。

`cells[i]` は目標点 `sites[i]` に割り当てた Laguerre 領域の頂点、`masses[i]` と `centroids[i]` はその確率と重心である。`displacements(points)` は各位置から目標点へ向かうベクトルを返す。点から領域重心への変位には `site_to_centroid` を使う。速度に換算する用途では、実験の時間間隔で変位を割る。

双対問題の重みを L-BFGS で更新し、セルを矩形でクリップして質量と一次モーメントを積分する。重み付き領域の勾配には、計算した確率と目標確率の差を使う。解には最大質量誤差、反復回数、二乗輸送費が付く。指定した絶対質量誤差に達しない場合は例外で知らせる。非周期の矩形を対象とし、点群間の一対一割当には従来の `optimal_assignment_transport` が使える。[Peyré・Cuturi, Computational Optimal Transport, 第5章](https://optimaltransport.github.io/pdf/ComputationalOT.pdf#page=96)

## 速度から有向近傍グラフを作る

`projected_flow_graph` は各格子点から4近傍または8近傍へ向かう変位 `d` に対し、その点の速度 `v` の射影率 `(v·d)/|d|²` を計算する。`min_rate` を超え、指定した向きの条件 `min_alignment` を満たす辺を残す。非等間隔格子では物理距離を使用し、周期軸の端では継ぎ目を横切る近傍にも辺を張る。観測窓外に頂点は付け加えない。

```python
from vectorfield import VectorField2D, projected_flow_graph

grid = Grid2D([0, 1, 3], [0, 2], periods=(5, None))
field = VectorField2D(np.ones(grid.shape), np.zeros(grid.shape), grid=grid)
graph = projected_flow_graph(field, adjacency="axial")
assert sorted(graph.sizes) == [3, 3]   # x 方向に各行が一周する
assert graph.cyclic.all()
```

`rates` は CSR 形式で、頂点番号は `j * nx + i`。強連結成分のラベルは元の格子形状、`sizes` はラベルごとの頂点数である。`cyclic` は有向サイクルに属する格子点を示す。この判定は選んだ近傍、格子解像度、速度閾値に依存する。連続流の周期軌道の証明や Conley 指数は別途検証を要する。
