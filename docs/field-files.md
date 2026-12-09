# 外部の格子速度ファイルと LIC

CSV の各行を物理点 `(x, y)` と速度 `(u, v)` として読み込むと、そのまま速度照会・流線図・位相解析に渡せる。付属の合成速度場をリポジトリ直下で表示するには、次を実行する。

```sh
python examples/plot_field_file.py examples/data/synthetic_vortex.csv --output vortex.png
python examples/plot_field_file.py examples/data/synthetic_wake.csv --output wake.png
```

CSV 引数には作業ディレクトリ外のファイルも指定できる。引数を省くとスクリプトの隣の `data/synthetic_vortex.csv` を開く。[表示用スクリプト](../examples/plot_field_file.py)

![一様流に重ねた合成渦の流線図と LIC 画像](synthetic-vortex-lic.png)

左の色は速さ、矢印は流れの向きを表す。右の LIC では、渦の中心を回る筋と、その外側を下流へ抜ける筋を同じ座標で追える。

## 座標付き CSV

```python
from vectorfield import read_field_csv, write_field_csv, plot_lic

field = read_field_csv("examples/data/synthetic_vortex.csv")
print(field.grid.x.shape, field.grid.y.shape, field.values.shape)
print(field.evaluate([[3.6, 0.1], [6, 0.5]]))
ax = plot_lic(field)
write_field_csv("export.csv", field)
```

ヘッダーの既定値は `x,y,u,v`。独自のヘッダーには `columns=("X", "Y", "Ux", "Uy")`、ヘッダーなしの数値表には `columns=(0, 1, 2, 3)` のように列を指定する。行順は自由で、座標から昇順の軸と `values[j, i, :]` を再構成する。直積格子の各座標対に有限の速度が一組必要で、欠測や重複があれば例外を返す。曲線座標格子の点列を扱う際には、元の幾何に応じた補間方法を選ぶ。

書き出し順は y ごとに x の昇順。17桁の有効数字で binary64 の座標と値を保存する。周期・不透過壁を指定した格子では、ヘッダー前の `# vectorfield-grid-v1` 行が周期長と境界条件を保存する。メタデータを持たないファイルは観測窓として読み込み、`read_field_csv(path, grid=known_grid)` で手元の格子と座標を照合してその境界条件を使える。

## 成分別 RAW

各ファイルはヘッダーのない一成分の配列で、x が最も速く変化する。グリッドと、バイト順を含む浮動小数点形式を指定する。

```python
import numpy as np
from vectorfield import Grid2D, read_raw_components, write_raw_components

grid = Grid2D(np.linspace(0, 8, 33), np.linspace(-2, 2, 17))
field = read_raw_components("u.raw", "v.raw", grid=grid, dtype="<f8")
write_raw_components("export-u.raw", "export-v.raw", field, dtype=">f4")
```

`<` はリトルエンディアン、`>` はビッグエンディアン、`f4` と `f8` は4バイトと8バイトを表す。各ファイルの長さを `ny * nx * itemsize` と照合する。上の書き出し例では値が単精度に丸められる。RAW を受け渡す際は、座標・単位・成分順・型をファイルに添える。

## 同梱する合成速度場

二つの CSV は、このプロジェクト用に定義した無次元の流れ関数から生成したもので、ライセンスは本体と同じ [MIT License](../LICENSE)。領域はどちらも `[0, 8] × [-2, 2]` の観測窓である。速度には次の式の解析微分を使う。

$$
\psi(x,y)=U y+\sum_k A_k\exp\!\left[-\tfrac12\left(
\frac{(x-x_k)^2}{s_{x,k}^2}+\frac{(y-y_k)^2}{s_{y,k}^2}
\right)\right],\qquad (u,v)=(\partial_y\psi,-\partial_x\psi).
$$

| ファイル | 格子 (行 × 列) | 一様流 $U$ | 渦のパラメータ $(A,x_k,y_k,s_x,s_y)$ |
| --- | --- | --- | --- |
| [単一渦](../examples/data/synthetic_vortex.csv) | 非等間隔 33 × 65 | 0.8 | $(2.2,3.6,0.1,1.0,0.67)$ |
| [後流の対渦](../examples/data/synthetic_wake.csv) | 等間隔 17 × 33 | 0.55 | $(1.15,3.75,-0.68,1.1,0.52)$ と $(-1.15,3.75,0.68,1.1,0.52)$ |

単一渦では各軸で等分した $t\in[-1,1]$ を $0.8t+0.2t^3$ で変換し、領域の中心付近を細かく採る。後流の対渦は中心線を挟んで逆方向に回り、等間隔の観測窓上で Natural HHD による背景流の分離を試せる。次のコマンドは両 CSV を `examples/data/` に再生成する。出力先を変えるにはディレクトリを引数に渡す。[生成スクリプト](../examples/generate_synthetic_fields.py)

```sh
python examples/generate_synthetic_fields.py
```

## LIC の数値画像

`line_integral_convolution(field)` は各格子点の流線に沿ったテクスチャ平均を `(ny, nx)` の NumPy 配列で返す。速度・テクスチャを双線形補間し、速度の長さを1に揃えて中点法で前後に進む。中心を一度数え、各方向に `steps` 回まで進み、実際に得た点数で割る。観測窓から出る場合や停留点ではその方向の追跡を終え、周期軸では継ぎ目をまたぐ。両方向を等しく重み付けするので、速度の符号を反転しても同じ模様になる。

```python
from vectorfield import line_integral_convolution

image = line_integral_convolution(field, steps=12, seed=17)
```

`step_size` は物理座標での1ステップの長さで、既定値は継ぎ目を含めた最小格子間隔。`steps=0` で入力テクスチャを得る。固定の `seed` でノイズを再現でき、`noise=` に任意の有限な格子画像を渡すこともできる。図の例は CSV を表示用の256 × 128格子に補間し、階調範囲を0.35〜0.65に設定して筋を見やすくした。この表示用の細分化は追加の観測値を意味しない。

画素ごとの Python ループを避け、行ブロックごとに全開始点の座標を一括更新する。等間隔軸の区間位置は算術で求め、速度・テクスチャの照会には SciPy の線形補間を使用する。192 × 256 の二重周期格子で各方向12ステップを計算した所要時間は **0.152 秒**（Windows 11、Intel Core Ultra 9 285K、Python 3.13.12、NumPy 2.4.2、SciPy 1.17.0、1回ウォームアップ後の7回中央値）。同じ入力で再計測できる。[ベンチマーク](../benchmarks/benchmark_analysis.py)
