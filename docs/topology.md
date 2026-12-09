# 場の位相解析

入力が速度の観測値なら `VelocityTopology`、流れ関数などのスカラー観測値なら `ScalarTopology` から始めます。鞍点の接続と境界がすでに分かっている問題では、`vectorfield.topology` の軌道木や ribbon graph を直接構成できます。

## 速度から鞍点と分離軌道を求める

次の Duffing の例は速度成分だけを入力にして、二つの渦を囲むホモクリニック軌道を追跡します。

```python
from vectorfield import Grid2D, VectorField2D, VelocityTopology
from vectorfield.topology.velocity_data import velocity_example

sample = velocity_example("duffing")
grid = Grid2D(sample["x"], sample["y"])
field = VectorField2D(sample["u"], sample["v"], grid=grid)
flow = VelocityTopology(field)
result = flow.connections()
assert [arc.kind for arc in result.connections] == ["homoclinic", "homoclinic"]
assert flow.planar_cot().word(abbreviated=True) == "b_empty-(b--)"
```

各セル内では両成分を双線形補間します。格子は非等間隔でもよく、周期軸には重複端点を除いた標本と物理周期を指定します。平衡点探索では、四隅の値域がゼロを含むセルを行ブロック単位で選び出します。候補セルに対する消去計算には、入力の浮動小数点数を正確に表す有理数を使います。無理数解の座標と固有方向は数値近似です。

返り値の `equilibria` には位置と分類、`branches` には安定・不安定多様体の各枝の点列、終了状態と理由が入ります。`connections` は両方向の追跡結果を照合して採択された接続です。近接していても追跡長不足や接続検査で決着しなかった枝は `branches` から調べられます。周期境界をまたぐ接続には巻き数が付きます。

`planar_cot(domain="auto")` は非周期の切り出し領域で、厳密な Hamiltonian の存在、正則な外周水準、閉じた鞍点ループの埋め込みと内外関係を検査します。`domain="open_disk"` は外周に単一の正則な帯があると利用者が指定するモードです。円板としての条件を満たさない場合は `ValueError` が理由を返します。ヘテロクリニック接続を含む場やトーラス上の接続の調査には `connections()` を使います。

## スカラー観測値の連結性を調べる

```python
from vectorfield import Grid2D, ScalarTopology
from vectorfield.topology import OpenInterval, interval_diagram

model = ScalarTopology(Grid2D([0, 1], [0, 1]), adjacency="axial")
height = [[0, 2], [2, 0]]
result = model.persistence(height)
assert [(bar.birth, bar.death) for bar in result.finite_pairs] == [(0, 2)]
assert model.bands(height).query(OpenInterval(-1, 1)).components == ((0,), (3,))
order = model.reeb_order(height)
assert interval_diagram(order).to_poset() == order
```

この格子の低い二頂点は四近傍では高さ 2 で初めて連結します。`adjacency="eight"` にすると高さ 0 で対角線が両者を結びます。`pl-main` と `pl-anti` は、それぞれ一本の対角線で各セルを三角形分割した PL モデルです。モデルを再利用すると、次のスカラー場でも同じ辺を使えます。

| 計算 | 出力と計算規模 |
| --- | --- |
| `persistence` | 同じ高さを一括処理した通常の H0。有限バー、無限バーの出生、合流イベントを返します。高さは binary64 です。 |
| `bands` | 開区間内の成分と、区間を広げたときの包含写像。各クエリは頂点数と辺数の和に対して線形です。高さの比較には有理数を使います。 |
| `reeb_order` | 連結な有限グラフ上の Reeb 半順序。整数・有理数の高さを保持します。参照アルゴリズムは最悪で三次時間を要し、既定の上限は 128 頂点です。 |

`band_connectivity.identity_interleaving` は同じグラフ上の二つの場を比較し、両方向の写像と上界を返します。`band_audit` では写像の検証や下界の検査ができます。`robustness` にはアンカーを固定した場合の連結性の頑健性、`sampling_audit` にはセル対角線による判定の差を調べる関数があります。

## 既知の軌道木を比較する

```python
from vectorfield.topology import DiskPCOT, marked_distance
from vectorfield.topology.examples.ribbon import doublewell_example
from vectorfield.topology.features import ProfileVectorizer, disk_records

disk = DiskPCOT.from_ribbon(doublewell_example().orbit)
assert DiskPCOT.from_dict(disk.to_dict()) == disk
assert marked_distance(disk, disk) == 0
record = disk_records(disk)
vectorizer = ProfileVectorizer(resolution=8).fit([record])
assert vectorizer.transform([record], "attachment_pi").shape == (1, 64)
```

`DiskPCOT` は正則な周期境界を一つ持ち、分岐する各ファイバーが一つの Morse 鞍点を含む円板を扱います。高さ、帯の接続、境界印、時間の向きを保存し、帯を切った COT 語を `decode_cut_word` で読めます。`marked_distance` は同じ時間向きの規約で境界印を保つ厳密な interleaving 距離を求めます。組合せ探索を含むため、小規模な木での比較に適します。

- 複数鞍点を含む既知のファイバーには `ribbon_graph.RibbonGraph` と `RibbonOrbitTree` を使います。half-edge の貼り合わせ、頂点周りの巡回順序、帯の接続を保存します。
- 平面の COT 語は `parse_planar_word`、向き付き鞍点図式は `decode_planar_diagram` で読み込みます。`planar_transition.transitions` は指定した一段遷移の候補を列挙します。
- `branch_display`、`attachment_code`、`tree_coarsening` は接続付きバー、接続符号、既知の高さ付き木の縮約を扱います。`tree_view_features` は合流高さ行列と persistence image を計算します。
- `features.profile_records` は一次元の観測列を道グラフとして扱い、`features.periodic_records` は二次元配列を両軸周期の四近傍グラフとして扱います。`fork_landscape` と `marked_landscape` は木の分岐や境界印に基づく数値表現です。複数標本の PI を比較する場合は、学習用標本で一度 fit した `ProfileVectorizer` を使い回します。

## 測度付き PCOT（Measured PCOT: MPCOT）

高さと接続に加えて**押し出し面積測度**（Reeb グラフの同値点集合の面積／頂点数）を保持する `MeasuredReebGraph` と `MeasureNetwork` を備えています。単連結な矩形・円板だけでなく、周期トーラス（$\beta_1 \ge 1$ のサイクル付き Reeb グラフ）や非等間隔格子にも対応し、追加の外部依存なし（NumPy/SciPy のみ）で最適輸送距離・時系列渦トラッキング・Barycenter・測地線補間・可視化を実行できます。

```python
import numpy as np
from vectorfield import Grid2D, ScalarTopology, VelocityTopology, read_field_csv
from vectorfield.topology import (
    coorbit_w1_distance,
    mpcot_barycenter,
    mpcot_fgw_distance,
    mpcot_geodesic,
    mpcot_tlb_distance,
)

grid = Grid2D(np.linspace(-2, 2, 25), np.linspace(-2, 2, 25))
X, Y = np.meshgrid(grid.x, grid.y)
topo = ScalarTopology(grid, adjacency="pl-main")
rg = topo.measured_pcot((X**2 - 1.0) ** 2 + Y**2)
rg_clean, features = rg.coarsen(min_excess_volume=0.01, cap_scale=2.0)
mn = rg_clean.to_measure_network(arc_bins=4)

# 速度場からは HHD（fft_hhd / natural_hhd）または非等間隔格子対応の least_squares で抽出
wake = VelocityTopology(read_field_csv("examples/data/synthetic_wake.csv")).measured_pcot()
assert abs(wake.reeb.total_mass() - 1.0) < 1e-12
```

- **距離と数値的な上下界**　同じ重み付き非補間グラフで高さを比較し、`alpha=0`、`cap_scale=None` としたとき、Co-Orbit $W_1$ の半分は $\mathrm{TLB}_1$ の下限です。$p=1,2$ で $\mathrm{TLB}_p \le d_{\mathrm{GW},p} \le \inf_c\|f-g-c\|_\infty$ が成立します。`mpcot_tlb_distance` の既定値は重み付き分位関数の段差ごとに積分し、線形最適輸送を解きます。正整数の `n_quantiles` は中点近似を選び、誤差は正負のどちらにもなります。`mpcot_fgw_distance(..., return_bounds=True)` は、同じ設定での TLB と、探索したカップリングによる FGW の上限を返します。数値には浮動小数点とソルバーの許容誤差が含まれます。
- **スパイクの影響**　`alpha=0, p=1, cap_scale=τ` の場合、質量 $\eta$ の集合を少なくとも一方の端点に持つ対だけで帯域幅が変わるなら、恒等カップリングの歪みによる距離上限は $\eta\tau$ です。スパイクが他の点どうしの経路を変える場合や、平均中心化した高さを使う既定の `alpha=0.25` では、この質量比例の上限は一般に成立しません。
- **時系列と補間**　`track_measured_series` は数値的に求めた FGW カップリングから渦の継続・合流・分裂・発生・消滅を追跡し、`mpcot_barycenter` は有限支持上の Fréchet 平均を近似します。`mpcot_geodesic` は `cap_scale=None` の距離に対応します。大域最適なカップリングを与え、その正質量をすべて保持すると定速測地線になります。自動計算では局所解を使うことがあります。`disk_pcot_to_measured_reeb` と `measured_reeb_to_disk_pcot` は適用条件を満たす木を `DiskPCOT` と相互変換します。
- **可視化**（`vectorfield.topology.views.measured`）：`draw_flow_area_barcode`（幅＝軌道周期密度・塗り面積＝渦面積の流束–面積バーコード）、`draw_height_area_diagram`（$\Delta h \times A_{\mathrm{eff}}$ 図）、`draw_barrier_image`（2D 過剰障壁分布）、`draw_tracking_diagram`（時系列渦軌跡図）。

## コマンドラインと図

```sh
vectorfield-planar velocity-example duffing | vectorfield-planar connections --file - --domain auto
vectorfield-planar example | vectorfield-planar word --file - --abbreviated
vectorfield-disk example mixed
python -m vectorfield.topology.examples.ribbon_demo --output ribbon-figures
```

ディスクの JSON には `vectorfield-disk word`、`section`、`distance`、`bars` が使えます。`bars` は接続付きバーを SVG として標準出力に書き出します。描画用 API には、既存の Matplotlib Axes に接続区間図を描く `views.interval.draw_diagram`、枝の対応をブラウザ上でたどれる HTML を生成する `views.explorer.write_explorer` があります。

## デモとチュートリアル

ブラウザで Flow-Area Barcode、5井戸の反例、スパイクの影響、2D Navier–Stokes 渦合体、合成速度場の HHD を調べられます。同じ解析を Python で実行するノートブックも同梱しています。[Web デモの起動方法](../README.md#interactive-web-demo) · [位相解析ノートブック](../notebook/03_topology_and_cot.ipynb) · [Measured PCOT ノートブック](../notebook/04_measured_pcot.ipynb)
