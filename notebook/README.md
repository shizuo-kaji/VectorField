# VectorField Notebooks

機能ごとに分割した実行可能なチュートリアル・デモノートブック集です。  
`01`〜`04` は基本依存（`numpy`, `scipy`, `matplotlib`）のみで実行できます。`05` の後半（Hamiltonian Neural Network）ではオプション依存 `.[hnn]`（PyTorch・OpenCV）を使います。

```sh
python -m pip install -e ".[notebook]"        # 01〜04 と 05 の Koopman 部
python -m pip install -e ".[notebook,hnn]"    # 05 の HNN 学習も含める場合
```

| ノートブック | 内容 |
| --- | --- |
| [01_basics_io_and_visualization.ipynb](01_basics_io_and_visualization.ipynb) | `Grid2D`・`VectorField2D`、勾配場・Hamiltonian 場、Duffing 系の可視化、合成渦の CSV 読込と LIC、散在点群からの局所 RBF 補間 |
| [02_hhd_transport_and_flow_graphs.ipynb](02_hhd_transport_and_flow_graphs.ipynb) | 二重周期 FFT Helmholtz–Hodge 分解、合成後流の開境界 Natural HHD、点群最適割当輸送、半離散最適輸送（Laguerre 領域）、有向近傍フローグラフ |
| [03_topology_and_cot.ipynb](03_topology_and_cot.ipynb) | Duffing 系の平衡点・分離軌道・平面 COT 語、`ScalarTopology`（隣接関係の比較、$H_0$ 持続図、帯域連結性、Reeb 半順序）、`DiskPCOT`・PsiClone 語交換・簡略化・時系列集計 |
| [04_measured_pcot.ipynb](04_measured_pcot.ipynb) | 測度付き PCOT（MPCOT）の押し出し面積測度・Flow-Area Barcode・$\Delta h \times A_{\mathrm{eff}}$ 図、超過体積縮約、5井戸反例、合成後流からの抽出、2D Navier–Stokes 周期トーラス渦合体トラッキング、FGW カップリングによる補間 |
| [05_koopman_and_hnn.ipynb](05_koopman_and_hnn.ipynb) | 疎 Koopman 生成子（Van der Pol の固有関数と制約付き近似不変量）、および Hamiltonian Neural Network（部分観測と境界法線制約からの Hamiltonian 復元、任意で PyTorch 使用） |

ブラウザで MPCOT を操作するデモは、リポジトリまたはソース配布物から起動できます。[Web デモの起動方法](../README.md#interactive-web-demo)
