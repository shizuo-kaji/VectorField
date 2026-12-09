# 円板 PCOT の時系列、COT 交換、枝の簡略化

`summarize_pcot_series` は、観測時刻ごとの `DiskPCOT` を、高さ・枝の接続・物理境界・時間方向を含めて比較する。速度スナップショットから直接得られるのは、現在は適用条件を満たす平面上の COT 語まで。円板 PCOT に進むには、各中心・鞍点のエネルギー、正則な物理境界とその高さ、Hamiltonian の向きの根拠が要る。[速度からの COT と円板の適用条件](topology.md)

## 既知の流れを時系列で比較する

次の解析例の Hamiltonian は `H = a (x⁴/4 − x³/3 − x² + y²/2)`。正の `a` では `H = a` が二つの井戸を囲む正則な境界、内部には中心が2個、鞍点が1個ある。向きは `(H_y, −H_x)` とする。各フレームの係数は格子点 `(0, 1)` の水平速度から読み取れる。高さの根拠は既知の式で、格子の近似積分には依存しない。

```python
from fractions import Fraction as F

import numpy as np
from vectorfield import Grid2D, VectorFieldSeries
from vectorfield.topology.cot_interchange import disk_from_cot, read_psiclone_word
from vectorfield.topology.disk_simplify import simplify_disk
from vectorfield.topology.pcot_series import summarize_pcot_series

grid = Grid2D(np.arange(-4, 5), np.arange(-4, 5))
x, y = np.meshgrid(grid.x, grid.y)
velocity = np.stack((y, -x * (x + 1) * (x - 2)), axis=-1)
series = VectorFieldSeries(grid, [0, 0.5, 2, 3], [a * velocity for a in (1, 1, 0, 2)])
interior = read_psiclone_word("b--{s-,s-}")

def witnessed_disk(time, snapshot):
    a = F(float(snapshot.u[5, 4]))
    if a <= 0:
        raise ValueError("正の係数を持つ Morse 円板の条件を満たさない")
    heights = {(): 0, (0,): -8 * a / 3, (1,): -5 * a / 12}
    return disk_from_cot(interior, heights=heights, boundary_height=a, orientation=1)

frames = list(series.pcot_frames(witnessed_disk, series_id="wells", convention="analytic H, cap=a"))
summary = summarize_pcot_series(frames)
assert [(r.first_time, r.last_time, r.samples) for r in summary.runs] == [(0, 0.5, 2), (3, 3, 1)]
assert len(summary.states) == 2
assert summary.observations[2].failure and not summary.transitions
assert len(summarize_pcot_series(frames, state="cot").states) == 1

reduced = simplify_disk(frames[0].value, F(1, 2))
assert [branch.persistence for branch in reduced.removed] == [F(5, 12)]
assert not simplify_disk(frames[-1].value, F(1, 2)).removed
```

最初の2点の区間は観測範囲 `[0, 0.5]` で、標本数は2。時刻2の失敗を挟む2区間の間に遷移は数えない。時刻3では境界も臨界値も2倍になり、完全な境界切断語は同じでも PCOT は異なる。

## フレームと集計の規約

- 既存の円板や語は `PCOTFrame(time, series_id, convention, value)` で渡す。欠測・適用条件の失敗は `PCOTFrame(time, series_id, convention, failure="理由")` とする。`pcot_frames` の抽出関数は測定時刻・その時刻の場を取り、円板を返す。入力がそのモデルに適合しないときは理由を付けた `ValueError` を投げる。
- 速度から定常スナップショットの語を求める場合は `summarize_pcot_series(series.cot_frames(series_id="flow"), state="cot")` を使う。各時刻で `VelocityTopology.planar_cot` の領域・発散・分離軌道などの条件を検査する。既定は `domain="auto"`。外側の正則な帯を別途確認した場合に限り `domain="open_disk"` を指定できる。得られた語を PCOT モードで渡すと、高さの根拠不足がフレームの失敗理由に残る。
- 異なる生成法、根の選択、較正・エネルギーの原点や単位には異なる `convention` を与える。規約を変更すると区間が分かれ、変更前後の遷移も数えない。複数系列は交互に入力でき、各系列内で時刻は厳密に増加する。
- `states` は最初の観測順の代表、`observations` は状態 ID または失敗理由、`runs` は区間、`transitions[(i, j)]` は直接隣接した異なる状態間の回数。同じ状態への反復は区間の標本数に入る。`min_samples=k` は両側に連続 (k) 標本以上ある遷移を選ぶ。短い区間を飛び越えた遷移は作らず、全区間を `runs` に残す。
- PCOT の状態判定は頂点番号・帯番号・正則な辺の細分に依存しない。各フレームの木を1回ずつ走査して部分木に ID を割り当て、系列ごとに直前の観測と比較する。任意の `distances=True` は、同一規約の連続する円板の境界印付き厳密距離を `distance_from_previous` に付ける。向きの異なる対には `distance_failure` が入る。異なる木の距離は小規模木向けの厳密探索である。

この集計が記述するのは観測間の状態変化であり、分岐の発生時刻や非定常流の粒子運動を特定するには別途時間方向の情報が要る。

## PsiClone のテキストと普通の COT

`read_psiclone_word` と `write_psiclone_word` は、PsiClone の完全表記のうち次の型を交換する。外部パッケージや保存オブジェクトの読み込みは不要。

| 交換表記 | 平面 COT とポートの扱い |
|---|---|
| `a0(...)`, `a±(...)`, `a2(...,...)` | `a_empty` の順序付き A 列、符号付き内側、正負の C 列。空リストは空欄または `L`。 |
| `s±`, `b±±{...,...}`, `b±∓(...,...)` | 中心、同符号の交換可能な2枝、符号で順序が決まる異符号の2枝。 |
| `B±{...}`, `c±(...,...)` | `beta±` の巡回 C 列（回転を同一視）、`c±` の符号付き B と逆符号の線形 C 列（順序を保存）。列の区切りは `.`。C 列の `L+`・`L-` は対応するポート符号も検査する。 |

入力全体は `a0` 根または符号付き B 部分木。既定では各ポートを完全に書く。例えば `b--` だけでは深さで枝を隠した表示と区別できない。一方、**出力元が通常の PsiClone 略記を生成したと確認できる場合**は `read_psiclone_word(text, abbreviated=True)` とする。この指定で、単独の非終端ラベルに省略された中心・空リストを文法に従って補う。旧例 `a0(a+.a+.a2(c+,L).a-.a-)` と `b+-(B+{c+.c+.c+(b++,c-)},s-)` をこのモードで読める。上の二重井戸の例も、この前提があれば `read_psiclone_word("b--", abbreviated=True)` から同じ実測高さで円板を構成できる。深さによる省略図・TeX・独自注記は対象外。交換時には、巡回列の開始位置や区切り文字の違いが正規化される。

`disk_interior_cot(disk)` は、指定された円板の境界の内側を普通の COT 部分木として取り出す。`write_psiclone_word(disk_interior_cot(disk))` で交換できる。`disk_from_cot` はこの部分木のほか、`VelocityTopology.planar_cot` の円板根、物理境界の帯で切った完全語も受け取る。各臨界値の辞書のキーは、**正規化後の内側の部分木**の子番号へのパスである。同じ語を持つ兄弟をどちらの実測点に対応づけるかは入力側で記録する。この逆変換の対象は単一鞍点のファイバーを持つ円板であり、穴を表す内部境界や複合鞍点は検証エラーとなる。正則な細分や元の帯番号も必要な往復保存には `DiskPCOT.to_dict()/from_dict()` を使う。

## エネルギーを使った簡略化

`simplify_disk(tree, max_persistence)` は、全ての枝が物理境界に向かって上昇する木に対して sublevel H₀ の elder rule を適用する。境界へ下降する木では `−H` に同じ規則を適用する。出生と合流の高さの差が指定値以下の有限枝を接続に沿って取り除く。残る枝は必ず自分より長い枝に付くため、元の高さのまま境界と本質的な枝を保つ部分木になる。閾値は `int` または `Fraction` で、エネルギーと同じ単位で指定する。

`source_vertices`・`source_bands` は結果 ID から元の ID への表。`removed` には除去枝ごとの元の中心から合流点までの頂点と寿命を記録する。合流点が残る枝にも属する場合は両方に現れる。分岐と合流が混在する円板、中心の出生高が同値で elder の選択が一意でない木は対象外。この簡略化には一般の円板に対する距離誤差保証や、与えられた物理場の摂動の構成は含まれない。
