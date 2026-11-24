# Datasets

The benchmark uses public cycling data from seven laboratories. Nothing is redistributed here:
`scripts/download_data.py` fetches every file from its official source into `data/` and verifies
its checksum. Please cite the original dataset papers listed below when you use the benchmark.

## Sources and licences

| Release | What it provides | Licence | Checksums |
|---|---|---|---|
| MATR / Severson et al. ([data.matr.io/1](https://data.matr.io/1/)) | the 124 LFP cells of Severson et al. (2019), three batch `.mat` files | CC BY 4.0, as listed by the data platform | SHA-256 in `scripts/checksums.json` |
| BatteryLife processed release ([doi:10.5281/zenodo.19688272](https://doi.org/10.5281/zenodo.19688272)) | HUST, Tongji, SNL, XJTU, SDU, Michigan and ISU-ILCC in one processed format, plus the per-cell life labels used for the label-parity check | CC BY 4.0 (Zenodo record); the original datasets' own terms also apply | MD5 published on the Zenodo record, checked by the downloader |

## Files

| Key | File | Size | Checksum |
|---|---|---|---|
| `matr` | `2017-05-12_batchdata_updated_struct_errorcorrect.mat` | 3.03 GB | sha256 `9d928ab978f0e3c70b31cb833a749fedd35094d01af76475d69b40aa3497f5ba` |
| `matr` | `2017-06-30_batchdata_updated_struct_errorcorrect.mat` | 2.01 GB | sha256 `63ab200d09ecb237fee5ef3a5c5db76e3212e3206a0bd92f769e1427fed338b8` |
| `matr` | `2018-04-12_batchdata_updated_struct_errorcorrect.mat` | 3.24 GB | sha256 `62c30e413b63e6144720e016deed3661fac8468641794a5807b123fe84717998` |
| `hust` | `HUST.zip` | 1.39 GB | md5 `de6b6d1b0b20616fbb96c72f3231c082` |
| `tongji` | `Tongji.zip` | 1.44 GB | md5 `432b52d30d655c4c45c6fc6a414dd443` |
| `snl` | `SNL.zip` | 0.12 GB | md5 `900a5bb283ffb0b3255da618118510b7` |
| `xjtu` | `XJTU.zip` | 0.40 GB | md5 `ec68d223209b9ddac6c7f5592b2463cd` |
| `sdu` | `SDU.zip` | 2.01 GB | md5 `6d557d6e74e7b7cf13f54a9cedd7b38b` |
| `mich` | `MICH.zip` | 0.12 GB | md5 `cc34ea7ed8edc6419cb30757548ca3da` |
| `isu` | `ISU_ILCC.zip` | 10.06 GB | md5 `98c0561ff25eb68538572c54aeb279ea` |
| (label parity) | `Life labels.zip` | 13 kB | fetched by `scripts/run_label_parity.py` |

About 24 GB in total. Download with:

```bash
python scripts/download_data.py --dataset matr
for k in hust tongji snl xjtu sdu mich isu; do python scripts/download_data.py --batterylife "$k"; done
```

Files already present are checksum-verified and not downloaded again. A mismatch stops the
download with an error.

## Role of each dataset

| Dataset | Chemistry | Cells in the benchmark | Original publication |
|---|---|---|---|
| MATR | LFP | 124 | Severson et al., *Nature Energy* 4, 383 (2019), doi:10.1038/s41560-019-0356-8 |
| HUST | LFP | 77 | Ma et al., *Energy Environ. Sci.* 15, 4083 (2022), doi:10.1039/D2EE01676A |
| ISU-ILCC | NMC | 115 | Li et al., *Cell Rep. Phys. Sci.* 5, 101891 (2024), doi:10.1016/j.xcrp.2024.101891 |
| SDU | NMC | 69 | Wang et al., *Cell Rep. Phys. Sci.* 6, 102657 (2025), doi:10.1016/j.xcrp.2025.102657 (data: doi:10.5281/zenodo.14859405) |
| Michigan | NMC | 40 | Weng et al., *Joule* 5, 2971 (2021), doi:10.1016/j.joule.2021.09.015 |
| Tongji | NMC, NCA | 22 NMC, 42 NCA | Zhu et al., *Nat. Commun.* 13, 2261 (2022), doi:10.1038/s41467-022-29837-w |
| SNL | NMC, NCA | 7 NMC, 18 NCA | Preger et al., *J. Electrochem. Soc.* 167, 120532 (2020), doi:10.1149/1945-7111/abae37 |
| XJTU | NMC | 0 (every cell is right-censored) | Wang et al., *Nat. Commun.* 15, 4332 (2024), doi:10.1038/s41467-024-48779-z |

The processed release is described in Tan et al., *BatteryLife: A Comprehensive Dataset and
Benchmark for Battery Life Prediction*, KDD 2025, doi:10.1145/3711896.3737372.

## How cells are admitted

A cell's life is the first cycle at which its median-smoothed discharge capacity reaches 80% of its
own initial capacity (the median of its first five cycles). A cell enters the benchmark only if that
end of life is observed in the recorded data, it has discharge voltage-capacity curves at cycles 10
and 100, and it is still alive at cycle 100. Cells with a blended NCM/NCA cathode, cells cycled over
a partial depth of discharge (initial capacity below 70% of nameplate), and Sandia's LFP cells are
out of scope. `scripts/run_exclusions.py` writes the per-dataset count of every exclusion to
`results/corpus_exclusions.csv`.

For MATR the benchmark uses Severson et al.'s published lives and their cell selection: five
batch-1 cells that never reach 80% and six noisy batch-3 channels are removed, and the five batch-1
cells whose test resumed in batch 2 are merged with their continuation, which gives 124 cells.
